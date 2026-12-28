#!/usr/bin/env python3
"""Finalize the V3 candidate: integrity re-read, V1/V2/V3 audit, unresolved accounting, statistics, card,
SHA-256 manifest, atomic activation of final_dataset/v3 (a previous v3 is kept as v3.previous.<ts>).
V2 and V1 are never modified."""
import hashlib, json, sqlite3, sys, time, unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
import v3_audit  # noqa: E402

W = HERE.parent
STAGE = W / "final_dataset" / "v3.partial"
OUT = W / "final_dataset" / "v3"
NAME = "uzbek_corpus_active_phase_v3.jsonl"
DB = W / "checkpoints" / "v3.sqlite"


def log(m):
    print(f"[v3-finalize {time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def stage(c, name):
    c.execute("INSERT OR REPLACE INTO meta VALUES ('v3_pipeline', ?)", (json.dumps({"stage": name, "since": time.time()}),))
    c.commit()


def main():
    c = sqlite3.connect(DB, timeout=60)
    b = json.loads((STAGE / "build_stats.json").read_text())
    st = b["stats"]
    stage(c, "Validation")
    log("integrity re-read")
    n = bad = nfc = 0
    tok = 0
    with open(STAGE / NAME, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            n += 1
            bad += not (isinstance(d.get("text"), str) and d["text"].strip() and list(d) == ["text"])
            nfc += unicodedata.normalize("NFC", d["text"]) != d["text"]
    for line in open(STAGE / "section_provenance.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d.get("v3_disposition") == "training_export":
            tok += d["tokens"]
    if n != st["rows"] or tok != st["tokens"] or bad or nfc:
        raise SystemExit(f"integrity failure rows {n}/{st['rows']} tokens {tok}/{st['tokens']} bad {bad} nfc {nfc}")
    log(f"rows {n}, tokens {tok}: consistent")
    log("V1/V2/V3 audit (V1, V2 cached)")
    aud = v3_audit.main(str(STAGE / NAME))
    (STAGE / "residual_errors.json").write_text(json.dumps(aud, indent=1, ensure_ascii=False))
    pt = aud["page_tasks"]
    v2stats = json.loads((W / "final_dataset" / "v2" / "dataset_statistics.json").read_text())
    usage = {r[0]: r[1] for r in sqlite3.connect(f"file:{W / 'checkpoints' / 'v2.sqlite'}?mode=ro", uri=True).execute(
        "SELECT 'api_tokens', COALESCE(SUM(prompt_tokens),0)+COALESCE(SUM(completion_tokens),0) FROM model_tasks")}
    c3 = sqlite3.connect(f"file:{W / 'checkpoints' / 'v3.sqlite'}?mode=ro", uri=True)
    v3runs = {pv: {"requests": n, "tokens": t} for pv, n, t in c3.execute(
        "SELECT prompt_version, COUNT(*), COALESCE(SUM(prompt_tokens),0)+COALESCE(SUM(completion_tokens),0) FROM model_runs "
        "WHERE status!='skipped' GROUP BY 1")}
    v3tok = sum(x["tokens"] for x in v3runs.values())
    stats = {"version": "V3-CANDIDATE-v1.1", "build": b["version"], "rules": b["rules"], "dataset": NAME,
             "status": "V3 CANDIDATE - automatically validated; residual errors measured in residual_errors.json; "
                       "unresolved errors are listed, not claimed repaired; manual review optional, not performed",
             "rows": n, "gemma_tokens": tok, "characters": st["chars"], "bytes": (STAGE / NAME).stat().st_size,
             "tokenizer": v2stats["tokenizer"], "token_counting": "exact: changed rows re-tokenized, unchanged rows keep V2 counts",
             "base": {"dataset": "V2", "rows": v2stats["rows"], "gemma_tokens": v2stats["gemma_tokens"]},
             "build_stats": st, "quarantined_critical_rows": st.get("quarantined_critical_rows", 0),
             "api_inference": {"new_tokens_v3": v3tok, "v3_runs_by_prompt": v3runs,
                               "cumulative_recovery_tokens": usage["api_tokens"] + v3tok,
                               "budget": 250_000_000, "remaining": 250_000_000 - usage["api_tokens"] - v3tok,
                               "model": "zehnmind-26b-v41 only (guarded session, thinking disabled)"},
             "page_tasks": pt}
    (STAGE / "dataset_statistics.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    (STAGE / "versions.json").write_text(json.dumps({"V3": stats["version"], "base_V2": "V2-IMPROVE-v1", "rules": b["rules"],
                                                     "fontmap": "V3-FONTMAP-v1.0", "pagecheck": "V3-PAGECHECK-v1.0",
                                                     "audit": aud["audit_version"]}, indent=1))
    (STAGE / "README.md").write_text(
        "# Uzbek corpus active phase - V3 candidate\n\n"
        f"`{NAME}`: one natural logical section per UTF-8 NFC JSONL row (`text`). {n:,} rows, {tok:,} Gemma tokens.\n\n"
        "Built from the frozen V2 export with deterministic, source-verified recovery; the only model-derived changes are\n"
        "PUA glyph maps confirmed by 3 independent zehnmind-26b-v41 crop readings (PUA-CROP-v2):\n"
        "font-verified PUA mapping from the source PDFs, contextual Uzbek apostrophes (U+02BB / U+02BC), Roman numerals\n"
        "typed in Cyrillic, lexicon-verified mixed-script words, lexicon/document-verified legacy-font slots, JSON-escaped LaTeX controls, and strictly anchored\n"
        "native-text-layer patches for omitted text, numbers, script and unsupported additions.\n\n"
        "Files: `section_provenance.jsonl` (per row: V2 provenance + V3 changes), `v3_patch_history.jsonl` (every applied\n"
        "source patch with evidence), `v3_rejected_patches.jsonl`, `quarantine_critical.jsonl` (rows with unresolved critical\n"
        "corruption, excluded from training), `residual_errors.json` (V1/V2/V3 identical detectors + page-task accounting),\n"
        "`dataset_statistics.json`, `SHA256SUMS`.\n\nResidual errors remain and are reported; nothing unresolved is claimed repaired.\n")
    stage(c, "Export")
    files = sorted(p for p in STAGE.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (STAGE / "SHA256SUMS").write_text("".join(f"{sha_file(p)}  {p.name}\n" for p in files))
    if OUT.exists():
        OUT.rename(OUT.parent / f"v3.previous.{int(time.time())}")
    STAGE.rename(OUT)
    c.execute("INSERT OR REPLACE INTO meta VALUES ('v3_export', ?)", (json.dumps({"path": str(OUT / NAME), "rows": n,
                                                                            "tokens": tok, "finished": time.time()}),))
    stage(c, "Completed")
    log(f"activated {OUT}")


if __name__ == "__main__":
    main()
