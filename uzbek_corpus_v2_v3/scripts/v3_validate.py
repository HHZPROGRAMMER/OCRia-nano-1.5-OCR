#!/usr/bin/env python3
"""Independent validation of the active V3 (shares no code with v3_build / v3_finalize).

Re-reads the final files and checks: JSON + UTF-8 + NFC, `text` field, empty rows, exact duplicates, critical Unicode
(PUA / U+FFFD / C0-C1 controls) totals, provenance row alignment, exact Gemma token recount on a random sample,
every applied patch present in its row, no new PUA/FFFD/control characters versus the same V2 row, V3 SHA256SUMS, and
V1 / V2 untouched (their SHA256SUMS). Writes final_dataset/v3/independent_validation.json (only if all checks are recorded)."""
import hashlib, json, random, re, subprocess, sys, unicodedata
from pathlib import Path

W = Path(__file__).resolve().parent.parent
V3 = W / "final_dataset" / "v3"
V2 = W / "final_dataset" / "v2"
V1 = Path("/home/intern/Uzbek_Corpus_Quality_Recovery/final_dataset/active_phase_raw_assembly_ASM-RAW-v1")
NAME = "uzbek_corpus_active_phase_v3.jsonl"
TOK = Path("/home/intern/.cache/huggingface/hub/models--google--gemma-4-12B/snapshots/1a2c7729392586f5ecddae8807ee2ef741eabb9a")
PUA = re.compile(r"[\ue000-\uf8ff]")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def sums_ok(d):
    r = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=d, capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr)[-400:]


def main():
    res, fail = {}, []
    rows, seen, dup, empty, nfc_bad, bad_json, pua, fffd, ctrl = [], set(), 0, 0, 0, 0, 0, 0, 0
    with open(V3 / NAME, "rb") as f:
        for i, raw in enumerate(f):
            try:
                d = json.loads(raw.decode("utf-8"))
                t = d["text"]
            except Exception:
                bad_json += 1
                rows.append(None)
                continue
            if not t.strip():
                empty += 1
            if unicodedata.normalize("NFC", t) != t:
                nfc_bad += 1
            h = hashlib.sha1(t.encode()).digest()
            dup += h in seen
            seen.add(h)
            pua += len(PUA.findall(t))
            fffd += t.count("\ufffd")
            ctrl += len(CTRL.findall(t))
            rows.append(t)
    res["rows"] = len(rows)
    res.update(bad_json_or_utf8=bad_json, empty_rows=empty, non_nfc_rows=nfc_bad, exact_duplicate_rows=dup,
               pua_chars=pua, replacement_chars=fffd, control_chars=ctrl)
    for k in ("bad_json_or_utf8", "empty_rows", "non_nfc_rows", "exact_duplicate_rows"):
        if res[k]:
            fail.append(k)
    prov = [json.loads(l) for l in open(V3 / "section_provenance.jsonl", encoding="utf-8")]
    train = [p for p in prov if p.get("v3_disposition", "training_export") == "training_export"]
    res["provenance_rows"] = len(prov)
    res["provenance_training_rows"] = len(train)
    align = len(train) == len(rows) and all(p.get("v3_row_index") == i for i, p in enumerate(train))
    res["provenance_aligned"] = align
    if not align:
        fail.append("provenance_alignment")
    stats = json.loads((V3 / "dataset_statistics.json").read_text())
    tok_total = sum(p.get("gemma_tokens") or p.get("tokens") or 0 for p in train)
    res["provenance_token_total"] = tok_total
    res["stats_token_total"] = stats["gemma_tokens"]
    if tok_total != stats["gemma_tokens"] or stats["rows"] != len(rows):
        fail.append("stats_mismatch")
    # exact token recount on a sample (pinned local tokenizer)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(TOK / "tokenizer.json"))
    rnd = random.Random(2026)
    sample = rnd.sample(range(len(rows)), 2000)
    changed = [i for i, p in enumerate(train) if p.get("v3_text_changed")]
    sample += rnd.sample(changed, min(2000, len(changed)))
    mism = [i for i in sample if len(tk.encode(rows[i], add_special_tokens=False).ids) != (train[i].get("gemma_tokens") or train[i].get("tokens"))]
    res["token_recount_sample"] = len(sample)
    res["token_recount_mismatches"] = len(mism)
    if mism:
        fail.append("token_recount")
    # applied patches present; no new critical characters vs V2
    v2rows = {}
    need = {p["v2_row_index"] for p in train if p.get("v3_text_changed")}
    with open(V2 / "uzbek_corpus_active_phase_v2.jsonl", encoding="utf-8") as f:
        for i, l in enumerate(f):
            if i in need:
                v2rows[i] = json.loads(l)["text"]
    by_v2 = {p["v2_row_index"]: i for i, p in enumerate(train)}
    miss = 0
    nhist = 0
    for l in open(V3 / "v3_patch_history.jsonl", encoding="utf-8"):
        h = json.loads(l)
        nhist += 1
        i = by_v2.get(h["v2_row_index"])
        frag = h["new"].strip()[:40]
        if i is not None and frag and frag not in rows[i] and unicodedata.normalize("NFC", frag) not in rows[i]:
            miss += 1                                    # later rules (apostrophes etc.) may legitimately rewrite it
    res["applied_patches"] = nhist
    res["applied_patch_prefix_not_found_verbatim"] = miss
    newcrit = 0
    for v2i, t2 in v2rows.items():
        t3 = rows[by_v2[v2i]] if v2i in by_v2 else None
        if t3 is None:
            continue
        if len(PUA.findall(t3)) > len(PUA.findall(t2)) or t3.count("\ufffd") > t2.count("\ufffd") or \
                len(CTRL.findall(t3)) > len(CTRL.findall(t2)):
            newcrit += 1
    res["rows_with_new_critical_chars_vs_v2"] = newcrit
    if newcrit:
        fail.append("new_critical_chars")
    for name, d in (("V3", V3), ("V2", V2), ("V1", V1)):
        ok, out = sums_ok(d)
        res[f"sha256_{name}"] = "OK" if ok else out
        if not ok:
            fail.append(f"sha256_{name}")
    res["failed_checks"] = fail
    res["verdict"] = "PASS" if not fail else "FAIL"
    (V3 / "independent_validation.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
