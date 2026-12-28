#!/usr/bin/env python
"""Plan (do not run) the targeted retry of failed / no-output active pages.

One page per request, identity kept outside model output, long pages split into segments
along natural boundaries (blank lines, table blocks, display formulas, dictionary entries,
verse stanzas). Segment identity: {"document_sha256","page","segment_id":"64-02",
"segment_index","segment_count"}. Token figures use rates measured on this pipeline's own
saved requests. Writes failure_recovery/retry_plan.jsonl and retry_budget.json. Read-only.
"""
import collections, hashlib, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uzbek_corpus.pipeline import quality_recovery as qr  # noqa: E402
from uzbek_corpus.storage import load_ocr  # noqa: E402

OUT = Path("/home/intern/Uzbek_Corpus_Quality_Recovery/failure_recovery")
SEGMENT_CHARS = 3000            # ~1.1k text tokens in, comfortably below every failure size seen
SYSTEM_PROMPT_TOKENS = 1265     # smallest single-page prompt_tokens in the checkpoint
TOKENS_PER_CHAR = 0.364         # fitted on 204 saved requests (prompt_tokens vs input chars)
OUTPUT_RATIO = 1.10             # corrected text + JSON envelope, relative to input text tokens
RETRY_FACTOR = 1.35             # budget for one segment-level retry on ~35% of segments

_TABLE = re.compile(r"^\s*\|")
_FORMULA_OPEN = re.compile(r"^\s*\$\$")
_DICT_HEAD = re.compile(r"^[A-ZА-ЯЎҚҒҲЁ][A-ZА-ЯЎҚҒҲЁʻʼ'\-]{2,}[,.(]")


def units(text):
    """Natural units: never split inside a table block, a $$ formula, or a dictionary entry."""
    lines, out, cur, mode = text.split("\n"), [], [], None
    for ln in lines:
        kind = "table" if _TABLE.match(ln) else None
        if mode == "formula":
            cur.append(ln)
            if "$$" in ln.strip()[2:] or ln.strip().endswith("$$"):
                out.append("\n".join(cur)); cur, mode = [], None
            continue
        if _FORMULA_OPEN.match(ln) and ln.count("$$") == 1:
            if cur: out.append("\n".join(cur))
            cur, mode = [ln], "formula"; continue
        if kind != mode and cur and (kind == "table" or mode == "table"):
            out.append("\n".join(cur)); cur = []
        mode = kind
        if kind is None and (not ln.strip() or _DICT_HEAD.match(ln)) and cur:
            out.append("\n".join(cur)); cur = []
        if ln.strip() or cur:
            cur.append(ln)
    if cur:
        out.append("\n".join(cur))
    return [u for u in out if u.strip()]


def segments(text, limit=SEGMENT_CHARS):
    segs, cur = [], ""
    for u in units(text):
        if cur and len(cur) + len(u) + 2 > limit:
            segs.append(cur); cur = ""
        if len(u) > limit and not _TABLE.match(u):  # oversize prose unit: split at sentence ends
            parts = re.split(r"(?<=[.!?…])\s+", u)
            for p_ in parts:
                if cur and len(cur) + len(p_) + 1 > limit:
                    segs.append(cur); cur = ""
                cur = f"{cur} {p_}".strip()
            continue
        cur = f"{cur}\n\n{u}" if cur else u
    if cur:
        segs.append(cur)
    return segs or [""]


def page_text(rec):
    """Text the model saw on the last attempt; fall back to the OCR artifact."""
    if rec.get("job_dir"):
        for att in sorted(Path(rec["job_dir"]).glob("attempt_*"), reverse=True):
            try:
                for p in json.load(open(att / "preprocessing.json"))["input_pages"]:
                    if p["page"] == rec["page"]:
                        return p["text"], f"{att.name}/preprocessing.json"
            except Exception:
                continue
    try:
        return (load_ocr(rec["ocr_json_path"]).get(rec["page"]) or {}).get("text", ""), "ocr_json"
    except Exception:
        return "", "missing"


def planned_text(rec):
    """Exact request text for a page (also used by the runner to re-derive and hash-check segments)."""
    text, origin = page_text(rec)
    decoded, legacy = qr.repair_legacy_font(text)
    if legacy and legacy.get("applied"):
        text = decoded
    return text, origin, legacy


def plan(rec):
    text, origin, legacy = planned_text(rec)
    segs = segments(text)
    n = len(segs)
    out = []
    for i, s in enumerate(segs, 1):
        tin = SYSTEM_PROMPT_TOKENS + TOKENS_PER_CHAR * len(s)
        tout = TOKENS_PER_CHAR * len(s) * OUTPUT_RATIO + 60
        out.append({"document_sha256": rec["document_sha256"], "page": rec["page"],
                    "segment_id": f"{rec['page']}-{i:02d}", "segment_index": i, "segment_count": n,
                    "chars": len(s), "sha256": hashlib.sha256(s.encode("utf-8")).hexdigest(),
                    "est_input_tokens": round(tin), "est_output_tokens": round(tout),
                    "max_tokens": min(16384, max(1024, round(tout * 1.6) + 256))})
    return {"job_id": rec["job_id"], "document_sha256": rec["document_sha256"], "page": rec["page"],
            "pdf": rec["pdf"], "category": rec["category"], "text_origin": origin,
            "job_dir": rec.get("job_dir"), "ocr_json_path": rec.get("ocr_json_path"),
            "legacy_predecoded": bool(legacy and legacy.get("applied")), "page_chars": len(text), "segments": out}


def main():
    replay = {}
    if (OUT / "loop_replay.jsonl").exists():
        for line in open(OUT / "loop_replay.jsonl", encoding="utf-8"):
            j = json.loads(line)
            replay[j["job_id"]] = j["last_attempt_all_false_positive"]
    no_out = {(r["document_sha256"], r["page"]): r for r in map(json.loads, open(OUT / "no_output_pages.jsonl"))}
    recs = []
    for line in open(OUT / "failed_pages.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["kind"] == "failed":
            fe = r["final_error"].split(":")[-1].strip() or "ValueError"
            r["category"] = ("DETECTOR_FALSE_POSITIVE:" if replay.get(r["job_id"]) else "") + fe
        else:
            cls = no_out.get((r["document_sha256"], r["page"]), {}).get("classification")
            if cls != "LONG_PAGE":
                continue  # blank / image-only / unreadable / locally recovered: no model request
            r["category"] = "DYNAMIC_SPLIT_REQUIRED"
        recs.append(r)
    import sqlite3
    from uzbek_corpus.config import DB
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
    ocr = dict(c.execute("SELECT job_id, ocr_json_path FROM correction_jobs WHERE status IN ('failed','needs_recovery','processed','validated')"))
    for r in recs:
        r["ocr_json_path"] = ocr.get(r["job_id"])
    with ProcessPoolExecutor(10) as ex:
        plans = list(ex.map(plan, recs, chunksize=32))
    budget = collections.defaultdict(lambda: collections.Counter())
    with open(OUT / "retry_plan.jsonl", "w", encoding="utf-8") as f:
        for p in plans:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
            b = budget[p["category"]]
            b["pages"] += 1
            b["requests"] += len(p["segments"])
            b["multi_segment_pages"] += len(p["segments"]) > 1
            b["legacy_predecoded"] += p["legacy_predecoded"]
            b["input_tokens"] += sum(s["est_input_tokens"] for s in p["segments"])
            b["output_tokens"] += sum(s["est_output_tokens"] for s in p["segments"])
    tot = collections.Counter()
    for b in budget.values():
        tot.update(b)
    res = {"assumptions": {"segment_chars": SEGMENT_CHARS, "system_prompt_tokens": SYSTEM_PROMPT_TOKENS,
                           "tokens_per_char": TOKENS_PER_CHAR, "output_ratio": OUTPUT_RATIO,
                           "retry_factor": RETRY_FACTOR, "concurrency": 48, "model": "zehnmind-26b-v41"},
           "by_category": {k: dict(v) for k, v in sorted(budget.items(), key=lambda x: -x[1]["pages"])},
           "total_first_pass": dict(tot),
           "total_with_retry_reserve": {"input_tokens": round(tot["input_tokens"] * RETRY_FACTOR),
                                        "output_tokens": round(tot["output_tokens"] * RETRY_FACTOR)}}
    (OUT / "retry_budget.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
