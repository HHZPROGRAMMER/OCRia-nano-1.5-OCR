#!/usr/bin/env python
"""Zero-token alternative for failed pages: raw OCR + deterministic QR repairs, validated
against the PDF text layer exactly like QR pages. Read-only; writes failure_recovery/ocr_fallback.jsonl."""
import collections, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fitz  # noqa: E402
import plan_failed_retry as P  # noqa: E402
from uzbek_corpus.pipeline import quality_recovery as qr  # noqa: E402

OUT = Path("/home/intern/Uzbek_Corpus_Quality_Recovery/failure_recovery")


def evaluate(p):
    src, origin, legacy = P.planned_text(p)
    try:
        layer = fitz.open(p["pdf"])[p["page"] - 1].get_text()
    except Exception:
        layer = ""
    blocks = qr.paragraphs_from_source(src, p["page"])
    blocks, reps, log = qr.repair_blocks(blocks, p["page"], None, bool(legacy and legacy.get("applied")))
    blocks, isl = qr.repair_script_island(blocks, layer + "\n" + src)
    text = qr.page_text(blocks)
    val = qr.validate(text, layer, p["page"], raw_text=src, method="source_recovered")
    found = qr.detect(text, blocks, src, p["page"], layer=layer)
    return {"document_sha256": p["document_sha256"], "page": p["page"], "category": p["category"],
            "status": val["status"], "reference": val["reference"], "cer": val["cer"], "wer": val["wer"],
            "numbers": val["numbers"], "residual": val["residual"], "chars": len(text),
            "critical": sorted({f["code"] for f in found if f["severity"] == "critical"}), "repairs": dict(reps)}


def main():
    plans = [json.loads(l) for l in open(OUT / "retry_plan.jsonl", encoding="utf-8")]
    with ProcessPoolExecutor(10) as ex:
        res = list(ex.map(evaluate, plans, chunksize=16))
    with open(OUT / "ocr_fallback.jsonl", "w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = collections.Counter(r["status"] for r in res)
    by = collections.defaultdict(collections.Counter)
    for r in res:
        by[r["category"]][r["status"]] += 1
    out = {"pages": len(res), "status": dict(s), "by_category": {k: dict(v) for k, v in by.items()}}
    (OUT / "ocr_fallback_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
