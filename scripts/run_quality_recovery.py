#!/usr/bin/env python
"""Quality recovery (QR-v1): stratified pilot, incremental worker and candidate dataset.

  --pilot                 stratified 500-1,000 page pilot into evaluation/pilot_<rules>/
  --run [--watch]         incremental worker over committed jobs (own checkpoint)
  --package               candidate dataset + manifests from validated sections
No model requests are made by any mode.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uzbek_corpus.pipeline import quality_recovery as qr  # noqa: E402
from uzbek_corpus.pipeline import quality_recovery_worker as w  # noqa: E402

REGRESSION = {"ziyouz_6999.pdf": [9, 44, 46], "ziyonet_125969.pdf": [9, 10, 11, 12], "ziyouz_2626.pdf": [129]}


def _classify_job(row):
    jid, sha, src, pdf, ids, out, ocr, upd = row
    try:
        res = json.load(open(out, encoding="utf-8"))
    except Exception:
        return None
    pages = (res.get("corrected") or {}).get("pages", [])
    text = "\n".join(b.get("text", "") for p in pages for b in p.get("blocks", []))
    types = Counter(b.get("type") for p in pages for b in p.get("blocks", []))
    lat, cyr = qr.script_share(text)
    script = "latin" if lat > 0.8 else "cyrillic" if cyr > 0.8 else "mixed" if text.strip() else "empty"
    if qr.legacy_evidence(text) and (qr.legacy_evidence(text)["scored"] >= 3):
        content = "legacy_font"
    elif types["table"]:
        content = "table"
    elif types["formula"] or "$" in text:
        content = "formula"
    elif any(qr.is_verse(b.get("text", "")) for p in pages for b in p.get("blocks", [])):
        content = "poetry"
    elif any(f.get("reason") for f in res.get("flags", []) if f.get("reason") not in ("NUMBER_REVIEW", "WATERMARK_REMOVED")):
        content = "flagged"
    else:
        content = "prose"
    return {"row": row, "script": script, "content": content,
            "volume": "nvme" if out.startswith("/home/") else "ssd", "source": src}


def pilot(args):
    rng = random.Random(args.seed)
    with w.prod() as p:
        rows = p.execute(f"SELECT job_id, document_sha256, source, pdf_path, page_ids, output_path, ocr_json_path, updated_at "
                         f"FROM correction_jobs WHERE status IN {w.DONE} AND output_path IS NOT NULL").fetchall()
    reg = [r for r in rows if Path(r[3]).name in REGRESSION and set(json.loads(r[4])) & set(REGRESSION[Path(r[3]).name])]
    pool = rng.sample(rows, args.pool)
    with ProcessPoolExecutor(args.workers) as ex:
        info = [x for x in ex.map(_classify_job, pool, chunksize=32) if x]
    strata = defaultdict(list)
    for x in info:
        strata[(x["script"], x["content"], x["volume"])].append(x)
    per = max(2, args.jobs // max(1, len(strata)))
    chosen = []
    for key in sorted(strata):
        chosen += strata[key][:per]
    rest = [x for x in info if x not in chosen]
    rng.shuffle(rest)
    chosen += rest[:max(0, args.jobs - len(chosen))]
    chosen_rows = [x["row"] for x in chosen] + [r for r in reg if r[0] not in {x["row"][0] for x in chosen}]
    stratum = {x["row"][0]: f"{x['script']}/{x['content']}/{x['volume']}" for x in chosen}
    docs = defaultdict(lambda: {"jobs": []})
    for jid, sha, src, pdf, ids, out, ocr, upd in chosen_rows:
        d = docs[sha]
        d.update(doc_sha=sha, source=src, pdf=pdf)
        d["jobs"].append({"job_id": jid, "page_ids": ids, "output_path": out, "ocr_json_path": ocr, "updated_at": upd})
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(w.process_document, docs.values()))
    outdir = qr.QR_ROOT / "evaluation" / f"pilot_{qr.RULES_VERSION}_seed{args.seed}"
    outdir.mkdir(parents=True, exist_ok=True)
    recs = []
    with open(outdir / "pages.jsonl", "w", encoding="utf-8") as f:
        for res in results:
            for rec in res["pages"]:
                rec["split"] = "eval" if int(rec["doc_sha"][-1], 16) % 2 else "dev"
                rec["stratum"] = stratum.get(rec["job_id"], "regression")
                rec["regression"] = Path(rec["pdf"]).name in REGRESSION and rec["page"] in REGRESSION[Path(rec["pdf"]).name]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                recs.append(rec)
    summary = summarize(recs)
    summary.update(seconds=round(time.time() - t0, 1), docs=len(docs), jobs=len(chosen_rows), pool=len(info),
                   strata=dict(Counter(r["stratum"] for r in recs)), rules=qr.RULES_VERSION)
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def summarize(recs):
    out = {}
    for split in ("dev", "eval", "all"):
        rs = [r for r in recs if split == "all" or r["split"] == split]
        if not rs:
            continue
        ref = [r for r in rs if r["validation"]["reference"] == "pdf_text_layer" and r["cer_before"] is not None]
        det = [r for r in ref if r["method"] == "deterministic"]
        worse = [r for r in det if r["validation"]["cer"] > r["cer_before"] + 0.002]
        better = [r for r in det if r["validation"]["cer"] < r["cer_before"] - 0.002]
        src = [r for r in ref if r["method"] == "source_recovered"]
        found = Counter(f["code"] for r in rs for f in r["found"])
        reps = Counter()
        for r in rs:
            reps.update(r["repairs"])
        avg = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
        out[split] = {
            "pages": len(rs), "status": dict(Counter(r["status"] for r in rs)), "method": dict(Counter(r["method"] for r in rs)),
            "language": dict(Counter(r["language"] for r in rs)),
            "pages_with_critical_detection": sum(1 for r in rs if r["critical"]),
            "detections_by_code": dict(found.most_common()), "repairs": dict(reps.most_common()),
            "reference_pages": len(ref),
            "deterministic_vs_text_layer": {"pages": len(det), "cer_before": avg([r["cer_before"] for r in det]),
                                             "cer_after": avg([r["validation"]["cer"] for r in det]),
                                             "improved": len(better), "worsened": len(worse),
                                             "worsened_pages": [[Path(r["pdf"]).name, r["page"], r["cer_before"], r["validation"]["cer"]] for r in worse][:30]},
            "source_recovered_vs_text_layer": {"pages": len(src), "cer_before": avg([r["cer_before"] for r in src]),
                                               "cer_after": avg([r["validation"]["cer"] for r in src])},
            "numbers_preserved": avg([r["validation"]["numbers"] for r in ref]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--package", action="store_true")
    ap.add_argument("--pool", type=int, default=3000)
    ap.add_argument("--jobs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch-docs", type=int, default=16)
    ap.add_argument("--poll", type=int, default=300)
    ap.add_argument("--nice", type=int, default=15)
    ap.add_argument("--max-load", type=float, default=14.0)
    ap.add_argument("--package-on-idle", action="store_true")
    args = ap.parse_args()
    if args.pilot:
        import os
        os.nice(args.nice)
        pilot(args)
    elif args.run:
        w.run(argparse.Namespace(watch=args.watch, workers=args.workers, batch_docs=args.batch_docs, poll=args.poll,
                                 nice=args.nice, only_docs=None, shuffle=False, max_load=args.max_load,
                                 package_on_idle=args.package_on_idle))
    elif args.package:
        from uzbek_corpus.pipeline.quality_recovery_package import package
        package()


if __name__ == "__main__":
    main()
