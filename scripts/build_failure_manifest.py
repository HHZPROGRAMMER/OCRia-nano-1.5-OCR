#!/usr/bin/env python
"""Persistent per-page classification of failed and no-output correction jobs (read-only).

Writes failure_recovery/failed_pages.jsonl (one row per page) and failure_summary.json.
Reads the production checkpoint read-only and the saved attempt artifacts; sends nothing.
"""
import json, sqlite3, sys, collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uzbek_corpus.config import DB, CORRECTION_OUTPUT, LEGACY_CORRECTION_OUTPUT  # noqa: E402
from uzbek_corpus.pipeline.quality_recovery_worker import frozen  # noqa: E402

OUT = Path("/home/intern/Uzbek_Corpus_Quality_Recovery/failure_recovery")


def jdir(j):
    for root in (CORRECTION_OUTPUT, LEGACY_CORRECTION_OUTPUT):
        p = Path(root) / j[:2] / j
        if p.exists():
            return p
    return None


def attempts(job):
    d = jdir(job)
    if d is None:
        return None, []
    hist = []
    for a in sorted(d.glob("attempt_*")):
        f, raws = a / "failure.json", sorted(x.name for x in a.glob("raw_*.json"))
        err = None
        if f.exists():
            try:
                fj = json.loads(f.read_text(encoding="utf-8", errors="replace"))
                err = fj.get("error") or fj.get("reason") or fj.get("detail")
                err = err if isinstance(err, str) else json.dumps(err, ensure_ascii=False)[:300]
            except ValueError:
                err = "UNREADABLE_FAILURE_JSON"
        hist.append({"attempt": a.name, "error": (err or "")[:300], "raw_files": raws})
    return str(d), hist


def main():
    fjobs = frozen()[1]
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
    rows = [r for r in c.execute(
        "SELECT job_id, document_sha256, pdf_path, page_ids, status, error, attempts, output_path "
        "FROM correction_jobs WHERE status='failed' OR (status IN ('processed','needs_recovery','validated') "
        "AND output_path IS NULL)") if r[0] not in fjobs]
    with ThreadPoolExecutor(16) as ex:
        hist = list(ex.map(lambda r: attempts(r[0]), rows))
    summ = collections.Counter()
    with open(OUT / "failed_pages.jsonl.tmp", "w", encoding="utf-8") as f:
        for (job, doc, pdf, ids, st, err, att, out), (d, h) in zip(rows, hist):
            final = (err or "").split("\n")[0]
            kind = "closed_without_output" if st != "failed" else "failed"
            for p in json.loads(ids):
                summ[(kind, final[:80])] += 1
                f.write(json.dumps({"document_sha256": doc, "page": p, "job_id": job, "pdf": pdf, "job_pages": json.loads(ids),
                                    "kind": kind, "final_error": final, "attempts": att, "job_dir": d,
                                    "attempt_history": h}, ensure_ascii=False) + "\n")
    (OUT / "failed_pages.jsonl.tmp").replace(OUT / "failed_pages.jsonl")
    summary = {"pages": sum(summ.values()), "by_kind_and_final_error": {f"{k}|{e}": v for (k, e), v in summ.most_common()},
               "jobs_without_attempt_dir": sum(1 for d, _ in hist if d is None)}
    (OUT / "failure_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
