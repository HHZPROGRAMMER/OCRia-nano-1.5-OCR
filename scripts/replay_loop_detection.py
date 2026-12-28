#!/usr/bin/env python
"""Replay old vs LOOP-v2 detectors over saved responses of failed jobs (local, read-only)."""
import json, sys, collections
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uzbek_corpus.qwen_client import has_true_degeneration_loop  # noqa: E402  (old detector)
from uzbek_corpus.loop_detection import detect_loop  # noqa: E402

OUT = Path("/home/intern/Uzbek_Corpus_Quality_Recovery/failure_recovery")


def replay(job_dir):
    rows = []
    for att in sorted(Path(job_dir).glob("attempt_*")):
        try:
            src = "\n".join(p.get("text", "") for p in json.load(open(att / "preprocessing.json"))["input_pages"])
        except Exception:
            src = ""
        for raw in sorted(att.glob("raw_*.json")):
            try:
                d = json.load(open(raw))
                ch = d["choices"][0]
                text = ch["message"]["content"] or ""
            except Exception:
                continue
            fin = ch.get("finish_reason")
            rows.append({"file": f"{att.name}/{raw.name}", "finish": fin, "chars": len(text),
                         "old": has_true_degeneration_loop(text), "new": detect_loop(text, src),
                         "tail": text[-160:]})
    return rows


def main():
    jobs = {}
    for line in open(OUT / "failed_pages.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["kind"] == "failed" and r["job_dir"]:
            jobs[r["job_id"]] = (r["job_dir"], r["final_error"], len(r["job_pages"]))
    with ProcessPoolExecutor(12) as ex:
        res = dict(zip(jobs, ex.map(replay, [jobs[j][0] for j in jobs], chunksize=16)))
    summ = collections.Counter()
    pages_fp = collections.Counter()
    with open(OUT / "loop_replay.jsonl", "w", encoding="utf-8") as f:
        for j, rows in res.items():
            err, npages = jobs[j][1], jobs[j][2]
            aborted = [r for r in rows if r["finish"] == "stream_aborted"]
            for r in aborted:
                summ[(err[:45], r["old"] or "-", r["new"] or "NO_LOOP")] += 1
            last = [r for r in aborted if r["file"].startswith(sorted({x["file"].split("/")[0] for x in rows})[-1])] if rows else []
            fp = bool(last) and all(r["new"] is None and r["old"] for r in last)
            if fp:
                pages_fp[err[:45]] += npages
            f.write(json.dumps({"job_id": j, "final_error": err, "pages": npages, "last_attempt_all_false_positive": fp,
                                "responses": rows}, ensure_ascii=False) + "\n")
    out = {"aborted_responses_by_error_old_new": {" | ".join(k): v for k, v in summ.most_common()},
           "pages_whose_last_attempt_aborts_were_all_false_positives": dict(pages_fp),
           "total_false_positive_pages": sum(pages_fp.values())}
    (OUT / "loop_replay_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()
