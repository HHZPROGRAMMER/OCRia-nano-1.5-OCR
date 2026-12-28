#!/usr/bin/env python
"""Targeted retry of failed / long active pages from retry_plan.jsonl (RETRY-v1).

* One page per request; long pages as deterministic segments ("64-02"). Page identity is
  assigned here, never taken from the model: if the model splits one page into several page
  objects, their blocks are merged back under the requested page.
* Every request goes through qwen_client.request_qwen, i.e. model_guard (only
  zehnmind-26b-v41, fail-closed) and the shared file-backed inference leases.
* A failed segment gets ONE targeted retry, as two smaller halves cut at natural boundaries
  with the retry penalties; an identical request is never repeated.
* Results go to the recovery store (failure_recovery/retry.sqlite + retry_outputs/), never
  to the production checkpoint or the original correction outputs.

Default is a dry run that builds and guard-checks every payload without sending anything.
Sending requires --execute (only after the workload and token budget are approved).
"""
import argparse, hashlib, json, re, sqlite3, sys, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_failed_retry as plan  # noqa: E402
from uzbek_corpus.model_guard import ALLOWED_MODEL, validate_model  # noqa: E402
from uzbek_corpus.qwen_client import RequestFailure, request_qwen  # noqa: E402
from uzbek_corpus.validators.quality_gate import get_schema_validator  # noqa: E402

ROOT = Path("/home/intern/Uzbek_Corpus_Quality_Recovery/failure_recovery")
DB = ROOT / "retry.sqlite"
OUTS = ROOT / "retry_outputs"
VERSION = "RETRY-v1"
_lock = threading.Lock()


def single_page_validate(page_id):
    def check(pages, corrected):
        get_schema_validator().validate(corrected)
        objs = corrected.get("pages") or []
        if not objs:
            raise ValueError("EMPTY_PAGES")
        blocks = [b for o in objs for b in (o.get("blocks") or [])]
        merged = dict(objs[0], page=page_id, blocks=blocks)
        corrected["pages"] = [merged]
        corrected["identity"] = {"assigned_page": page_id, "model_page_ids": [o.get("page") for o in objs]}
    return check


MIN_WORD_RECALL = 0.95
MIN_NUMBER_RECALL = 0.95
_WORD = re.compile(r"[^\W\d_]{2,}")
_NUM = re.compile(r"\d+")


def content_gate(source, text, page):
    """Output must keep the source's words and numbers; only the page number and numbers on the
    first/last two lines (running headers/footers) may disappear."""
    sw, tw = Counter(_WORD.findall(source.lower())), Counter(_WORD.findall(text.lower()))
    lines = [ln.strip() for ln in source.split("\n") if ln.strip()]
    edge = set(_NUM.findall(" ".join(lines[:2] + lines[-2:])))
    sn, tn = Counter(_NUM.findall(source)), Counter(_NUM.findall(text))
    lost = [n for n in (sn - tn).elements() if n != str(page) and n not in edge]
    w = sum((sw & tw).values()) / max(1, sum(sw.values()))
    n = 1 - len(lost) / max(1, sum(sn.values()))
    return {"word_recall": round(w, 4), "number_recall": round(n, 4), "lost_numbers": lost[:20],
            "passed": w >= MIN_WORD_RECALL and n >= MIN_NUMBER_RECALL}


def connect():
    c = sqlite3.connect(DB, timeout=60)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("""CREATE TABLE IF NOT EXISTS segments (
        document_sha256 TEXT, page INTEGER, segment_id TEXT, segment_index INTEGER, segment_count INTEGER,
        job_id TEXT, category TEXT, input_sha256 TEXT, status TEXT, error TEXT, output_path TEXT,
        input_tokens INTEGER, output_tokens INTEGER, attempts INTEGER, version TEXT, updated_at TEXT,
        PRIMARY KEY (document_sha256, page, segment_id))""")
    return c


def run_segment(p, seg, text, execute):
    page = p["page"]
    out_dir = OUTS / p["document_sha256"][:2] / p["document_sha256"] / seg["segment_id"]
    usage, metrics = Counter(), Counter()
    req = [{"page": page, "text": text}]
    if not execute:
        validate_model(ALLOWED_MODEL, allowed_model_id=ALLOWED_MODEL)
        return {"status": "dry_run", "error": None, "out": None, "usage": usage, "attempts": 0}
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        res = request_qwen(req, out_dir, "seg", usage, metrics, single_page_validate(page), attempt=1)
        parts, attempts = [res], 1
    except RequestFailure as first:
        halves = plan.segments(text, limit=max(600, len(text) // 2 + 1))
        if len(halves) < 2:
            return {"status": "failed", "error": f"{first}", "out": None, "usage": usage, "attempts": 1}
        parts, attempts = [], 2
        try:
            for i, h in enumerate(halves, 1):
                parts.append(request_qwen([{"page": page, "text": h}], out_dir, f"seg_h{i}", usage, metrics,
                                          single_page_validate(page), attempt=2))
        except RequestFailure as second:
            return {"status": "failed", "error": f"{first} | retry: {second}", "out": None, "usage": usage, "attempts": 2}
    blocks = [b for r in parts for b in r["pages"][0]["blocks"]]
    gate = content_gate(text, "\n".join(b.get("text", "") for b in blocks), page)
    result = {"version": VERSION, "document_sha256": p["document_sha256"], "page": page, **{
        k: seg[k] for k in ("segment_id", "segment_index", "segment_count", "sha256")},
        "job_id": p["job_id"], "blocks": blocks, "identity": [r.get("identity") for r in parts],
        "issues": [i for r in parts for i in (r.get("issues") or [])], "attempts": attempts, "content_gate": gate}
    path = out_dir / "result.json"
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    if not gate["passed"]:  # the model output is kept for audit, never accepted
        return {"status": "rejected_content_loss", "error": json.dumps(gate, ensure_ascii=False)[:300],
                "out": str(path), "usage": usage, "attempts": attempts}
    return {"status": "ok", "error": None, "out": str(path), "usage": usage, "attempts": attempts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", default="", help="comma list; empty = all")
    ap.add_argument("--limit-pages", type=int, default=0, help="pilot size")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--execute", action="store_true", help="send requests (needs approved budget)")
    a = ap.parse_args()
    cats = {c for c in a.categories.split(",") if c}
    plans = [json.loads(l) for l in open(ROOT / "retry_plan.jsonl", encoding="utf-8")]
    plans = [p for p in plans if not cats or p["category"] in cats]
    if a.limit_pages:
        # stratified pilot: the same share of every category, deterministic order
        by = {}
        for p in plans:
            by.setdefault(p["category"], []).append(p)
        pick = []
        for k, v in by.items():
            v.sort(key=lambda p: hashlib.sha256(f"{p['document_sha256']}{p['page']}".encode()).hexdigest())
            pick += v[:max(1, round(a.limit_pages * len(v) / len(plans)))]
        plans = pick
    conn = connect()
    done = {(d, p, s) for d, p, s in conn.execute("SELECT document_sha256, page, segment_id FROM segments WHERE status='ok'")}
    work = []
    for p in plans:
        text = plan.planned_text(p)[0]
        segs = plan.segments(text)
        if len(segs) != len(p["segments"]):
            print(f"[skip] {p['document_sha256'][:10]} p{p['page']}: segmentation changed since planning")
            continue
        for seg, s_text in zip(p["segments"], segs):
            if hashlib.sha256(s_text.encode("utf-8")).hexdigest() != seg["sha256"]:
                print(f"[skip] {seg['segment_id']}: input hash changed since planning")
                continue
            if (p["document_sha256"], p["page"], seg["segment_id"]) not in done:
                work.append((p, seg, s_text))
    tin = sum(s["est_input_tokens"] for _, s, _ in work)
    tout = sum(s["est_output_tokens"] for _, s, _ in work)
    print(f"{'EXECUTE' if a.execute else 'DRY RUN'}: {len(plans)} pages, {len(work)} segment requests, "
          f"est. {tin/1e6:.2f}M input + {tout/1e6:.2f}M output tokens, model {ALLOWED_MODEL}", flush=True)
    stats = Counter()
    with ThreadPoolExecutor(max(1, min(a.concurrency, 48))) as ex:
        futs = {ex.submit(run_segment, p, s, t, a.execute): (p, s) for p, s, t in work}
        for f in as_completed(futs):
            p, s = futs[f]
            try:
                r = f.result()
            except Exception as err:  # isolate
                r = {"status": "failed", "error": f"WORKER_EXCEPTION:{type(err).__name__}: {err}"[:300],
                     "out": None, "usage": Counter(), "attempts": 0}
            stats[r["status"]] += 1
            if a.execute:
                with _lock:
                    conn.execute("INSERT OR REPLACE INTO segments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,datetime('now'))", (
                        p["document_sha256"], p["page"], s["segment_id"], s["segment_index"], s["segment_count"],
                        p["job_id"], p["category"], s["sha256"], r["status"], r["error"], r["out"],
                        r["usage"].get("input_tokens", 0), r["usage"].get("output_tokens", 0), r["attempts"], VERSION))
                    conn.commit()
    print(dict(stats))


if __name__ == "__main__":
    main()
