"""Incremental quality-recovery worker (QR-v1).

Reads committed correction jobs from the production checkpoint (read-only), processes
whole documents in page order, and writes to its own store under QR_ROOT:

  checkpoints/recovery.sqlite   jobs, pages, documents, sections, queue, excluded, runs
  repaired_outputs/*.jsonl      one repaired page per line (sharded, append-only)
  final_dataset/staging/*.jsonl one logical section per line (sharded, append-only)
  reports/live_stats.json       cached counters for the dashboard

No model requests. Original result.json files are only read.
"""

import argparse
import json
import os
import random
import signal
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fitz

from uzbek_corpus.config import DB, MILESTONE_1M_DB
from uzbek_corpus.pipeline import quality_recovery as qr
from uzbek_corpus.pipeline.milestone_exporter import classify_section_language
from uzbek_corpus.storage import load_ocr
from uzbek_corpus.validators.text_normalizer import detect_repeated_running_headers

ROOT = qr.QR_ROOT
CKPT = ROOT / "checkpoints" / "recovery.sqlite"
LOCK = ROOT / "checkpoints" / "recovery.lock"
STATS = ROOT / "reports" / "live_stats.json"
SHARD_BYTES = 256 << 20
DONE = ("processed", "needs_recovery", "validated")
CAPTION_RE = qr.re.compile(r"^(?:Rasm|Расм|Jadval|Жадвал|Chizma|Чизма|Diagramma|Диаграмма|Fig\.?|Figure|Table|Схема|Sxema)\s*[-.№]?\s*\d", qr.re.I)
GOOD = ("validated", "source_verified")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(job_id TEXT PRIMARY KEY, doc_sha TEXT, out_sha TEXT, prod_updated TEXT,
  rules TEXT, processed_at REAL);
CREATE TABLE IF NOT EXISTS pages(doc_sha TEXT, page INTEGER, job_id TEXT, pdf TEXT, source TEXT, volume TEXT,
  method TEXT, status TEXT, language TEXT, legacy INTEGER, found TEXT, repairs TEXT, critical INTEGER,
  cer REAL, wer REAL, numbers REAL, cer_before REAL, reference TEXT, shard TEXT, offset INTEGER, length INTEGER,
  rules TEXT, processed_at REAL, PRIMARY KEY(doc_sha, page));
CREATE INDEX IF NOT EXISTS pages_status ON pages(status);
CREATE INDEX IF NOT EXISTS pages_time ON pages(processed_at);
CREATE TABLE IF NOT EXISTS documents(doc_sha TEXT PRIMARY KEY, pdf TEXT, source TEXT, pages INTEGER,
  complete INTEGER, legacy INTEGER, sections INTEGER, candidate_sections INTEGER, rules TEXT, built_at REAL);
CREATE TABLE IF NOT EXISTS sections(section_id TEXT PRIMARY KEY, doc_sha TEXT, idx INTEGER, status TEXT,
  reason TEXT, language TEXT, first_page INTEGER, last_page INTEGER, chars INTEGER, words INTEGER,
  sha256 TEXT, shard TEXT, offset INTEGER, length INTEGER, rules TEXT);
CREATE INDEX IF NOT EXISTS sections_status ON sections(status);
CREATE TABLE IF NOT EXISTS queue(doc_sha TEXT, page INTEGER, reason TEXT, evidence TEXT, created REAL,
  PRIMARY KEY(doc_sha, page));
CREATE TABLE IF NOT EXISTS excluded(doc_sha TEXT, page INTEGER, reason TEXT, language TEXT, created REAL,
  PRIMARY KEY(doc_sha, page));
CREATE TABLE IF NOT EXISTS runs(ts REAL, pages INTEGER, docs INTEGER, seconds REAL);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""


_FROZEN = {}


def frozen():
    """Exact frozen milestone identities from snapshot_pages: (pages, jobs, pages_by_doc)."""
    if not _FROZEN:
        m = sqlite3.connect(f"file:{MILESTONE_1M_DB}?mode=ro", uri=True, timeout=30)
        pages, jobs, by_doc = set(), {}, defaultdict(set)
        for job, doc, page in m.execute("SELECT job_id, document_sha256, page FROM snapshot_pages"):
            pages.add((doc, int(page)))
            jobs.setdefault(job, set()).add((doc, int(page)))
            by_doc[doc].add(int(page))
        m.close()
        _FROZEN.update(pages=pages, jobs=jobs, by_doc=by_doc)
    return _FROZEN["pages"], _FROZEN["jobs"], _FROZEN["by_doc"]


def verify_scope():
    """Page accounting of frozen vs active against the production checkpoint (exact identities)."""
    fpages, fjobs, _ = frozen()
    acc = Counter()
    with prod() as p:
        for job, doc, ids, st, out in p.execute(
                "SELECT job_id, document_sha256, page_ids, status, output_path FROM correction_jobs"):
            pages = {(doc, int(x)) for x in json.loads(ids)}
            inter = pages & fpages
            if inter and inter != pages:
                raise RuntimeError(f"job {job} mixes frozen and active pages")
            if inter:
                acc["frozen_found"] += len(inter)
                acc["frozen_job_exact"] += len(pages) if fjobs.get(job) == pages else 0
                continue
            acc["active_target"] += len(pages)
            if st in DONE:
                acc["active_committed"] += len(pages)
                if out:
                    acc["active_committed_with_output"] += len(pages)
            acc[f"active_{st}"] += len(pages)
    acc["frozen_pages"] = len(fpages)
    acc["overlap"] = 0  # by construction: a job is either wholly frozen or wholly active (checked above)
    acc["verified"] = int(acc["frozen_found"] == acc["frozen_job_exact"] == len(fpages))
    return dict(acc)


def connect():
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(CKPT, timeout=60)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA synchronous=NORMAL")
    c.executescript(SCHEMA)
    for table in ("pages", "sections"):
        cols = {row[1] for row in c.execute(f"PRAGMA table_info({table})")}
        if "scope" not in cols:
            c.execute(f"ALTER TABLE {table} ADD COLUMN scope TEXT")
    c.execute("CREATE INDEX IF NOT EXISTS pages_scope ON pages(scope, status)")
    c.execute("CREATE TABLE IF NOT EXISTS sections_historical AS SELECT * FROM sections WHERE 0")
    return c


def apply_scope(conn):
    """Tag every page record active/frozen by exact identity; archive pre-scope sections."""
    fpages, _, _ = frozen()
    n = Counter()
    with conn:
        for doc, page, scope in conn.execute("SELECT doc_sha, page, scope FROM pages").fetchall():
            want = "frozen" if (doc, page) in fpages else "active"
            if scope != want:
                conn.execute("UPDATE pages SET scope=? WHERE doc_sha=? AND page=?", (want, doc, page))
            n[want] += 1
        old = conn.execute("SELECT COUNT(*) FROM sections WHERE scope IS NULL").fetchone()[0]
        if old:  # sections built before the scope change: keep as history, rebuild active ones
            conn.execute("INSERT INTO sections_historical SELECT * FROM sections WHERE scope IS NULL")
            conn.execute("DELETE FROM sections WHERE scope IS NULL")
            conn.execute("UPDATE documents SET complete=0, sections=NULL, candidate_sections=NULL")
            conn.execute("INSERT OR REPLACE INTO meta VALUES('sections_archived_pre_scope', ?)", (str(old),))
    return dict(n), old


def prod():
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
    c.execute("PRAGMA query_only=ON")
    return c


class Shards:
    """Append-only JSONL shards; records are addressed by (shard, offset, length)."""

    def __init__(self, folder, prefix):
        self.folder, self.prefix = Path(folder), prefix
        self.folder.mkdir(parents=True, exist_ok=True)
        existing = sorted(self.folder.glob(f"{prefix}-*.jsonl"))
        self.n = int(existing[-1].stem.split("-")[-1]) if existing else 0
        self.f = None

    def _open(self):
        path = self.folder / f"{self.prefix}-{self.n:05d}.jsonl"
        if self.f is None or self.f.name != str(path):
            if self.f:
                self.f.close()
            self.f = open(path, "ab")
        if self.f.tell() >= SHARD_BYTES:
            self.n += 1
            return self._open()
        return self.f

    def write(self, rec):
        f = self._open()
        data = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
        off = f.tell()
        f.write(data)
        return os.path.basename(f.name), off, len(data)

    def flush(self):
        if self.f:
            self.f.flush()
            os.fsync(self.f.fileno())


def read_record(folder, shard, offset, length):
    with open(Path(folder) / shard, "rb") as f:
        f.seek(offset)
        return json.loads(f.read(length))


# =============================================================================
# Document processing (runs in worker processes)
# =============================================================================
def process_document(doc):
    """doc: {doc_sha, pdf, source, jobs:[{job_id, page_ids, output_path, ocr_json_path, updated_at}]}"""
    t0 = time.time()
    try:
        pdf = fitz.open(doc["pdf"]) if doc["pdf"] and os.path.isfile(doc["pdf"]) else None
    except Exception:
        pdf = None
    raw_cache, pages, jobs_out = {}, [], []
    for job in doc["jobs"]:
        try:
            data = open(job["output_path"], "rb").read()
            res = json.loads(data)
        except (OSError, ValueError) as err:
            jobs_out.append({**job, "out_sha": None, "error": f"{type(err).__name__}"})
            continue
        if job["ocr_json_path"] not in raw_cache:
            try:
                raw_cache[job["ocr_json_path"]] = load_ocr(job["ocr_json_path"])
            except Exception:
                raw_cache[job["ocr_json_path"]] = {}
        raw = raw_cache[job["ocr_json_path"]]
        jobs_out.append({**job, "out_sha": qr.sha256_bytes(data)})
        for po in (res.get("corrected") or {}).get("pages", []):
            p = po["page"]
            pages.append((p, job, po, raw.get(p) or {}))
    pages.sort(key=lambda x: x[0])
    layers = {p: (qr.text_layer(pdf, p) if pdf is not None else "") for p, *_ in pages}
    all_layers = [qr.text_layer(pdf, i + 1) for i in range(len(pdf))] if pdf is not None and len(pdf) <= 1500 else list(layers.values())
    repeated = qr.repeated_edge_lines(all_layers) or qr.repeated_edge_lines([r.get("text", "") for _, _, _, r in pages])
    finals = [qr.page_text(po.get("blocks", [])) for _, _, po, _ in pages]
    doc_legacy = any((ev := qr.legacy_evidence(t)) and ev["scored"] >= 3 and ev["hit_rate"] >= 0.6 for t in finals)
    out = []
    for (p, job, po, rawp), final in zip(pages, finals):
        rec = qr.process_page(po, rawp, layers[p], p, doc_legacy=doc_legacy, repeated=repeated)
        text = qr.page_text(rec["blocks"])
        label = rawp.get("page_label")
        val = qr.validate(text, layers[p], p, label, repeated=repeated, method=rec["method"], raw_text=rawp.get("text"))
        before = qr.validate(final, layers[p], p, label, repeated=repeated) if val["reference"] == "pdf_text_layer" else {}
        lang = classify_section_language(text) if text.strip() else {"language": "empty", "is_foreign": False}
        if not lang.get("is_foreign") and (lf := qr.latin_foreign(text)):
            lang = {"language": lf, "is_foreign": True}
        status = val["status"]
        if rec["method"] == "unresolved" or (val["residual"] and val["reference"] == "none"):
            status = "unresolved"
        if lang.get("is_foreign") and status != "unresolved":
            status = "excluded_foreign"
        out.append({
            "doc_sha": doc["doc_sha"], "page": p, "job_id": job["job_id"], "pdf": doc["pdf"], "source": doc["source"],
            "volume": "nvme" if job["output_path"].startswith("/home/") else "ssd",
            "method": rec["method"], "status": status, "language": lang.get("language"), "legacy": int(rec["legacy"]),
            "found": rec["found"], "repairs": rec["repairs"], "repair_log": rec["repair_log"], "evidence": rec["evidence"],
            "critical": sum(1 for f in rec["found"] if f["severity"] == "critical"),
            "validation": val, "cer_before": before.get("cer"), "blocks": rec["blocks"],
            "continues_to_next": rec["continues_to_next"], "continues_from_previous": rec["continues_from_previous"],
            "rules": qr.RULES_VERSION,
        })
    return {"doc_sha": doc["doc_sha"], "pages": out, "jobs": jobs_out, "legacy": doc_legacy,
            "repeated": sorted(repeated)[:20], "seconds": time.time() - t0, "pdf_pages": len(pdf) if pdf is not None else None}


# =============================================================================
# Sections (main process, complete documents only)
# =============================================================================
def build_sections(conn, doc_sha, page_shards):
    rows = conn.execute("SELECT page, status, language, shard, offset, length FROM pages WHERE doc_sha=? "
                        "AND scope='active' ORDER BY page", (doc_sha,)).fetchall()
    recs = [read_record(page_shards, sh, off, ln) for _, _, _, sh, off, ln in rows]
    if not recs:
        return []
    headers = detect_repeated_running_headers([r["blocks"] for r in recs])
    joins = Counter()
    units = []  # (block, page, status, language)
    for r in recs:
        blocks = [b for i, b in enumerate(r["blocks"])
                  if not (i in (0, len(r["blocks"]) - 1) and b["text"].strip() in headers)]
        for i, b in enumerate(blocks):
            b = dict(b)
            if b.get("type") == "heading" and CAPTION_RE.match(b["text"]):
                b["type"] = "caption"
                joins["CAPTION_RECLASSIFIED"] += 1
            if (i == 0 and units and units[-1][0].get("type") == "paragraph" and b.get("type") == "paragraph"
                    and units[-1][1] == r["page"] - 1 and not units[-1][0]["text"].rstrip().endswith(qr.TERMINAL)
                    and b["text"][:1].islower()):
                prev = units[-1]
                left = prev[0]["text"].rstrip()
                if qr.re.search(r"\w-$", left):
                    merged, how = qr._join_hyphen(left, b["text"].lstrip())
                    joins["CROSS_PAGE_WORD_JOIN" if how == "joined" else "CROSS_PAGE_SENTENCE_JOIN"] += 1
                else:
                    merged = left + " " + b["text"].lstrip()
                    joins["CROSS_PAGE_SENTENCE_JOIN"] += 1
                units[-1] = ({**prev[0], "text": merged}, prev[1], prev[2], prev[3], sorted(set(prev[4]) | {r["page"]}))
                continue
            units.append((b, r["page"], r["status"], r["language"], [r["page"]]))
    sections, cur = [], []
    for u in units:
        if u[0].get("type") == "heading" and cur and any(x[0].get("type") != "heading" for x in cur):
            sections.append(cur)
            cur = []
        cur.append(u)
    if cur:
        sections.append(cur)
    have = {r["page"] for r in recs}
    frozen_pages = frozen()[2].get(doc_sha, set())
    missing = {p for p in range(1, max(have) + 1) if p not in have} - frozen_pages
    out = []
    for idx, sec in enumerate(sections):
        pages = sorted({p for u in sec for p in u[4]})
        statuses = {r["status"] for r in recs if r["page"] in pages}
        if (pages[0] - 1) in missing or (pages[-1] + 1) in missing:
            statuses = statuses | {"adjacent_gap"}
        if (pages[0] - 1) in frozen_pages or (pages[-1] + 1) in frozen_pages:
            statuses = statuses | {"crosses_frozen_milestone_boundary"}
        langs = Counter(u[3] for u in sec)
        text = "\n\n".join(u[0]["text"] for u in sec if u[0]["text"].strip())
        lang = classify_section_language(text) if text else {"language": "empty", "is_foreign": False}
        if not lang.get("is_foreign") and (lf := qr.latin_foreign(text)):
            lang = {"language": lf, "is_foreign": True}
        if lang.get("is_foreign"):
            status, reason = "excluded_foreign", lang["language"]
        elif statuses <= set(GOOD):
            status, reason = "candidate", None
        else:
            status, reason = "held", ",".join(sorted(statuses - set(GOOD)))
        out.append({
            "section_id": qr.sha256_bytes(f"{doc_sha}:{pages[0]}:{idx}".encode())[:24],
            "doc_sha": doc_sha, "idx": idx, "status": status, "reason": reason, "language": lang.get("language"),
            "pages": pages, "heading": next((u[0]["text"] for u in sec if u[0].get("type") == "heading"), None),
            "text": text, "chars": len(text), "words": len(qr.words(text)),
            "sha256": qr.sha256_bytes(text.encode("utf-8")), "page_statuses": sorted(statuses),
            "source": recs[0]["source"], "pdf": recs[0]["pdf"], "rules": qr.RULES_VERSION,
        })
    return out, dict(joins)


# =============================================================================
# Main loop
# =============================================================================
def pending_documents(conn, limit_docs=None, only_docs=None):
    """Committed jobs whose output is new or changed since it was processed."""
    seen = dict(conn.execute("SELECT job_id, prod_updated || '|' || rules FROM jobs"))
    fjobs = frozen()[1]
    docs = defaultdict(lambda: {"jobs": []})
    with prod() as p:
        q = (f"SELECT job_id, document_sha256, source, pdf_path, page_ids, output_path, ocr_json_path, updated_at "
             f"FROM correction_jobs WHERE status IN {DONE} AND output_path IS NOT NULL ORDER BY rowid")
        for jid, sha, src, pdf, ids, out, ocr, upd in p.execute(q):
            if only_docs is not None and sha not in only_docs:
                continue
            if seen.get(jid) == f"{upd}|{qr.RULES_VERSION}" or jid in fjobs:
                continue
            d = docs[sha]
            d.update(doc_sha=sha, source=src, pdf=pdf)
            d["jobs"].append({"job_id": jid, "page_ids": ids, "output_path": out, "ocr_json_path": ocr, "updated_at": upd})
            if limit_docs and len(docs) > limit_docs:
                docs.pop(sha)
                break
    return list(docs.values())


def doc_completion(doc_shas):
    """Documents whose jobs are all committed (nothing pending, running or failed)."""
    if not doc_shas:
        return set()
    out = set()
    with prod() as p:
        shas = list(doc_shas)
        for i in range(0, len(shas), 500):
            chunk = shas[i:i + 500]
            marks = ",".join("?" * len(chunk))
            for sha, open_jobs in p.execute(
                    f"SELECT document_sha256, SUM(status IN ('pending', 'running')) FROM correction_jobs "
                    f"WHERE document_sha256 IN ({marks}) GROUP BY document_sha256", chunk):
                if not open_jobs:
                    out.add(sha)
    return out


def save_results(conn, results, page_shards, sec_shards):
    now = time.time()
    n_pages = 0
    for res in results:
        for rec in res["pages"]:
            shard, off, ln = page_shards.write(rec)
            v = rec["validation"]
            if (rec["doc_sha"], rec["page"]) in frozen()[0]:
                raise RuntimeError(f"frozen milestone page reached the active worker: {rec['doc_sha']}:{rec['page']}")
            conn.execute("INSERT OR REPLACE INTO pages VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'active')", (
                rec["doc_sha"], rec["page"], rec["job_id"], rec["pdf"], rec["source"], rec["volume"], rec["method"],
                rec["status"], rec["language"], rec["legacy"], json.dumps([f["code"] for f in rec["found"]]),
                json.dumps(rec["repairs"]), rec["critical"], v.get("cer"), v.get("wer"), v.get("numbers"),
                rec["cer_before"], v.get("reference"), shard, off, ln, rec["rules"], now))
            conn.execute("DELETE FROM queue WHERE doc_sha=? AND page=?", (rec["doc_sha"], rec["page"]))
            conn.execute("DELETE FROM excluded WHERE doc_sha=? AND page=?", (rec["doc_sha"], rec["page"]))
            if rec["status"] in ("unresolved", "review", "unverifiable"):
                reason = ",".join(sorted({f["code"] for f in rec["found"] if f["severity"] == "critical"} | set(v.get("residual", [])))) or rec["status"]
                conn.execute("INSERT INTO queue VALUES(?,?,?,?,?)", (rec["doc_sha"], rec["page"], f"{rec['status']}:{reason}",
                             json.dumps({"evidence": rec["evidence"], "validation": v}, ensure_ascii=False), now))
            if rec["status"] == "excluded_foreign":
                conn.execute("INSERT INTO excluded VALUES(?,?,?,?,?)", (rec["doc_sha"], rec["page"], "foreign_only", rec["language"], now))
            n_pages += 1
        for job in res["jobs"]:
            if job.get("out_sha"):
                conn.execute("INSERT OR REPLACE INTO jobs VALUES(?,?,?,?,?,?)", (job["job_id"], res["doc_sha"], job["out_sha"],
                             job["updated_at"], qr.RULES_VERSION, now))
        first = res["pages"][0] if res["pages"] else {}
        conn.execute("INSERT INTO documents(doc_sha, pdf, source, pages, complete, legacy, rules) VALUES(?,?,?,?,0,?,?) "
                     "ON CONFLICT(doc_sha) DO UPDATE SET legacy=excluded.legacy, pages=excluded.pages",
                     (res["doc_sha"], first.get("pdf"), first.get("source"), res["pdf_pages"], int(res["legacy"]), qr.RULES_VERSION))
    page_shards.flush()
    finalize_docs(conn, {r["doc_sha"] for r in results}, page_shards, sec_shards)
    return n_pages


def finalize_docs(conn, shas, page_shards, sec_shards):
    """Build sections for documents whose correction jobs are all closed (active pages only)."""
    now = time.time()
    complete = doc_completion(set(shas))
    joins_total = Counter()
    for sha in complete:
        built = build_sections(conn, sha, page_shards.folder)
        if not built:
            continue
        secs, joins = built
        joins_total.update(joins)
        conn.execute("DELETE FROM sections WHERE doc_sha=?", (sha,))
        for s in secs:
            shard, off, ln = sec_shards.write(s)
            conn.execute("INSERT OR REPLACE INTO sections VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'active')", (
                s["section_id"], sha, s["idx"], s["status"], s["reason"], s["language"], s["pages"][0], s["pages"][-1],
                s["chars"], s["words"], s["sha256"], shard, off, ln, s["rules"]))
        conn.execute("UPDATE documents SET complete=1, sections=?, candidate_sections=?, built_at=? WHERE doc_sha=?",
                     (len(secs), sum(s["status"] == "candidate" for s in secs), now, sha))
    sec_shards.flush()
    for k, v in joins_total.items():
        conn.execute("INSERT INTO meta VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=CAST(value AS INTEGER)+?",
                     (f"doc_repairs.{k}", str(v), v))
    return len(complete)


_SCOPE_CACHE = {"t": 0, "acc": None}


def write_stats(conn):
    if time.time() - _SCOPE_CACHE["t"] > 600 or _SCOPE_CACHE["acc"] is None:
        _SCOPE_CACHE.update(t=time.time(), acc=verify_scope())
    acc = _SCOPE_CACHE["acc"]
    A = "scope='active'"
    st = {"rules": qr.RULES_VERSION, "updated_epoch": time.time(), "scope": "active_correction_phase", "accounting": acc}
    st["target_pages"] = acc["active_target"]
    st["pages_by_status"] = dict(conn.execute(f"SELECT status, COUNT(*) FROM pages WHERE {A} GROUP BY status"))
    st["pages_by_method"] = dict(conn.execute(f"SELECT method, COUNT(*) FROM pages WHERE {A} GROUP BY method"))
    st["audited_pages"] = sum(st["pages_by_status"].values())
    st["historical_frozen_records"] = conn.execute("SELECT COUNT(*) FROM pages WHERE scope='frozen'").fetchone()[0]
    st["pages_with_critical"] = conn.execute(f"SELECT COUNT(*) FROM pages WHERE {A} AND critical > 0").fetchone()[0]
    found, reps = Counter(), Counter()
    repaired = 0
    for f, r in conn.execute(f"SELECT found, repairs FROM pages WHERE {A}"):
        found.update(json.loads(f))
        rr = json.loads(r)
        reps.update(rr)
        repaired += bool(rr)
    st["repaired_pages"] = repaired
    st["found_pages_by_code"] = dict(found.most_common())
    st["repairs"] = dict(reps.most_common())
    st["doc_repairs"] = {k.split(".", 1)[1]: int(v) for k, v in conn.execute("SELECT key, value FROM meta WHERE key LIKE 'doc_repairs.%'")}
    st["queue"] = conn.execute(f"SELECT COUNT(*) FROM queue q JOIN pages p USING(doc_sha, page) WHERE p.{A}").fetchone()[0]
    st["excluded_pages"] = conn.execute(f"SELECT COUNT(*) FROM excluded x JOIN pages p USING(doc_sha, page) WHERE p.{A}").fetchone()[0]
    st["sections_by_status"] = dict(conn.execute(f"SELECT status, COUNT(*) FROM sections WHERE {A} GROUP BY status"))
    st["sections_crossing_frozen_boundary"] = conn.execute(
        f"SELECT COUNT(*) FROM sections WHERE {A} AND reason LIKE '%crosses_frozen_milestone_boundary%'").fetchone()[0]
    cer = conn.execute(f"SELECT AVG(cer_before), AVG(cer), COUNT(*) FROM pages WHERE {A} AND reference='pdf_text_layer' "
                       "AND method='deterministic' AND cer IS NOT NULL AND cer_before IS NOT NULL").fetchone()
    st["cer_vs_text_layer"] = {"model_output": cer[0], "repaired": cer[1], "pages": cer[2]}
    runs = conn.execute("SELECT SUM(pages), MIN(ts) FROM runs WHERE ts > ?", (time.time() - 3600,)).fetchone()
    st["pages_per_sec_1h"] = (runs[0] / max(60.0, time.time() - runs[1])) if runs[0] and runs[1] else None
    st["committed_pages"] = acc.get("active_committed_with_output", 0)
    st["remaining_pages"] = max(0, st["target_pages"] - st["audited_pages"])
    st["auditable_now"] = max(0, st["committed_pages"] - st["audited_pages"])
    st["waiting_on_correction"] = st["target_pages"] - st["committed_pages"]
    st["eta_sec"] = st["auditable_now"] / st["pages_per_sec_1h"] if st["pages_per_sec_1h"] else None
    cands = sorted((ROOT / "final_dataset").glob("candidate_active_*/manifest.json"))
    if cands:
        m = json.loads(cands[-1].read_text())
        st["candidate"] = {k: m.get(k) for k in ("created_utc", "candidate_rows", "candidate_tokens", "candidate_pages")}
    st["storage_bytes"] = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file())
    STATS.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATS.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False))
    tmp.replace(STATS)
    return st


def run(args):
    import fcntl
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lock = open(LOCK, "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one writer only; fails if another is running
    os.nice(args.nice)
    conn = connect()
    page_shards = Shards(ROOT / "repaired_outputs", "pages")
    sec_shards = Shards(ROOT / "final_dataset" / "staging", "sections")
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    only = set(json.loads(Path(args.only_docs).read_text())) if args.only_docs else None
    acc = verify_scope()
    print(f"[qr] scope {json.dumps(acc)}", flush=True)
    if not acc["verified"]:
        raise SystemExit("frozen milestone identities do not match the production checkpoint")
    tagged, archived = apply_scope(conn)
    print(f"[qr] existing records tagged {tagged}; pre-scope sections archived {archived}", flush=True)
    todo = [d for (d,) in conn.execute("SELECT DISTINCT doc_sha FROM pages WHERE scope='active' AND doc_sha IN "
                                       "(SELECT doc_sha FROM documents WHERE complete=0)")]
    for i in range(0, len(todo), 200):
        with conn:
            finalize_docs(conn, todo[i:i + 200], page_shards, sec_shards)
    print(f"[qr] sections rebuilt for {len(todo)} documents with active pages", flush=True)
    write_stats(conn)
    with ProcessPoolExecutor(args.workers) as ex:
        while not stop["flag"]:
            docs = pending_documents(conn, only_docs=only)
            random.Random(0).shuffle(docs) if args.shuffle else None
            if not docs:
                write_stats(conn)
                if getattr(args, "package_on_idle", False) and time.time() - getattr(run, "last_package", 0) > 6 * 3600:
                    try:
                        from uzbek_corpus.pipeline.quality_recovery_package import package
                        print(f"[qr] caught up; packaging candidate dataset -> {package()}", flush=True)
                    except Exception as err:
                        print(f"[qr] packaging failed: {type(err).__name__}: {err}", flush=True)
                    run.last_package = time.time()
                if not args.watch:
                    break
                for _ in range(args.poll):
                    if stop["flag"]:
                        break
                    time.sleep(1)
                continue
            for i in range(0, len(docs), args.batch_docs):
                if stop["flag"]:
                    break
                batch = docs[i:i + args.batch_docs]
                while os.getloadavg()[0] > args.max_load and not stop["flag"]:  # yield to production
                    time.sleep(30)
                t0 = time.time()
                results = list(ex.map(process_document, batch))
                with conn:
                    n = save_results(conn, results, page_shards, sec_shards)
                    conn.execute("INSERT INTO runs VALUES(?,?,?,?)", (time.time(), n, len(batch), time.time() - t0))
                if time.time() - getattr(run, "last_stats", 0) > 60:
                    st = write_stats(conn)
                    run.last_stats = time.time()
                    print(f"[qr] audited {st['audited_pages']:,} | {n / (time.time() - t0):.1f} p/s | "
                          f"queue {st['queue']:,} | status {st['pages_by_status']}", flush=True)
            if not args.watch and only is not None:
                break
    write_stats(conn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch-docs", type=int, default=16)
    ap.add_argument("--poll", type=int, default=300)
    ap.add_argument("--nice", type=int, default=15)
    ap.add_argument("--only-docs", help="JSON list of document hashes (pilot)")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--max-load", type=float, default=14.0)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
