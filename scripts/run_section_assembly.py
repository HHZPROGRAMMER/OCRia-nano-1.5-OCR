#!/usr/bin/env python
"""Full active-phase section assembly (ASM-v1). Local only: API requests = 0.

  --assemble   per-document assembly into the checkpoint (resumable)
  --cross      reconcile sections that touch the frozen-milestone boundary (read-only milestone)
  --finalize   dedupe, exact Gemma tokens, tier files, provenance, page coverage, shards, checksums
"""
import argparse, collections, hashlib, json, os, shutil, sqlite3, sys, time, unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from uzbek_corpus.config import DB  # noqa: E402
from uzbek_corpus.pipeline import quality_recovery as qr  # noqa: E402
from uzbek_corpus.pipeline import quality_recovery_worker as W  # noqa: E402
from uzbek_corpus.pipeline import section_assembly as A  # noqa: E402

QR = Path("/home/intern/Uzbek_Corpus_Quality_Recovery")
FR = QR / "failure_recovery"
OUT = QR / "final_dataset" / "active_1_1m_section_assembly"
CK = OUT / "assembly_checkpoint.sqlite"
STAGE = OUT / "staging"
MILESTONE = Path("/mnt/external_ssd/OCR_llama_index/final_dataset/milestone_1m")
TOKENIZER = Path("/home/intern/.cache/huggingface/hub/models--google--gemma-4-12B/snapshots/"
                 "1a2c7729392586f5ecddae8807ee2ef741eabb9a")
DONE = ("processed", "needs_recovery", "validated")


def log(msg):
    line = f"[asm {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


def connect():
    OUT.mkdir(parents=True, exist_ok=True)
    STAGE.mkdir(exist_ok=True)
    c = sqlite3.connect(CK, timeout=60)
    c.execute("PRAGMA journal_mode=WAL")
    c.executescript("""
    CREATE TABLE IF NOT EXISTS docs(doc_sha TEXT PRIMARY KEY, pdf TEXT, source TEXT, pages INTEGER,
        sections INTEGER, seconds REAL, phase TEXT, version TEXT);
    CREATE TABLE IF NOT EXISTS sections(section_id TEXT PRIMARY KEY, doc_sha TEXT, idx INTEGER, tier TEXT,
        phase TEXT, first_page INTEGER, chars INTEGER, sha256 TEXT, file TEXT, offset INTEGER, length INTEGER,
        tokens INTEGER, final_tier TEXT, final_reason TEXT);
    CREATE TABLE IF NOT EXISTS pagemap(doc_sha TEXT, page INTEGER, kind TEXT, candidate TEXT, section_ids TEXT,
        PRIMARY KEY(doc_sha, page));
    CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
    """)
    return c


# ----------------------------------------------------------------------------- inventory
def inventory():
    fjobs = W.frozen()[1]
    frozen_by_doc = W.frozen()[2]
    p = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    docs = collections.defaultdict(lambda: {"kinds": {}, "qr": {}, "rebuild": {}})
    counts = collections.Counter()
    for job, d, src, pdf, ids, status, out in p.execute(
            "SELECT job_id, document_sha256, source, pdf_path, page_ids, status, output_path FROM correction_jobs"):
        if job in fjobs:
            continue
        n = len(json.loads(ids))
        counts["active_pages"] += n
        counts["corrected_pages" if status in DONE and out else "failed_pages" if status == "failed"
               else "closed_without_output" if status in DONE else f"other:{status}"] += n
        docs[d].update(pdf=pdf, source=src)
    q = sqlite3.connect(f"file:{W.CKPT}?mode=ro", uri=True, timeout=60)
    for d, pg, st, sh, off, ln in q.execute(
            "SELECT doc_sha, page, status, shard, offset, length FROM pages WHERE scope='active'"):
        docs[d]["kinds"][pg] = "active"
        docs[d]["qr"][pg] = (sh, off, ln)
        counts["qr_active_records"] += 1
    fb = {(r["document_sha256"], r["page"]): r for r in map(json.loads, open(FR / "ocr_fallback.jsonl"))}
    for pl in map(json.loads, open(FR / "retry_plan.jsonl", encoding="utf-8")):
        key = (pl["document_sha256"], pl["page"])
        st = fb[key]["status"]
        docs[key[0]]["kinds"][key[1]] = "rebuilt"
        docs[key[0]]["rebuild"][key[1]] = {"plan": pl, "status": st}
        counts[f"rebuilt_{st}"] += 1
    for r in map(json.loads, open(FR / "no_output_pages.jsonl")):
        key = (r["document_sha256"], r["page"])
        c = r["classification"]
        if c == "LONG_PAGE":
            continue  # in the retry plan / fallback above
        if c in ("VERIFIED_BLANK", "IMAGE_ONLY"):
            docs[key[0]]["kinds"][key[1]] = "blank"
        elif c == "SCANNED_TEXT" and r.get("recovered_text"):
            docs[key[0]]["kinds"][key[1]] = "rebuilt"
            docs[key[0]]["rebuild"][key[1]] = {"text": r["recovered_text"], "status": "unverifiable",
                                               "method": r.get("recovery_method")}
        else:
            docs[key[0]]["kinds"][key[1]] = "missing"
        docs[key[0]].setdefault("noout", {})[key[1]] = c
        counts[f"no_output_{c}"] += 1
    for d, info in docs.items():
        for fp in frozen_by_doc.get(d, ()):
            info["kinds"].setdefault(fp, "frozen")
        known = info["kinds"]
        if known:
            for pg in range(1, max(known) + 1):
                if pg not in known:
                    known[pg] = "absent"  # in no phase's inventory (e.g. unrecovered OCR): a gap, not an active page
    return docs, counts


# ----------------------------------------------------------------------------- worker
def rebuilt_record(pg, info):
    if "text" in info:
        src, legacy = info["text"], None
    else:
        import plan_failed_retry as P
        src, _, legacy = P.planned_text(info["plan"])
    blocks = qr.paragraphs_from_source(src, pg)
    blocks, _, _ = qr.repair_blocks(blocks, pg, None, bool(legacy and legacy.get("applied")))
    status = info["status"]
    return {"page": pg, "status": status if src.strip() else "missing", "method": "ocr_source_rebuilt",
            "found": [], "validation": {"residual": []}, "blocks": blocks, "language": None,
            "continues_to_next": None, "continues_from_previous": None,
            "candidate": f"ocr_rebuild:{info.get('method') or 'raw_ocr+QR-v1.3'}"}


def work(task):
    try:
        return _work(task)
    except Exception as err:  # isolate: the document is recorded, every page stays traceable
        import traceback
        kinds = task["kinds"]
        return {"doc_sha": task["doc_sha"], "pdf": task.get("pdf"), "source": task.get("source"), "sections": [],
                "pagemap": [(task["doc_sha"], pg, "assembly_error", None, "[]") for pg in sorted(kinds)
                            if kinds[pg] != "frozen"], "stats": {"ASSEMBLY_ERROR": 1}, "seconds": 0,
                "pages": sum(1 for k in kinds.values() if k != "frozen"),
                "error": f"{type(err).__name__}: {err}", "trace": traceback.format_exc()[-800:]}


def _work(task):
    t0 = time.time()
    d, info = task["doc_sha"], task
    records, kinds = {}, dict(info["kinds"])
    for pg, (sh, off, ln) in info["qr"].items():
        r = W.read_record(QR / "repaired_outputs", sh, off, ln)
        r["candidate"] = f"qr:{r.get('rules')}:{r.get('method')}:{sh}:{off}"
        records[pg] = r
    for pg, rb in info["rebuild"].items():
        try:
            r = rebuilt_record(pg, rb)
        except Exception as err:  # no source text available
            kinds[pg] = "missing"
            continue
        if r["status"] == "missing" or not r["blocks"]:
            kinds[pg] = "missing"
            continue
        records[pg] = r
    secs, page_secs, stats = A.assemble_document(d, kinds, records, info.get("pdf"), info.get("source"))
    pagemap = [(d, pg, kinds[pg], records[pg]["candidate"] if pg in records else None,
                json.dumps(page_secs.get(pg, []))) for pg in sorted(kinds) if kinds[pg] != "frozen"]
    return {"doc_sha": d, "pdf": info.get("pdf"), "source": info.get("source"), "sections": secs,
            "pagemap": pagemap, "stats": stats, "seconds": time.time() - t0, "pages": len(pagemap)}


def status_block(c, counts, t0, done_docs, total_docs, pages_done):
    el = time.time() - t0
    tiers = dict(c.execute("SELECT tier, COUNT(*) FROM sections WHERE phase='active' GROUP BY tier"))
    contrib = c.execute("SELECT COUNT(*) FROM pagemap WHERE section_ids != '[]'").fetchone()[0]
    size = sum(f.stat().st_size for f in STAGE.glob("*.jsonl"))
    rate = pages_done / el if el else 0
    remaining = (total_docs - done_docs) * (el / max(1, done_docs)) if done_docs else 0
    nv, ssd = shutil.disk_usage("/home").free, shutil.disk_usage("/mnt/external_ssd").free
    s = {"total_active_pages": counts["active_pages"], "available_corrected_pages": counts["corrected_pages"],
         "pages_inspected": pages_done, "documents_assembled": done_docs, "documents_remaining": total_docs - done_docs,
         "accepted": tiers.get("accepted", 0), "review_required": tiers.get("review_required", 0),
         "held": tiers.get("held", 0), "quarantine": tiers.get("quarantine", 0),
         "cross_boundary": tiers.get("cross_boundary", 0), "excluded": tiers.get("excluded", 0),
         "unique_contributing_pages": contrib, "staging_bytes": size, "pages_per_sec": round(rate, 1),
         "documents_per_min": round(done_docs / el * 60, 1) if el else 0, "elapsed_sec": round(el),
         "eta_sec": round(remaining), "nvme_free_gb": round(nv / 1e9), "external_ssd_free_gb": round(ssd / 1e9),
         "api_requests": 0}
    (OUT / "assembly_status.json").write_text(json.dumps(s, indent=1))
    log("SECTION ASSEMBLY STATUS | docs %d/%d | pages %d (%.0f p/s) | accepted %d review %d held %d quarantine %d "
        "cross %d excluded %d | contributing pages %d | staging %.2f GB | ETA %.0f min | NVMe %d GB free | "
        "SSD %d GB free | API requests 0" % (done_docs, total_docs, pages_done, rate, s["accepted"],
        s["review_required"], s["held"], s["quarantine"], s["cross_boundary"], s["excluded"], contrib,
        size / 1e9, remaining / 60, s["nvme_free_gb"], s["external_ssd_free_gb"]))


def write_result(c, fh, res, phase="active"):
    for s in res["sections"]:
        data = (json.dumps(s, ensure_ascii=False) + "\n").encode("utf-8")
        off = fh.tell()
        fh.write(data)
        c.execute("INSERT OR REPLACE INTO sections(section_id, doc_sha, idx, tier, phase, first_page, chars, sha256,"
                  " file, offset, length) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (s["section_id"], s["document_sha256"], s["idx"], s["tier"], phase, s["page_start"], s["chars"],
                   s["content_sha256"], os.path.basename(fh.name), off, len(data)))
    if phase == "active":
        c.executemany("INSERT OR REPLACE INTO pagemap VALUES (?,?,?,?,?)", res["pagemap"])
        c.execute("INSERT OR REPLACE INTO docs VALUES (?,?,?,?,?,?,?,?)",
                  (res["doc_sha"], res["pdf"], res["source"], res["pages"], len(res["sections"]), res["seconds"],
                   phase, A.VERSION))


def assemble(workers):
    c = connect()
    docs, counts = inventory()
    c.execute("INSERT OR REPLACE INTO meta VALUES ('inventory', ?)", (json.dumps(counts),))
    c.commit()
    log(f"inventory {dict(counts)}")
    done = {d for (d,) in c.execute("SELECT doc_sha FROM docs WHERE phase='active'")}
    tasks = [{"doc_sha": d, **{k: v for k, v in info.items()}} for d, info in sorted(docs.items())
             if d not in done and any(k != "frozen" for k in info["kinds"].values())]
    total = len(done) + len(tasks)
    log(f"documents: {total} ({len(done)} already assembled, {len(tasks)} to go)")
    t0, pages_done, n = time.time(), 0, len(done)
    agg = collections.Counter()
    from concurrent.futures import as_completed
    with open(STAGE / f"sections-{int(t0)}.jsonl", "ab") as fh, ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(work, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res.get("error"):
                log(f"ASSEMBLY_ERROR {res['doc_sha'][:12]} {res['error']}")
                (OUT / "assembly_errors.jsonl").open("a").write(json.dumps(
                    {"doc_sha": res["doc_sha"], "error": res["error"], "trace": res["trace"]}) + "\n")
            write_result(c, fh, res)
            agg.update(res["stats"])
            pages_done += res["pages"]
            n += 1
            if i % 50 == 0 or i == len(tasks):
                fh.flush()
                os.fsync(fh.fileno())
                c.commit()
            if i % 200 == 0 or i == len(tasks):
                status_block(c, counts, t0, n, total, pages_done)
    prev = json.loads((c.execute("SELECT value FROM meta WHERE key='assembly_stats'").fetchone() or ["{}"])[0])
    agg.update(prev)
    c.execute("INSERT OR REPLACE INTO meta VALUES ('assembly_stats', ?)", (json.dumps(agg),))
    c.commit()
    log(f"assembly done; structural repairs {dict(agg)}")


# ----------------------------------------------------------------------------- cross boundary
def milestone_rows(needed_pages):
    """Milestone rows (exported or deferred) containing any of the needed frozen (doc, page)."""
    gen = json.loads((MILESTONE / "sec-v1.1-reconciled" / "active_generation.json").read_text())["generation"]
    base = MILESTONE / gen
    rows = {}
    for name, status in (("provenance_manifest.jsonl.tmp", "exported"), ("deferred_sections.jsonl.tmp", "deferred")):
        with open(base / name, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                d = r["document_sha256"]
                pages = r.get("pages") or r.get("page_ids") or []
                hit = [p for p in pages if (d, p) in needed_pages]
                if hit:
                    for p in hit:
                        rows[(d, p)] = {"row_id": r["row_id"], "status": status, "pages": pages,
                                        "quality_status": r.get("quality_status"), "row_index": r.get("row_index")}
    return rows, gen


def cross_work(task):
    """Re-assemble one document with the needed frozen pages filled from their correction outputs (read-only),
    using the same QR page processing, and return the sections that span both phases."""
    d = task["doc_sha"]
    res_frozen = W.process_document({"doc_sha": d, "pdf": task.get("pdf"), "source": task.get("source"),
                                     "jobs": task["frozen_jobs"]})
    records, kinds = {}, dict(task["kinds"])
    for pg, (sh, off, ln) in task["qr"].items():
        r = W.read_record(QR / "repaired_outputs", sh, off, ln)
        r["candidate"] = f"qr:{r.get('rules')}:{r.get('method')}:{sh}:{off}"
        records[pg] = r
    for pg, rb in task["rebuild"].items():
        try:
            r = rebuilt_record(pg, rb)
            if r["blocks"] and r["status"] != "missing":
                records[pg] = r
            else:
                kinds[pg] = "missing"
        except Exception:
            kinds[pg] = "missing"
    frozen_used = set()
    for r in res_frozen["pages"]:
        if r["page"] in task["frozen_needed"]:
            r["candidate"] = f"frozen_correction:{r['job_id']}"
            records[r["page"]] = r
            kinds[r["page"]] = "active"
            frozen_used.add(r["page"])
    secs, _, _ = A.assemble_document(d, kinds, records, task.get("pdf"), task.get("source"))
    out = []
    for s in secs:
        fp = sorted(set(s["page_ids"]) & frozen_used)
        ap = sorted(set(s["page_ids"]) - frozen_used)
        if fp and ap:
            rows = {}
            for p in fp:
                mr = task["milestone"].get(str(p)) or task["milestone"].get(p)
                if mr:
                    rows[mr["row_id"]] = mr
            s.update(phases=["frozen", "active"], frozen_pages=fp, active_pages=ap,
                     milestone_rows=list(rows.values()),
                     duplicates_milestone_export=any(r["status"] == "exported" for r in rows.values()),
                     reconciled_tier=s["tier"], tier="cross_boundary",
                     section_id=A.sha(f"{d}:{s['page_start']}:{s['idx']}:{A.VERSION}:cross")[:24])
            out.append(s)
    return {"doc_sha": d, "sections": out}


def cross(workers):
    c = connect()
    docs, counts = inventory()
    need = collections.defaultdict(set)
    for (d,) in c.execute("SELECT DISTINCT doc_sha FROM sections WHERE tier='cross_boundary' AND phase='active'"):
        need[d] = set()
    edge = set()
    for d in need:
        kinds = docs[d]["kinds"]
        for pg, k in kinds.items():
            if k == "frozen" and (kinds.get(pg - 1) in ("active", "rebuilt") or kinds.get(pg + 1) in ("active", "rebuilt")):
                edge.add((d, pg))
    log(f"cross-boundary: {len(need)} documents, {len(edge)} frozen edge pages")
    rows, gen = milestone_rows(edge)
    # whole milestone rows on the frozen side of each edge (bounded), else the edge page alone
    for (d, pg) in list(edge):
        r = rows.get((d, pg))
        span = r["pages"] if r and len(r["pages"]) <= 40 else [pg]
        need[d].update(p for p in span if docs[d]["kinds"].get(p) == "frozen")
    fj = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    snap = sqlite3.connect(f"file:{W.MILESTONE_1M_DB}?mode=ro", uri=True, timeout=60)
    job_of = {}
    for job, d, pg in snap.execute("SELECT job_id, document_sha256, page FROM snapshot_pages"):
        if d in need and pg in need[d]:
            job_of[(d, pg)] = job
    jobs = {}
    wanted = set(job_of.values())
    for job, ids, out, ocr, upd in fj.execute("SELECT job_id, page_ids, output_path, ocr_json_path, updated_at FROM correction_jobs"):
        if job in wanted and out:
            jobs[job] = {"job_id": job, "page_ids": ids, "output_path": out, "ocr_json_path": ocr, "updated_at": upd}
    done = {d for (d,) in c.execute("SELECT doc_sha FROM docs WHERE phase='cross'")}
    tasks = []
    for d in sorted(need):
        if d in done:
            continue
        fjobs = sorted({job_of[(d, p)] for p in need[d] if (d, p) in job_of and job_of[(d, p)] in jobs})
        tasks.append({"doc_sha": d, **docs[d], "frozen_needed": sorted(need[d]),
                      "frozen_jobs": [jobs[j] for j in fjobs],
                      "milestone": {str(p): rows[(d2, p)] for (d2, p) in rows if d2 == d}})
    log(f"cross-boundary tasks {len(tasks)}; milestone generation {gen}")
    with open(STAGE / f"cross-{int(time.time())}.jsonl", "ab") as fh, ProcessPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(cross_work, tasks, chunksize=1), 1):
            write_result(c, fh, res, phase="cross")
            c.execute("INSERT OR REPLACE INTO docs VALUES (?,?,?,?,?,?,?,?)",
                      (res["doc_sha"] + ":cross", None, None, 0, len(res["sections"]), 0, "cross", A.VERSION))
            if i % 25 == 0 or i == len(tasks):
                fh.flush()
                c.commit()
                ncross = c.execute("SELECT COUNT(*) FROM sections WHERE phase='cross'").fetchone()[0]
                log(f"cross-boundary {i}/{len(tasks)} documents, {ncross} reconciled candidates")
    c.commit()


# ----------------------------------------------------------------------------- finalize
def read_staged(fname, off, ln):
    with open(STAGE / fname, "rb") as f:
        f.seek(off)
        return json.loads(f.read(ln))


_tok = None


def count_tokens(texts):
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)
    enc = _tok(texts, add_special_tokens=False)["input_ids"]
    return [len(e) for e in enc]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finalize(workers):
    c = connect()
    inv = json.loads(c.execute("SELECT value FROM meta WHERE key='inventory'").fetchone()[0])
    gen = json.loads((MILESTONE / "sec-v1.1-reconciled" / "active_generation.json").read_text())["generation"]
    milestone_hashes = set()
    with open(MILESTONE / gen / "uzbek_corpus_1m.jsonl.tmp", encoding="utf-8") as f:
        for line in f:
            milestone_hashes.add(A.sha(unicodedata.normalize("NFC", json.loads(line)["text"]).strip()))
    log(f"milestone exported rows hashed: {len(milestone_hashes)}")
    rows = c.execute("SELECT section_id, doc_sha, idx, tier, phase, sha256, file, offset, length FROM sections "
                     "ORDER BY phase, doc_sha, idx").fetchall()
    seen = set()
    final = {}
    for sid, d, idx, tier, phase, h, *_ in rows:
        ft, why = tier, None
        if phase == "active" and tier == "cross_boundary":
            ft, why = "held", "crosses_frozen_boundary:see_cross_boundary_sections"
        if phase == "active" and tier in ("accepted", "review_required"):
            if h in milestone_hashes:
                ft, why = "excluded", "duplicate_of_milestone_row"
            elif h in seen:
                ft, why = "excluded", "duplicate_section"
            seen.add(h)
        final[sid] = (ft, why)
    # exact tokens for every staged section
    log(f"tokenizing {len(rows)} sections with the pinned Gemma tokenizer")
    batch, ids, tok = [], [], {}
    with ProcessPoolExecutor(workers) as ex:
        futs = []
        for sid, d, idx, tier, phase, h, fn, off, ln in rows:
            batch.append(read_staged(fn, off, ln)["text"])
            ids.append(sid)
            if len(batch) >= 2000:
                futs.append((ids, ex.submit(count_tokens, batch)))
                batch, ids = [], []
        if batch:
            futs.append((ids, ex.submit(count_tokens, batch)))
        for i, (sids, f) in enumerate(futs, 1):
            tok.update(zip(sids, f.result()))
            if i % 50 == 0:
                log(f"tokenized {i}/{len(futs)} batches")
    for sid, (ft, why) in final.items():
        c.execute("UPDATE sections SET final_tier=?, final_reason=?, tokens=? WHERE section_id=?", (ft, why, tok[sid], sid))
    c.commit()

    files = {"accepted": "uzbek_active_sections.jsonl", "review_required": "review_required_sections.jsonl",
             "held": "held_sections.jsonl", "quarantine": "quarantine_sections.jsonl",
             "excluded": "excluded_sections.jsonl", "cross_boundary": "cross_boundary_sections.jsonl"}
    handles = {k: open(OUT / v, "w", encoding="utf-8") for k, v in files.items()}
    row_idx = collections.Counter()
    st = collections.defaultdict(collections.Counter)
    lang_tok = collections.Counter()
    lengths = []
    accepted = []
    cross_pages = set()
    with open(OUT / "section_provenance.jsonl", "w", encoding="utf-8") as prov:
        for sid, d, idx, tier, phase, h, fn, off, ln in rows:
            rec = read_staged(fn, off, ln)
            ft, why = final[sid]
            text = rec.pop("text")
            if phase == "cross":
                cross_pages.update((d, p) for p in rec.get("active_pages", []))
            row_idx[ft] += 1
            handles[ft].write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            rec.update(quality_status=ft, assembly_tier=tier, final_reason=why, file=files[ft],
                       row_index=row_idx[ft], gemma_tokens=tok[sid],
                       selected_candidate_references=None)
            prov.write(json.dumps(rec, ensure_ascii=False) + "\n")
            st[ft]["sections"] += 1
            st[ft]["tokens"] += tok[sid]
            st[ft]["chars"] += len(text)
            if ft == "accepted":
                lang_tok[rec.get("language")] += tok[sid]
                lengths.append(tok[sid])
                accepted.append((sid, text, tok[sid]))
    for fh in handles.values():
        fh.close()

    # page coverage: best final tier among sections containing the page
    sec_tier = {sid: final[sid][0] for sid in final}
    cover = collections.Counter()
    contributing = collections.Counter()
    with open(OUT / "page_coverage_manifest.jsonl", "w", encoding="utf-8") as fc:
        for d, pg, kind, cand, sids in c.execute("SELECT doc_sha, page, kind, candidate, section_ids FROM pagemap ORDER BY doc_sha, page"):
            sids = json.loads(sids)
            tiers = sorted((sec_tier[s] for s in sids if s in sec_tier), key=lambda t: A.TIER_RANK[t])
            if (d, pg) in cross_pages and (not tiers or A.TIER_RANK[tiers[0]] > A.TIER_RANK["cross_boundary"]):
                disp = "cross_boundary_candidate"
                contributing["cross_boundary"] += 1
            elif tiers:
                disp = {"accepted": "included_accepted", "review_required": "included_review_required",
                        "cross_boundary": "cross_boundary_candidate", "held": "held_incomplete_section",
                        "quarantine": "quarantined", "excluded": "excluded"}[tiers[0]]
                contributing[tiers[0]] += 1
            elif kind == "blank":
                disp = "verified_blank_or_image_only"
            elif kind == "missing":
                disp = "missing_correction_output"
            elif kind == "absent":
                disp = "not_in_active_inventory"
            elif kind == "assembly_error":
                disp = "assembly_error"
            else:
                disp = "no_text_after_cleanup"
            cover[disp] += 1
            fc.write(json.dumps({"document_sha256": d, "page": pg, "kind": kind, "candidate": cand,
                                 "disposition": disp, "section_ids": sids}, ensure_ascii=False) + "\n")

    # four balanced delivery shards (row counts differ by at most one; whole sections only)
    order = sorted(accepted, key=lambda x: -x[2])
    parts = [[] for _ in range(4)]
    for i, item in enumerate(order):
        r, k = divmod(i, 4)
        parts[k if r % 2 == 0 else 3 - k].append(item)
    shard_stats = {}
    pos = {sid: i for i, (sid, _, _) in enumerate(accepted)}
    for k, part in enumerate(parts, 1):
        part.sort(key=lambda x: pos[x[0]])
        name = f"uzbek_active_part_{k:02d}.jsonl"
        with open(OUT / name, "w", encoding="utf-8") as f:
            for sid, text, t in part:
                f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        shard_stats[name] = {"rows": len(part), "tokens": sum(t for _, _, t in part)}
        with open(OUT / f"uzbek_active_part_{k:02d}.section_ids.txt", "w") as f:
            f.write("\n".join(sid for sid, _, _ in part) + "\n")

    # integrity: every output line is valid UTF-8 JSON with only "text"
    bad = 0
    for name in list(files.values()) + list(shard_stats):
        with open(OUT / name, "rb") as f:
            for line in f:
                o = json.loads(line.decode("utf-8"))
                if list(o) != ["text"] or unicodedata.normalize("NFC", o["text"]) != o["text"]:
                    bad += 1
    pages_total = sum(cover.values())
    stats = {
        "version": A.VERSION, "api_requests": 0, "inventory": inv,
        "page_coverage": dict(cover), "page_coverage_total": pages_total,
        "unique_contributing_pages_by_best_tier": dict(contributing),
        "unique_documents": c.execute("SELECT COUNT(*) FROM docs WHERE phase='active'").fetchone()[0],
        "tiers": {k: dict(v) for k, v in st.items()}, "shards": shard_stats,
        "accepted_tokens_by_language": dict(lang_tok),
        "accepted_avg_tokens": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "accepted_max_tokens": max(lengths) if lengths else 0,
        "jsonl_integrity_errors": bad,
        "structural_repairs": json.loads((c.execute("SELECT value FROM meta WHERE key='assembly_stats'").fetchone() or ["{}"])[0]),
        "tokenizer": {"name": "google/gemma-4-12B", "revision": TOKENIZER.name},
        "milestone_generation_read": gen,
    }
    (OUT / "statistics.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    manifest = {"status_accepted": "ACCEPTED_SECTIONS_NOT_PUBLISHED", "status_other_tiers": "NOT_TRAINING_READY",
                "scope": "active correction phase (frozen 1M milestone untouched; cross-boundary candidates separate)",
                "unit": "one logical section per JSONL row; text field only; provenance in section_provenance.jsonl "
                        "(file + row_index + content_sha256)", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "files": {}}
    names = list(files.values()) + list(shard_stats) + ["section_provenance.jsonl", "page_coverage_manifest.jsonl",
                                                        "statistics.json"]
    with open(OUT / "SHA256SUMS", "w") as fs:
        for n in names:
            h = sha_file(OUT / n)
            manifest["files"][n] = {"sha256": h, "bytes": (OUT / n).stat().st_size}
            fs.write(f"{h}  {n}\n")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log(json.dumps({"tiers": stats["tiers"], "coverage": cover, "shards": shard_stats, "integrity_errors": bad}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--cross", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    if a.assemble:
        assemble(a.workers)
    if a.cross:
        cross(a.workers)
    if a.finalize:
        finalize(a.workers)


if __name__ == "__main__":
    main()
