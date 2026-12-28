#!/usr/bin/env python3
"""ASM-RAW-v1: assemble the ORIGINAL stored ZehnMind-26B V4.1 correction outputs into section JSONL.

Active phase only (frozen 1,000,092-page milestone excluded by exact job identity). Reads result.json
files resolved through the production checkpoint (read-only). No Quality Recovery text, no raw-OCR
substitution, no Unicode/apostrophe normalisation, no spelling or encoding repair, no formula markup,
no language or quality filtering, no deduplication. Only structural assembly: page order, cross-page
paragraph/word/table continuation, running header/page-number line removal (every removed line is
recorded in pdf_manifest.jsonl), heading-based section boundaries. Zero model requests. Resumable.
NOT training-ready: a raw assembled dataset for later inspection, filtering and repair.
"""
import argparse, collections, hashlib, json, os, sqlite3, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uzbek_corpus.config import DB  # noqa: E402
from uzbek_corpus.pipeline import quality_recovery_worker as W  # noqa: E402  (frozen-job identities only)
from uzbek_corpus.pipeline import section_assembly as A  # noqa: E402
from uzbek_corpus.pipeline.milestone_exporter import classify_section_language  # noqa: E402

VERSION = "ASM-RAW-v1"
AUTHORIZED = "zehnmind-26b-v41"
QR = Path("/home/intern/Uzbek_Corpus_Quality_Recovery")
FR = QR / "failure_recovery"
OUT = QR / "final_dataset" / "active_phase_raw_assembly_ASM-RAW-v1"
CK = OUT / "assembly_checkpoint.sqlite"
STAGE = OUT / "staging"
MAIN = "uzbek_corpus_active_phase_raw_assembled.jsonl"
TOKENIZER = Path("/home/intern/.cache/huggingface/hub/models--google--gemma-4-12B/snapshots/"
                 "1a2c7729392586f5ecddae8807ee2ef741eabb9a")
DONE = ("processed", "needs_recovery", "validated")


def log(msg):
    print(f"[asm {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def connect():
    OUT.mkdir(parents=True, exist_ok=True)
    STAGE.mkdir(exist_ok=True)
    c = sqlite3.connect(CK, timeout=60)
    c.execute("PRAGMA journal_mode=WAL")
    c.executescript("""
    CREATE TABLE IF NOT EXISTS docs(doc_sha TEXT PRIMARY KEY, pdf TEXT, source TEXT, pages INTEGER,
        sections INTEGER, seconds REAL, phase TEXT, version TEXT, manifest TEXT);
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
    fz = W.frozen()
    fjobs, frozen_by_doc = fz[1], fz[2]
    noout = {}
    for r in map(json.loads, open(FR / "no_output_pages.jsonl")):
        noout[(r["document_sha256"], r["page"])] = r["classification"]
    p = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    docs = collections.defaultdict(lambda: {"kinds": {}, "jobs": [], "ocr": set()})
    counts = collections.Counter()
    for job, d, src, pdf, ids, status, out, ocr in p.execute(
            "SELECT job_id, document_sha256, source, pdf_path, page_ids, status, output_path, ocr_json_path "
            "FROM correction_jobs"):
        if job in fjobs:
            continue
        ids = json.loads(ids)
        info = docs[d]
        info.update(pdf=pdf, source=src)
        info["ocr"].add(ocr)
        counts["target_pages"] += len(ids)
        if status in DONE and out:
            counts["pages_with_correction_output"] += len(ids)
            info["jobs"].append({"job_id": job, "page_ids": ids, "output_path": out, "status": status})
            for pg in ids:
                info["kinds"][pg] = "active"
        else:
            for pg in ids:
                if status == "failed":
                    info["kinds"][pg] = "missing:correction_failed"
                else:
                    c = noout.get((d, pg), "UNCLASSIFIED")
                    info["kinds"][pg] = "blank" if c in ("VERIFIED_BLANK", "IMAGE_ONLY") else f"missing:no_output_{c}"
            counts["pages_failed_correction" if status == "failed" else "pages_closed_without_output"] += len(ids)
    for d, info in docs.items():
        for fp in frozen_by_doc.get(d, ()):
            info["kinds"].setdefault(fp, "frozen")
        info["ocr"] = sorted(info["ocr"])
    return docs, counts


# ----------------------------------------------------------------------------- worker
def _load(path):
    with open(path, "rb") as f:
        data = f.read()
    return data, json.loads(data)


def work(task):
    try:
        return _work(task)
    except Exception as err:
        import traceback
        return {"doc_sha": task["doc_sha"], "error": f"{type(err).__name__}: {err}", "trace": traceback.format_exc()[-800:]}


def _work(task):
    t0 = time.time()
    d, kinds = task["doc_sha"], dict(task["kinds"])
    records, page_src, jobs_meta = {}, {}, []
    ident = collections.Counter()
    for job in task["jobs"]:
        try:
            data, res = _load(job["output_path"])
        except (OSError, ValueError) as err:
            for pg in job["page_ids"]:
                kinds[pg] = "missing:output_unreadable"
            jobs_meta.append({**job, "error": type(err).__name__})
            continue
        ids = {k: res.get(k) for k in ("inference_model_id", "served_model_id", "model")}
        ok_model = all(v in (None, AUTHORIZED) for v in ids.values()) and AUTHORIZED in ids.values()
        ok_job = res.get("job_id") in (None, job["job_id"]) and (res.get("document_sha256") or res.get("sha256")) in (None, d)
        ident[f"{ids.get('inference_model_id')}|{ids.get('served_model_id')}|{ids.get('model')}"] += len(job["page_ids"])
        jobs_meta.append({"job_id": job["job_id"], "output_path": job["output_path"], "status": job["status"],
                          "output_sha256": hashlib.sha256(data).hexdigest(), "worker_version": res.get("worker_version"),
                          "model_ids": ids, "model_verified": ok_model, "identity_verified": ok_job})
        if not (ok_model and ok_job):
            for pg in job["page_ids"]:
                kinds[pg] = "missing:model_identity_unverified" if not ok_model else "missing:output_identity_mismatch"
            continue
        got = {po["page"]: po for po in (res.get("corrected") or {}).get("pages", [])}
        for pg in job["page_ids"]:
            po = got.get(pg)
            if po is None:
                kinds[pg] = "missing:page_not_in_output"
                continue
            records[pg] = {"blocks": po.get("blocks") or [], "status": "raw", "found": [], "method": "original",
                           "continues_from_previous": po.get("continues_from_previous"),
                           "continues_to_next": po.get("continues_to_next")}
            page_src[pg] = job["job_id"]
    # OCR-unrecovered pages (never reached correction) and any other gaps inside the PDF: recorded, never bridged
    unresolved = set()
    for o in task["ocr"]:
        if o and o.endswith("recovery_result.json"):
            try:
                unresolved |= set(json.load(open(o)).get("unresolved_pages") or [])
            except (OSError, ValueError):
                pass
    pdf_pages = None
    try:
        import fitz
        with fitz.open(task.get("pdf")) as doc:
            pdf_pages = len(doc)
    except Exception:
        pass
    top = max([pdf_pages or 0, *kinds, *unresolved])
    for pg in range(1, top + 1):
        if pg not in kinds:
            kinds[pg] = "absent:ocr_unrecovered" if pg in unresolved else "absent:not_in_any_inventory"
    asm_kinds = {pg: ("missing" if k.startswith("missing") else "absent" if k.startswith("absent") else k)
                 for pg, k in kinds.items()}
    secs, page_secs, stats = A.assemble_document(d, asm_kinds, records, task.get("pdf"), task.get("source"), raw=True)
    removed = stats.pop("_removed", [])
    out = []
    for s in secs:
        if not s["text"].strip():
            continue
        sid = sha(f"{d}:{s['page_start']}:{s['idx']}:{VERSION}")[:24]
        gaps = s["gap_flags"]
        edge = [g for g in gaps if not (g.startswith("gap_before") and s.get("starts_with_heading"))]
        lang = classify_section_language(s["text"])
        out.append({**{k: s[k] for k in ("document_sha256", "pdf_path", "source", "idx", "chapter", "section",
                                         "subsection", "heading", "page_start", "page_end", "page_ids", "gap_flags",
                                         "assembly_policy", "block_types", "chars", "content_sha256", "text",
                                         "cross_page_joins", "starts_with_heading")},
                    "section_id": sid, "version": VERSION, "complete": not edge, "incomplete_reasons": edge,
                    "page_jobs": {str(pg): page_src.get(pg) for pg in s["page_ids"]},
                    "language_info": lang.get("language"), "paragraphs": s["text"].count("\n\n") + 1})
    final_ids = collections.defaultdict(list)
    for s in out:
        for pg in s["page_ids"]:
            final_ids[pg].append(s["section_id"])
    pagemap = []
    for pg, k in sorted(kinds.items()):
        if k == "frozen":
            continue
        if k == "active":
            k = "included" if final_ids.get(pg) else "no_text_after_structural_assembly"
        pagemap.append((d, pg, k, page_src.get(pg), json.dumps(final_ids.get(pg, []))))
    kc = collections.Counter(k for _, _, k, _, _ in pagemap)
    manifest = {"document_sha256": d, "pdf_path": task.get("pdf"), "source": task.get("source"), "pdf_pages": pdf_pages,
                "page_dispositions": dict(kc), "frozen_pages_excluded": sum(1 for k in kinds.values() if k == "frozen"),
                "missing_pages": sorted(pg for pg, k in kinds.items() if k.startswith("missing")),
                "absent_pages": sorted(pg for pg, k in kinds.items() if k.startswith("absent")),
                "jobs": jobs_meta, "model_identity_pages": dict(ident), "sections": len(out),
                "incomplete_sections": sum(1 for s in out if not s["complete"]),
                "structural_stats": stats, "structurally_removed_lines": removed, "version": VERSION}
    return {"doc_sha": d, "pdf": task.get("pdf"), "source": task.get("source"), "sections": out, "pagemap": pagemap,
            "manifest": manifest, "pages": sum(1 for _, _, k, _, _ in pagemap if not k.startswith("absent")),
            "seconds": time.time() - t0, "stats": stats}


# ----------------------------------------------------------------------------- assemble
def status(c, counts, t0, done, total, pages):
    el = time.time() - t0
    n_sec = c.execute("SELECT COUNT(*) FROM sections").fetchone()[0]
    inc = c.execute("SELECT COUNT(*) FROM sections WHERE tier='incomplete'").fetchone()[0]
    size = sum(f.stat().st_size for f in STAGE.glob("*.jsonl"))
    eta = (total - done) * el / max(1, done) if done else 0
    s = {"version": VERSION, "total_active_pages": counts["target_pages"],
         "available_corrected_pages": counts["pages_with_correction_output"], "pages_inspected": pages,
         "documents_assembled": done, "documents_remaining": total - done, "sections": n_sec,
         "incomplete_sections": inc, "staging_bytes": size, "elapsed_sec": round(el), "eta_sec": round(eta),
         "api_requests": 0}
    (OUT / "assembly_status.json").write_text(json.dumps(s, indent=1))
    log(f"RAW ASSEMBLY STATUS | docs {done}/{total} | pages {pages} ({pages / max(el, 1):.0f} p/s) | sections {n_sec} "
        f"(incomplete {inc}) | staging {size / 1e9:.2f} GB | ETA {eta / 60:.0f} min | API requests 0")


def assemble(workers):
    c = connect()
    docs, counts = inventory()
    c.execute("INSERT OR REPLACE INTO meta VALUES ('inventory', ?)", (json.dumps(counts),))
    c.commit()
    log(f"inventory {dict(counts)} documents {len(docs)}")
    done = {x for (x,) in c.execute("SELECT doc_sha FROM docs")}
    tasks = [{"doc_sha": d, **info} for d, info in sorted(docs.items()) if d not in done]
    total, t0 = len(docs), time.time()
    pages = c.execute("SELECT COALESCE(SUM(pages),0) FROM docs").fetchone()[0]
    agg = collections.Counter(json.loads((c.execute("SELECT value FROM meta WHERE key='assembly_stats'").fetchone()
                                          or ["{}"])[0]))
    with open(STAGE / f"sections-{int(t0)}.jsonl", "ab") as fh, ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(work, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res.get("error"):
                log(f"ASSEMBLY_ERROR {res['doc_sha'][:12]} {res['error']}")
                with open(OUT / "assembly_errors.jsonl", "a") as ef:
                    ef.write(json.dumps(res) + "\n")
                continue
            for s in res["sections"]:
                data = (json.dumps(s, ensure_ascii=False) + "\n").encode("utf-8")
                off = fh.tell()
                fh.write(data)
                c.execute("INSERT OR REPLACE INTO sections(section_id, doc_sha, idx, tier, phase, first_page, chars,"
                          " sha256, file, offset, length) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                          (s["section_id"], s["document_sha256"], s["idx"], "complete" if s["complete"] else "incomplete",
                           "active", s["page_start"], s["chars"], s["content_sha256"], os.path.basename(fh.name), off,
                           len(data)))
            c.executemany("INSERT OR REPLACE INTO pagemap VALUES (?,?,?,?,?)", res["pagemap"])
            c.execute("INSERT OR REPLACE INTO docs VALUES (?,?,?,?,?,?,?,?,?)",
                      (res["doc_sha"], res["pdf"], res["source"], res["pages"], len(res["sections"]), res["seconds"],
                       "active", VERSION, json.dumps(res["manifest"], ensure_ascii=False)))
            agg.update(res["stats"])
            pages += res["pages"]
            if i % 50 == 0 or i == len(futs):
                fh.flush()
                c.execute("INSERT OR REPLACE INTO meta VALUES ('assembly_stats', ?)", (json.dumps(agg),))
                c.commit()
            if i % 200 == 0 or i == len(futs):
                status(c, counts, t0, len(done) + i, total, pages)
    c.execute("INSERT OR REPLACE INTO meta VALUES ('assembly_stats', ?)", (json.dumps(agg),))
    c.commit()
    log(f"assembly done; structural changes {dict(agg)}")


# ----------------------------------------------------------------------------- finalize
_tok = None


def count_tokens(texts):
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)
    return [len(e) for e in _tok(texts, add_special_tokens=False)["input_ids"]]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def finalize(workers):
    c = connect()
    counts = json.loads(c.execute("SELECT value FROM meta WHERE key='inventory'").fetchone()[0])
    docs = c.execute("SELECT doc_sha, pdf, manifest FROM docs ORDER BY pdf, doc_sha").fetchall()
    order = {d: i for i, (d, _, _) in enumerate(docs)}
    rows = sorted(c.execute("SELECT section_id, doc_sha, idx, file, offset, length FROM sections").fetchall(),
                  key=lambda r: (order[r[1]], r[2]))
    log(f"tokenizing {len(rows)} sections with the pinned Gemma tokenizer; writing {MAIN}")
    fhs, per_doc = {}, collections.defaultdict(lambda: collections.Counter())
    tot = collections.Counter()
    lang_tok = collections.Counter()

    def read(fn, off, ln):
        f = fhs.get(fn) or fhs.setdefault(fn, open(STAGE / fn, "rb"))
        f.seek(off)
        return json.loads(f.read(ln))

    tmp_main, tmp_prov = OUT / (MAIN + ".partial"), OUT / "section_provenance.jsonl.partial"
    with open(tmp_main, "wb") as fm, open(tmp_prov, "wb") as fp, ProcessPoolExecutor(workers) as ex:
        B, WIN = 2000, max(4, workers * 2)
        batches = [rows[i:i + B] for i in range(0, len(rows), B)]
        row_index = 0
        for w in range(0, len(batches), WIN):
            group = batches[w:w + WIN]
            recs = [[read(*r[3:]) for r in b] for b in group]
            toks = list(ex.map(count_tokens, [[s["text"] for s in rb] for rb in recs]))
            for rb, tb in zip(recs, toks):
                for s, t in zip(rb, tb):
                    fm.write((json.dumps({"text": s["text"]}, ensure_ascii=False) + "\n").encode("utf-8"))
                    meta = {k: v for k, v in s.items() if k != "text"}
                    meta.update(row_index=row_index, file=MAIN, gemma_tokens=t)
                    fp.write((json.dumps(meta, ensure_ascii=False) + "\n").encode("utf-8"))
                    c.execute("UPDATE sections SET tokens=?, final_tier='exported', final_reason=? WHERE section_id=?",
                              (t, f"row:{row_index}", s["section_id"]))
                    pd = per_doc[s["document_sha256"]]
                    pd.update(rows=1, chars=s["chars"], tokens=t, incomplete=0 if s["complete"] else 1)
                    tot.update(rows=1, chars=s["chars"], tokens=t, paragraphs=s["paragraphs"],
                               incomplete_rows=0 if s["complete"] else 1, multi_page_rows=int(len(s["page_ids"]) > 1),
                               incomplete_tokens=0 if s["complete"] else t)
                    lang_tok[s.get("language_info") or "unknown"] += t
                    tot["max_tokens"] = max(tot["max_tokens"], t)
                    row_index += 1
            c.commit()
            log(f"tokenized {min(w + WIN, len(batches))}/{len(batches)} batches; rows {row_index}")
    for f in fhs.values():
        f.close()
    os.replace(tmp_main, OUT / MAIN)
    os.replace(tmp_prov, OUT / "section_provenance.jsonl")
    log("JSONL export written; writing pdf manifest and coverage")
    # pdf manifest
    with open(OUT / "pdf_manifest.jsonl", "w", encoding="utf-8") as f:
        for d, pdf, man in docs:
            m = json.loads(man)
            m.update(rows=per_doc[d]["rows"], chars=per_doc[d]["chars"], gemma_tokens=per_doc[d]["tokens"])
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    # coverage
    kinds = collections.Counter(dict(c.execute("SELECT kind, COUNT(*) FROM pagemap GROUP BY kind")))
    target = {k: v for k, v in kinds.items() if not k.startswith("absent")}
    absent = {k: v for k, v in kinds.items() if k.startswith("absent")}
    model_pages = collections.Counter()
    identities = collections.Counter()
    for _, _, man in docs:
        for k, v in json.loads(man)["model_identity_pages"].items():
            identities[k] += v
    contributing = c.execute("SELECT COUNT(*) FROM pagemap WHERE section_ids != '[]'").fetchone()[0]
    coverage = {
        "version": VERSION, "scope": "active phase only; frozen 1,000,092-page milestone excluded by job identity",
        "target_pages": counts["target_pages"], "target_pages_accounted": sum(target.values()),
        "target_reconciles": sum(target.values()) == counts["target_pages"],
        "pages_with_correction_output": counts["pages_with_correction_output"],
        "target_dispositions": dict(sorted(target.items())), "unique_contributing_pages": contributing,
        "outside_target_gap_pages": dict(sorted(absent.items())),
        "outside_target_note": ("Pages inside active PDFs that never reached correction: OCR could not recover them "
                                "(listed as unresolved_pages in the OCR recovery_result.json) or they are in no phase's "
                                "inventory. They are not part of the 1,111,252 target and are never bridged."),
        "model_identity_pages": dict(identities),
        "frozen_pages_in_active_documents_excluded": sum(json.loads(m)["frozen_pages_excluded"] for _, _, m in docs),
        "documents": len(docs), "documents_with_rows": sum(1 for d in per_doc if per_doc[d]["rows"]),
    }
    del model_pages
    (OUT / "coverage_report.json").write_text(json.dumps(coverage, indent=1, ensure_ascii=False))
    # integrity
    errs, n = 0, 0
    with open(OUT / MAIN, "rb") as f:
        for line in f:
            n += 1
            try:
                o = json.loads(line)
                errs += int(list(o) != ["text"] or not o["text"])
            except ValueError:
                errs += 1
    agg = json.loads(c.execute("SELECT value FROM meta WHERE key='assembly_stats'").fetchone()[0])
    stats = {
        "version": VERSION, "dataset": MAIN, "status": "RAW ASSEMBLED - NOT TRAINING-READY (no filtering, repair or review)",
        "api_requests": 0, "rows": tot["rows"], "rows_verified_in_file": n, "jsonl_integrity_errors": errs,
        "characters": tot["chars"], "paragraphs": tot["paragraphs"], "gemma_tokens": tot["tokens"],
        "avg_tokens_per_row": round(tot["tokens"] / max(1, tot["rows"]), 1), "max_tokens_row": tot["max_tokens"],
        "complete_rows": tot["rows"] - tot["incomplete_rows"], "incomplete_rows": tot["incomplete_rows"],
        "incomplete_rows_tokens": tot["incomplete_tokens"], "multi_page_rows": tot["multi_page_rows"],
        "tokens_by_detected_language_informational": dict(lang_tok.most_common()),
        "structural_changes": agg, "dataset_bytes": (OUT / MAIN).stat().st_size,
        "tokenizer": {"name": "google/gemma-4-12B", "revision": TOKENIZER.name},
        "text_policy": {"source": "original result.json corrected.pages[].blocks[].text",
                        "quality_recovery_text_used": False, "raw_ocr_substitution": False,
                        "unicode_normalization": False, "apostrophe_normalization": False,
                        "formula_markup_added": False, "language_filter": False, "quality_filter": False,
                        "deduplication": False},
        "coverage": coverage,
    }
    (OUT / "dataset_statistics.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    files = [MAIN, "section_provenance.jsonl", "pdf_manifest.jsonl", "coverage_report.json", "dataset_statistics.json"]
    with open(OUT / "SHA256SUMS", "w") as f:
        for fn in files:
            f.write(f"{sha_file(OUT / fn)}  {fn}\n")
    log(json.dumps({"rows": tot["rows"], "chars": tot["chars"], "gemma_tokens": tot["tokens"],
                    "integrity_errors": errs, "target_reconciles": coverage["target_reconciles"]}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.assemble:
        assemble(a.workers)
    if a.finalize:
        finalize(a.workers)


if __name__ == "__main__":
    main()
