#!/usr/bin/env python3
"""V2 stage 1-2: verify immutable V1, then streaming audit + deterministic repair + routing of every V1 row.

Resumable (row-level checkpoint), zero model requests. V1 is only read. Output: checkpoint rows/fragments,
staging records for every non-clean row (repaired text, change log, removed fragments, findings).
"""
import argparse, hashlib, json, os, re, sqlite3, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_common as C  # noqa: E402


def log(msg):
    print(f"[v2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- V1 verification
def verify_v1():
    log("verifying V1 checksums and statistics (read-only)")
    sums = {}
    for line in open(C.V1 / "SHA256SUMS"):
        h, fn = line.split()
        sums[fn] = h
    res = {}
    for fn, h in sums.items():
        d = hashlib.sha256()
        with open(C.V1 / fn, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                d.update(b)
        res[fn] = d.hexdigest() == h
    st = json.loads((C.V1 / "dataset_statistics.json").read_text())
    cov = json.loads((C.V1 / "coverage_report.json").read_text())
    expected = {"rows": 422771, "gemma_tokens": 746205584, "characters": 1867342547,
                "unique_contributing_pages": 1067975, "documents_with_rows": 7678}
    actual = {"rows": st["rows"], "gemma_tokens": st["gemma_tokens"], "characters": st["characters"],
              "unique_contributing_pages": cov["unique_contributing_pages"], "documents_with_rows": cov["documents_with_rows"]}
    out = {"checksums_ok": all(res.values()), "files": res, "expected": expected, "actual": actual,
           "statistics_match": expected == actual, "v1_main_sha256": sums[C.V1_MAIN], "verified_at": time.time()}
    (C.W / "audit" / "v1_verification.json").write_text(json.dumps(out, indent=1))
    log(f"V1 verification: checksums {out['checksums_ok']} statistics {out['statistics_match']} {actual}")
    if not (out["checksums_ok"] and out["statistics_match"]):
        raise SystemExit("V1 verification failed; refusing to continue")
    return out


# ----------------------------------------------------------------------------- reuse QR page findings
SEMANTIC = {"CONTENT_OMISSION", "UNSUPPORTED_ADDITION", "SCRIPT_CHANGED", "NUMBER_MISMATCH", "REPETITION_LOOP",
            "REPEATED_PARAGRAPH", "LABEL_LEAK", "RESIDUAL_CORRUPTION", "EMPTY_OUTPUT"}


def grade(code, x, page):
    """Evidence strength of one QR page detection -> major | uncertain | info."""
    n = int(x.get("count") or 0)
    if code in ("CONTENT_OMISSION", "SCRIPT_CHANGED", "EMPTY_OUTPUT", "RESIDUAL_CORRUPTION"):
        return "major"
    if code == "UNSUPPORTED_ADDITION":
        return "major" if n >= 3 else "uncertain"
    if code == "NUMBER_MISMATCH":
        m = re.search(r"missing \[([^\]]*)\]", x.get("sample") or "")
        miss = re.findall(r"'([^']+)'", m.group(1)) if m else []
        real = [v for v in miss if not (v.isdigit() and abs(int(v) - page) <= 40) and not re.fullmatch(r"(?:1[89]|20)\d\d", v)]
        return "major" if len(real) >= 3 else "uncertain"
    if code == "REPETITION_LOOP":
        return "info"  # superseded by the LOOP-v2 paragraph check run on every row
    return "uncertain"  # REPEATED_PARAGRAPH, LABEL_LEAK (paragraph-level checks also run)


def load_page_findings():
    """QR detections were computed on the same original ZehnMind page outputs; reused only where the
    job output hash recorded by QR equals the hash recorded by V1 (pdf_manifest)."""
    v1_sha = {}
    for line in open(C.V1 / "pdf_manifest.jsonl", encoding="utf-8"):
        for j in json.loads(line)["jobs"]:
            v1_sha[j["job_id"]] = j.get("output_sha256")
    q = sqlite3.connect(f"file:{C.QR_DB}?mode=ro", uri=True, timeout=60)
    qr_sha = dict(q.execute("SELECT job_id, out_sha FROM jobs"))
    match = {j for j, h in v1_sha.items() if h and qr_sha.get(j) == h}
    pf, stats, need = {}, Counter(), []
    for d, pg, job, found, ref, sh, off, ln in q.execute(
            "SELECT doc_sha, page, job_id, found, reference, shard, offset, length FROM pages WHERE scope='active'"):
        if job not in match:
            stats["page_findings_not_reused_hash_mismatch"] += 1
            continue
        codes = set(json.loads(found or "[]")) & SEMANTIC
        stats["page_findings_reused"] += 1
        if codes:
            need.append((sh, off, ln, d, pg, codes, ref))
    # evidence strength from the stored QR records (counts and samples), read in file order
    need.sort()
    fh = {}
    for sh, off, ln, d, pg, codes, ref in need:
        f = fh.get(sh) or fh.setdefault(sh, open(C.QR_DB.parent.parent / "repaired_outputs" / sh, "rb"))
        f.seek(off)
        found = {x["code"]: x for x in json.loads(f.read(ln)).get("found", [])}
        graded = []
        for code in sorted(codes):
            x = found.get(code, {})
            sev = grade(code, x, pg)
            graded.append((code, sev))
            stats[f"page:{code}:{ref}:{sev}"] += 1
        pf[(d, pg)] = (graded, ref)
    for f in fh.values():
        f.close()
    stats["jobs_hash_matched"] = len(match)
    stats["jobs_in_v1"] = len(v1_sha)
    return pf, stats


# ----------------------------------------------------------------------------- worker
def _init():
    import v2_rules  # noqa: F401  (warm lexicon in each worker)
    from uzbek_corpus.pipeline import quality_recovery as qr
    qr.lexicon()


def process_chunk(chunk):
    import v2_rules as R
    out = []
    for item in chunk:
        try:
            out.append(C.audit_row(R, item))
        except Exception as err:
            out.append({"row_index": item["row_index"], "error": f"{type(err).__name__}: {err}"})
    return out


def audit(workers):
    c = C.connect()
    if not c.execute("SELECT value FROM meta WHERE key='v1_verification'").fetchone():
        v = verify_v1()
        c.execute("INSERT OR REPLACE INTO meta VALUES ('v1_verification', ?)", (json.dumps(v),))
        c.commit()
    log("loading reusable page findings (hash-matched)")
    pf, pstats = load_page_findings()
    c.execute("INSERT OR REPLACE INTO meta VALUES ('page_findings', ?)", (json.dumps(pstats),))
    c.commit()
    log(f"page findings: {dict(pstats)}")
    done = {r for (r,) in c.execute("SELECT row_index FROM rows")}
    log(f"rows already audited: {len(done)}")
    t0 = time.time()
    stage = open(C.STAGE / f"audit-{int(t0)}.jsonl", "ab")
    n_new = 0

    def chunks():
        buf = []
        with open(C.V1 / C.V1_MAIN, "rb") as fm, open(C.V1 / "section_provenance.jsonl", "rb") as fp:
            for i, (a, b) in enumerate(zip(fm, fp)):
                if i in done:
                    continue
                prov = json.loads(b)
                assert prov["row_index"] == i
                pages = prov["page_ids"]
                buf.append({"row_index": i, "text": json.loads(a)["text"], "v1_bytes_sha": hashlib.sha256(a).hexdigest(),
                            "prov": {k: prov.get(k) for k in ("section_id", "document_sha256", "pdf_path", "page_start",
                                                               "page_end", "page_ids", "language_info", "complete",
                                                               "incomplete_reasons", "gemma_tokens", "chars", "heading")},
                            "page_findings": {str(p): pf[(prov["document_sha256"], p)] for p in pages
                                              if (prov["document_sha256"], p) in pf}})
                if len(buf) >= 300:
                    yield buf
                    buf = []
        if buf:
            yield buf

    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for k, res in enumerate(ex.map(process_chunk, chunks()), 1):
            for r in res:
                C.save_audit(c, stage, r)
            n_new += len(res)
            if k % 10 == 0:
                stage.flush()
                c.commit()
                C.write_status(c, "audit", t0, n_new)
    stage.close()
    c.commit()
    C.write_status(c, "audit_done", t0, n_new)
    log("audit done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.verify_only:
        verify_v1()
    else:
        audit(a.workers)


if __name__ == "__main__":
    main()
