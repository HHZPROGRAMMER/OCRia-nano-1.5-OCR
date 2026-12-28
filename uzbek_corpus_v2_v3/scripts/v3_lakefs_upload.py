#!/usr/bin/env python3
"""Resumable, verified lakeFS publication of V3 (existing branch only; never overwrites, never deletes).

Stages (checkpoint: checkpoints/lakefs_upload.sqlite):
  hash     SHA-256 + MD5 of every active-phase PDF (identity check against document_sha256)
  reused   verify PDFs already stored by the first milestone: lakeFS checksum == local MD5 and size equal
           (streamed SHA-256 through lakeFS when the stored checksum is not a plain MD5)
  upload   upload_plan.json files + new PDFs with If-None-Match:* (an existing object is verified, never replaced)
  verify   stat every uploaded object: size + MD5 checksum, or streamed SHA-256 when the checksum is a multipart ETag
  final    branch diff must contain only additions under the new prefix; previous milestone listing unchanged
  commit   only with --commit, after every check passed
Credentials come from ~/.lakectl.yaml and are never printed. Presigned URLs are disabled (internal minio hostname)."""
import argparse, hashlib, json, os, sqlite3, sys, threading, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests
import yaml

W = Path(__file__).resolve().parent.parent
CK = W / "checkpoints" / "lakefs_upload.sqlite"
PLAN = W / "lakefs_package" / "upload_plan.json"
REPO, BRANCH = "llm", "hasan-uzbek-corpus-v5"
PREFIX = "cpt/active_phase_2026_12_28"
PREV_PREFIX = "cpt/v5_2026_12_24"
BASE_COMMIT = "a83c3b064926a174f52d7e4e69609df206353d727eddaffae648c9cec355acb9"
MSG = "Add active-phase Uzbek corpus V3 with verified original PDFs and source provenance"


def log(m):
    print(f"[lakefs {time.strftime('%H:%M:%S')}] {m}", flush=True)


cfg = yaml.safe_load(open(os.path.expanduser("~/.lakectl.yaml")))
API = cfg["server"]["endpoint_url"].rstrip("/") + "/api/v1"
AUTH = (cfg["credentials"]["access_key_id"], cfg["credentials"]["secret_access_key"])
_tl = threading.local()


def sess():
    if not hasattr(_tl, "s"):
        _tl.s = requests.Session()
        _tl.s.auth = AUTH
    return _tl.s


def q(p):
    return urllib.parse.quote(p, safe="")


def db():
    c = sqlite3.connect(CK, timeout=60, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT)")
    c.execute("CREATE TABLE IF NOT EXISTS pdf_hash(path TEXT PRIMARY KEY, sha256 TEXT, md5 TEXT, size INTEGER, ts REAL)")
    c.execute("CREATE TABLE IF NOT EXISTS objects(dest TEXT PRIMARY KEY, local TEXT, kind TEXT, size INTEGER, sha256 TEXT, md5 TEXT, "
              "state TEXT, attempts INTEGER DEFAULT 0, error TEXT, checksum TEXT, verify TEXT, ts REAL)")
    return c


def setmeta(c, k, v):
    c.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, json.dumps(v)))
    c.commit()


def stat(path, ref=BRANCH):
    r = sess().get(f"{API}/repositories/{REPO}/refs/{ref}/objects/stat", params={"path": path, "presign": "false"}, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


def stream_sha(path, ref=BRANCH):
    h = hashlib.sha256()
    with sess().get(f"{API}/repositories/{REPO}/refs/{ref}/objects", params={"path": path, "presign": "false"},
                    stream=True, timeout=(30, 600)) as r:
        r.raise_for_status()
        for b in r.iter_content(1 << 20):
            h.update(b)
    return h.hexdigest()


def hash_file(p):
    s, m, n = hashlib.sha256(), hashlib.md5(), 0
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            s.update(b)
            m.update(b)
            n += len(b)
    return s.hexdigest(), m.hexdigest(), n


def stage_hash(c, workers):
    setmeta(c, "stage", "hashing source PDFs")
    if not Path("/mnt/external_ssd/Uzbek_Pretraining_Corpus").is_dir():
        sys.exit("source volume not mounted")
    man = [json.loads(l) for l in open(W / "final_dataset" / "v2" / "pdf_manifest.jsonl", encoding="utf-8")]
    done = {r[0] for r in c.execute("SELECT path FROM pdf_hash")}
    todo = [m["pdf_path"] for m in man if m["pdf_path"] not in done]
    log(f"hash: {len(todo)} of {len(man)} PDFs to hash")
    with ThreadPoolExecutor(workers) as ex:
        for k, (p, r) in enumerate(zip(todo, ex.map(hash_file, todo))):
            c.execute("INSERT OR REPLACE INTO pdf_hash VALUES (?,?,?,?,?)", (p, *r, time.time()))
            if k % 200 == 0:
                c.commit()
                setmeta(c, "hash_progress", {"done": len(done) + k + 1, "total": len(man)})
    c.commit()
    bad = [m["pdf_path"] for m in man if c.execute("SELECT sha256 FROM pdf_hash WHERE path=?", (m["pdf_path"],)).fetchone()[0]
           != m["document_sha256"]]
    setmeta(c, "hash_progress", {"done": len(man), "total": len(man), "identity_mismatch": len(bad)})
    log(f"hash done; identity mismatches {len(bad)}")
    if bad:
        sys.exit("PDF identity mismatch: " + "; ".join(bad[:5]))


def stage_reused(c, prev_manifest):
    setmeta(c, "stage", "verifying reused milestone PDFs")
    prev = {d["document_sha256"]: d for d in map(json.loads, open(prev_manifest, encoding="utf-8"))}
    man = [json.loads(l) for l in open(W / "final_dataset" / "v2" / "pdf_manifest.jsonl", encoding="utf-8")]
    hashes = {r[0]: r[1:] for r in c.execute("SELECT path, sha256, md5, size FROM pdf_hash")}
    items = []
    for m in man:
        if m["document_sha256"] in prev:
            dest = f"{PREV_PREFIX}/{prev[m['document_sha256']]['package_relative_pdf_path']}"
            s, md5, size = hashes[m["pdf_path"]]
            c.execute("INSERT OR IGNORE INTO objects(dest, local, kind, size, sha256, md5, state, ts) VALUES (?,?,?,?,?,?,?,?)",
                      (dest, m["pdf_path"], "pdf_reused", size, s, md5, "pending_verify", time.time()))
            items.append(dest)
    c.commit()
    todo = [r for r in c.execute("SELECT dest, size, sha256, md5 FROM objects WHERE kind='pdf_reused' AND state!='verified'")]

    def one(r):
        dest, size, s, md5 = r
        st = stat(dest)
        if not st:
            return dest, "missing", None, None
        if st["size_bytes"] != size:
            return dest, "size_mismatch", st.get("checksum"), None
        if st.get("checksum") == md5:
            return dest, "verified", st["checksum"], "md5"
        return dest, ("verified" if stream_sha(dest) == s else "sha256_mismatch"), st.get("checksum"), "sha256_stream"
    with ThreadPoolExecutor(8) as ex:
        for k, f in enumerate(as_completed([ex.submit(one, r) for r in todo])):
            dest, state, ck, how = f.result()
            c.execute("UPDATE objects SET state=?, checksum=?, verify=?, ts=? WHERE dest=?", (state, ck, how, time.time(), dest))
            if k % 100 == 0:
                c.commit()
    c.commit()
    bad = c.execute("SELECT COUNT(*) FROM objects WHERE kind='pdf_reused' AND state!='verified'").fetchone()[0]
    log(f"reused PDFs: {len(items)}, not verified: {bad}")
    if bad:
        sys.exit("reused PDF verification failed")


def upload_one(dest_full, local):
    with open(local, "rb") as f:
        r = sess().post(f"{API}/repositories/{REPO}/branches/{BRANCH}/objects", params={"path": dest_full},
                        data=f, headers={"Content-Type": "application/octet-stream", "If-None-Match": "*"}, timeout=(30, 3600))
    return r


def stage_upload(c, workers):
    plan = json.load(open(PLAN))
    for x in plan["files"] + plan["pdfs"]:
        kind = "pdf_new" if x in plan["pdfs"] else x["kind"]
        c.execute("INSERT OR IGNORE INTO objects(dest, local, kind, size, sha256, md5, state, ts) VALUES (?,?,?,?,?,?,?,?)",
                  (f"{PREFIX}/{x['dest']}", x["local"], kind, x["size"], x["sha256"], x.get("md5"), "pending", time.time()))
    c.commit()
    setmeta(c, "stage", "uploading")
    todo = c.execute("SELECT dest, local, size, sha256, md5 FROM objects WHERE kind!='pdf_reused' AND state IN ('pending','failed') "
                     "AND attempts < 5 ORDER BY CASE kind WHEN 'package' THEN 0 WHEN 'metadata' THEN 1 ELSE 2 END, size").fetchall()
    total = c.execute("SELECT COALESCE(SUM(size),0) FROM objects WHERE kind!='pdf_reused'").fetchone()[0]
    lock = threading.Lock()
    prog = {"t0": time.time(), "bytes": 0}
    log(f"upload: {len(todo)} objects pending")

    def one(r):
        dest, local, size, s, md5 = r
        if not Path(local).exists():
            return dest, "failed", "local file missing", 0
        if md5 is None:
            s2, md5, n = hash_file(local)
            if s2 != s or n != size:
                return dest, "failed", "local file changed since plan", 0
        for att in range(5):
            try:
                rr = upload_one(dest, local)
                if rr.status_code in (200, 201):
                    return dest, "uploaded", None, size
                if rr.status_code == 412:              # already exists: verify, never overwrite
                    return dest, "exists", None, 0
                err = f"http {rr.status_code}: {rr.text[:200]}"
                if rr.status_code < 500 and rr.status_code != 429:
                    return dest, "failed", err, 0
            except requests.RequestException as e:
                err = f"{type(e).__name__}: {str(e)[:150]}"
            time.sleep(min(60, 5 * 2 ** att))
        return dest, "failed", err, 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, r) for r in todo]
        for f in as_completed(futs):
            dest, state, err, n = f.result()
            with lock:
                prog["bytes"] += n
                c.execute("UPDATE objects SET state=?, error=?, attempts=attempts+1, ts=? WHERE dest=?", (state, err, time.time(), dest))
                el = time.time() - prog["t0"]
                done = c.execute("SELECT COALESCE(SUM(size),0) FROM objects WHERE kind!='pdf_reused' AND state IN "
                                 "('uploaded','exists','verified')").fetchone()[0]
                spd = prog["bytes"] / el if el > 0 else 0
                setmeta(c, "upload_progress", {"bytes_done": done, "bytes_total": total, "speed_Bps": spd,
                                               "eta_s": int((total - done) / spd) if spd > 0 else None, "updated": time.time()})
    failed = c.execute("SELECT COUNT(*) FROM objects WHERE kind!='pdf_reused' AND state='failed'").fetchone()[0]
    log(f"upload pass done; failed {failed}")
    return failed


def stage_verify(c):
    setmeta(c, "stage", "verifying uploaded objects")
    todo = c.execute("SELECT dest, size, sha256, md5 FROM objects WHERE kind!='pdf_reused' AND state IN ('uploaded','exists')").fetchall()

    def one(r):
        dest, size, s, md5 = r
        st = stat(dest)
        if not st:
            return dest, "failed", None, None, "missing after upload"
        if st["size_bytes"] != size:
            return dest, "conflict", st.get("checksum"), None, f"size {st['size_bytes']} != {size}"
        if md5 and st.get("checksum") == md5:
            return dest, "verified", st["checksum"], "md5", None
        ok = stream_sha(dest) == s
        return dest, "verified" if ok else "conflict", st.get("checksum"), "sha256_stream", None if ok else "sha256 mismatch"
    with ThreadPoolExecutor(8) as ex:
        for k, f in enumerate(as_completed([ex.submit(one, r) for r in todo])):
            dest, state, ck, how, err = f.result()
            c.execute("UPDATE objects SET state=?, checksum=?, verify=?, error=?, ts=? WHERE dest=?", (state, ck, how, err, time.time(), dest))
            if k % 100 == 0:
                c.commit()
                setmeta(c, "verify_progress", {"done": k + 1, "total": len(todo)})
    c.commit()
    bad = c.execute("SELECT COUNT(*) FROM objects WHERE state NOT IN ('verified')").fetchone()[0]
    log(f"verify done; not verified {bad}")
    return bad


def stage_final(c):
    setmeta(c, "stage", "final checks")
    br = sess().get(f"{API}/repositories/{REPO}/branches/{BRANCH}", timeout=60).json()
    if br["commit_id"] != BASE_COMMIT:
        return [f"branch head moved: {br['commit_id']}"]
    problems, after, n = [], None, 0
    while True:
        p = {"amount": 1000}
        if after:
            p["after"] = after
        d = sess().get(f"{API}/repositories/{REPO}/branches/{BRANCH}/diff", params=p, timeout=120).json()
        for x in d["results"]:
            n += 1
            if x["type"] != "added" or not x["path"].startswith(PREFIX + "/"):
                problems.append(f"unexpected change {x['type']} {x['path']}")
        if not d["pagination"]["has_more"]:
            break
        after = d["pagination"]["next_offset"]
    expect = c.execute("SELECT COUNT(*) FROM objects WHERE kind!='pdf_reused'").fetchone()[0]
    if n != expect:
        problems.append(f"diff has {n} added objects, expected {expect}")
    setmeta(c, "final_check", {"diff_objects": n, "expected": expect, "problems": problems[:20]})
    log(f"final: diff {n} objects, expected {expect}, problems {len(problems)}")
    return problems


def stage_commit(c):
    setmeta(c, "stage", "committing")
    tot = json.loads(c.execute("SELECT value FROM meta WHERE key='totals'").fetchone()[0])
    meta = {"dataset": f"{PREFIX}/dataset/v3/uzbek_corpus_active_phase_v3.jsonl", "rows": "407108", "gemma_tokens": "722168481",
            "source_pdfs": str(tot["pdfs"]), "reused_pdfs": str(tot["reused_existing_object"]),
            "new_pdfs": str(tot["uploaded_new_object"]), "base_commit": BASE_COMMIT, "redistribution": "blocked_missing_clearance"}
    r = sess().post(f"{API}/repositories/{REPO}/branches/{BRANCH}/commits", json={"message": MSG, "metadata": meta}, timeout=600)
    r.raise_for_status()
    cid = r.json()["id"]
    setmeta(c, "commit", {"id": cid, "message": MSG, "ts": time.time()})
    setmeta(c, "stage", "completed")
    log(f"committed {cid}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["hash", "reused", "upload", "all"])
    ap.add_argument("--prev-manifest", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--commit", action="store_true")
    a = ap.parse_args()
    import fcntl
    lk = open(W / "checkpoints" / "lakefs_upload.lock", "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another uploader holds the lock")
    c = db()
    if a.stage == "hash":
        return stage_hash(c, a.workers)
    if a.stage == "reused":
        return stage_reused(c, a.prev_manifest)
    for rnd in range(3):
        if stage_upload(c, a.workers) == 0:
            break
    if stage_upload(c, a.workers) or stage_verify(c):
        setmeta(c, "stage", "blocked: failed or unverified objects")
        sys.exit("blocked")
    problems = stage_final(c)
    if problems:
        setmeta(c, "stage", "blocked: " + problems[0])
        sys.exit("final checks failed")
    if a.commit:
        stage_commit(c)
    else:
        setmeta(c, "stage", "verified - awaiting commit")


if __name__ == "__main__":
    main()
