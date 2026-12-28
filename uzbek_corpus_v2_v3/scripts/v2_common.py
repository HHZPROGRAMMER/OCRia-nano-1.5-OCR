"""Shared paths, checkpoint schema, per-row routing and status telemetry for the V2 improvement pipeline."""
import hashlib, json, re, shutil, sqlite3, time, unicodedata
from collections import Counter
from pathlib import Path

W = Path("/home/intern/Uzbek_Corpus_V2_Improvement")
V1 = Path("/home/intern/Uzbek_Corpus_Quality_Recovery/final_dataset/active_phase_raw_assembly_ASM-RAW-v1")
V1_MAIN = "uzbek_corpus_active_phase_raw_assembled.jsonl"
QR_DB = Path("/home/intern/Uzbek_Corpus_Quality_Recovery/checkpoints/recovery.sqlite")
CK = W / "checkpoints" / "v2.sqlite"
STAGE = W / "staging"
OUT = W / "final_dataset" / "v2"
TOKENIZER = Path("/home/intern/.cache/huggingface/hub/models--google--gemma-4-12B/snapshots/"
                 "1a2c7729392586f5ecddae8807ee2ef741eabb9a")
VERSION = "V2-IMPROVE-v1"
LONG_ROW_TOKENS = 32768
ROUTE_RANK = ["CLEAN", "MINOR", "UNCERTAIN", "MAJOR", "CRITICAL"]
STATES = ["pending_audit", "clean", "python_repair", "model_pending", "model_running", "validation_pending",
          "accepted", "rejected", "quarantined", "exported"]

_counts = Counter()


def connect(readonly=False):
    if readonly:
        return sqlite3.connect(f"file:{CK}?mode=ro", uri=True, timeout=10)
    c = sqlite3.connect(CK, timeout=60)
    c.execute("PRAGMA journal_mode=WAL")
    c.executescript("""
    CREATE TABLE IF NOT EXISTS rows(row_index INTEGER PRIMARY KEY, section_id TEXT, doc_sha TEXT, pdf TEXT,
        page_start INTEGER, page_end INTEGER, n_pages INTEGER, v1_sha TEXT, v1_chars INTEGER, v1_tokens INTEGER,
        lang TEXT, route TEXT, state TEXT, disposition TEXT, reason TEXT, n_changes INTEGER, n_removed INTEGER,
        n_major INTEGER, n_uncertain INTEGER, long_row INTEGER, v2_sha TEXT, v2_chars INTEGER, v2_tokens INTEGER,
        stage_file TEXT, stage_off INTEGER, stage_len INTEGER, updated REAL);
    CREATE INDEX IF NOT EXISTS rows_route ON rows(route);
    CREATE INDEX IF NOT EXISTS rows_state ON rows(state);
    CREATE INDEX IF NOT EXISTS rows_updated ON rows(updated);
    CREATE TABLE IF NOT EXISTS fragments(frag_id TEXT PRIMARY KEY, row_index INTEGER, para INTEGER, page INTEGER,
        code TEXT, severity TEXT, route TEXT, state TEXT, chars INTEGER, text_sha TEXT);
    CREATE INDEX IF NOT EXISTS frag_row ON fragments(row_index);
    CREATE INDEX IF NOT EXISTS frag_code ON fragments(code, state);
    CREATE TABLE IF NOT EXISTS model_tasks(task_id TEXT PRIMARY KEY, row_index INTEGER, frag_ids TEXT, kind TEXT,
        doc_sha TEXT, pdf TEXT, page INTEGER, para INTEGER, input_sha TEXT, state TEXT, attempts INTEGER DEFAULT 0,
        pilot INTEGER DEFAULT 0, prompt_tokens INTEGER, completion_tokens INTEGER, reasoning_tokens INTEGER,
        latency REAL, thinking TEXT, verdict TEXT, detail TEXT, created REAL, updated REAL);
    CREATE INDEX IF NOT EXISTS task_state ON model_tasks(state);
    CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY AUTOINCREMENT, target TEXT, row_index INTEGER,
        decision TEXT, note TEXT, ts REAL);
    CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
    """)
    return c


def sha(s):
    return hashlib.sha256(s.encode("utf-8", "surrogatepass")).hexdigest()


def letters(s):
    return sum(ch.isalpha() for ch in s)


def digits(s):
    return re.findall(r"\d", s)


# ----------------------------------------------------------------------------- per-row audit/repair/routing
def audit_row(R, item):
    text, prov = item["text"], item["prov"]
    lang = prov.get("language_info") or ""
    paras = text.split("\n\n")
    r = R.repair_row(text, lang, prov.get("page_end"))
    findings = Counter()
    frags, removed = [], list(r["removed"])
    kept = dict(r["kept_text"])
    # deterministic-repair validation: digits of every kept paragraph must be unchanged, NFC, no new U+FFFD
    orig_kept = "\n\n".join(paras[i] for i in kept)
    repaired = "\n\n".join(kept[i] for i in kept)
    reverted = None
    if digits(R.decode_pua_for_compare(orig_kept)) != digits(repaired):
        reverted = "DIGIT_SEQUENCE_CHANGED"
    elif repaired.count("\ufffd") > orig_kept.count("\ufffd"):
        reverted = "NEW_REPLACEMENT_CHAR"
    elif unicodedata.normalize("NFC", repaired) != repaired:
        reverted = "NOT_NFC_AFTER_REPAIR"
    changes = r["changes"]
    if reverted:  # fall back to V1 paragraphs (still drop verified structural removals)
        kept = {i: paras[i] for i in kept}
        changes = []
        findings[f"REPAIR_REVERTED:{reverted}"] += 1
    for ch in changes:
        findings[f"fix:{ch['rule']}"] += ch["n"]
    for x in removed:
        findings[f"removed:{x['reason']}"] += 1
    # paragraph findings -> fragments; critical and foreign become removal candidates
    drop = {}
    for f in r["fragments"]:
        findings[f["code"]] += 1
        if f["severity"] in ("critical", "foreign"):
            drop[f["para"]] = (f["code"], f["severity"])
        else:
            frags.append({"para": f["para"], "page": None, "code": f["code"], "severity": f["severity"],
                          "chars": f["chars"], "text_sha": sha(kept.get(f["para"], ""))})
    # page-level semantic findings reused from hash-matched QR audit (source evidence: pdf text layer)
    for pg, (graded, ref) in (item.get("page_findings") or {}).items():
        for code, grade in graded:
            findings[f"page:{code}:{grade}"] += 1
            if grade == "info":
                continue
            sev = "major" if grade == "major" and (ref or "").startswith("pdf_text_layer") else "uncertain"
            frags.append({"para": None, "page": int(pg), "code": code, "severity": sev, "chars": 0, "text_sha": None,
                          "reference": ref})
    long_row = int((prov.get("gemma_tokens") or 0) > LONG_ROW_TOKENS)
    heads = R.heading_candidates("\n\n".join(kept.values())) if long_row else []
    if long_row:
        findings["LONG_ROW"] += 1
    if prov.get("complete") is False:
        findings["INCOMPLETE_SECTION"] += 1
    total = sum(len(v) for v in kept.values()) or 1
    drop_chars = sum(len(kept[i]) for i in drop if i in kept)
    remain = "\n\n".join(v for i, v in kept.items() if i not in drop)
    disposition, state, reason = "unchanged", None, None
    if lang.startswith("foreign_"):
        disposition, state, reason = "excluded_foreign", "rejected", f"row_language:{lang}"
    elif drop and (drop_chars > 0.5 * total or letters(remain) < 200):
        foreign_share = sum(len(kept[i]) for i, (c, s) in drop.items() if s == "foreign" and i in kept)
        if foreign_share > 0.5 * total:
            disposition, state, reason = "excluded_foreign", "rejected", "mostly_foreign_paragraphs"
        else:
            disposition, state, reason = "quarantined", "quarantined", "irrecoverable_fragments_dominate:" + \
                ",".join(sorted({c for c, s in drop.values()}))
    if state is None:
        for i, (code, sev) in drop.items():
            if i in kept:
                removed.append({"para": i, "reason": code, "text": kept[i],
                                "route": "CRITICAL" if sev == "critical" else "LANGUAGE"})
        final = remain
        if letters(final) < 50:
            findings["LOW_TEXT_VALUE"] += 1
            frags.append({"para": None, "page": None, "code": "LOW_TEXT_VALUE", "severity": "uncertain", "chars": len(final),
                          "text_sha": sha(final)})
    else:
        final = None
    sev = {f["severity"] for f in frags}
    if state in ("quarantined",) or any(x["route"] == "CRITICAL" for x in removed):
        route = "CRITICAL"
    elif "major" in sev:
        route = "MAJOR"
    elif "uncertain" in sev:
        route = "UNCERTAIN"
    elif changes or removed:
        route = "MINOR"
    else:
        route = "CLEAN"
    if state is None:
        if final == text:
            state = "clean" if route == "CLEAN" else ("model_pending" if route == "MAJOR" else "accepted")
            disposition = "unchanged"
        else:
            state = "model_pending" if route == "MAJOR" else "accepted"
            disposition = "modified"
    return {"row_index": item["row_index"], "prov": prov, "v1_sha": sha(text), "v1_chars": len(text), "lang": lang,
            "route": route, "state": state, "disposition": disposition, "reason": reason,
            "changes": changes[:60], "change_counts": dict(Counter(ch["rule"] for ch in changes)),
            "removed": removed, "fragments": frags, "findings": dict(findings), "long_row": long_row,
            "heading_candidates": heads[:400], "v2_text": final if (final is not None and final != text) else None,
            "v2_sha": sha(final) if final is not None else None, "v2_chars": len(final) if final is not None else 0}


def save_audit(c, stage, r):
    global _counts
    if "error" in r:
        c.execute("INSERT OR REPLACE INTO rows(row_index, route, state, reason, updated) VALUES (?,?,?,?,?)",
                  (r["row_index"], "UNCERTAIN", "pending_audit", "AUDIT_ERROR:" + r["error"][:200], time.time()))
        return
    p = r["prov"]
    off = ln = None
    fn = None
    if r["route"] != "CLEAN" or r["v2_text"] is not None:
        data = (json.dumps({k: v for k, v in r.items() if k != "prov"} | {"section_id": p["section_id"],
                "document_sha256": p["document_sha256"], "pdf_path": p["pdf_path"], "page_ids": p["page_ids"]},
                ensure_ascii=False) + "\n").encode("utf-8", "surrogatepass")
        off = stage.tell()
        stage.write(data)
        ln, fn = len(data), Path(stage.name).name
    n_major = sum(1 for f in r["fragments"] if f["severity"] == "major")
    n_unc = sum(1 for f in r["fragments"] if f["severity"] == "uncertain")
    c.execute("INSERT OR REPLACE INTO rows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
              (r["row_index"], p["section_id"], p["document_sha256"], p["pdf_path"], p["page_start"], p["page_end"],
               len(p["page_ids"]), r["v1_sha"], r["v1_chars"], p.get("gemma_tokens"), r["lang"], r["route"], r["state"],
               r["disposition"], r["reason"], sum(r["change_counts"].values()), len(r["removed"]), n_major, n_unc,
               r["long_row"], r["v2_sha"], r["v2_chars"], None, fn, off, ln, time.time()))
    for k, f in enumerate(r["fragments"]):
        fid = sha(f"{r['row_index']}:{f['para']}:{f['page']}:{f['code']}:{k}")[:20]
        c.execute("INSERT OR REPLACE INTO fragments VALUES (?,?,?,?,?,?,?,?,?,?)",
                  (fid, r["row_index"], f["para"], f["page"], f["code"], f["severity"],
                   {"major": "MAJOR", "uncertain": "UNCERTAIN"}.get(f["severity"], "INFO"),
                   "pending" if f["severity"] == "major" else "preserved", f["chars"], f["text_sha"]))
    for k, x in enumerate(r["removed"]):
        fid = sha(f"{r['row_index']}:{x['para']}:removed:{x['reason']}:{k}")[:20]
        c.execute("INSERT OR REPLACE INTO fragments VALUES (?,?,?,?,?,?,?,?,?,?)",
                  (fid, r["row_index"], x["para"], None, x["reason"], "removed", x["route"], "removed", len(x["text"]),
                   sha(x["text"])))
    for k, v in r["findings"].items():
        _counts[k] += v


def disk():
    return {"nvme_free_gb": round(shutil.disk_usage("/home").free / 1e9, 1),
            "external_ssd_free_gb": round(shutil.disk_usage("/mnt/external_ssd").free / 1e9, 1)}


def write_status(c, phase, t0, n_new):
    el = max(1e-6, time.time() - t0)
    routes = dict(c.execute("SELECT route, COUNT(*) FROM rows GROUP BY route"))
    states = dict(c.execute("SELECT state, COUNT(*) FROM rows GROUP BY state"))
    done = sum(routes.values())
    prev = json.loads((c.execute("SELECT value FROM meta WHERE key='finding_counts'").fetchone() or ["{}"])[0])
    merged = Counter(prev)
    merged.update(_counts)
    _counts.clear()
    c.execute("INSERT OR REPLACE INTO meta VALUES ('finding_counts', ?)", (json.dumps(merged),))
    s = {"phase": phase, "audited_rows": done, "total_rows": 422771, "routes": routes, "states": states,
         "rows_per_sec": round(n_new / el, 1), "elapsed_sec": round(el),
         "eta_sec": round((422771 - done) / (n_new / el)) if n_new else None, "updated": time.time(),
         "api_requests": 0, **disk()}
    c.execute("INSERT OR REPLACE INTO meta VALUES ('status', ?)", (json.dumps(s),))
    c.commit()
    print(f"[v2 {time.strftime('%H:%M:%S')}] AUDIT | rows {done}/422771 ({s['rows_per_sec']}/s) | routes {routes} | "
          f"ETA {round((s['eta_sec'] or 0) / 60)} min | API requests 0", flush=True)
