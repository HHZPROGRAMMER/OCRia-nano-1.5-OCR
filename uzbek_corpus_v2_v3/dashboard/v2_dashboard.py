#!/usr/bin/env python3
"""Uzbek Corpus — V1 to V2 Quality Improvement: local read-only dashboard (manual reviews are the only writes,
kept in their own SQLite file). Telemetry comes from the V2 checkpoint; JSONL files are never scanned per refresh."""
import argparse, difflib, json, os, random, sqlite3, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v2_common as C  # noqa: E402

HTML = (Path(__file__).parent / "index.html").read_bytes
REVIEWS = C.W / "checkpoints" / "manual_reviews.sqlite"
_cache, _lock = {}, threading.Lock()
_series = []
_v1_offsets = None


def rconn():
    c = sqlite3.connect(REVIEWS, timeout=10)
    c.execute("CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY AUTOINCREMENT, row_index INTEGER, target TEXT,"
              " decision TEXT, note TEXT, ts REAL)")
    return c


def cached(key, ttl, fn):
    with _lock:
        v = _cache.get(key)
        if v and time.time() - v[0] < ttl:
            return v[1]
    res = fn()
    with _lock:
        _cache[key] = (time.time(), res)
    return res


def q(sql, *a):
    c = C.connect(readonly=True)
    try:
        return c.execute(sql, a).fetchall()
    finally:
        c.close()


def meta(key, default=None):
    r = q("SELECT value FROM meta WHERE key=?", key)
    return json.loads(r[0][0]) if r else default


def stats():
    if not C.CK.exists():
        return {"available": False}
    st = meta("status", {})
    routes = dict(q("SELECT route, COUNT(*) FROM rows GROUP BY route"))
    states = dict(q("SELECT state, COUNT(*) FROM rows GROUP BY state"))
    disp = dict(q("SELECT disposition, COUNT(*) FROM rows GROUP BY disposition"))
    agg = q("SELECT COUNT(*), SUM(n_pages), SUM(v1_chars), SUM(v2_chars), SUM(n_changes>0), SUM(n_removed>0), "
            "SUM(long_row) FROM rows")[0]
    frag = dict(q("SELECT severity || ':' || state, COUNT(*) FROM fragments GROUP BY severity, state"))
    tasks = dict(q("SELECT state, COUNT(*) FROM model_tasks GROUP BY state"))
    tok = q("SELECT COUNT(*), SUM(prompt_tokens), SUM(completion_tokens), SUM(reasoning_tokens), AVG(latency) "
            "FROM model_tasks WHERE prompt_tokens IS NOT NULL")[0]
    verdict = dict(q("SELECT verdict, COUNT(*) FROM model_tasks WHERE verdict IS NOT NULL GROUP BY verdict"))
    model = meta("model_capabilities", {})
    exp = meta("export", {})
    now = time.time()
    point = {"t": now, "rows": agg[0] or 0, "pages": agg[1] or 0, "tasks_done": sum(v for k, v in tasks.items() if k in ("accepted", "rejected", "failed"))}
    if not _series or now - _series[-1]["t"] >= 4:
        _series.append(point)
        del _series[:-720]
    rate = {}
    if len(_series) >= 2:
        a, b = _series[max(0, len(_series) - 13)], _series[-1]
        dt = b["t"] - a["t"] or 1
        rate = {"rows_per_sec": (b["rows"] - a["rows"]) / dt, "pages_per_sec": (b["pages"] - a["pages"]) / dt}
    if len(_series) >= 2:
        rate["tasks_per_sec"] = (b["tasks_done"] - a["tasks_done"]) / dt
    try:
        from uzbek_corpus.inference_concurrency import inference_snapshot
        slots = inference_snapshot()
    except Exception as err:
        slots = {"error": type(err).__name__}
    queued = tasks.get("queued", 0) + tasks.get("running", 0)
    audit_left = 422771 - (agg[0] or 0)
    eta = {"audit_s": audit_left / rate["rows_per_sec"] if rate.get("rows_per_sec") else (0 if not audit_left else None),
           "model_s": queued / rate["tasks_per_sec"] if rate.get("tasks_per_sec") else None,
           "model_note": "see ZehnMind Recovery tab" if queued else ""}
    v1 = meta("v1_verification", {})
    fixed_rows_minor = routes.get("MINOR", 0)
    return {"available": True, "status": st, "routes": routes, "states": states, "dispositions": disp,
            "audited_rows": agg[0], "pages_in_audited_rows": agg[1], "v1_chars_audited": agg[2], "v2_chars": agg[3],
            "rows_python_changed": agg[4], "rows_with_removals": agg[5], "long_rows": agg[6], "fragments": frag,
            "model_tasks": tasks, "model_requests": tok[0], "prompt_tokens": tok[1], "completion_tokens": tok[2],
            "reasoning_tokens": tok[3], "avg_latency": tok[4], "verdicts": verdict, "model": model,
            "finding_counts": meta("finding_counts", {}), "page_findings": meta("page_findings", {}),
            "rates": rate, "v1": v1, "export": exp, "disk": C.disk(), "rows_minor": fixed_rows_minor,
            "queue": meta("queue", {}), "pilot": meta("pilot", {}), "long_rows_info": meta("long_rows", {}),
            "slots": slots, "eta": eta, "tasks_remaining": queued,
            "removed_fragments": sum(v for k, v in frag.items() if k.endswith(":removed")),
            "removed_sections": sum(v for k, v in states.items() if k in ("rejected", "quarantined")),
            "training_ready": False, "approval": "automatic pipeline; residual errors measured; manual review optional", "updated": now}


def v1_text(i):
    global _v1_offsets
    if _v1_offsets is None:
        cache = C.W / "dashboard" / "v1_offsets.json"
        if cache.exists():
            _v1_offsets = json.loads(cache.read_text())
        else:
            offs, pos = [], 0
            with open(C.V1 / C.V1_MAIN, "rb") as f:
                for line in f:
                    offs.append(pos)
                    pos += len(line)
            cache.write_text(json.dumps(offs))
            _v1_offsets = offs
    with open(C.V1 / C.V1_MAIN, "rb") as f:
        f.seek(_v1_offsets[i])
        return json.loads(f.readline())["text"]


def staged(fn, off, ln):
    with open(C.STAGE / fn, "rb") as f:
        f.seek(off)
        return json.loads(f.read(ln))


def para_diff(a, b, limit=40):
    pa, pb = a.split("\n\n"), b.split("\n\n")
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, pa, pb, autojunk=False).get_opcodes():
        if op != "equal":
            out.append({"op": op, "v1": "\n\n".join(pa[i1:i2])[:3000], "v2": "\n\n".join(pb[j1:j2])[:3000], "para": i1})
            if len(out) >= limit:
                break
    return out


def row_view(i):
    r = q("SELECT row_index, section_id, doc_sha, pdf, page_start, page_end, route, state, disposition, reason, "
          "n_changes, n_removed, n_major, n_uncertain, stage_file, stage_off, stage_len, v1_tokens, v2_tokens FROM rows "
          "WHERE row_index=?", i)
    if not r:
        return {"error": "not found"}
    keys = ["row_index", "section_id", "doc_sha", "pdf", "page_start", "page_end", "route", "state", "disposition",
            "reason", "n_changes", "n_removed", "n_major", "n_uncertain", "stage_file", "stage_off", "stage_len",
            "v1_tokens", "v2_tokens"]
    d = dict(zip(keys, r[0]))
    v1 = v1_text(i)
    rec = staged(d["stage_file"], d["stage_off"], d["stage_len"]) if d["stage_file"] else {}
    py = rec.get("v2_text") or (v1 if d["disposition"] in ("unchanged", "modified") else "")
    tasks = q("SELECT task_id, kind, page, state, verdict, thinking, detail FROM model_tasks WHERE row_index=?", i)
    model = [{"task_id": t[0], "kind": t[1], "page": t[2], "state": t[3], "verdict": t[4], "thinking": t[5],
              "detail": json.loads(t[6] or "{}")} for t in tasks]
    final = py
    for m in model:
        dt = m["detail"]
        if m["state"] == "accepted" and dt.get("fragment") and dt.get("corrected") and dt["fragment"] in final:
            final = final.replace(dt["fragment"], dt["corrected"], 1)
    reviews = rconn().execute("SELECT decision, note, ts FROM reviews WHERE row_index=? ORDER BY id DESC LIMIT 5", (i,)).fetchall()
    return {**d, "v1_text": v1, "python_text": py, "final_text": final, "diff": para_diff(v1, final),
            "changes": rec.get("changes", []), "change_counts": rec.get("change_counts", {}), "removed": rec.get("removed", []),
            "fragments": rec.get("fragments", []), "findings": rec.get("findings", {}), "model": model,
            "pages": rec.get("page_ids") or [], "reviews": reviews,
            "pdf_page_url": f"/api/pdfpage?row={i}&page={d['page_start']}"}


def latest(kind, limit, mode):
    limit = max(1, min(int(limit), 50))
    where = {"corrections": "disposition='modified'", "removed": "n_removed>0", "major": "route='MAJOR'",
             "uncertain": "route='UNCERTAIN'", "critical": "route='CRITICAL'", "model": "row_index IN (SELECT row_index FROM model_tasks WHERE state IN ('accepted','rejected','failed'))",
             "review": "route IN ('MAJOR','UNCERTAIN','CRITICAL')"}.get(kind, "disposition='modified'")
    order = "random()" if mode == "random" else "updated DESC"
    rows = q(f"SELECT row_index, pdf, page_start, page_end, route, state, disposition, reason, n_changes, n_removed, "
             f"n_major, n_uncertain FROM rows WHERE {where} ORDER BY {order} LIMIT ?", limit)
    k = ["row_index", "pdf", "page_start", "page_end", "route", "state", "disposition", "reason", "n_changes", "n_removed",
         "n_major", "n_uncertain"]
    return {"items": [dict(zip(k, r)) for r in rows]}


def pipeline_view():
    rec = meta("recovery", {})
    active = [k for k, v in (rec.get("kinds") or {}).items() if v.get("state") in ("scaling", "pilot")]
    states = dict(q("SELECT state, COUNT(*) FROM model_tasks GROUP BY state"))
    elig = q("SELECT COUNT(*) FROM model_tasks WHERE state='queued' AND kind IN (%s)" % ",".join("?" * len(active)), *active)[0][0] if active else 0
    unrec = q("SELECT COUNT(*) FROM model_tasks WHERE json_extract(detail,'$.model_status')='UNRECOVERABLE'")[0][0]
    exp = meta("export", {})
    inflight = sum((rec.get("inflight") or {}).values()) if rec.get("phase") in ("scale", "pilot") and time.time() - rec.get("updated", 0) < 30 else 0
    return {"pipeline": meta("pipeline", {}), "export_progress": meta("export_progress", {}),
            "counters": {"pending_eligible": elig, "running": states.get("running", 0), "accepted": states.get("accepted", 0),
                         "rejected": states.get("rejected", 0) + states.get("failed", 0), "stopped": states.get("stopped", 0),
                         "false_positives": states.get("no_change", 0) + states.get("merged", 0),
                         "irrecoverable_tasks": unrec, "irrecoverable_fragments_removed": (exp.get("stats") or {}).get("irrecoverable_fragments_removed"),
                         "unverifiable": states.get("unverifiable", 0) + states.get("skipped", 0)},
            "active_categories": active, "stopped_categories": [k for k, v in (rec.get("kinds") or {}).items() if v.get("state", "").startswith("stopped")],
            "eta_seconds": rec.get("eta_seconds") if active else None, "actual_inflight": inflight,
            "throughput_per_min": rec.get("throughput_tasks_per_min") if inflight else 0}


V3DB = C.W / "checkpoints" / "v3.sqlite"


LKDB = C.W / "checkpoints" / "lakefs_upload.sqlite"


def lakefs_view():
    """LakeFS publication telemetry straight from the uploader checkpoint (read-only)."""
    import sqlite3
    if not LKDB.exists():
        return {"available": False}
    k = sqlite3.connect(f"file:{LKDB}?mode=ro", uri=True, timeout=10)
    try:
        m = {a: json.loads(b) for a, b in k.execute("SELECT key, value FROM meta")}
        try:
            objs = k.execute("SELECT kind, state, COUNT(*), COALESCE(SUM(size),0) FROM objects GROUP BY 1, 2").fetchall()
        except sqlite3.OperationalError:
            objs = []
        hashed = k.execute("SELECT COUNT(*) FROM pdf_hash").fetchone()[0]
    finally:
        k.close()
    by = {}
    for kind, state, n, b in objs:
        by.setdefault(kind, {})[state] = {"n": n, "bytes": b}
    tot = m.get("totals", {})

    def cnt(kind, states):
        return sum(v["n"] for st, v in by.get(kind, {}).items() if st in states)

    def allc(kind):
        return sum(v["n"] for v in by.get(kind, {}).values())
    up = m.get("upload_progress", {})
    files = {kd: {"total": allc(kd), "verified": cnt(kd, {"verified"})} for kd in ("dataset", "metadata", "package")}
    return {"available": True, "stage": m.get("stage", "—"), "source_pdfs": tot.get("pdfs", 8263),
            "reusable_pdfs": tot.get("reused_existing_object"), "reused_verified": cnt("pdf_reused", {"verified"}),
            "new_pdfs": tot.get("uploaded_new_object"), "new_uploaded": cnt("pdf_new", {"uploaded", "exists", "verified"}),
            "new_verified": cnt("pdf_new", {"verified"}),
            "remaining_pdfs": allc("pdf_new") - cnt("pdf_new", {"uploaded", "exists", "verified"}) if allc("pdf_new") else tot.get("uploaded_new_object"),
            "failed": sum(cnt(kd, {"failed", "conflict", "missing", "size_mismatch", "sha256_mismatch"}) for kd in by),
            "files": files, "bytes_done": up.get("bytes_done", 0), "bytes_total": up.get("bytes_total"),
            "speed_Bps": up.get("speed_Bps"), "eta_s": up.get("eta_s"), "hash": m.get("hash_progress", {"done": hashed}),
            "verify": m.get("verify_progress"), "final_check": m.get("final_check"), "commit": m.get("commit"),
            "states": by}


def v3q(sql, *a):
    import sqlite3
    if not V3DB.exists():
        return []
    k = sqlite3.connect(f"file:{V3DB}?mode=ro", uri=True, timeout=10)
    try:
        return k.execute(sql, a).fetchall()
    finally:
        k.close()


def v3_view():
    """Per-category V3 recovery progress. Stopped / unresolved work is never shown as repaired."""
    m = {k: json.loads(v) for k, v in v3q("SELECT key, value FROM meta")}
    d3 = C.W / "final_dataset" / "v3"
    part = C.W / "final_dataset" / "v3.partial"
    bstats = {}
    for d in (part, d3):
        if (d / "build_stats.json").exists():
            bstats = json.loads((d / "build_stats.json").read_text())["stats"]
    resid = json.loads((d3 / "residual_errors.json").read_text()) if (d3 / "residual_errors.json").exists() else {}
    cnt = resid.get("counts", {})
    v2tasks = {}
    for kind, state, n in q("SELECT kind, state, COUNT(*) FROM model_tasks GROUP BY 1, 2"):
        v2tasks.setdefault(kind, {})[state] = n
    pc = {}
    for kind, res, n in v3q("SELECT kind, result, COUNT(*) FROM page_checks GROUP BY 1, 2"):
        pc.setdefault(kind, {})[res] = n
    pt = {}
    for cat, state, n in v3q("SELECT category, state, COUNT(*) FROM patches WHERE method='source_align' GROUP BY 1, 2"):
        pt.setdefault(cat, {})[state] = n
    plan = m.get("v3_model_plan", {})
    used = q("SELECT COALESCE(SUM(prompt_tokens),0)+COALESCE(SUM(completion_tokens),0) FROM model_tasks")[0][0]
    try:
        used3 = v3q("SELECT COALESCE(SUM(prompt_tokens),0)+COALESCE(SUM(completion_tokens),0) FROM model_runs")[0][0]
    except Exception:
        used3 = 0
    used += used3
    live = []
    try:
        runs = {}
        for pv, stt, n, tk in v3q("SELECT prompt_version, status, COUNT(*), COALESCE(SUM(prompt_tokens),0)+COALESCE(SUM(completion_tokens),0) "
                                  "FROM model_runs GROUP BY 1, 2"):
            runs.setdefault(pv, {"tokens": 0})[stt] = n
            runs[pv]["tokens"] += tk
        for k, v in m.items():
            if k.startswith("v3_model_progress_"):
                live.append(dict(v, category=k[len("v3_model_progress_"):]))
        live.sort(key=lambda x: x["category"])
    except Exception:
        runs = {}
    exported = d3.exists()
    stage = (m.get("v3_pipeline") or {}).get("stage", "Waiting")

    def c3(key):
        x = cnt.get(key)
        return x if x else None

    def cat_stage(local_done, model_key):
        if not exported:
            return stage if stage != "Completed" else "Export"
        if model_key in plan and "awaiting" in plan[model_key].get("status", ""):
            return "Local recovery completed · model stage blocked: awaiting inference approval"
        return "Completed" if local_done else "Waiting"
    rows = []
    para_cats = [("Apostrophes Oʻ/Gʻ/tutuq (chars)", "non_u02bb_oʻ_gʻ_apostrophes", ["APOSTROPHE", "APOSTROPHE+SCRIPT", "CONTROL_APOSTROPHE"], None, "APOSTROPHE"),
                 ("PUA characters (chars)", "pua_chars", ["PUA_FONT_MAP"], "para:PRIVATE_USE_AREA", "PUA"),
                 ("Legacy font encoding (paragraphs)", "para:LEGACY_FONT_RESIDUE", ["LEGACY_FONT_LEXICON", "LEGACY_FONT_DOC", "ROMAN_NUMERAL_SCRIPT"], "para:LEGACY_FONT_RESIDUE", "LEGACY"),
                 ("Replacement characters U+FFFD (chars)", "replacement_chars", [], "para:REPLACEMENT_CHAR", "FFFD"),
                 ("Control characters (chars)", "control_chars", ["CONTROL_LATEX_ESCAPE"], None, "CONTROL"),
                 ("Mojibake (paragraphs)", "para:MOJIBAKE", [], "para:MOJIBAKE", "MOJIBAKE"),
                 ("Formula / LaTeX errors (paragraphs)", "para:LATEX_ERRORS_ANY", [], "para:LATEX_INVALID", "FORMULA"),
                 ("Mixed-script words (words)", "mixed_script_words", ["MIXED_SCRIPT_WORD", "APOSTROPHE+SCRIPT", "ROMAN_NUMERAL_SCRIPT"], None, "SCRIPT_WORDS")]
    for label, key, fixes, v2kind, mk in para_cats:
        x = c3(key) or {}
        v2k = v2tasks.get(v2kind.replace("para:", "para:") if v2kind else "", {})
        rows.append({"category": label, "unit": "detector", "v1": x.get("V1"), "v2": x.get("V2"), "v3": x.get("V3"),
                     "local_fixes": sum(bstats.get(f, 0) for f in fixes),
                     "stopped_v2_tasks": v2k.get("stopped", 0), "pending_model": (plan.get(mk) or {}).get("eligible", 0),
                     "active": 0, "accepted": None, "rejected": None, "tokens": 0,
                     "est_tokens": (plan.get(mk) or {}).get("est_tokens"), "stage": cat_stage(True, mk)})
    for code in ("UNSUPPORTED_ADDITION", "NUMBER_MISMATCH", "CONTENT_OMISSION", "SCRIPT_CHANGED"):
        kind = "page:" + code
        t = v2tasks.get(kind, {})
        r_ = pc.get(kind, {})
        p_ = pt.get(code, {})
        acc, rej = p_.get("accepted", 0), p_.get("rejected", 0)
        remaining = r_.get("confirmed_unpatchable", 0) + r_.get("not_located", 0) + r_.get("source_unreliable", 0)
        rows.append({"category": code.replace("_", " ").title() + " (page tasks)", "unit": "page tasks",
                     "v1": sum(t.values()), "v2": sum(t.values()) - t.get("accepted", 0), "v3": remaining if r_ else None,
                     "false_positives_resolved": r_.get("resolved_false_positive", 0),
                     "local_fixes": bstats.get("SOURCE:" + code, 0), "pages_patched": r_.get("confirmed_patched", 0),
                     "stopped_v2_tasks": t.get("stopped", 0), "pending_model": (plan.get(code) or {}).get("eligible", 0),
                     "active": t.get("running", 0), "accepted": acc + t.get("accepted", 0), "rejected": rej + t.get("rejected", 0),
                     "acceptance": round(acc / (acc + rej), 3) if acc + rej else None,
                     "regression_rate": round(rej / (acc + rej), 3) if acc + rej else None,
                     "tokens": q("SELECT COALESCE(SUM(prompt_tokens),0)+COALESCE(SUM(completion_tokens),0) FROM model_tasks WHERE kind=?", kind)[0][0],
                     "est_tokens": (plan.get(code) or {}).get("est_tokens"), "stage": cat_stage(bool(r_), code)})
    v3stats = json.loads((d3 / "dataset_statistics.json").read_text()) if (d3 / "dataset_statistics.json").exists() else {}
    prog = m.get("pagecheck_progress", {})
    return {"stage": stage, "exported": exported, "rows": rows, "budget": {"total": 250_000_000, "used": used,
            "remaining": 250_000_000 - used}, "v3": {k: v3stats.get(k) for k in ("rows", "gemma_tokens", "characters", "bytes",
            "quarantined_critical_rows", "status")}, "build": bstats, "plan": plan, "pagecheck_progress": prog,
            "live": live, "runs": runs, "v3_api_tokens": used3, "decisions": m.get("v3_model_decisions", {})}


def recovery():
    st = meta("recovery", {})
    live = {}
    for kind, state, n, pt, ct in q("SELECT kind, state, COUNT(*), SUM(prompt_tokens), SUM(completion_tokens) FROM model_tasks GROUP BY kind, state"):
        d = live.setdefault(kind, {"tokens_in": 0, "tokens_out": 0})
        d[state] = n
        d["tokens_in"] += pt or 0
        d["tokens_out"] += ct or 0
    lat = []
    for tid, kind, ri, page, det, upd in q("SELECT task_id, kind, row_index, page, detail, updated FROM model_tasks "
                                         "WHERE state='accepted' ORDER BY updated DESC LIMIT 50"):
        d = json.loads(det or "{}")
        lat.append({"task_id": tid, "kind": kind, "row_index": ri, "page": d.get("source_page") or page,
                    "before": (d.get("fragment") or "")[:700], "after": (d.get("corrected") or "")[:700],
                    "v1": (d.get("v1_fragment") or d.get("fragment") or "")[:700], "model_raw": (d.get("model_raw") or d.get("corrected") or "")[:700],
                    "template": d.get("template"), "verifier": (d.get("verifier") or {}).get("verdict"), "prompt": d.get("prompt_version"),
                    "fidelity": d.get("fidelity"), "slot_pool": d.get("slot_pool"), "updated": upd})
    try:
        from uzbek_corpus.inference_concurrency import inference_snapshot
        slots = inference_snapshot()
    except Exception:
        slots = {}
    fc = meta("finding_counts", {})
    states = dict(q("SELECT state, COUNT(*) FROM model_tasks GROUP BY state"))
    req = q("SELECT COUNT(*), SUM(prompt_tokens), SUM(completion_tokens) FROM model_tasks WHERE prompt_tokens IS NOT NULL")[0]
    ver = q("SELECT COUNT(*), SUM(json_extract(detail,'$.verifier.verdict')='ACCEPT') FROM model_tasks WHERE json_extract(detail,'$.verifier') IS NOT NULL")[0]
    rows_st = dict(q("SELECT state, COUNT(*) FROM rows GROUP BY state"))
    exp = meta("export", {})
    acc = states.get("accepted", 0)
    quality = {"total_detected_errors": sum(v for k, v in fc.items() if not k.startswith(("fix:", "removed:"))),
               "deterministic_repairs": sum(v for k, v in fc.items() if k.startswith("fix:")),
               "model_corrected": acc, "verified_corrections": acc, "verifier_calls": ver[0], "verifier_accept": ver[1] or 0,
               "verification_failures": states.get("rejected", 0) + states.get("failed", 0),
               "unverifiable": states.get("unverifiable", 0), "no_change": states.get("no_change", 0),
               "covered_by_other_patch": states.get("merged", 0), "skipped_no_evidence": states.get("skipped", 0),
               "remaining_recoverable": st.get("remaining_in_active_categories"), "queued_all": states.get("queued", 0),
               "irrecoverable_removed": (exp.get("stats") or {}).get("irrecoverable_fragments_removed"),
               "removed_sections": rows_st.get("rejected", 0) + rows_st.get("quarantined", 0),
               "model_requests": req[0], "tokens_in": req[1] or 0, "tokens_out": req[2] or 0,
               "tokens_per_accepted": round(((req[1] or 0) + (req[2] or 0)) / acc) if acc else None,
               "v2_rows": exp.get("rows"), "v2_tokens": exp.get("gemma_tokens"), "residual": meta("residual", {}),
               "prompt_ab": meta("prompt_ab", {})}
    return {"status": st, "live": live, "latest": lat, "slots": slots, "quality": quality, "pipe": pipeline_view()}


def removed_list(limit, reason=""):
    rows = q("SELECT f.row_index, f.code, f.route, f.chars, r.pdf, r.page_start, r.page_end, r.stage_file, r.stage_off, "
             "r.stage_len, f.para FROM fragments f JOIN rows r USING(row_index) WHERE f.state='removed' "
             + ("AND f.code=? " if reason else "") + "ORDER BY random() LIMIT ?", *((reason,) if reason else ()), int(limit))
    out = []
    for ri, code, route, chars, pdf, ps, pe, fn, off, ln, para in rows:
        rec = staged(fn, off, ln)
        txt = next((x["text"] for x in rec.get("removed", []) if x["para"] == para and x["reason"] == code), "")
        out.append({"row_index": ri, "reason": code, "route": route, "chars": chars, "pdf": pdf, "pages": [ps, pe],
                    "text": txt[:2000]})
    return {"items": out, "by_reason": dict(q("SELECT code, COUNT(*) FROM fragments WHERE state='removed' GROUP BY code"))}


def pdf_page(row, page):
    import fitz
    pdf = q("SELECT pdf FROM rows WHERE row_index=?", row)[0][0]
    with fitz.open(pdf) as doc:
        pix = doc[page - 1].get_pixmap(dpi=110)
        return pix.tobytes("png")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def js(self, fn):
        try:
            body = json.dumps(fn(), ensure_ascii=False, default=str).encode("utf-8", "surrogatepass")
            self.send(200, "application/json; charset=utf-8", body)
        except Exception as err:
            self.send(500, "application/json", json.dumps({"error": f"{type(err).__name__}: {err}"}).encode())

    def do_GET(self):
        u = urlsplit(self.path)
        a = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in ("/", "/index.html"):
            self.send(200, "text/html; charset=utf-8", HTML())
        elif u.path == "/health":
            self.send(200, "text/plain", b"ok")
        elif u.path == "/api/stats":
            self.js(lambda: cached("stats", 3, stats))
        elif u.path == "/api/recovery":
            self.js(lambda: cached("recovery", 3, recovery))
        elif u.path == "/api/pipeline":
            self.js(lambda: cached("pipeline", 3, pipeline_view))
        elif u.path == "/api/lakefs":
            self.js(lambda: cached("lakefs", 3, lakefs_view))
        elif u.path == "/api/v3":
            self.js(lambda: cached("v3", 5, v3_view))
        elif u.path == "/api/series":
            self.js(lambda: {"points": _series[-720:]})
        elif u.path == "/api/latest":
            self.js(lambda: latest(a.get("kind", "corrections"), a.get("limit", 10), a.get("mode", "latest")))
        elif u.path == "/api/row":
            self.js(lambda: row_view(int(a.get("i", 0))))
        elif u.path == "/api/removed":
            self.js(lambda: removed_list(a.get("limit", 25), a.get("reason", "")))
        elif u.path == "/api/reviews":
            self.js(lambda: {"items": [dict(zip(["id", "row_index", "target", "decision", "note", "ts"], r)) for r in
                                       rconn().execute("SELECT * FROM reviews ORDER BY id DESC LIMIT 200").fetchall()],
                             "counts": dict(rconn().execute("SELECT decision, COUNT(*) FROM reviews GROUP BY decision").fetchall())})
        elif u.path == "/api/pdfpage":
            try:
                self.send(200, "image/png", pdf_page(int(a["row"]), int(a["page"])))
            except Exception:
                self.send(404, "text/plain", b"not available")
        else:
            self.send(404, "text/plain", b"not found")

    def do_POST(self):
        if urlsplit(self.path).path != "/api/review":
            return self.send(404, "text/plain", b"not found")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            dec = body.get("decision")
            if dec not in ("accept", "reject", "needs_review"):
                raise ValueError("decision")
            c = rconn()
            c.execute("INSERT INTO reviews(row_index, target, decision, note, ts) VALUES (?,?,?,?,?)",
                      (int(body["row_index"]), body.get("target", "row"), dec, (body.get("note") or "")[:2000], time.time()))
            c.commit()
            self.send(200, "application/json", b'{"ok":true}')
        except Exception as err:
            self.send(400, "application/json", json.dumps({"error": str(err)}).encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8504)
    a = ap.parse_args()
    import socket
    with socket.socket() as s:
        if s.connect_ex((a.host, a.port)) == 0:
            raise SystemExit(f"port {a.port} already in use")
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
