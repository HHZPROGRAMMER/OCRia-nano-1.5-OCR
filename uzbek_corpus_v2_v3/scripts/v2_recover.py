#!/usr/bin/env python3
"""V2 selective source-grounded recovery (ZehnMind-26B V4.1 only, guarded session, page image attached).

Phase A: stratified pilot per error category at concurrency 8.
Phase B: only categories that pass the quality gate are scaled 16 -> 32 -> 48 when validation quality, HTTP health,
latency and engine load allow. Above 16 requests, slots of the paused main-correction pool are used only while
ocr-corpus-correction is inactive; otherwise the run stays on the 16 recovery slots.
Rolling per-category stop rules, a hard token budget, <=1 extra attempt per fragment, no thinking (unsupported).
Single instance (flock). Graceful stop: touch checkpoints/STOP_RECOVERY."""
import argparse, fcntl, json, os, random, re, subprocess, sys, time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
import v2_common as C  # noqa: E402
import v2_rules as R  # noqa: E402
import v2_model as M  # noqa: E402

PRIORITY = ["para:LATEX_INVALID", "para:PRIVATE_USE_AREA", "para:REPLACEMENT_CHAR", "para:LEGACY_FONT_RESIDUE",
            "para:MOJIBAKE", "page:NUMBER_MISMATCH", "page:UNSUPPORTED_ADDITION", "page:CONTENT_OMISSION",
            "page:SCRIPT_CHANGED"]
REGRESSION = {"source_recall_dropped", "source_numbers_lost", "unsupported_numbers", "script_changed",
              "glyph_artifact_introduced", "latex_invalid", "length_ratio", "prose_outside_math_changed",
              "unsupported_words", "omission_not_restored", "repetition_loop", "leak_or_reasoning"}
import v2_prompts as P  # noqa: E402
# gate on valid acceptance = accepted / (accepted + rejected); abstentions (NO_CHANGE / UNRECOVERABLE / NEEDS_MORE_EVIDENCE /
# verifier UNVERIFIABLE) are reported separately; yield = accepted / sent
PASS_ACC, PASS_YIELD, PASS_REG, MAX_TOK_PER_OK = 0.50, 0.15, 0.15, 30000
STOP_ACC, STOP_REG, WINDOW = 0.35, 0.25, 150
LADDER = [8, 16, 32, 48]
RECOVERY_POOL = 16
STOPF = C.W / "checkpoints" / "STOP_RECOVERY"
OUTF = C.W / "model_outputs" / "recovery_responses.jsonl"
_PC = None


def log(m):
    print(f"[v2-recover {time.strftime('%H:%M:%S')}] {m}", flush=True)


# ------------------------------------------------------------------ preparation (worker processes)
def _init():
    global _PC
    M.IMAGES_ALL = False      # prepare2 renders a fragment crop (or the page) itself
    M.IMAGE_LATER = True
    M.PAGE_MIN_LAYER_Q = 0.6
    _PC = C.connect(readonly=True)


BEST_PROMPT = {"page:UNSUPPORTED_ADDITION": "generic"}   # best measured prompt per category (A/B + 1,055 validated outcomes)


def _prep(task):
    try:
        if BEST_PROMPT.get(task[2]) == "generic":
            M.IMAGES_ALL = True                  # identical evidence to the run that established the result
            try:
                spec, why = M.prepare(_PC, task)
            finally:
                M.IMAGES_ALL = False
            if spec:
                spec.update(template="generic", prompt_version="V2-PROMPTS-v1-generic")
        else:
            spec, why = M.prepare2(_PC, task)
    except Exception as err:  # isolate bad PDFs
        spec, why = None, f"prepare_error:{type(err).__name__}"
    return task, spec, why


# ------------------------------------------------------------------ fidelity metrics
def defects(t):
    return {"pua": len(R.PUA.findall(t)), "fffd": t.count("\ufffd"),
            "latex_errors": len(R.latex_errors(t, R.para_type(t))) if ("$" in t or "\\" in t) else 0,
            "legacy": len(re.findall(r"[іґІµЈ¤Ґ]", t))}


def precision(t, src):
    w = M.norm_words(t)
    s = set(M.norm_words(src))
    return round(sum(x in s for x in w) / len(w), 4) if w and s else None


# ------------------------------------------------------------------ capacity
def correction_active():
    try:
        st = subprocess.run(["systemctl", "is-active", "ocr-corpus-correction"], capture_output=True, text=True).stdout.strip()
    except OSError:
        st = "unknown"
    busy = subprocess.run(["pgrep", "-f", "scripts/run_worker.py"], capture_output=True).returncode == 0
    return st == "active" or busy


def engine_metrics():
    import requests
    from uzbek_corpus.config import load_api_config
    api = load_api_config()
    base = api["models_url"].rsplit("/v1/", 1)[0]
    try:
        r = requests.get(base + "/metrics", headers={"Authorization": f"Bearer {api['api_key']}"}, timeout=10)
        if r.status_code != 200:
            return {}
        def m(n):
            v = [float(x) for x in re.findall(rf"^{n}\{{[^}}]*\}} ([0-9.e+]+)$", r.text, re.M)]
            return sum(v) if v else None
        return {"running": m("vllm:num_requests_running"), "waiting": m("vllm:num_requests_waiting"),
                "kv_cache": m("vllm:kv_cache_usage_perc") or m("vllm:gpu_cache_usage_perc")}
    except Exception:
        return {}


# ------------------------------------------------------------------ controller
class Run:
    def __init__(self, c, budget):
        self.c, self.budget = c, budget
        self.kinds = {k: {"state": "pilot", "sent": 0, "accepted": 0, "rejected": 0, "failed": 0, "regressions": 0,
                          "no_change": 0, "unverifiable": 0, "verifier_calls": 0, "verifier_accept": 0, "covered": 0,
                          "templates": Counter(),
                          "skipped": Counter(), "tokens_in": 0, "tokens_out": 0, "window": deque(maxlen=WINDOW),
                          "fid": Counter(), "reason": ""} for k in PRIORITY}
        self.limit = LADDER[0]
        self.inflight = {"recovery": 0, "correction": 0}
        self.tokens = 0
        self.done_times = deque(maxlen=4000)
        self.win = deque(maxlen=400)   # (ok, http_fail, latency)
        self.corr_busy = correction_active()
        self.engine = {}
        self.phase = "pilot"
        self.t0 = time.time()
        self.since_step = 0
        self.pilot_ref = {}
        self.events = []
        self.out = open(OUTF, "a", encoding="utf-8")

    # ---- result handling (main thread only)
    def record(self, spec, res, slot):
        k = self.kinds[spec["kind"]]
        att = res.get("attempts") or [{}]
        pt = sum(a.get("prompt_tokens") or 0 for a in att)
        ct = sum(a.get("completion_tokens") or 0 for a in att)
        lat = sum(a.get("latency") or 0 for a in att)
        self.tokens += pt + ct
        k["tokens_in"] += pt
        k["tokens_out"] += ct
        v = res.get("verdict", "failed")
        reasons = res.get("reasons") or []
        reg = v == "rejected" and any(r.split(":")[0] in REGRESSION for r in reasons)
        k["sent"] += 1
        k[v if v in ("accepted", "rejected", "no_change", "unverifiable") else "failed"] += 1
        k["templates"][spec.get("template", "?")] += 1
        if res.get("verifier"):
            k["verifier_calls"] += 1
            k["verifier_accept"] += res["verifier"]["verdict"] == "ACCEPT"
        k["regressions"] += reg
        if v in ("accepted", "rejected"):
            k["window"].append((v == "accepted", reg))
        httpfail = v == "failed"
        self.win.append((v == "accepted", httpfail, lat))
        self.done_times.append(time.time())
        self.since_step += 1
        fid = None
        if v == "accepted":
            new = res["corrected"]
            b, a = defects(spec["fragment"]), defects(new)
            fid = {"defects_before": b, "defects_after": a, "src_precision_before": precision(spec["fragment"], spec["source"]),
                   "src_precision_after": precision(new, spec["source"])}
            k["fid"]["defects_removed"] += sum(b.values()) - sum(a.values())
            if fid["src_precision_before"] is not None and fid["src_precision_after"] is not None:
                k["fid"]["precision_gain_x1e4"] += int(round((fid["src_precision_after"] - fid["src_precision_before"]) * 1e4))
                k["fid"]["precision_n"] += 1
        detail = {"codes": [spec["code"]], "fragment": spec["fragment"], "corrected": res.get("corrected"),
                  "v1_fragment": spec.get("v1_fragment"), "model_raw": res.get("model_raw"), "model_status": res.get("model_status"),
                  "confidence": res.get("confidence"), "error_types": res.get("error_types"), "evidence": res.get("evidence"),
                  "verifier": res.get("verifier"), "template": spec.get("template"), "image_meta": spec.get("image_meta"),
                  "prompt_version": spec.get("prompt_version"),
                  "para_span": spec["para_span"], "source_page": spec["source_page"], "image_used": bool(spec.get("image")),
                  "layer_quality": spec["layer_quality"], "reasons": reasons, "attempts": len(att), "fidelity": fid,
                  "phase": self.phase, "slot_pool": slot, "validator": "V2-VAL-v2 (minimal source-supported patch)",
                  "merge_stats": spec.get("_merge_stats")}
        state = {"accepted": "accepted", "rejected": "rejected", "no_change": "no_change", "unverifiable": "unverifiable"}.get(v, "failed")
        self.c.execute("UPDATE model_tasks SET state=?, attempts=?, prompt_tokens=?, completion_tokens=?, reasoning_tokens=?,"
                       " latency=?, thinking=?, verdict=?, detail=?, input_sha=?, pilot=?, updated=? WHERE task_id=?",
                       (state, len(att), pt, ct, sum(a.get("reasoning_tokens") or 0 for a in att), lat,
                        "not_supported_by_backend (enable_thinking=false)", v, json.dumps(detail, ensure_ascii=False),
                        C.sha(spec["fragment"] + spec["source"]), 2 if self.phase == "pilot" else 3, time.time(), spec["task_id"]))
        if v == "accepted":
            self.c.execute("UPDATE rows SET state='accepted', updated=? WHERE row_index=? AND state='model_pending'",
                           (time.time(), spec["row_index"]))
            if spec["kind"].startswith("para"):   # sibling tasks on the same paragraph already fixed by this patch
                d = defects(res["corrected"])
                need = {"PRIVATE_USE_AREA": d["pua"], "REPLACEMENT_CHAR": d["fffd"], "LATEX_INVALID": d["latex_errors"],
                        "LEGACY_FONT_RESIDUE": d["legacy"]}
                for tid, kind2 in self.c.execute("SELECT task_id, kind FROM model_tasks WHERE row_index=? AND para=(SELECT para FROM "
                                                 "model_tasks WHERE task_id=?) AND state='queued' AND task_id!=?",
                                                 (spec["row_index"], spec["task_id"], spec["task_id"])).fetchall():
                    if need.get(kind2.split(":", 1)[1], 1) == 0:
                        self.c.execute("UPDATE model_tasks SET state='merged', verdict='covered', detail=json_set(COALESCE(detail,'{}'),"
                                       " '$.covered_by', ?) WHERE task_id=?", (spec["task_id"], tid))
                        self.kinds[kind2]["covered"] += 1
        self.out.write(json.dumps({"task_id": spec["task_id"], "phase": self.phase, "slot_pool": slot,
                                   **{x: y for x, y in res.items() if x != "spec"}}, ensure_ascii=False) + "\n")
        # rolling stop rule (scaling phase)
        if self.phase == "scale" and k["state"] == "scaling" and len(k["window"]) >= 60:
            acc = sum(a for a, _ in k["window"]) / len(k["window"])
            rg = sum(r for _, r in k["window"]) / len(k["window"])
            tpo = (k["tokens_in"] + k["tokens_out"]) / max(1, k["accepted"])
            if acc < STOP_ACC or rg > STOP_REG or (k["sent"] >= 200 and tpo > MAX_TOK_PER_OK):
                k["state"], k["reason"] = "stopped", f"rolling valid acceptance {acc:.2f} / regression {rg:.2f} / {tpo:.0f} tokens per accepted"
                self.event(f"STOP {spec['kind']}: {k['reason']}")

    def skip(self, task, why):
        kind = task[2]
        self.kinds[kind]["skipped"][why] += 1
        self.c.execute("UPDATE model_tasks SET state='skipped', verdict='skipped', detail=json_set(COALESCE(detail,'{}'),"
                       " '$.skip_reason', ?), updated=? WHERE task_id=?", (why, time.time(), task[0]))

    def event(self, m):
        self.events.append({"t": time.time(), "msg": m})
        del self.events[:-60]
        log(m)

    # ---- capacity / ladder
    def slot_for_new(self):
        if self.inflight["recovery"] < min(RECOVERY_POOL, self.limit):
            return "recovery"
        if self.limit > RECOVERY_POOL and not self.corr_busy and sum(self.inflight.values()) < self.limit:
            return "correction"
        return None

    def adjust(self):
        if self.phase != "scale" or self.since_step < 300 or len(self.win) < 100:
            return
        w = list(self.win)[-300:]
        fail = sum(f for _, f, _ in w) / len(w)
        lats = sorted(l for _, _, l in w)
        p95 = lats[int(len(lats) * 0.95) - 1]
        acc = sum(a for a, _, _ in w) / len(w)
        self.engine = engine_metrics()
        other = max(0.0, (self.engine.get("running") or 0) - sum(self.inflight.values()))
        waiting = self.engine.get("waiting") or 0
        i = LADDER.index(self.limit)
        ref_acc = self.pilot_ref.get("acceptance", 0.4)
        if fail > 0.10 or p95 > 90 or waiting > 16:
            if i > 1:
                self.limit = LADDER[i - 1]
                self.event(f"step DOWN to {self.limit} (fail {fail:.2f}, p95 {p95:.0f}s, waiting {waiting:.0f})")
        elif (fail < 0.03 and p95 < max(30, 2.5 * self.pilot_ref.get("p95", 12)) and acc >= 0.8 * ref_acc
              and waiting <= 4 and other <= 4 and i + 1 < len(LADDER)):
            nxt = LADDER[i + 1]
            if nxt > RECOVERY_POOL and self.corr_busy:
                return
            self.limit = nxt
            self.event(f"step UP to {self.limit} (fail {fail:.2f}, p95 {p95:.1f}s, acceptance {acc:.2f}, engine waiting "
                       f"{waiting:.0f}, other load {other:.0f})")
        self.since_step = 0

    # ---- status for dashboard
    def status(self, remaining):
        now = time.time()
        recent = [t for t in self.done_times if now - t <= 120]
        tps = len(recent) / 120 if recent else 0.0
        kinds = {}
        for k, v in self.kinds.items():
            n = v["accepted"] + v["rejected"] + v["failed"]
            nv = v["accepted"] + v["rejected"]
            kinds[k] = {"state": v["state"], "sent": v["sent"], "accepted": v["accepted"], "rejected": v["rejected"],
                        "failed": v["failed"], "no_change": v["no_change"], "unverifiable": v["unverifiable"],
                        "acceptance": round(v["accepted"] / nv, 3) if nv else None, "yield": round(v["accepted"] / v["sent"], 3) if v["sent"] else None,
                        "regression_rate": round(v["regressions"] / v["sent"], 3) if v["sent"] else None,
                        "tokens_per_accepted": round((v["tokens_in"] + v["tokens_out"]) / v["accepted"]) if v["accepted"] else None,
                        "verifier_calls": v["verifier_calls"], "verifier_accept": v["verifier_accept"], "covered_siblings": v["covered"],
                        "templates": dict(v["templates"]), "tokens_in": v["tokens_in"],
                        "tokens_out": v["tokens_out"], "skipped": dict(v["skipped"]), "remaining": remaining.get(k, 0),
                        "defects_removed": v["fid"]["defects_removed"],
                        "mean_src_precision_gain": round(v["fid"]["precision_gain_x1e4"] / 1e4 / v["fid"]["precision_n"], 4)
                        if v["fid"]["precision_n"] else None, "reason": v["reason"]}
        rem = sum(remaining.get(k, 0) for k, v in self.kinds.items() if v["state"] in ("pilot", "scaling"))
        st = {"phase": self.phase, "concurrency_limit": self.limit, "inflight": dict(self.inflight),
              "correction_service_active": self.corr_busy, "engine": self.engine, "tokens_this_run": self.tokens,
              "token_budget": self.budget, "throughput_tasks_per_min": round(tps * 60, 1),
              "eta_seconds": round(rem / tps) if tps else None, "remaining_in_active_categories": rem,
              "kinds": kinds, "events": self.events[-25:], "started": self.t0, "updated": now, "pilot_ref": self.pilot_ref,
              "model": "zehnmind-26b-v41", "thinking": "not supported by backend; not simulated", "prompt_version": P.PROMPT_VERSION,
              "images": "fragment crop (200 dpi for formulas/symbols/tables/legacy) or full page"}
        self.c.execute("INSERT OR REPLACE INTO meta VALUES ('recovery', ?)", (json.dumps(st),))
        self.c.commit()
        return st

    # ---- execution engine
    def stream(self, task_iter, remaining, stop_after=None):
        """Prepare in processes, request in threads, record in this thread."""
        prep = ProcessPoolExecutor(10, initializer=_init)
        req = ThreadPoolExecutor(max(LADDER))
        pf, rf, ready = set(), {}, deque()
        exhausted, last_st, last_cap = False, 0, 0
        sent_target = dict(stop_after or {})
        try:
            while True:
                if STOPF.exists() or self.tokens >= self.budget:
                    if not getattr(self, "_draining", False):
                        self._draining = True
                        self.event("graceful drain: " + ("STOP_RECOVERY file" if STOPF.exists() else "token budget reached"))
                    exhausted = True
                    ready.clear()
                while not exhausted and len(pf) + len(ready) < 3 * self.limit + 8:
                    try:
                        task = next(task_iter)
                    except StopIteration:
                        exhausted = True
                        break
                    kind = task[2]
                    if self.kinds[kind]["state"] not in ("pilot", "scaling"):
                        continue
                    if sent_target and sent_target.get(kind, 0) <= 0:
                        continue
                    pf.add(prep.submit(_prep, task))
                while ready:
                    slot = self.slot_for_new()
                    if not slot:
                        break
                    spec = ready.popleft()
                    if self.kinds[spec["kind"]]["state"] not in ("pilot", "scaling"):
                        continue
                    if sent_target:
                        if sent_target.get(spec["kind"], 0) <= 0:
                            self.c.execute("UPDATE model_tasks SET state='queued' WHERE task_id=?", (spec["task_id"],))
                            continue
                        sent_target[spec["kind"]] -= 1
                    spec["_corr_slot"] = slot == "correction"
                    self.inflight[slot] += 1
                    self.c.execute("UPDATE model_tasks SET state='running', updated=? WHERE task_id=?", (time.time(), spec["task_id"]))
                    fn = (lambda sp: M.run_task(sp, None, None)) if spec.get("template") == "generic" else M.run_task2
                    rf[req.submit(fn, spec)] = (spec, slot)
                if exhausted and not pf and not rf and not ready:
                    break
                done, _ = wait(pf | set(rf), timeout=1.0, return_when=FIRST_COMPLETED)
                for f in done:
                    if f in pf:
                        pf.discard(f)
                        task, spec, why = f.result()
                        if spec is None and why == "pdf_unreadable" and not os.path.exists(task[3]):
                            self.event(f"source PDF not accessible ({task[3][:60]}...): source volume unavailable - draining")
                            STOPF.touch()
                            continue
                        if spec is None:
                            self.skip(task, why)
                            remaining[task[2]] = max(0, remaining.get(task[2], 0) - 1)
                            self.done_times.append(time.time())
                        else:
                            ready.append(spec)
                    else:
                        spec, slot = rf.pop(f)
                        self.inflight[slot] -= 1
                        try:
                            res = f.result()
                        except Exception as err:
                            res = {"verdict": "failed", "reasons": [f"{type(err).__name__}: {str(err)[:120]}"], "attempts": []}
                        remaining[spec["kind"]] = max(0, remaining.get(spec["kind"], 0) - 1)
                        self.record(spec, res, slot)
                now = time.time()
                if now - last_cap > 30:
                    self.corr_busy = correction_active()
                    if self.corr_busy and self.limit > RECOVERY_POOL:
                        self.limit = RECOVERY_POOL
                        self.event("main correction became active: capped at the 16 recovery slots")
                    last_cap = now
                self.adjust()
                if now - last_st > 3:
                    self.c.commit()
                    self.status(remaining)
                    last_st = now
        finally:
            for spec in ready:
                self.c.execute("UPDATE model_tasks SET state='queued' WHERE task_id=? AND state!='accepted'", (spec["task_id"],))
            prep.shutdown(cancel_futures=True)
            req.shutdown(wait=True)
            self.c.commit()
            self.status(remaining)


def ordered_grouped(c, kinds):
    """Scale order: most damaged rows first, tasks of the same document/page consecutive (PDF and render cache reuse)."""
    out = {}
    for k in kinds:
        out[k] = [r[:6] for r in c.execute(
            "SELECT t.task_id, t.row_index, t.kind, t.pdf, t.page, t.para, t.doc_sha FROM model_tasks t JOIN rows r USING(row_index) "
            "WHERE t.kind=? AND t.state='queued' ORDER BY MIN(r.n_major, 20) DESC, t.doc_sha, t.page", (k,))]
    return out


def weighted(seqs, run):
    """Interleave categories in proportion to measured yield per token (accepted corrections per 1k tokens)."""
    its = {k: iter(v) for k, v in seqs.items()}
    served = Counter()
    def w(k):
        v = run.kinds[k]
        return max(0.05, v["accepted"] / max(1, (v["tokens_in"] + v["tokens_out"]) / 1000))
    while its:
        live = [k for k in its if run.kinds[k]["state"] in ("pilot", "scaling")]
        for k in set(its) - set(live):
            its.pop(k)
        if not live:
            return
        k = min(live, key=lambda x: served[x] / w(x))
        try:
            yield next(its[k])
            served[k] += 1
        except StopIteration:
            its.pop(k)


def ordered(c, kinds, seed=29, exclude_rows=None):
    """Deterministic, row/PDF-stratified order per kind (round-robin over documents)."""
    out = {}
    for k in kinds:
        rows = c.execute("SELECT task_id, row_index, kind, pdf, page, para, doc_sha FROM model_tasks WHERE kind=? AND state='queued'",
                         (k,)).fetchall()
        rnd = random.Random(seed)
        rnd.shuffle(rows)
        by = {}
        for r in rows:
            by.setdefault(r[6], []).append(r[:6])
        lists = list(by.values())
        rnd.shuffle(lists)
        seq, i = [], 0
        while lists:
            nxt = []
            for l in lists:
                seq.append(l.pop())
                if l:
                    nxt.append(l)
            lists = nxt
        out[k] = seq
    return out


def interleave(seqs, kinds_state):
    its = {k: iter(v) for k, v in seqs.items()}
    while its:
        for k in list(its):
            if kinds_state[k]["state"] not in ("pilot", "scaling"):
                its.pop(k)
                continue
            try:
                yield next(its[k])
            except StopIteration:
                its.pop(k)


def ab(n_per_kind, conc=8):
    """Old generic prompt vs V2-PROMPTS-v2 on the same saved pilot tasks (same source page); results in prompt_ab."""
    c = C.connect()
    c.execute("CREATE TABLE IF NOT EXISTS prompt_ab(task_id TEXT PRIMARY KEY, kind TEXT, old_verdict TEXT, old_tokens INTEGER, "
              "old_latency REAL, new_verdict TEXT, new_status TEXT, new_tokens INTEGER, new_latency REAL, template TEXT, reasons TEXT, "
              "fidelity TEXT, verifier TEXT, upgraded INTEGER, ts REAL)")
    done = {r[0] for r in c.execute("SELECT task_id FROM prompt_ab")}
    pick = []
    for k in PRIORITY:
        acc = c.execute("SELECT task_id,row_index,kind,pdf,page,para FROM model_tasks WHERE pilot=2 AND kind=? AND verdict='accepted' "
                        "ORDER BY task_id LIMIT ?", (k, n_per_kind // 2)).fetchall()
        oth = c.execute("SELECT task_id,row_index,kind,pdf,page,para FROM model_tasks WHERE pilot=2 AND kind=? AND verdict!='accepted' "
                        "ORDER BY task_id LIMIT ?", (k, n_per_kind - len(acc))).fetchall()
        pick += [t for t in acc + oth if t[0] not in done]
    log(f"A/B: {len(pick)} saved pilot tasks")
    with ProcessPoolExecutor(8, initializer=_init) as pp:
        prepared = list(pp.map(_prep, pick, chunksize=2))
    specs = [sp for _, sp, _ in prepared if sp]
    with ThreadPoolExecutor(conc) as ex:
        for spec, res in zip(specs, ex.map(M.run_task2, specs)):
            old = c.execute("SELECT verdict, prompt_tokens + completion_tokens, latency, detail FROM model_tasks WHERE task_id=?",
                            (spec["task_id"],)).fetchone()
            att = res.get("attempts") or []
            tok = sum((a.get("prompt_tokens") or 0) + (a.get("completion_tokens") or 0) for a in att)
            lat = sum(a.get("latency") or 0 for a in att)
            fid = None
            if res.get("verdict") == "accepted":
                b, a = defects(spec["fragment"]), defects(res["corrected"])
                fid = {"defects_before": b, "defects_after": a, "src_precision_before": precision(spec["fragment"], spec["source"]),
                       "src_precision_after": precision(res["corrected"], spec["source"])}
            up = int(res.get("verdict") == "accepted" and old[0] != "accepted")
            if up:
                det = json.loads(old[3] or "{}")
                det.setdefault("validator_history", []).append({"verdict": old[0], "reasons": det.get("reasons"), "prompt": "generic"})
                det.update(fragment=spec["fragment"], corrected=res["corrected"], model_raw=res.get("model_raw"),
                           v1_fragment=spec.get("v1_fragment"), template=spec["template"], verifier=res.get("verifier"),
                           reasons=res.get("reasons"), fidelity=fid, prompt_version=P.PROMPT_VERSION, ab_upgrade=True)
                c.execute("UPDATE model_tasks SET state='accepted', verdict='accepted', detail=?, updated=? WHERE task_id=?",
                          (json.dumps(det, ensure_ascii=False), time.time(), spec["task_id"]))
            c.execute("INSERT OR REPLACE INTO prompt_ab VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (spec["task_id"], spec["kind"], old[0], old[1], old[2], res.get("verdict"), res.get("model_status"), tok, lat,
                       spec["template"], json.dumps(res.get("reasons")), json.dumps(fid), json.dumps(res.get("verifier")), up, time.time()))
            with open(C.W / "model_outputs" / "prompt_ab_responses.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"task_id": spec["task_id"], **res}, ensure_ascii=False) + "\n")
            c.commit()
    ab_summary(c)


def ab_summary(c):
    summ = {}
    for k, ov, ot, nv, ns, nt, nl, fid, upg in c.execute("SELECT kind, old_verdict, old_tokens, new_verdict, new_status, new_tokens, "
                                                         "new_latency, fidelity, upgraded FROM prompt_ab"):
        d = summ.setdefault(k, Counter())
        d["n"] += 1
        d["old_accepted"] += ov == "accepted"
        d["new_accepted"] += nv == "accepted"
        d["new_rejected"] += nv == "rejected"
        d["new_abstained"] += nv in ("no_change", "unverifiable")
        d["old_tokens"] += ot or 0
        d["new_tokens"] += nt or 0
        d["new_latency_x100"] += int((nl or 0) * 100)
        d["upgraded"] += upg
        d["both_accepted"] += ov == "accepted" and nv == "accepted"
        d["new_lost_old_accept"] += ov == "accepted" and nv != "accepted"
        if fid and fid != "null":
            f = json.loads(fid)
            d["new_defects_removed"] += sum(f["defects_before"].values()) - sum(f["defects_after"].values())
    rep = {}
    for k, d in summ.items():
        rep[k] = {**dict(d), "old_tokens_per_accepted": round(d["old_tokens"] / d["old_accepted"]) if d["old_accepted"] else None,
                  "new_tokens_per_accepted": round(d["new_tokens"] / d["new_accepted"]) if d["new_accepted"] else None,
                  "new_valid_acceptance": round(d["new_accepted"] / max(1, d["new_accepted"] + d["new_rejected"]), 3),
                  "new_mean_latency": round(d["new_latency_x100"] / 100 / d["n"], 2)}
        rep[k].pop("new_latency_x100", None)
    c.execute("INSERT OR REPLACE INTO meta VALUES ('prompt_ab', ?)", (json.dumps(rep),))
    c.commit()
    (C.W / "reports" / "prompt_ab_report.json").write_text(json.dumps(rep, indent=1))
    log("A/B " + json.dumps(rep))


def rescore2():
    """Offline re-validation of saved V2-PROMPTS-v2 responses (A/B + pilot) with the current validator; verifier requests
    only for newly accepted high-value patches. No correction request is repeated."""
    c = C.connect()
    _init()
    ab_ids = {r[0]: r for r in c.execute("SELECT task_id, old_verdict FROM prompt_ab")}
    pil = {r[0] for r in c.execute("SELECT task_id FROM model_tasks WHERE json_extract(detail,'$.prompt_version')=?", (P.PROMPT_VERSION,))}
    src = [(C.W / "model_outputs" / "prompt_ab_responses.jsonl", "ab"), (OUTF, "pilot")]
    n = Counter()
    for f, kind_src in src:
        for line in open(f, encoding="utf-8"):
            o = json.loads(line)
            tid = o["task_id"]
            if (kind_src == "ab" and tid not in ab_ids) or (kind_src == "pilot" and (tid not in pil or o.get("template") is None)):
                continue
            t = c.execute("SELECT task_id,row_index,kind,pdf,page,para FROM model_tasks WHERE task_id=?", (tid,)).fetchone()
            _, spec, why = _prep(t)
            if not spec:
                continue
            res = {"verdict": "rejected", "reasons": ["no_content"]}
            for att in [a for a in o.get("attempts", []) if a.get("role") == "correction" and a.get("content")]:
                v, rs, new, j = M.validate2(spec, att["content"])
                res = {"verdict": v, "reasons": rs, "corrected": new, "model_status": (j or {}).get("status"),
                       "model_raw": (j or {}).get("corrected_fragment")}
                if v in ("accepted", "no_change", "unverifiable"):
                    break
            ver_tok = 0
            if res["verdict"] == "accepted" and M.needs_verifier(spec):
                out = M.verify2(spec, res["corrected"])
                ver_tok = (out.get("prompt_tokens") or 0) + (out.get("completion_tokens") or 0)
                try:
                    vv = json.loads(out.get("content") or "")["verdict"]
                except (ValueError, KeyError, TypeError):
                    vv = "UNVERIFIABLE"
                res["verifier"] = {"verdict": vv}
                n["verifier_calls"] += 1
                if vv == "REJECT":
                    res.update(verdict="rejected", reasons=["verifier_reject"], corrected=None)
                elif vv != "ACCEPT":
                    res.update(verdict="unverifiable", reasons=["verifier_unverifiable"], corrected=None)
            n[f"{kind_src}:{res['verdict']}"] += 1
            fid = None
            if res["verdict"] == "accepted":
                b, a2 = defects(spec["fragment"]), defects(res["corrected"])
                fid = {"defects_before": b, "defects_after": a2}
            if kind_src == "ab":
                old_v = ab_ids[tid][1]
                up = int(res["verdict"] == "accepted" and old_v != "accepted")
                c.execute("UPDATE prompt_ab SET new_verdict=?, new_status=?, reasons=?, fidelity=?, verifier=?, upgraded=?, "
                          "new_tokens=new_tokens+? WHERE task_id=?", (res["verdict"], res.get("model_status"), json.dumps(res["reasons"]),
                                                                       json.dumps(fid), json.dumps(res.get("verifier")), up, ver_tok, tid))
            else:
                up = True
            if up:
                det = json.loads(c.execute("SELECT detail FROM model_tasks WHERE task_id=?", (tid,)).fetchone()[0] or "{}")
                if kind_src == "ab":
                    det.setdefault("validator_history", []).append({"verdict": old_v, "prompt": "generic"})
                det.update(fragment=spec["fragment"], corrected=res.get("corrected"), model_raw=res.get("model_raw"),
                           v1_fragment=spec.get("v1_fragment"), template=spec["template"], verifier=res.get("verifier"),
                           reasons=res["reasons"], fidelity=fid, prompt_version=P.PROMPT_VERSION, rescored="V2-VAL-v3")
                st = {"accepted": "accepted", "no_change": "no_change", "unverifiable": "unverifiable"}.get(res["verdict"], "rejected")
                if kind_src == "pilot" or st == "accepted":
                    c.execute("UPDATE model_tasks SET state=?, verdict=?, detail=? WHERE task_id=?",
                              (st, st, json.dumps(det, ensure_ascii=False), tid))
            c.commit()
    ab_summary(c)
    prev = json.loads((c.execute("SELECT value FROM meta WHERE key='recovery'").fetchone() or ["{}"])[0])
    prev["prompt_version"] = P.PROMPT_VERSION + " (identity-check defect; re-pilot)"
    c.execute("INSERT OR REPLACE INTO meta VALUES ('recovery', ?)", (json.dumps(prev),))
    c.commit()
    log(f"rescore2 {dict(n)}")


def plan():
    """DB-only reclassification (no PDF re-audit, no inference): categories without demonstrated benefit are stopped;
    their queued tasks move to state 'stopped' (kept, reversible) with the gate evidence."""
    c = C.connect()
    ev = {}
    for k, pv, v, n in c.execute("SELECT kind, CASE WHEN json_extract(detail,'$.prompt_version') IS NULL OR "
                                 "json_extract(detail,'$.prompt_version')='V2-PROMPTS-v1-generic' THEN 'generic' "
                                 "ELSE json_extract(detail,'$.prompt_version') END, verdict, COUNT(*) "
                                 "FROM model_tasks WHERE verdict IN ('accepted','rejected','no_change','unverifiable') GROUP BY 1,2,3"):
        ev.setdefault(k, {}).setdefault(pv, Counter())[v] += n
    best = {}
    for k, d in ev.items():
        rates = {pv: (x["accepted"] / max(1, x["accepted"] + x["rejected"]), x["accepted"] + x["rejected"]) for pv, x in d.items()}
        big = {pv: x for pv, x in rates.items() if x[1] >= 100} or rates      # a prompt needs >=100 validated outcomes
        best[k] = max(big.items(), key=lambda kv: (kv[1][0], kv[1][1]))
    prev = json.loads((c.execute("SELECT value FROM meta WHERE key='recovery'").fetchone() or ["{}"])[0])
    kinds = {}
    for k in PRIORITY:
        pv, (acc, n) = best.get(k, ("-", (0, 0)))
        if k in BEST_PROMPT and acc >= STOP_ACC and n >= 100:
            kinds[k] = {"state": "scaling", "reason": f"best prompt {pv}: valid acceptance {acc:.2f} over {n} validated outcomes"}
        else:
            kinds[k] = {"state": "stopped", "reason": f"no demonstrated benefit: best prompt {pv} valid acceptance {acc:.2f} (n={n})"}
            moved = c.execute("UPDATE model_tasks SET state='stopped', detail=json_set(COALESCE(detail,'{}'), '$.stop_reason', ?) "
                              "WHERE kind=? AND state='queued'", (kinds[k]["reason"], k)).rowcount
            kinds[k]["moved_to_stopped"] = moved
    prev.update(prompt_version=P.PROMPT_VERSION, kinds=kinds, phase="planned", plan_evidence={k: {pv: dict(x) for pv, x in d.items()}
                                                                                           for k, d in ev.items()})
    c.execute("INSERT OR REPLACE INTO meta VALUES ('recovery', ?)", (json.dumps(prev),))
    c.commit()
    log("plan " + json.dumps(kinds))


def revalidate():
    """Offline: re-prepare every accepted V2-recovery task and re-validate its stored response with the current validator."""
    c = C.connect()
    _init()
    tasks = {r[0]: r for r in c.execute("SELECT task_id, row_index, kind, pdf, page, para FROM model_tasks "
                                        "WHERE state='accepted' AND pilot IN (2,3)")}
    tasks.update({r[0]: r for r in c.execute("SELECT task_id, row_index, kind, pdf, page, para FROM model_tasks "
                                             "WHERE state='accepted' AND pilot=1")})
    n = Counter()
    lines = []
    for f in (C.W / "model_outputs" / "pilot_responses.jsonl", OUTF):
        if f.exists():
            lines += open(f, encoding="utf-8").readlines()
    for line in reversed(lines):
        o = json.loads(line)
        t = tasks.pop(o["task_id"], None)
        if not t:
            continue
        _, spec, why = _prep(t)
        if why == "pdf_unreadable" or (why or "").startswith("prepare_error"):
            n["kept_source_unavailable"] += 1          # never reject a patch because the source volume is unavailable
            continue
        ok, rs, new = False, [why or "no_content"], None
        if spec:
            for att in o.get("attempts") or []:
                if att.get("content"):
                    ok, rs, new = M.validate(spec, att["content"])
                    if ok:
                        break
        det = json.loads(c.execute("SELECT detail FROM model_tasks WHERE task_id=?", (t[0],)).fetchone()[0])
        if ok:
            det["corrected"] = new
            det["revalidated"] = "V2-VAL-v3"
            c.execute("UPDATE model_tasks SET detail=? WHERE task_id=?", (json.dumps(det, ensure_ascii=False), t[0]))
            n["still_accepted"] += 1
        else:
            det.update(corrected=None, reasons=rs, revalidated="V2-VAL-v3 rejected")
            c.execute("UPDATE model_tasks SET state='rejected', verdict='rejected', detail=? WHERE task_id=?",
                      (json.dumps(det, ensure_ascii=False), t[0]))
            n["now_rejected"] += 1
    c.commit()
    c.execute("INSERT OR REPLACE INTO meta VALUES ('revalidation', ?)", (json.dumps(dict(n)),))
    c.commit()
    log(f"revalidated {dict(n)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revalidate", action="store_true")
    ap.add_argument("--ab", type=int, default=0)
    ap.add_argument("--rescore2", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--pilot-per-category", type=int, default=40)
    ap.add_argument("--token-budget", type=float, default=250e6)
    ap.add_argument("--pilot-only", action="store_true")
    a = ap.parse_args()
    if a.revalidate:
        return revalidate()
    lock = open(C.W / "checkpoints" / "v2_recover.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another v2_recover instance holds the lock; not starting a duplicate")
    lock.write(str(os.getpid()))
    lock.flush()
    if a.ab:
        return ab(a.ab)
    if a.rescore2:
        return rescore2()
    if a.plan:
        return plan()
    c = C.connect()
    c.execute("UPDATE model_tasks SET state='queued' WHERE state='running'")   # resume after crash
    c.commit()
    used = c.execute("SELECT COALESCE(SUM(prompt_tokens),0)+COALESCE(SUM(completion_tokens),0) FROM model_tasks").fetchone()[0]
    caps = json.loads((c.execute("SELECT value FROM meta WHERE key='model_capabilities'").fetchone() or ["{}"])[0])
    used += sum((p.get("prompt_tokens") or 0) + (p.get("completion_tokens") or 0) for p in caps.get("probe_requests", []))
    remaining_budget = a.token_budget - used                  # the 250M budget is cumulative across all runs
    log(f"token budget {a.token_budget:.0f}: already used {used}, remaining {remaining_budget:.0f}")
    if remaining_budget <= 0:
        sys.exit("token budget exhausted")
    run = Run(c, remaining_budget)
    prev = json.loads((c.execute("SELECT value FROM meta WHERE key='recovery'").fetchone() or ["{}"])[0])
    remaining = dict(c.execute("SELECT kind, COUNT(*) FROM model_tasks WHERE state='queued' GROUP BY kind"))
    # resume: restore per-category gate decisions from a previous run
    same_prompts = prev.get("prompt_version") == P.PROMPT_VERSION
    if not same_prompts:
        log(f"prompt version {prev.get('prompt_version')} -> {P.PROMPT_VERSION}: every category is re-piloted")
        run.c.execute("INSERT OR REPLACE INTO meta VALUES ('recovery_previous_prompts', ?)", (json.dumps(prev),))
    for k, v in ((prev.get("kinds") or {}).items() if same_prompts else []):
        if k in run.kinds and v.get("state") in ("scaling", "stopped", "stopped_after_pilot", "held"):
            run.kinds[k]["state"], run.kinds[k]["reason"] = v["state"], v.get("reason", "")
    run.pilot_ref = prev.get("pilot_ref") or {}
    log(f"start: queued by kind {remaining}; correction active={run.corr_busy}; budget {a.token_budget:.0f} tokens")
    # ---------------- phase A: pilot per category (concurrency 8)
    pilot_kinds = [k for k in PRIORITY if run.kinds[k]["state"] == "pilot" and remaining.get(k)]
    if pilot_kinds:
        run.phase, run.limit = "pilot", 8
        seqs = ordered(c, pilot_kinds)
        # oversample candidates because preparation may skip unlocatable fragments
        cand = {k: v[:a.pilot_per_category * 4] for k, v in seqs.items()}
        run.stream(interleave(cand, run.kinds), remaining, stop_after={k: a.pilot_per_category for k in pilot_kinds})
        ok_n = tot_n = 0
        lats = sorted(l for _, _, l in run.win) or [10]
        for k in pilot_kinds:
            v = run.kinds[k]
            n = v["sent"]
            nv = v["accepted"] + v["rejected"]
            acc = v["accepted"] / nv if nv else 0
            yl = v["accepted"] / n if n else 0
            reg = v["regressions"] / n if n else 0
            tpo = (v["tokens_in"] + v["tokens_out"]) / max(1, v["accepted"])
            ok_n += v["accepted"]
            tot_n += nv
            msg = (f"pilot valid acceptance {acc:.2f}, yield {yl:.2f}, regression {reg:.2f}, abstained {v['no_change'] + v['unverifiable']}, "
                   f"{tpo:.0f} tokens/accepted (n={n})")
            if n >= 8 and acc >= PASS_ACC and yl >= PASS_YIELD and reg <= PASS_REG and tpo <= MAX_TOK_PER_OK:
                v["state"], v["reason"] = "scaling", msg
            else:
                v["state"], v["reason"] = "stopped_after_pilot", msg if n else "no locatable fragments"
            run.event(f"GATE {k}: {v['state']} - {v['reason']}")
        run.pilot_ref = {"acceptance": ok_n / max(1, tot_n), "p95": lats[int(len(lats) * 0.95) - 1], "tasks": tot_n}
        run.status(remaining)
    if a.pilot_only:
        log("pilot-only: done")
        return
    # ---------------- phase B: scale passing categories
    scale = [k for k in PRIORITY if run.kinds[k]["state"] == "scaling" and remaining.get(k)]
    if not scale:
        log("no category passed the gate; nothing to scale")
        run.phase = "finished"
        run.status(remaining)
        return
    run.phase, run.limit, run.since_step = "scale", 16, 0
    run.event(f"scaling {scale} at concurrency 16")
    run.stream(weighted(ordered_grouped(c, scale), run), remaining)
    run.phase = "finished" if not STOPF.exists() and run.tokens < run.budget else "drained"
    for k in scale:
        if run.kinds[k]["state"] == "scaling" and not remaining.get(k):
            run.kinds[k]["state"] = "completed"
    run.status(remaining)
    log(f"finished: tokens {run.tokens}; " + json.dumps({k: run.status(remaining)['kinds'][k] for k in scale})[:2000])


if __name__ == "__main__":
    main()
