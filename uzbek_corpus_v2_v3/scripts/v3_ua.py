#!/usr/bin/env python3
"""V3 model run for UNSUPPORTED_ADDITION pages re-confirmed against current V2 (v3_pagecheck: confirmed_unpatchable).

Reuses the approved V2 path unchanged: v2_model.prepare (generic template, page image + native text layer),
v2_model.run_task (guarded zehnmind-26b-v41 session, thinking disabled, model_guard fails closed) and
v2_model.validate (independent source-grounded validator). Extra V3 gates on top (never weaker):
  * corrected fragment must not lower native-text-layer word precision and must not add PUA/FFFD/LaTeX/legacy defects
  * the result becomes a patch only if the fragment occurs exactly once in the frozen V2 row text
Results go to v3.sqlite (model_runs, patches method='model_generic'); v2.sqlite is opened read-only.
Rolling stop rule as in V2: valid acceptance < 0.35 or regression > 0.25 over the last 150 decided tasks."""
import argparse, json, os, random, sqlite3, subprocess, sys, threading, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
import v2_common as C          # noqa: E402
import v2_model as M           # noqa: E402
from v2_recover import defects, precision, REGRESSION   # noqa: E402

W = HERE.parent
DB = W / "checkpoints" / "v3.sqlite"
V2J = W / "final_dataset" / "v2" / "uzbek_corpus_active_phase_v2.jsonl"
V2P = W / "final_dataset" / "v2" / "section_provenance.jsonl"
BUDGET = 250_000_000
PV = "V2-PROMPTS-v1-generic@V3-UA-v1"
STOP_ACC, STOP_REG, WIN = 0.35, 0.25, 150


def log(m):
    print(f"[v3-ua {time.strftime('%H:%M:%S')}] {m}", flush=True)


def used_tokens(c):
    v2 = sqlite3.connect(f"file:{W}/checkpoints/v2.sqlite?mode=ro", uri=True)
    a = v2.execute("SELECT COALESCE(SUM(prompt_tokens),0)+COALESCE(SUM(completion_tokens),0) FROM model_tasks").fetchone()[0]
    caps = json.loads((v2.execute("SELECT value FROM meta WHERE key='model_capabilities'").fetchone() or ["{}"])[0])
    a += sum((p.get("prompt_tokens") or 0) + (p.get("completion_tokens") or 0) for p in caps.get("probe_requests", []))
    b = c.execute("SELECT COALESCE(SUM(prompt_tokens),0)+COALESCE(SUM(completion_tokens),0) FROM model_runs").fetchone()[0]
    return a + b


def correction_inactive():
    r = subprocess.run(["systemctl", "is-active", "ocr-corpus-correction"], capture_output=True, text=True)
    return r.stdout.strip() != "active"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=40)
    ap.add_argument("--pilot-concurrency", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, required=True)
    a = ap.parse_args()
    if not Path("/mnt/external_ssd/Uzbek_Pretraining_Corpus").is_dir():
        sys.exit("source volume not mounted - not starting")
    lockf = open(W / "checkpoints" / "v3_ua.lock", "w")
    import fcntl
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another v3_ua instance holds the lock")
    c = sqlite3.connect(DB, timeout=60, check_same_thread=False)
    c.execute("CREATE TABLE IF NOT EXISTS model_runs(cand_id TEXT PRIMARY KEY, prompt_version TEXT, status TEXT, reason TEXT, "
              "prompt_tokens INTEGER, completion_tokens INTEGER, latency REAL, response TEXT, patch TEXT, created REAL)")
    start_used = used_tokens(c)
    if start_used + a.max_tokens > BUDGET:
        sys.exit(f"cap {a.max_tokens} exceeds remaining cumulative budget {BUDGET - start_used}")
    want = [r[0] for r in c.execute("SELECT task_id FROM page_checks WHERE kind='page:UNSUPPORTED_ADDITION' "
                                    "AND result='confirmed_unpatchable'")]
    done = {r[0][3:] for r in c.execute("SELECT cand_id FROM model_runs WHERE cand_id LIKE 'ua:%' AND status!='failed'")}
    v2 = C.connect(readonly=True)
    q = "SELECT task_id, row_index, kind, pdf, page, para, doc_sha FROM model_tasks WHERE task_id=?"
    tasks = [v2.execute(q, (t,)).fetchone() for t in want if t not in done]
    random.Random(23).shuffle(tasks)
    log(f"budget used {start_used}, cap {a.max_tokens}; confirmed tasks {len(want)}, to run {len(tasks)}")
    # V1 row -> V2 row and text (for exact patch location)
    v1to2 = {}
    with open(V2P, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            v1to2[d["v1_row_index"]] = d["v2_row_index"]
    need = {v1to2.get(t[1]) for t in tasks} - {None}
    v2text = {}
    with open(V2J, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in need:
                v2text[i] = json.loads(line)["text"]
    M.IMAGES_ALL, M.IMAGE_LATER, M.PAGE_MIN_LAYER_Q = True, True, 0.6
    tl = threading.local()
    lk = threading.Lock()
    st = {"sent": 0, "accepted": 0, "rejected": 0, "failed": 0, "skipped": 0, "regressions": 0, "tokens": 0,
          "concurrency": 0, "phase": "pilot", "t0": time.time(), "total": len(tasks), "stopped": None}
    window = deque(maxlen=WIN)
    corr_free = correction_inactive()

    def progress():
        el = time.time() - st["t0"]
        rate = (st["sent"] + st["skipped"]) / el if el > 0 else 0
        left = st["total"] - st["sent"] - st["skipped"]
        st["eta_s"] = int(left / rate) if rate > 0 else None
        c.execute("INSERT OR REPLACE INTO meta VALUES ('v3_model_progress_UNSUPPORTED_ADDITION', ?)",
                  (json.dumps(dict(st, updated=time.time())),))
        c.commit()

    def one(task, slot):
        try:
            if not hasattr(tl, "c"):
                tl.c = C.connect(readonly=True)
            spec, why = M.prepare(tl.c, task[:6])
        except Exception as err:
            return task, None, f"prepare_error:{type(err).__name__}", None
        if spec is None:
            return task, None, why, None
        spec.update(template="generic", prompt_version=PV, _corr_slot=slot)
        return task, spec, None, M.run_task(spec, None, None)

    def record(task, spec, why, res):
        tid = task[0]
        if spec is None:
            st["skipped"] += 1
            c.execute("INSERT OR REPLACE INTO model_runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                      ("ua:" + tid, PV, "skipped", why, 0, 0, 0, None, None, time.time()))
            if why == "pdf_unreadable" and not os.path.exists(task[3]):
                st["stopped"] = "source volume unavailable"
            return
        att = res.get("attempts") or [{}]
        pt = sum(x.get("prompt_tokens") or 0 for x in att)
        ct = sum(x.get("completion_tokens") or 0 for x in att)
        st["tokens"] += pt + ct
        st["sent"] += 1
        v, reasons, patch = res.get("verdict", "failed"), list(res.get("reasons") or []), None
        if v == "accepted":
            frag, new = spec["fragment"], res["corrected"]
            b, af = defects(frag), defects(new)
            p0, p1 = precision(frag, spec["source"]), precision(new, spec["source"])
            r2 = v1to2.get(task[1])
            t2 = v2text.get(r2, "")
            k = t2.find(frag)
            if any(af[x] > b[x] for x in b):
                v, reasons = "rejected", ["v3_gate:new_defects"]
            elif p0 is not None and p1 is not None and p1 < p0:
                v, reasons = "rejected", ["v3_gate:source_precision_decreased"]
            elif k < 0 or t2.find(frag, k + 1) >= 0:
                v, reasons = "rejected", ["v3_gate:fragment_not_unique_in_v2"]
            else:
                patch = {"v2_row": r2, "pos": k, "before": t2[max(0, k - 60):k], "after": t2[k + len(frag):k + len(frag) + 60],
                         "old": frag, "new": new, "precision": [p0, p1], "defects": [b, af], "source_page": spec["source_page"]}
                c.execute("INSERT OR REPLACE INTO patches VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                          ("ua:" + tid, r2, None, "UNSUPPORTED_ADDITION", "model_generic", frag, new,
                           json.dumps({k2: patch[k2] for k2 in ("pos", "before", "after", "precision", "source_page")} |
                                      {"task_id": tid, "prompt_version": PV, "model": "zehnmind-26b-v41"}, ensure_ascii=False),
                           "proposed", None, time.time()))
        reg = v == "rejected" and any(r.split(":")[0] in REGRESSION for r in reasons)
        st["regressions"] += reg
        st[v if v in ("accepted", "rejected") else "failed"] += 1
        if v in ("accepted", "rejected"):
            window.append((v == "accepted", reg))
        c.execute("INSERT OR REPLACE INTO model_runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                  ("ua:" + tid, PV, v, ";".join(reasons)[:500], pt, ct, sum(x.get("latency") or 0 for x in att),
                   (att[-1].get("content") or att[-1].get("error") or "")[:12000], json.dumps(patch, ensure_ascii=False) if patch else None,
                   time.time()))

    def phase(items, conc):
        st["concurrency"] = conc
        it = iter(items)
        with ThreadPoolExecutor(conc) as ex:
            fut, slots = {}, list(range(conc))
            while True:
                while slots and not st["stopped"] and st["tokens"] < a.max_tokens:
                    t = next(it, None)
                    if t is None:
                        break
                    s = slots.pop()
                    fut[ex.submit(one, t, s >= 16 and corr_free)] = s
                if not fut:
                    break
                dn, _ = wait(set(fut), timeout=2, return_when=FIRST_COMPLETED)
                for f in dn:
                    slots.append(fut.pop(f))
                    with lk:
                        record(*f.result())
                with lk:
                    n = len(window)
                    if n >= 60:
                        acc = sum(x for x, _ in window) / n
                        rg = sum(r for _, r in window) / n
                        if acc < STOP_ACC or rg > STOP_REG:
                            st["stopped"] = f"rolling gate: acceptance {acc:.2f}, regression {rg:.2f} over {n}"
                    progress()
    phase(tasks[:a.pilot], a.pilot_concurrency)
    nv = st["accepted"] + st["rejected"]
    acc = st["accepted"] / nv if nv else 0
    reg = st["regressions"] / max(1, st["sent"])
    log(f"pilot: {st}")
    if nv >= 20 and acc >= STOP_ACC and reg <= STOP_REG and not st["stopped"]:
        st["phase"] = "scaling"
        phase(tasks[a.pilot:], a.concurrency if corr_free else min(16, a.concurrency))
    elif not st["stopped"]:
        st["stopped"] = f"pilot gate failed: acceptance {acc:.2f}, regression {reg:.2f}, decided {nv}"
    st["phase"] = "stopped" if st["stopped"] else "completed"
    st["concurrency"] = 0
    progress()
    log(f"final: {st}")


if __name__ == "__main__":
    main()
