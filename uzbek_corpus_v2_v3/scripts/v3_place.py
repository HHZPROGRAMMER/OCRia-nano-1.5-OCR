#!/usr/bin/env python3
"""Deterministic placement of known omitted source runs (no inference).

For a model candidate (v3_pagecheck --candidates-only) the run is inserted only when the 3 source tokens before
AND the 3 source tokens after the run each occur exactly once in the V2 window and are adjacent there (gap 0), or
the gap tokens are all contained in the run itself (a partial copy that the verbatim source run replaces).
Tables / numeric runs are excluded. Writes patches(method='python_place3'); candidate state -> python_placed."""
import json, re, sqlite3, sys, time
from collections import Counter
from pathlib import Path

W = Path(__file__).resolve().parent.parent
DB = W / "checkpoints" / "v3.sqlite"
TOK = re.compile(r"[^\W_]+")
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
from uzbek_corpus.pipeline.quality_recovery import known   # noqa: E402


def spans(t):
    return [(m.group().casefold(), m.start(), m.end()) for m in TOK.finditer(t)]


def aposnorm(x):
    x = re.sub(r"(?i)([og])['`’‘ʼ]", r"\1ʻ", x)
    return re.sub(r"['`’‘]", "ʼ", x).casefold()


def classify(p):
    w = p["v2_window"]
    if w.count("|") > 6 or sum(ch.isdigit() for ch in p["source_run"]) > 0.15 * max(1, len(p["source_run"])):
        return "table_or_numeric", None
    ws = spans(w)
    wt = [x[0] for x in ws]
    b = [x[0] for x in spans(p["src_before"])][-3:]
    a = [x[0] for x in spans(p["src_after"])][:3]
    if len(b) < 3 or len(a) < 3:
        return "short_context", None
    ib = [i for i in range(len(wt) - 2) if wt[i:i + 3] == b]
    ia = [i for i in range(len(wt) - 2) if wt[i:i + 3] == a]
    if len(ib) == 1 and len(ia) == 1:
        gap = ia[0] - (ib[0] + 3)
        if gap == 0:
            return "gap0", (ws, ib[0] + 3, ia[0])
        if 0 < gap <= 5:
            run = {x[0] for x in spans(p["source_run"])}
            if all(t in run for t in wt[ib[0] + 3:ia[0]]):
                return "gap_subset", (ws, ib[0] + 3, ia[0])
            return "gap_other", None
        return "anchors_far", None
    if ib or ia:
        return "one_anchor_or_repeated", None
    return "no_anchor", None


INITIAL = re.compile(r"(?:\b[A-ZА-ЯЁЎҚҒҲ]\.\s*){1,3}$")
V2J = W / "final_dataset" / "v2" / "uzbek_corpus_active_phase_v2.jsonl"


def seam_ok(w, s0, e0):
    """Reject insertion points inside brackets/quotes, between initials and a surname, or inside a word/number."""
    left = w[max(0, s0 - 200):s0]
    line = left.rsplit("\n", 1)[-1]
    if line.count("(") > line.count(")") or line.count("[") > line.count("]") or line.count("«") > line.count("»"):
        return "inside_brackets"
    right = w[e0:e0 + 120].split("\n", 1)[0]
    if right.count("»") > right.count("«"):
        return "inside_brackets"
    if INITIAL.search(left.rstrip()):
        return "after_initials"
    if s0 > 0 and w[s0 - 1].isalnum() and e0 < len(w) and w[e0].isalnum():
        return "inside_token"
    return None


def boundary_ok(w, s0, e0, run):
    """Both seams must be natural boundaries; a mid-sentence seam is never trusted."""
    left = w[:s0].rstrip(" \t")
    r0 = run.strip()
    hyph = left.endswith("-") and r0[:1].islower()
    lb = hyph or left == "" or left.endswith("\n") or bool(re.search(r"[.!?:;»\"”]$", left))
    ra = w[e0:]
    rb = bool(re.search(r"[.!?:;]$", r0)) or ("\n" in w[s0:e0]) or bool(re.match(r"\s*\n", ra)) or \
        (w[max(0, e0 - 1):e0] == "\n")
    return lb and rb


def main():
    c = sqlite3.connect(DB, timeout=60)
    st = Counter()
    c.execute("DELETE FROM patches WHERE method='python_place3'")   # model verdicts stay in model_runs
    rows = {r for (r,) in c.execute("SELECT DISTINCT v2_row FROM model_candidates WHERE category='CONTENT_OMISSION'")}
    v2 = {}
    with open(V2J, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in rows:
                v2[i] = " ".join(x[0] for x in spans(json.loads(line)["text"]))
    for cid, tid, row, pl in c.execute("SELECT cand_id, task_id, v2_row, payload FROM model_candidates "
                                       "WHERE category='CONTENT_OMISSION' AND state IN ('candidate','rejected','python_placed')").fetchall():
        p = json.loads(pl)
        if not p.get("same_column"):
            st["source_run_other_column_or_flow"] += 1
            continue
        rt = [x[0] for x in spans(p["source_run"])]
        aw = [aposnorm(x) for x in re.findall(r"[^\W\d_]+(?:['`’‘ʼʻ][^\W\d_]+)*", p["source_run"])]
        if len(rt) < 6 or " ".join(rt[:5]) in v2.get(row, "") or " ".join(rt[-5:]) in v2.get(row, ""):
            st["run_short_or_already_in_row"] += 1
            continue
        words = [x for x in aw if len(x) >= 4]
        if not words or sum(1 for x in words if known(x)) / len(words) < 0.8:
            st["source_run_noisy_text_layer"] += 1        # native layer has its own OCR errors: do not import them
            continue
        cls, loc = classify(p)
        st[cls] += 1
        if not loc:
            continue
        ws, i_start, i_after = loc
        w = p["v2_window"]
        s0 = ws[i_start][1] if i_start < i_after else ws[i_after][1]
        e0 = ws[i_after][1]                         # replace the gap (empty for gap0) up to the after-anchor
        bad = seam_ok(w, s0, e0) or (None if boundary_ok(w, s0, e0, p["source_run"]) else "not_sentence_or_line_boundary")
        if bad:
            st["seam:" + bad] += 1
            continue
        old = w[s0:e0]
        new = p["source_run"] + " "
        pos = p["v2_window_start"] + s0
        ev = {"pos": pos, "before": w[max(0, s0 - 60):s0], "after": w[e0:e0 + 60], "class": cls,
              "anchor": "unique 3-token source anchors on both sides", "src_tokens": p.get("src_tokens")}
        c.execute("INSERT OR REPLACE INTO patches VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (f"pl:{cid}", row, None, "CONTENT_OMISSION", "python_place3", old, new,
                   json.dumps(ev, ensure_ascii=False), "proposed", None, time.time()))
        c.execute("UPDATE model_candidates SET state='python_placed' WHERE cand_id=?", (cid,))
        st["placed"] += 1
    c.execute("INSERT OR REPLACE INTO meta VALUES ('v3_place', ?)", (json.dumps(st),))
    c.commit()
    print(dict(st))


if __name__ == "__main__":
    main()
