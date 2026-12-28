#!/usr/bin/env python3
"""V3 stage 0: one streaming pass over the frozen V2 JSONL that indexes every residual finding at paragraph
level (same detector definitions as v2_final_audit) into checkpoints/v3.sqlite. Read-only on V2."""
import json, re, sqlite3, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
import v2_rules as R  # noqa: E402
import v2_final_audit as A  # noqa: E402

W = HERE.parent
V2 = W / "final_dataset" / "v2" / "uzbek_corpus_active_phase_v2.jsonl"
DB = W / "checkpoints" / "v3.sqlite"
SCHEMA = """
CREATE TABLE IF NOT EXISTS findings(v2_row INTEGER, para INTEGER, code TEXT, n INTEGER, sample TEXT, ptype TEXT,
    PRIMARY KEY(v2_row, para, code));
CREATE INDEX IF NOT EXISTS f_code ON findings(code);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS patches(patch_id TEXT PRIMARY KEY, v2_row INTEGER, para INTEGER, category TEXT, method TEXT,
    old TEXT, new TEXT, evidence TEXT, state TEXT, reason TEXT, created REAL);
CREATE INDEX IF NOT EXISTS p_row ON patches(v2_row);
CREATE INDEX IF NOT EXISTS p_cat ON patches(category, state);
CREATE TABLE IF NOT EXISTS font_maps(map_key TEXT PRIMARY KEY, pdf TEXT, font TEXT, codepoint INTEGER, target TEXT,
    method TEXT, support INTEGER, conflicts INTEGER, verified INTEGER);
CREATE TABLE IF NOT EXISTS page_checks(task_id TEXT PRIMARY KEY, kind TEXT, v2_row INTEGER, pdf TEXT, page INTEGER,
    result TEXT, detail TEXT, updated REAL);
"""


def ctx(p, m, w=40):
    return p[max(0, m.start() - w): m.end() + w]


def scan(args):
    start, lines = args
    out = []
    for k, line in enumerate(lines):
        i = start + k
        t = json.loads(line)["text"]
        for j, p in enumerate(t.split("\n\n")):
            pt = R.para_type(p)
            f = {}
            ms = list(A.ASCII_APOS.finditer(p))
            if ms:
                f["APOSTROPHE"] = (len(ms), " ‖ ".join(ctx(p, m, 25) for m in ms[:3]))
            ms = list(R.PUA.finditer(p))
            if ms:
                f["PUA"] = (len(ms), " ‖ ".join(f"U+{ord(m.group()):04X}:" + ctx(p, m, 20) for m in ms[:4]))
            if "\ufffd" in p:
                f["FFFD"] = (p.count("\ufffd"), ctx(p, re.search("\ufffd", p), 50))
            ms = list(A.CONTROL.finditer(p))
            if ms:
                f["CONTROL"] = (len(ms), " ‖ ".join(f"U+{ord(m.group()):04X}:" + ctx(p, m, 20) for m in ms[:3]))
            for code, sev in R.detect(p, pt, "uzbek"):
                if sev != "info" and code in ("MOJIBAKE", "LEGACY_FONT_RESIDUE"):
                    f[code] = (1, p[:300])
            if ("$" in p or "\\" in p):
                le = R.latex_errors(p, pt)
                if le:
                    f["LATEX"] = (len(le), json.dumps(sorted(set(map(str, le)))[:8], ensure_ascii=False) + " ‖ " + p[:240])
            for code, (n, s) in f.items():
                out.append((i, j, code, n, s, pt))
    return out


def chunks(size=2000):
    buf, start = [], 0
    with open(V2, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            buf.append(line)
            if len(buf) >= size:
                yield start, buf
                start, buf = i + 1, []
    if buf:
        yield start, buf


def main():
    c = sqlite3.connect(DB)
    c.executescript(SCHEMA)
    if c.execute("SELECT value FROM meta WHERE key='scan'").fetchone():
        print("scan already present; delete meta 'scan' to rescan")
        return
    t0, tot = time.time(), Counter()
    with ProcessPoolExecutor(12) as ex:
        for rows in ex.map(scan, chunks()):
            c.executemany("INSERT OR REPLACE INTO findings VALUES (?,?,?,?,?,?)", rows)
            for r in rows:
                tot[r[2] + ":paras"] += 1
                tot[r[2] + ":count"] += r[3]
    c.execute("INSERT OR REPLACE INTO meta VALUES ('scan', ?)",
              (json.dumps({"v2": str(V2), "v2_size": V2.stat().st_size, "counts": tot, "seconds": round(time.time() - t0)}),))
    c.commit()
    print(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main()
