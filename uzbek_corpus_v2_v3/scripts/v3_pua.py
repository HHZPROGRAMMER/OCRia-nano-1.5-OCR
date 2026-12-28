#!/usr/bin/env python3
"""V3 PUA row maps: for each V2 row with PUA, the code points are mapped only when every font producing that
code point on the row's own source pages has a VERIFIED mapping and all those mappings agree.
Output: patches(category='PUA', method='font_map') with a JSON {codepoint: target} map + evidence per row.
Unresolved code points are recorded with a reason; nothing is deleted."""
import json, sqlite3, sys, time
from collections import Counter, defaultdict
from pathlib import Path

W = Path(__file__).resolve().parent.parent
DB = W / "checkpoints" / "v3.sqlite"
PROV = W / "final_dataset" / "v2" / "section_provenance.jsonl"
sys.path.insert(0, str(W / "scripts"))
from v3_fontmap import EQUIV  # noqa: E402


def main():
    c = sqlite3.connect(DB, timeout=60)
    rows = defaultdict(Counter)
    import re
    for r, s in c.execute("SELECT v2_row, sample FROM findings WHERE code='PUA'"):
        rows[r]  # codepoints come from the row text at build time; here we need the row's page range
    prov = {}
    for line in open(PROV, encoding="utf-8"):
        d = json.loads(line)
        if d["v2_row_index"] in rows:
            prov[d["v2_row_index"]] = (d["pdf_path"], d["page_start"], d["page_end"])
    maps = {(p, f, u): (t, m) for p, f, u, t, m in c.execute(
        "SELECT pdf, font, codepoint, target, method FROM font_maps WHERE font IS NOT NULL")}
    occ = defaultdict(lambda: defaultdict(set))          # pdf -> cp -> {(page, font)}
    for p, pg, f, u, n in c.execute("SELECT pdf, page, font, codepoint, n FROM font_occ"):
        occ[p][u].add((pg, f))
    # font-family propagation: a glyph-name-verified target for the same font name in another PDF
    fam = defaultdict(set)
    for (p, f, u), (t, m) in maps.items():
        if t and m.startswith("glyph_name"):
            fam[(f, u)].add(EQUIV.get(t, t))
    c.execute("DELETE FROM patches WHERE category='PUA' AND method='font_map'")
    stat = Counter()
    for ri, (pdf, ps, pe) in prov.items():
        cps = defaultdict(set)
        for u, places in occ[pdf].items():
            for pg, f in places:
                if ps <= pg <= pe:
                    cps[u].add(f)
        rmap, why = {}, {}
        for u, fonts in cps.items():
            tg = set()
            for f in fonts:
                t, m = maps.get((pdf, f, u), (None, "unmapped"))
                if t is None and len(fam.get((f, u), ())) == 1:
                    t, m = next(iter(fam[(f, u)])), "glyph_name:same_font_other_pdf"
                tg.add(EQUIV.get(t, t) if t else None)
            if None in tg or len(tg) != 1:
                why[u] = "unmapped_font" if None in tg else "fonts_disagree"
                continue
            t = next(iter(tg))
            # keep the exact target of the first font (EQUIV only for agreement)
            f0 = sorted(fonts)[0]
            rmap[u] = maps.get((pdf, f0, u), (t, ""))[0] or t
        stat["rows"] += 1
        stat["rows_with_map"] += bool(rmap)
        c.execute("INSERT OR REPLACE INTO patches VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (f"pua:{ri}", ri, None, "PUA", "font_map", None, json.dumps({str(k): v for k, v in rmap.items()},
                   ensure_ascii=False), json.dumps({"pdf": pdf, "pages": [ps, pe], "unresolved": {str(k): v for k, v in why.items()}}),
                   "proposed", None, time.time()))
    c.commit()
    print(dict(stat))


if __name__ == "__main__":
    main()
