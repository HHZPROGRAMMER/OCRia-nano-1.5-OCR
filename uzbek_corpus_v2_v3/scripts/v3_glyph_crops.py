#!/usr/bin/env python3
"""Render crops of unmapped PUA glyphs (ocr_benchmark env: PyMuPDF texttrace). Local only, no inference.

For every (font, codepoint) without a verified font map, up to 3 occurrences from different PDFs (else pages)
are rendered at 400 dpi with surrounding line context; the glyph is boxed in red. Output: checkpoints/v3_glyph_crops.jsonl"""
import base64, json, re, sqlite3, sys
from collections import defaultdict
from pathlib import Path
import fitz

W = Path(__file__).resolve().parent.parent
DB = W / "checkpoints" / "v3.sqlite"
OUT = W / "checkpoints" / "v3_glyph_crops.jsonl"


def main():
    if not Path("/mnt/external_ssd/Uzbek_Pretraining_Corpus").is_dir():
        sys.exit("source volume not mounted")
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    pairs = c.execute("SELECT font, codepoint, pdf, page, n FROM font_occ o WHERE NOT EXISTS (SELECT 1 FROM font_maps m "
                      "WHERE m.font=o.font AND m.codepoint=o.codepoint AND m.target IS NOT NULL "
                      "AND m.method NOT IN ('conflict','unmapped')) ORDER BY n DESC").fetchall()
    pick = defaultdict(list)
    for font, cp, pdf, page, n in pairs:
        L = pick[(font, cp)]
        if len(L) < 3 and all(x[0] != pdf for x in L):
            L.append((pdf, page))
    for font, cp, pdf, page, n in pairs:          # fill with other pages of the same PDF if needed
        L = pick[(font, cp)]
        if len(L) < 3 and (pdf, page) not in L:
            L.append((pdf, page))
    done = set()
    if OUT.exists():
        done = {(d["font"], d["codepoint"], d["pdf"], d["page"]) for d in map(json.loads, open(OUT, encoding="utf-8"))}
    fo = open(OUT, "a", encoding="utf-8")
    n_ok = 0
    for (font, cp), occs in pick.items():
        for pdf, page in occs:
            if (font, cp, pdf, page) in done:
                continue
            try:
                doc = fitz.open(pdf)
                pg = doc[page - 1]
                hit = None
                for sp in pg.get_texttrace():
                    if re.sub(r"^[A-Z]{6}\+", "", sp["font"]) != font:
                        continue
                    for ch in sp["chars"]:
                        if ch[0] == cp:
                            hit = fitz.Rect(ch[3])
                            break
                    if hit:
                        break
                if not hit or hit.is_empty:
                    continue
                h = max(hit.height, 8)
                clip = fitz.Rect(hit.x0 - 90, hit.y0 - h * 0.9, hit.x1 + 90, hit.y1 + h * 0.9) & pg.rect
                pg.draw_rect(hit + (-1, -1, 1, 1), color=(1, 0, 0), width=0.6)
                png = pg.get_pixmap(dpi=400, clip=clip).tobytes("png")
                line = pg.get_text("text", clip=fitz.Rect(pg.rect.x0, hit.y0 - 1, pg.rect.x1, hit.y1 + 1)).strip()
                line = "".join("⟦?⟧" if ord(x) == cp else x for x in line)[:300]
                fo.write(json.dumps({"font": font, "codepoint": cp, "pdf": pdf, "page": page, "line": line,
                                     "png_b64": base64.b64encode(png).decode()}) + "\n")
                n_ok += 1
                doc.close()
            except Exception as err:
                print("skip", font, hex(cp), type(err).__name__, file=sys.stderr)
    print(json.dumps({"pairs": len(pick), "crops_written": n_ok}))


if __name__ == "__main__":
    main()
