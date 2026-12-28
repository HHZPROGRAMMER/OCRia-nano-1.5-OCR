#!/usr/bin/env python3
"""V3 PUA source evidence: per (PDF, font, PUA code point) -> Unicode, established from the source PDF itself.

For every page of every V2 row that still contains PUA, the PDF text trace gives the font and glyph id that
produced each PUA code point. Two independent mappings are derived:
  * glyph_name   - the embedded font program's glyph name (fontTools AGL: 'parenlefttp', 'uni2032', 'theta1')
  * font_encoding- the font's standard encoding (Adobe Symbol for Symbol/SymbolMT fonts; Adobe-PUA F8E5-F8FE)
A mapping is VERIFIED when the two agree, or when only one exists and it is unambiguous for that font.
Conflicts are recorded and never applied. The same code point in a different font is a different key.
Runs in the ocr_benchmark env (fontTools + PyMuPDF 1.26/2.2); read-only on the PDFs."""
import io, json, re, sqlite3, sys, time, unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fitz
from fontTools import agl
from fontTools.ttLib import TTFont

W = Path(__file__).resolve().parent.parent
DB = W / "checkpoints" / "v3.sqlite"
PROV = W / "final_dataset" / "v2" / "section_provenance.jsonl"
VERSION = "V3-FONTMAP-v1.0"

# Adobe Symbol encoding -> Unicode (modern code points; NFC-stable choices, e.g. U+27E8 instead of U+2329)
SYMBOL = {0x20: " ", 0x21: "!", 0x22: "∀", 0x23: "#", 0x24: "∃", 0x25: "%", 0x26: "&", 0x27: "∋", 0x28: "(", 0x29: ")",
          0x2A: "∗", 0x2B: "+", 0x2C: ",", 0x2D: "−", 0x2E: ".", 0x2F: "/", 0x3A: ":", 0x3B: ";", 0x3C: "<", 0x3D: "=",
          0x3E: ">", 0x3F: "?", 0x40: "≅", 0x41: "Α", 0x42: "Β", 0x43: "Χ", 0x44: "Δ", 0x45: "Ε", 0x46: "Φ", 0x47: "Γ",
          0x48: "Η", 0x49: "Ι", 0x4A: "ϑ", 0x4B: "Κ", 0x4C: "Λ", 0x4D: "Μ", 0x4E: "Ν", 0x4F: "Ο", 0x50: "Π", 0x51: "Θ",
          0x52: "Ρ", 0x53: "Σ", 0x54: "Τ", 0x55: "Υ", 0x56: "ς", 0x57: "Ω", 0x58: "Ξ", 0x59: "Ψ", 0x5A: "Ζ", 0x5B: "[",
          0x5C: "∴", 0x5D: "]", 0x5E: "⊥", 0x5F: "_", 0x61: "α", 0x62: "β", 0x63: "χ", 0x64: "δ", 0x65: "ε", 0x66: "φ",
          0x67: "γ", 0x68: "η", 0x69: "ι", 0x6A: "ϕ", 0x6B: "κ", 0x6C: "λ", 0x6D: "μ", 0x6E: "ν", 0x6F: "ο", 0x70: "π",
          0x71: "θ", 0x72: "ρ", 0x73: "σ", 0x74: "τ", 0x75: "υ", 0x76: "ϖ", 0x77: "ω", 0x78: "ξ", 0x79: "ψ", 0x7A: "ζ",
          0x7B: "{", 0x7C: "|", 0x7D: "}", 0x7E: "∼", 0xA1: "ϒ", 0xA2: "′", 0xA3: "≤", 0xA4: "⁄", 0xA5: "∞", 0xA6: "ƒ",
          0xA7: "♣", 0xA8: "♦", 0xA9: "♥", 0xAA: "♠", 0xAB: "↔", 0xAC: "←", 0xAD: "↑", 0xAE: "→", 0xAF: "↓", 0xB0: "°",
          0xB1: "±", 0xB2: "″", 0xB3: "≥", 0xB4: "×", 0xB5: "∝", 0xB6: "∂", 0xB7: "•", 0xB8: "÷", 0xB9: "≠", 0xBA: "≡",
          0xBB: "≈", 0xBC: "…", 0xBD: "⏐", 0xBE: "⎯", 0xBF: "↵", 0xC0: "ℵ", 0xC1: "ℑ", 0xC2: "ℜ", 0xC3: "℘", 0xC4: "⊗",
          0xC5: "⊕", 0xC6: "∅", 0xC7: "∩", 0xC8: "∪", 0xC9: "⊃", 0xCA: "⊇", 0xCB: "⊄", 0xCC: "⊂", 0xCD: "⊆", 0xCE: "∈",
          0xCF: "∉", 0xD0: "∠", 0xD1: "∇", 0xD2: "®", 0xD3: "©", 0xD4: "™", 0xD5: "∏", 0xD6: "√", 0xD7: "⋅", 0xD8: "¬",
          0xD9: "∧", 0xDA: "∨", 0xDB: "⇔", 0xDC: "⇐", 0xDD: "⇑", 0xDE: "⇒", 0xDF: "⇓", 0xE0: "◊", 0xE1: "⟨", 0xE2: "®",
          0xE3: "©", 0xE4: "™", 0xE5: "∑", 0xE6: "⎛", 0xE7: "⎜", 0xE8: "⎝", 0xE9: "⎡", 0xEA: "⎢", 0xEB: "⎣", 0xEC: "⎧",
          0xED: "⎨", 0xEE: "⎩", 0xEF: "⎪", 0xF1: "⟩", 0xF2: "∫", 0xF3: "⌠", 0xF4: "⎮", 0xF5: "⌡", 0xF6: "⎞", 0xF7: "⎟",
          0xF8: "⎠", 0xF9: "⎤", 0xFA: "⎥", 0xFB: "⎦", 0xFC: "⎫", 0xFD: "⎬", 0xFE: "⎭"}
SYMBOL.update({0x30 + i: str(i) for i in range(10)})
# Adobe corporate PUA (AGL) for Symbol extension pieces -> standard Unicode
ADOBE_PUA = {0xF8E6: "⏐", 0xF8E7: "⎯", 0xF8E8: "®", 0xF8E9: "©", 0xF8EA: "™", 0xF8EB: "⎛", 0xF8EC: "⎜", 0xF8ED: "⎝",
             0xF8EE: "⎡", 0xF8EF: "⎢", 0xF8F0: "⎣", 0xF8F1: "⎧", 0xF8F2: "⎨", 0xF8F3: "⎩", 0xF8F4: "⎪", 0xF8F5: "⎮",
             0xF8F6: "⎞", 0xF8F7: "⎟", 0xF8F8: "⎠", 0xF8F9: "⎤", 0xF8FA: "⎥", 0xF8FB: "⎦", 0xF8FC: "⎫", 0xF8FD: "⎬",
             0xF8FE: "⎭"}
# Wingdings: only glyphs whose identity is unambiguous (bullets / check marks)
WINGDINGS = {0x6C: "●", 0x6E: "■", 0x71: "❑", 0x76: "❖", 0xA7: "▪", 0xD8: "➢", 0xFC: "✔", 0xFB: "✘"}
# visually/semantically identical alternatives that must not be reported as conflicts
EQUIV = {"∆": "Δ", "Ω": "Ω", "µ": "μ", "-": "−", "·": "⋅", "∙": "⋅", "*": "∗", "~": "∼", "/": "⁄", "〈": "⟨", "〉": "⟩",
         "φ": "ϕ", "′": "′", "ϴ": "ϑ"}


def is_pua(u):
    return 0xE000 <= u <= 0xF8FF or u >= 0xF0000


def family(name):
    n = re.sub(r"^[A-Z]{6}\+", "", name or "").lower()
    if "wingding" in n:
        return "wingdings"
    if "symbol" in n and not any(x in n for x in ("euclid", "extra", "mt extra", "math")):
        return "symbol"
    return "other:" + re.sub(r"[,\-].*", "", n)


def table_target(fam, cp):
    if cp in ADOBE_PUA and fam == "symbol":
        return ADOBE_PUA[cp]
    code = cp - 0xF000 if 0xF000 <= cp <= 0xF0FF else (cp if cp < 0x100 else None)
    if code is None:
        return None
    return (SYMBOL if fam == "symbol" else WINGDINGS if fam == "wingdings" else {}).get(code)


def name_target(gname):
    if not gname or re.fullmatch(r"(?:glyph|g|cid|index|\.notdef)\d*|\.notdef|uniF[0-8][0-9A-F]{2}|u?F[0-8][0-9A-F]{2}", gname, re.I):
        return None
    try:
        u = agl.toUnicode(gname)
    except Exception:
        return None
    if not u or len(u) != 1:
        return None
    cp = ord(u)
    if cp in ADOBE_PUA:
        return ADOBE_PUA[cp]
    if is_pua(cp) or unicodedata.category(u) in ("Cc", "Cn", "Co"):
        return None
    return u


def norm_eq(c):
    return EQUIV.get(c, c)


def glyph_names(doc, page):
    """font name (without subset tag) -> list(gid -> glyph name) for the page's embedded TrueType/OpenType fonts."""
    out = {}
    for xref, ext, typ, base, name, enc, *_ in page.get_fonts(full=True):
        key = re.sub(r"^[A-Z]{6}\+", "", base)
        if key in out or ext not in ("ttf", "otf", "cff"):
            continue
        try:
            buf = doc.extract_font(xref)[3]
            f = TTFont(io.BytesIO(buf), lazy=True, fontNumber=0)
            out[key] = f.getGlyphOrder()
        except Exception:
            out[key] = None
    return out


def work(item):
    pdf, pages = item
    occ, gid_names = Counter(), defaultdict(Counter)
    try:
        doc = fitz.open(pdf)
    except Exception as e:
        return pdf, None, f"unreadable:{type(e).__name__}"
    gcache = {}
    for pno in sorted(pages):
        if not 1 <= pno <= len(doc):
            continue
        page = doc[pno - 1]
        try:
            spans = page.get_texttrace()
        except Exception:
            continue
        need = any(is_pua(ch[0]) for sp in spans for ch in sp["chars"])
        if not need:
            continue
        for k, v in glyph_names(doc, page).items():
            gcache.setdefault(k, v)
        for sp in spans:
            font = re.sub(r"^[A-Z]{6}\+", "", sp["font"])
            for ch in sp["chars"]:
                u, gid = ch[0], ch[1]
                if is_pua(u):
                    occ[(pno, font, u)] += 1
                    order = gcache.get(font)
                    gname = order[gid] if order and 0 <= gid < len(order) else None
                    gid_names[(font, u)][gname] += 1
    doc.close()
    return pdf, (occ, gid_names), None


def decide(font, cp, names):
    fam = family(font)
    tt = table_target(fam, cp)
    gn = [n for n, _ in names.most_common()]
    nts = {name_target(n) for n in gn} - {None}
    nt = nts.pop() if len(nts) == 1 else None
    if len({norm_eq(x) for x in ({nt} | nts) - {None}}) > 1:
        return None, "conflict:glyph_names", gn[:3]
    if tt and nt:
        if norm_eq(tt) == norm_eq(nt):
            return tt, "glyph_name+font_encoding", gn[:3]
        return None, f"conflict:{tt}|{nt}", gn[:3]
    if nt:
        return nt, "glyph_name", gn[:3]
    if tt:
        return tt, "font_encoding:" + fam, gn[:3]
    return None, "unmapped:" + fam, gn[:3]


def main():
    c = sqlite3.connect(DB, timeout=60)
    c.executescript("""CREATE TABLE IF NOT EXISTS font_occ(pdf TEXT, page INTEGER, font TEXT, codepoint INTEGER, n INTEGER,
                       PRIMARY KEY(pdf, page, font, codepoint));
                       CREATE TABLE IF NOT EXISTS font_maps(map_key TEXT PRIMARY KEY, pdf TEXT, font TEXT, codepoint INTEGER,
                       target TEXT, method TEXT, support INTEGER, conflicts INTEGER, verified INTEGER);""")
    try:
        c.execute("ALTER TABLE font_maps ADD COLUMN glyph_names TEXT")
    except sqlite3.OperationalError:
        pass
    rows = {r[0] for r in c.execute("SELECT DISTINCT v2_row FROM findings WHERE code='PUA'")}
    want = defaultdict(set)
    for line in open(PROV, encoding="utf-8"):
        d = json.loads(line)
        if d["v2_row_index"] in rows:
            want[d["pdf_path"]].update(range(d["page_start"], d["page_end"] + 1))
    done = {r[0] for r in c.execute("SELECT DISTINCT pdf FROM font_maps")}
    items = [(p, pg) for p, pg in want.items() if p not in done]
    print(f"{len(want)} PDFs with PUA rows, {len(items)} to process, {sum(len(v) for v in want.values())} pages", flush=True)
    t0, n = time.time(), 0
    with ProcessPoolExecutor(10) as ex:
        for pdf, res, err in ex.map(work, items, chunksize=1):
            n += 1
            if err:
                c.execute("INSERT OR REPLACE INTO font_maps VALUES (?,?,?,?,?,?,?,?,?,?)",
                          (pdf + "|ERR", pdf, None, None, None, err, 0, 0, 0, None))
                c.commit()
                continue
            occ, names = res
            c.executemany("INSERT OR REPLACE INTO font_occ VALUES (?,?,?,?,?)",
                          [(pdf, p, f, u, k) for (p, f, u), k in occ.items()])
            sup = Counter()
            for (p, f, u), k in occ.items():
                sup[(f, u)] += k
            for (f, u), k in sup.items():
                tgt, method, gn = decide(f, u, names[(f, u)])
                c.execute("INSERT OR REPLACE INTO font_maps VALUES (?,?,?,?,?,?,?,?,?,?)",
                          (f"{pdf}|{f}|{u}", pdf, f, u, tgt, method, k, int(method.startswith("conflict")),
                           int(tgt is not None), json.dumps(gn)))
            if not occ:
                c.execute("INSERT OR REPLACE INTO font_maps VALUES (?,?,?,?,?,?,?,?,?,?)",
                          (pdf + "|NONE", pdf, None, None, None, "no_pua_in_source_pages", 0, 0, 0, None))
            c.commit()
            if n % 50 == 0:
                print(f"{n}/{len(items)} PDFs {time.time() - t0:.0f}s", flush=True)
    s = dict(c.execute("SELECT method, SUM(support) FROM font_maps GROUP BY method"))
    c.execute("INSERT OR REPLACE INTO meta VALUES ('fontmap', ?)", (json.dumps({"version": VERSION, "by_method": s,
                                                                           "seconds": round(time.time() - t0)}),))
    c.commit()
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
