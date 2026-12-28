#!/usr/bin/env python3
"""V3-RULES-v1.0: deterministic, text-only repairs applied on top of the frozen V2 text.

Every rule returns (new_text, Counter(category -> n)). No rule deletes content. Changes are accepted
only with explicit evidence: Uzbek lexicon support, row/document language context, or an established
document-level legacy-font mapping. Math, code, URLs and e-mail addresses are protected spans."""
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
import v2_rules as R  # noqa: E402
from uzbek_corpus.pipeline import quality_recovery as qr  # noqa: E402
from uzbek_corpus.validators import text_normalizer as tn  # noqa: E402

RULES_VERSION = "V3-RULES-v1.1"
UZ_LATIN_ROWS = ("uzbek_latin", "uzbek_mixed", "bilingual_uzbek_russian", "bilingual_uzbek_english",
                 "bilingual_uzbek_arabic")

# ----------------------------------------------------------------------------- protected spans
_MATH_URL = (r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$[^$\n]+\$|```[\s\S]*?```"
             r"|(?:https?://|www\.)\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
PROTECT_STRICT = re.compile(_MATH_URL + r"|`[^`\n]+`")
PROTECT_NO_INLINE_CODE = re.compile(_MATH_URL)
BACKTICK = re.compile(r"`")
BACKTICK_APOS = re.compile(r"(?<=[A-Za-z\u0400-\u04ff])`(?=[A-Za-z\u0400-\u04ff])")


def _protect_for(p):
    """Inline `code` protection is dropped when every backtick sits between two letters (o`zbek):
    then the backticks are apostrophes, not code delimiters."""
    n = len(BACKTICK.findall(p))
    if n and n == len(BACKTICK_APOS.findall(p)):
        return PROTECT_NO_INLINE_CODE
    return PROTECT_STRICT


def outside(p, fn, protect=None):
    protect = protect or _protect_for(p)
    out, pos, n = [], 0, Counter()
    for m in protect.finditer(p):
        t, k = fn(p[pos:m.start()])
        out += [t, m.group()]
        n.update(k)
        pos = m.end()
    t, k = fn(p[pos:])
    out.append(t)
    n.update(k)
    return "".join(out), n


# ----------------------------------------------------------------------------- apostrophes
APOS = "'`‘’´ʼ\x91\x92\x97"                 # \x91 \x92 \x97: C1 controls left by cp1252 quote bytes
TOKEN = re.compile(rf"[A-Za-z\u0400-\u04ffʻ{APOS}]+")
OG = re.compile(rf"([OoGg])[{APOS}](?=[A-Za-zʻʼ])")
CYR_HOMO = dict(zip("аеорсухіјАВЕКМНОРСТХІЈ", "aeopcyxijABEKMHOPCTXIJ"))
FOREIGN = re.compile(r"^(?:O[\W_]?(?:Brien|Connor|Neill|Reilly|Hara|Donnell|Keefe|Neal|Sullivan|Toole)|o'clock)$", re.I)


def _known(w):
    return qr.known(w.lower())


def _tutuq_target(pre, rest):
    key = pre.casefold()
    roots = tn._TUTUQ_ROOTS.get(key, ())
    r = rest.casefold()
    return bool(roots) and any(r.startswith(x) and tn._UZ_FLEXION.fullmatch(r[len(x):]) for x in roots)


def _fix_token(tok, strong):
    """Return (fixed_token, category) or (tok, None). strong = Uzbek Latin context at row level."""
    if FOREIGN.match(tok) or not any(c in APOS for c in tok):
        return tok, None
    base, cat = tok, "APOSTROPHE"
    has_cyr = any("\u0400" <= c <= "\u04ff" for c in tok)
    if has_cyr:                                       # Cyrillic homoglyphs inside a Latin word (Кo'p, оg'ir)
        if not all(c in CYR_HOMO for c in tok if "\u0400" <= c <= "\u04ff"):
            return tok, None
        if not any("a" <= c.lower() <= "z" for c in tok if c not in CYR_HOMO):
            return tok, None
        base, cat = "".join(CYR_HOMO.get(c, c) for c in tok), "APOSTROPHE+SCRIPT"

    cur = [base]

    def rep(m):
        l = m.group(1)
        s = m.start()
        pre = cur[0][:s + 1]
        rest = cur[0][m.end():]
        if _tutuq_target(pre, rest):
            return l + "ʼ"
        if l in "Gg" or s == 0:
            return l + "ʻ"
        a, b = _known(pre + "ʻ" + rest), _known(pre + "ʼ" + rest)
        if a >= 1 and a > b:
            return l + "ʻ"
        if b >= 1 and b > a:
            return l + "ʼ"
        return m.group()
    new = base
    for _ in range(3):
        cur[0] = new
        nxt = OG.sub(rep, new)
        if nxt == new:
            break
        new = nxt
    # Tutuq after a vowel (maʼno, taʼlim): lexical roots only
    new = re.sub(rf"(?<=[AEIUaeiu])[{APOS}](?=[a-z])",
                 lambda m, w=new: "ʼ" if _tutuq_target(w[:m.start()], w[m.end():]) else m.group(), new)
    if new == tok:
        return tok, None
    if any(c in "\x91\x92\x97" for c in tok):
        cat = "CONTROL_APOSTROPHE"
    lex = _known(new) >= 1
    if has_cyr or not strong or cat == "CONTROL_APOSTROPHE":
        if not lex:                                   # weak context or script change: lexicon must confirm
            return tok, None
    return new, cat


def fix_apostrophes(p, ptype, row_lang):
    if ptype == "code":
        return p, Counter()
    strong = (row_lang in UZ_LATIN_ROWS or bool(R.UZ_MARKERS.search(p))) and ptype != "formula"

    def seg(s):
        n = Counter()

        def rep(m):
            new, cat = _fix_token(m.group(), strong)
            if cat:
                n[cat] += 1
            return new
        return TOKEN.sub(rep, s), n
    return outside(p, seg)


# ----------------------------------------------------------------------------- Roman numerals typed in Cyrillic
ROMAN = re.compile(r"(?<![A-Za-z\u0400-\u04ff])[IVXІХ]{1,7}(?![A-Za-z\u0400-\u04ff])")


def fix_roman(p, ptype):
    n = Counter()

    def rep(m):
        t = m.group()
        if re.search(r"[А-ЯЁЎҚҒҲA-Z]\.$", p[max(0, m.start() - 2):m.start()]) or \
                re.match(r"\.\s?[А-ЯЁЎҚҒҲ]\.", p[m.end():m.end() + 4]):
            return t                                  # initials (Ф.И.І, И.І.Каримов), not a numeral
        if "І" not in t:                              # needs the unambiguous Cyrillic І (not an Uzbek/Russian letter)
            return t
        if not re.fullmatch(r"(?:X{0,3}|ХX{0,2})?(?:IX|IV|V?I{0,3})", t.replace("І", "I").replace("Х", "X")):
            return t
        n["ROMAN_NUMERAL_SCRIPT"] += 1
        return t.replace("І", "I").replace("Х", "X")
    return ROMAN.sub(rep, p), n


# ----------------------------------------------------------------------------- legacy Uzbek Cyrillic font slots
def fix_legacy(p, ptype, doc_established):
    """CP1251 legacy slots (і=қ, ґ=ў, І=ғ, µ=ҳ, Ј=Қ, ¤=Ў, Ґ=Ҳ). Per word: decoded word must be in the lexicon
    while the original is not; with an established document-level mapping, all candidate words decode."""
    if ptype not in R.TEXTUAL and ptype != "table":
        return p, Counter()
    n = Counter()
    out, pos = [], 0
    for s, e, orig, dec, kind in qr.legacy_candidates(p):
        if s < pos or kind != "cp1251":
            continue
        ok = len(dec) >= 3 and _known(dec) >= 1 and _known(orig) == 0
        if not ok and doc_established and len(dec) >= 2 and _known(orig) == 0:
            ok = True
        if ok:
            out += [p[pos:s], dec]
            pos = e
            n["LEGACY_FONT_DOC" if doc_established and _known(dec) < 1 else "LEGACY_FONT_LEXICON"] += 1
    out.append(p[pos:])
    return "".join(out), n


# ----------------------------------------------------------------------------- control characters
_BS_CMDS = {"beth", "beta", "bar", "bf", "binom", "boldsymbol", "begin", "bot", "bullet", "big", "bigg", "Big",
            "Bigg", "backslash", "bmod", "bigcup", "bigcap", "bigoplus", "bigotimes", "breve", "boxed"}


def fix_controls(p, ptype):
    """\\x08 followed by the rest of a known LaTeX command -> \\command (JSON "\\b" escape damage).
    All other control characters are left in place (reported as unresolved), never deleted."""
    n = Counter()

    def rep(m):
        cmd = "b" + m.group(1)
        if cmd in _BS_CMDS:
            n["CONTROL_LATEX_ESCAPE"] += 1
            return "\\" + cmd
        return m.group()
    return re.sub(r"\x08([A-Za-z]+)", rep, p), n


# ----------------------------------------------------------------------------- mixed-script words
C2L = {"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j", "з": "z", "и": "i", "й": "y",
       "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
       "х": "x", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "ʼ", "ь": "", "э": "e", "ю": "yu", "я": "ya",
       "ў": "oʻ", "қ": "q", "ғ": "gʻ", "ҳ": "h", "і": "i", "ы": "i"}
L2C_DI = [("o'", "ў"), ("oʻ", "ў"), ("o`", "ў"), ("o‘", "ў"), ("g'", "ғ"), ("gʻ", "ғ"), ("g`", "ғ"), ("g‘", "ғ"),
          ("sh", "ш"), ("ch", "ч"), ("yo", "ё"), ("yu", "ю"), ("ya", "я")]
L2C = {"a": "а", "b": "б", "c": "с", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "ҳ", "i": "и", "j": "ж", "k": "к",
       "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "қ", "r": "р", "s": "с", "t": "т", "u": "у", "v": "в",
       "x": "х", "y": "й", "z": "з", "'": "ъ", "ʼ": "ъ", "`": "ъ", "’": "ъ", "w": "в"}
MIXTOK = re.compile(rf"[A-Za-z\u0400-\u04ffʻ{APOS}]+")


def _case_like(src, out):
    letters = [c for c in src if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(letters) > 1:
        return out.upper()
    if letters and letters[0].isupper():
        return out[:1].upper() + out[1:]
    return out


def _to_lat(w):
    return "".join(C2L.get(c, c) for c in w.lower())


def _to_cyr(w):
    s = w.lower()
    outs = {""}
    i = 0
    while i < len(s):
        di = next(((a, b) for a, b in L2C_DI if s.startswith(a, i)), None)
        nxt = set()
        for o in outs:
            if di:
                nxt.add(o + di[1])
                if di[0] in ("yo", "yu", "ya", "sh", "ch"):     # also the split reading (й+о, с+ҳ ...)
                    nxt.add(o + L2C.get(di[0][0], di[0][0]) + L2C.get(di[0][1], di[0][1]))
            else:
                ch = s[i]
                nxt.add(o + L2C.get(ch, ch))
                if ch == "h":
                    nxt.add(o + "х")
                if ch == "f":                             # legacy fonts render Ғ with a Latin F glyph
                    nxt.add(o + "ғ")
                if ch == "e" and i == 0:
                    nxt.add(o + "э")
        outs = set(sorted(nxt)[:64])
        i += len(di[0]) if di else 1
    return outs


def _lat_cands(t):
    base = _to_lat(t)
    norm = re.sub(rf"([og])[{APOS}]", r"\1ʻ", base)
    norm = re.sub(rf"[{APOS}]", "ʼ", norm)
    return {base, norm}


def fix_mixed_script(p, ptype, row_lang=""):
    """A word mixing Latin and Cyrillic letters (orqали, yordамида, bilаn) is rewritten entirely in the paragraph's
    dominant script only when the result is a known word (lexicon count >= 2); otherwise it is left as is."""
    if ptype not in R.TEXTUAL and ptype != "table":
        return p, Counter()
    toks = MIXTOK.findall(p)
    mixed = [t for t in toks if re.search(r"[A-Za-z]", t) and re.search(r"[\u0400-\u04ff]", t)]
    if not mixed:
        return p, Counter()
    rest = " ".join(t for t in toks if t not in mixed)
    cyr = len(re.findall(r"[\u0400-\u04ff]", rest))
    lat = len(re.findall(r"[A-Za-z]", rest))
    dom = "cyr" if cyr > 1.5 * lat and cyr >= 20 else "lat" if lat > 1.5 * cyr and lat >= 20 else None
    if dom is None:                                   # no paragraph evidence: the row language decides, else skip
        dom = "lat" if row_lang == "uzbek_latin" else "cyr" if row_lang == "uzbek_cyrillic" else None
    if dom is None:
        return p, Counter()
    n = Counter()

    def best(cands):
        sc = sorted(((_known(x), x) for x in cands if x), reverse=True)
        return sc[0] if sc else (0, None)

    def rep(m):
        t = m.group()
        if not (re.search(r"[A-Za-z]", t) and re.search(r"[\u0400-\u04ff]", t)) or len(re.findall(r"\w", t)) < 3:
            return t
        if m.start() > 0 and m.string[m.start() - 1] == "\\":
            return t                                  # escape remnants (\n, \t) are not words
        kl, wl = best(_lat_cands(t))
        kc, wc = best(_to_cyr(t))
        if dom == "lat" and kl >= 2:
            new = wl
        elif dom == "cyr" and kc >= 2:
            new = wc
        else:
            return t
        n["MIXED_SCRIPT_WORD"] += 1
        return _case_like(t, new)
    return outside(p, lambda s: (MIXTOK.sub(rep, s), Counter()))[0], n


# ----------------------------------------------------------------------------- driver
def apply(text, row_lang, doc_legacy=False):
    out, tot = [], Counter()
    for p in text.split("\n\n"):
        pt = R.para_type(p)
        for fn in (lambda x: fix_controls(x, pt), lambda x: fix_roman(x, pt),
                   lambda x: fix_legacy(x, pt, doc_legacy), lambda x: fix_mixed_script(x, pt, row_lang),
                   lambda x: fix_apostrophes(x, pt, row_lang)):
            q, k = fn(p)
            if q != p:
                p = q
                tot.update(k)
        out.append(p)
    return "\n\n".join(out), tot
