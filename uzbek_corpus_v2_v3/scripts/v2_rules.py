"""V2-RULES-v1: deterministic, auditable, idempotent repairs and evidence-based detectors for V1 rows.

Unit of work: one paragraph (V1 rows join model blocks with blank lines). Paragraph type is inferred
from its own shape (table, formula, code, list, poetry, heading, prose); generic text rules only touch
prose-like paragraphs and never protected spans (math, code, URLs, e-mail). No rule changes a digit.
Every change is logged as {para, rule, n, before, after}. Model output is never replaced by raw OCR.
"""
import hashlib
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
from uzbek_corpus.loop_detection import detect_loop  # noqa: E402
from uzbek_corpus.pipeline import quality_recovery as qr  # noqa: E402
from uzbek_corpus.validators import text_normalizer as tn  # noqa: E402

RULES_VERSION = "V2-RULES-v1.1"
LETTER, TUTUQ = "\u02bb", "\u02bc"

INVISIBLE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u202a-\u202e\u2066-\u2069]")
SOFT_HYPHEN = "\u00ad"
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
PUA = re.compile(r"[\ue000-\uf8ff\U000f0000-\U0010fffd]")
SURROGATE = re.compile(r"[\ud800-\udfff]")
MOJIBAKE = re.compile(r"(?:Ð[\x80-\xbf]|Ñ[\x80-\xbf]|Ã[\x80-\xbf]|Â[\xa0-\xbf]){2,}|[\u00c0-\u00ff]{4,}")
LEAK = re.compile(r'"(?:page|blocks|type|text|issues|continues_[a-z_]+|corrected)"\s*:|```json|</?think>|<\|[a-z_]+\|>'
                  r'|\[/?INST\]|\b(?:NEEDS_[A-Z_]{4,}|LAYOUT_ARTIFACT|READING_ORDER_REVIEW|ARTIFACT_REMOVED)\b'
                  r'|\[(?:PARAGRAPH|HEADING|FORMULA|TABLE|LIST|CAPTION|FOOTNOTE)\]|QUALITY FLAGS'
                  r'|^(?:Here is|Below is) the (?:corrected|fixed)|^Corrected (?:text|output)\s*:', re.M | re.I)
PROTECT = re.compile(r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$[^$\n]+\$|```[\s\S]*?```|`[^`\n]+`"
                     r"|(?:https?://|www\.)\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
LATEX_CMD = re.compile(r"\\[A-Za-z]+")
LIST_LINE = re.compile(r"^\s*(?:[-•●▪◦–—*]\s+|\d{1,3}[.)]\s+|[a-zа-я][.)]\s+)")
PAGE_NUM_PARA = re.compile(r"^[-–—\s]*(\d{1,4})[-–—\s]*$")
CHAPTER = re.compile(r"^(?:(?:\d+|[IVXLCDM]+)\s*[-–.]?\s*)?(?:bob|боб|qism|қисм|bo[ʻ'‘’]?lim|бўлим|глава|раздел|mavzu|мавзу)\b"
                     r"|^(?:\d+|[IVXLCDM]+)[-–]\s*(?:bob|боб|qism|қисм|bo[ʻ'‘’]?lim|бўлим|mavzu|мавзу)\b", re.I)
SUBSEC = re.compile(r"^(?:\d+\.\d+(?:\.\d+)*\.?|§\s*\d+(?:\.\d+)*\.?|\d+\.\d+-§)\s+\S")
CYR_LAT = dict(zip("аеорсухіјАВЕКМНОРСТХІЈ", "aeopcyxijABEKMHOPCTXIJ"))
LAT_CYR = dict(zip("aeopcyxABEKMHOPCTX", "аеорсухАВЕКМНОРСТХ"))
WORD = re.compile(r"[^\W\d_]{2,}(?:[ʻʼ'‘’][^\W\d_]+)*")
CITATION = re.compile(r"\b(?:1[89]\d\d|20[0-2]\d)\b|\b(?:М\.|Т\.|С\.|стр\.|Под ред|Изд|//|№|pp?\.|Vol\.|ISBN)", re.I)
UZ_CYR_MARK = re.compile(r"[ўқғҳЎҚҒҲ]")
RU_ONLY = re.compile(r"[щыэъЩЫЭЪ]")
UZ_LAT_MARK = re.compile(r"(?:[oOgG][ʻ'‘’`]|\b(?:va|bilan|uchun|ham|bu|deb|edi|bo[ʻ']?lib|qilib|kerak)\b)")


def sha(s):
    return hashlib.sha256(s.encode("utf-8", "surrogatepass")).hexdigest()


# ----------------------------------------------------------------------------- paragraph typing
def para_type(p):
    s = p.strip()
    lines = [l for l in s.split("\n") if l.strip()]
    if not lines:
        return "empty"
    if s.startswith("```"):
        return "code"
    if sum(1 for l in lines if l.lstrip().startswith("|")) >= max(2, 0.6 * len(lines)):
        return "table"
    if s.startswith(("$$", "\\[", "\\begin{")) or (len(LATEX_CMD.findall(s)) >= 2 and
                                                    sum(c.isalpha() for c in LATEX_CMD.sub("", s)) < 0.5 * len(s)):
        return "formula"
    if len(lines) >= 2 and sum(1 for l in lines if LIST_LINE.match(l)) >= 0.5 * len(lines):
        return "list"
    if len(lines) >= 3 and tn.detect_poetry_or_columns(s).get("is_poetry"):
        return "poetry"
    if len(lines) == 1 and len(s) <= 160 and not s.endswith((".", ",", ";", ":", "?", "!")):
        return "heading"
    return "prose"


TEXTUAL = {"prose", "heading", "list", "poetry"}


def _outside_protected(text, fn):
    """Apply fn only to unprotected spans; returns (text, n)."""
    out, pos, n = [], 0, 0
    for m in PROTECT.finditer(text):
        t, k = fn(text[pos:m.start()])
        out += [t, m.group()]
        n += k
        pos = m.end()
    t, k = fn(text[pos:])
    out.append(t)
    return "".join(out), n + k


# ----------------------------------------------------------------------------- character-level repairs
# JSON escapes swallowed LaTeX backslashes in model output: "\frac" was decoded as FF + "rac", "\beta" as
# BS + "eta", "\theta" as TAB + "heta", "\rho" as CR + "ho", "\nabla" as LF + "abla". Restored only when the
# control character is followed by the exact remainder of a known LaTeX command.
LATEX_COMMANDS = set("""frac dfrac tfrac beta bar bf binom boldsymbol bigg Bigg big Big begin bot bullet backslash
theta tau times text textbf textit tan tanh tilde top to triangle tfrac tiny
rho right rightarrow Rightarrow rangle rm rfloor rceil
nabla neq ne nu not ni newline norm nonumber notin
""".split())
_ESC = {"\x0c": "f", "\x08": "b", "\t": "t", "\r": "r", "\n": "n"}
_ESC_RE = re.compile("([\x0c\x08\t\r\n])([A-Za-z]+)")


def fix_json_escaped_latex(p, ptype):
    if not any(c in p for c in "\x0c\x08\t\r") and not (ptype == "formula" or "$" in p or "\\" in p):
        return p, 0
    n = 0

    def rep(m):
        nonlocal n
        lead = _ESC[m.group(1)]
        word = m.group(2)
        for cmd in sorted((c for c in LATEX_COMMANDS if c.startswith(lead) and word.startswith(c[1:])), key=len, reverse=True):
            rest = word[len(cmd) - 1:]
            # LF/TAB/CR are also legitimate whitespace: require math context and a command boundary
            if m.group(1) in "\n\t\r" and (rest[:1].isalpha() or not (ptype == "formula" or "\\" in p)):
                continue
            n += 1
            return "\\" + cmd + rest
        return m.group()
    return _ESC_RE.sub(rep, p), n


_LATIN1_RUN = re.compile(r"[\u00c0-\u00ff][\u00c0-\u00ff\s.,;:!?«»()\-–\d]*[\u00c0-\u00ff]")


def fix_cp1251_mojibake(p, ptype):
    """'Ê òåìå' -> 'К теме': CP1251 bytes shown as Latin-1; accepted only when the whole run decodes to
    Cyrillic letters (no Latin-1 left) and the run has at least 4 letters."""
    if ptype not in TEXTUAL and ptype != "table":
        return p, 0
    n = 0

    def rep(m):
        nonlocal n
        run = m.group()
        if sum(c.isalpha() for c in run) < 4:
            return run
        try:
            dec = run.encode("latin-1").decode("cp1251")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return run
        if re.search(r"[\u00c0-\u00ff]", dec) or not all("\u0400" <= c <= "\u04ff" for c in dec if c.isalpha()):
            return run
        n += 1
        return dec
    return _LATIN1_RUN.sub(rep, p), n


def fix_symbol_pua(p, ptype):
    """Standard Adobe Symbol-font PUA (U+F020-F0FF) -> Unicode symbol; skipped when tall 2D delimiter
    pieces are present (those need visual recovery). Unknown PUA is never deleted."""
    return tn.decode_symbol_font_pua_simple(p)


def decode_pua_for_compare(t):
    return "".join(tn.SYMBOL_FONT_PUA_MAP.get(ch, ch) for ch in t)


def fix_invisible(p, ptype):
    n = len(INVISIBLE.findall(p)) + len(CONTROL.findall(p))
    p = CONTROL.sub("", INVISIBLE.sub("", p))
    if ptype in TEXTUAL and SOFT_HYPHEN in p:
        n += p.count(SOFT_HYPHEN)
        p = p.replace(SOFT_HYPHEN, "")
    return p, n


def fix_nfc(p, ptype):
    q = unicodedata.normalize("NFC", p)
    return q, int(q != p)


def _homoglyph_word(w):
    lat = sum(1 for c in w if "a" <= c.lower() <= "z")
    cyr = sum(1 for c in w if "\u0400" <= c <= "\u04ff")
    if not lat or not cyr or len(w) < 3:
        return w
    lat_unique = any("a" <= c.lower() <= "z" and c not in LAT_CYR for c in w)
    cyr_unique = any("\u0400" <= c <= "\u04ff" and c not in CYR_LAT for c in w)
    if lat_unique and not cyr_unique and all(c in CYR_LAT for c in w if "\u0400" <= c <= "\u04ff"):
        return "".join(CYR_LAT.get(c, c) for c in w)
    if cyr_unique and not lat_unique and all(c in LAT_CYR for c in w if "a" <= c.lower() <= "z"):
        return "".join(LAT_CYR.get(c, c) for c in w)
    return w


def fix_homoglyphs(p, ptype):
    if ptype not in TEXTUAL:
        return p, 0

    def f(seg):
        n = 0

        def rep(m):
            nonlocal n
            w = _homoglyph_word(m.group())
            n += w != m.group()
            return w
        return re.sub(r"[A-Za-z\u0400-\u04ff]{3,}", rep, seg), n
    return _outside_protected(p, f)


def fix_double_quote_apostrophe(p, ptype):
    """o"zbek / ma"no: a double quote between letters used as Uzbek apostrophe; accepted only when the
    lexical Uzbek normaliser classifies the mark as Oʻ/Gʻ or tutuq."""
    if ptype not in TEXTUAL or '"' not in p:
        return p, 0

    def f(seg):
        n = 0

        def rep(m):
            nonlocal n
            cand = tn.normalize_uzbek_apostrophes(m.group().replace('"', "'"))
            if '"' not in cand and "'" not in cand and (LETTER in cand or TUTUQ in cand):
                n += 1
                return cand
            return m.group()
        return re.sub(r'(?<![\w"])[A-Za-z]+"[a-z]+(?![\w"])', rep, seg), n
    return _outside_protected(p, f)


def fix_apostrophes(p, ptype):
    if ptype not in TEXTUAL:
        return p, 0
    q = tn.normalize_uzbek_apostrophes(p)  # protects math, code, URLs internally; lexical Oʻ/Gʻ and tutuq only
    return q, sum(1 for a, b in zip(p, q) if a != b) if len(p) == len(q) else int(q != p)


def fix_split_apostrophe(p, ptype):
    if ptype != "prose":
        return p, 0
    q, info = qr.repair_split_apostrophe(p)
    return q, (info or {}).get("count", 0) if isinstance(info, dict) else int(q != p)


def fix_legacy(p, ptype, doc_established=False):
    if ptype not in TEXTUAL and ptype != "table":
        return p, 0
    q, info = qr.repair_legacy_font(p, doc_established)
    return (q, (info or {}).get("count", 1)) if info and info.get("applied", True) and q != p else (p, 0)


def _unwrap(seg):
    """Join hard line wraps inside one prose paragraph; line-end hyphen removed only when the lexicon
    prefers the joined word; poetry/list/table-like lines were already excluded by para_type."""
    lines = [l.strip() for l in seg.split("\n")]
    lines = [l for l in lines if l]
    if len(lines) < 2:
        return seg, 0
    out, n = lines[0], 0
    for nxt in lines[1:]:
        m = re.search(r"(\w+)-$", out)
        if m and re.match(r"\w", nxt) and nxt[:1].islower():
            a, b = m.group(1), re.match(r"\w+", nxt).group()
            out = out[:-1] + nxt if qr.known(a + b) > qr.known(f"{a}-{b}") else out + nxt
        else:
            out = out + " " + nxt
        n += 1
    return out, n


def fix_hard_wraps(p, ptype):
    if ptype != "prose" or "\n" not in p.strip() or PUA.search(p) or "\ufffd" in p:
        return p, 0
    lines = [l for l in p.split("\n") if l.strip()]
    if any(len(l.strip()) < 25 for l in lines[:-1]):
        return p, 0  # short non-final lines: formula fragments, verse, labels - not width-wrapped prose
    # keep deliberate line structure: dialogue dashes, many short lines, or line-final colons
    if sum(1 for l in lines if l.lstrip().startswith(("—", "–", "-"))) >= 2 or \
            sum(1 for l in lines if len(l) < 35) > 0.6 * len(lines):
        return p, 0
    return _outside_protected(p, _unwrap) if not PROTECT.search(p) else (p, 0)


def fix_spaces(p, ptype):
    if ptype in ("table", "code", "formula", "poetry"):
        q = re.sub(r"[ \t]+$", "", p, flags=re.M)
        return q, int(q != p)
    q = re.sub(r"[ \t]+$", "", p, flags=re.M)
    q, n = _outside_protected(q, lambda s: re.subn(r"(?<=\S)[ \t]{2,}(?=\S)", " ", s))
    return q, n + int(q.strip() != q)


CHAR_RULES = [("JSON_ESCAPED_LATEX_RESTORED", fix_json_escaped_latex), ("MOJIBAKE_CP1251_DECODED", fix_cp1251_mojibake),
              ("SYMBOL_PUA_DECODED", fix_symbol_pua), ("INVISIBLE_CONTROL_REMOVED", fix_invisible), ("NFC", fix_nfc), ("LEGACY_FONT_DECODED", fix_legacy),
              ("HOMOGLYPH_FIXED", fix_homoglyphs), ("DOUBLE_QUOTE_APOSTROPHE", fix_double_quote_apostrophe),
              ("APOSTROPHE_NORMALIZED", fix_apostrophes), ("SPLIT_APOSTROPHE_JOINED", fix_split_apostrophe),
              ("HARD_WRAP_JOINED", fix_hard_wraps), ("WHITESPACE", fix_spaces)]


# ----------------------------------------------------------------------------- detectors (residual evidence)
def latex_errors(p, ptype):
    if not ("$" in p or "\\" in p):
        return []
    try:
        return list(tn.validate_latex_formulas(p, "formula" if ptype == "formula" else "paragraph"))
    except Exception as err:
        return [f"LATEX_VALIDATOR_ERROR:{type(err).__name__}"]


def table_errors(p):
    rows = [l.strip() for l in p.split("\n") if l.strip().startswith("|")]
    if len(rows) < 2:
        return []
    cols = Counter(r.count("|") for r in rows)
    errs = []
    if len(cols) > 1:
        errs.append("TABLE_COLUMN_COUNT_INCONSISTENT")
    if not any(re.fullmatch(r"\|?[\s:\-|]+\|?", r) for r in rows[1:2]):
        errs.append("TABLE_NO_HEADER_RULE")
    return errs


def foreign_paragraph(p, row_lang):
    """Confident unrelated foreign prose inside an Uzbek row (never Uzbek Cyrillic as Russian)."""
    if len(p) < 300 or not row_lang.startswith("uzbek"):
        return None
    if len(CITATION.findall(p)) >= 2:
        return None  # bibliography / source citations are preserved
    if UZ_CYR_MARK.search(p) or UZ_LAT_MARK.search(p):
        return None
    cyr = len(re.findall(r"[\u0400-\u04ff]", p))
    lat = len(re.findall(r"[A-Za-z]", p))
    if cyr > 3 * lat:
        if len(RU_ONLY.findall(p)) >= 3 and len(p) >= 300:
            return "russian"
        return None
    if lat > 3 * cyr:
        return qr.latin_foreign(p)
    return None


def detect(p, ptype, row_lang):
    """Residual findings after deterministic repair: [(code, severity)] where severity is
    critical (irrecoverable here), major (needs source-grounded recovery), uncertain, info."""
    f = []
    if SURROGATE.search(p):
        f.append(("UNPAIRED_SURROGATE", "critical"))
    nf = p.count("\ufffd")
    if nf:
        f.append(("REPLACEMENT_CHAR", "critical" if nf >= 3 and nf * 200 > len(p) else "major"))
    nm = len(MOJIBAKE.findall(p)) if ptype in TEXTUAL else 0
    if nm:
        f.append(("MOJIBAKE", "critical" if nm >= 3 else "major"))
    npua = len(PUA.findall(p))
    if npua:
        f.append(("PRIVATE_USE_AREA", "major"))
    if ptype in TEXTUAL:
        ev = qr.legacy_evidence(p)
        if ev and len(re.findall(r"[іґІµЈ¤Ґ]", p)) >= 3:
            f.append(("LEGACY_FONT_RESIDUE", "major" if ev["hit_rate"] >= 0.3 else "uncertain"))
    if LEAK.search(p):
        f.append(("PROCESSING_METADATA_LEAK", "critical"))
    loop = detect_loop(p) if len(p) >= 120 and ptype in ("prose", "list", "heading") else None
    if loop:
        f.append((f"REPETITION_{loop}", "critical"))
    if ptype in ("formula", "prose", "table", "list"):
        le = latex_errors(p, ptype)
        if le:
            f.append(("LATEX_INVALID", "major"))
    if ptype == "table":
        for e in table_errors(p):
            f.append((e, "uncertain"))
    fl = foreign_paragraph(p, row_lang) if ptype == "prose" else None
    if fl:
        f.append((f"FOREIGN_PROSE:{fl}", "foreign"))
    return f


# ----------------------------------------------------------------------------- row processing
def repair_row(text, row_lang="uzbek_latin", page_end=None, doc_legacy=False):
    """Deterministic repair of one V1 row. Returns dict with text, changes, removed, fragments."""
    paras = text.split("\n\n")
    changes, removed, frags, out = [], [], [], []
    for i, p in enumerate(paras):
        ptype = para_type(p)
        q = p
        for name, fn in CHAR_RULES:
            q2, n = fn(q, ptype, doc_legacy) if fn is fix_legacy else fn(q, ptype)
            if q2 != q:
                changes.append({"para": i, "rule": name, "n": int(n) or 1, "before": q[:240], "after": q2[:240]})
                q = q2
        out.append((i, ptype, q))
    # paragraph-level structural removals (verified, recorded, reversible from V1)
    kept = []
    for k, (i, ptype, q) in enumerate(out):
        s = q.strip()
        prev_t = out[k - 1][1] if k else None
        next_t = out[k + 1][1] if k + 1 < len(out) else None
        reason = None
        if not s:
            reason = "EMPTY_PARAGRAPH"
        elif kept and len(s) >= 40 and s == kept[-1][2].strip():
            reason = "CONSECUTIVE_DUPLICATE_PARAGRAPH"
        elif (m := PAGE_NUM_PARA.match(s)) and prev_t == "prose" and next_t == "prose" and page_end \
                and 1 <= int(m.group(1)) <= page_end + 40:
            reason = "STANDALONE_PAGE_NUMBER"
        elif ptype in ("heading", "prose") and len(s) < 120 and tn.is_watermark_text(s):
            reason = "WATERMARK"
        elif len(s) < 200 and LEAK.search(s) and not re.search(r"[^\W\d_]{3,}\s+[^\W\d_]{3,}\s+[^\W\d_]{3,}",
                                                               LEAK.sub("", s)):
            reason = "PURE_METADATA_LEAK"
        if reason:
            if reason != "EMPTY_PARAGRAPH":
                removed.append({"para": i, "reason": reason, "text": q, "route": "MINOR"})
            continue
        kept.append((i, ptype, q))
    for i, ptype, q in kept:
        for code, sev in detect(q, ptype, row_lang):
            frags.append({"para": i, "type": ptype, "code": code, "severity": sev, "chars": len(q)})
    new_text = "\n\n".join(q for _, _, q in kept)
    return {"text": new_text, "paras": [(i, t) for i, t, _ in kept], "kept_text": {i: q for i, _, q in kept},
            "changes": changes, "removed": removed, "fragments": frags}


def heading_candidates(text):
    """Lexically strong section headings inside a row (chapter/§/numbered subsection), for long-row
    splitting; must still be verified against PDF typography before any split."""
    out = []
    pos = 0
    for i, p in enumerate(text.split("\n\n")):
        s = p.strip()
        if 0 < len(s) <= 140 and "\n" not in s and (CHAPTER.match(s) or SUBSEC.match(s)) and not s.endswith((",", ";")):
            out.append({"para": i, "offset": pos, "text": s, "level": 1 if CHAPTER.match(s) else 3})
        pos += len(p) + 2
    return out


# ---------------------------------------------------------------------------- V2-RULES-v1.1 lexical Oʻ/Gʻ pass
OG_WORD = re.compile(r"\b([A-Za-zʻʼ]*?)([OoGg])['‘’`´ʼ]([a-zʻʼ][A-Za-zʻʼ]*)")
UZ_MARKERS = re.compile(r"\b(?:va|bilan|uchun|boʻl|ham|edi|esa|kabi|hamda|qilib|deb|bu|yoki)\b|ʻ|sh|ch", re.I)
TUTUQ_WORD = re.compile(r"\b([A-Za-z]*[AEIUaeiu])['‘’`´]([a-z][A-Za-zʻʼ]*)")
FOREIGN_O = re.compile(r"^(?:O'?(?:Brien|Connor|Neill|Reilly|Hara|Donnell|Keefe)|o'clock)", re.I)


def fix_og_lexical(p):
    """oʻ/gʻ for o/g + apostrophe variant + lowercase letter in Uzbek Latin context. g' is always the letter gʻ;
    word-initial o' is the letter oʻ; mid-word o' is changed only when the lexicon prefers oʻ over the tutuq form."""
    if not UZ_MARKERS.search(p):
        return p, 0

    def one(seg):
        n = 0

        def rep(m):
            nonlocal n
            pre, l, rest = m.groups()
            whole = m.group()
            if FOREIGN_O.match(whole):
                return whole
            key = (pre + l).casefold()
            roots = tn._TUTUQ_ROOTS.get(key, ())
            right = rest.casefold()
            if roots and any(right.startswith(r) and tn._UZ_FLEXION.fullmatch(right[len(r):]) for r in roots):
                target = "ʼ"                                    # lexical tutuq (moʼjiza, moʼtabar, ...)
            elif l in "Gg" or not pre or not roots:
                target = "ʻ"
            else:                                               # tutuq-family prefix but unknown root: lexicon decides
                a, b = qr.known(pre + l + "ʻ" + rest), qr.known(pre + l + "ʼ" + rest)
                target = "ʻ" if a >= 1 and a > b else None
            if not target or whole[len(pre) + 1] == target:
                return whole
            n += 1
            return pre + l + target + rest
        def rep_t(m):
            nonlocal n
            left, rest = m.group(1), m.group(2)
            roots = tn._TUTUQ_ROOTS.get(left.casefold(), ())
            if any(rest.casefold().startswith(r) and tn._UZ_FLEXION.fullmatch(rest.casefold()[len(r):]) for r in roots):
                n += 1
                return left + "ʼ" + rest
            return m.group()
        seg = TUTUQ_WORD.sub(rep_t, seg)
        for _ in range(3):                                      # overlapping pairs (toʻgʻri)
            seg2 = OG_WORD.sub(rep, seg)
            if seg2 == seg:
                break
            seg = seg2
        return seg, n
    return _outside_protected(p, one)


def final_apostrophe_pass(text):
    """Applied at export after model patches; formula/code paragraphs untouched. Returns (text, n)."""
    out, n = [], 0
    for p in text.split("\n\n"):
        if para_type(p) in ("formula", "code"):
            out.append(p)
            continue
        q, k = fix_og_lexical(p)
        out.append(q)
        n += k
    return "\n\n".join(out), n
