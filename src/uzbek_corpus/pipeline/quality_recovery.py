"""Error detection, deterministic repair, source recovery and independent validation (QR-v1).

Reads committed correction outputs, never modifies them, and sends no model requests.
Every repair records its rule, evidence and before/after samples.
"""

import hashlib
import json
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from rapidfuzz.distance import Levenshtein
from rapidfuzz import fuzz, process

from uzbek_corpus.validators.text_normalizer import (
    KNOWN_WATERMARKS,
    detect_poetry_or_columns,
    normalize_uzbek_apostrophes,
    repair_literal_newlines,
    validate_latex_formulas,
)

RULES_VERSION = "QR-v1.3"
QR_ROOT = Path("/home/intern/Uzbek_Corpus_Quality_Recovery")
LEXICON_PATH = QR_ROOT / "checkpoints" / "lexicon_v1.json"

WORD_RE = re.compile(r"[^\W\d_](?:[^\W\d_]|[ʻʼ'’‘`´-](?=[^\W\d_]))*", re.U)
TERMINAL = tuple('.!?…:;»"”)')

# ---- legacy 8-bit Uzbek Cyrillic fonts -------------------------------------
# These fonts put Uzbek letters in CP1251 slots of Belarusian/Ukrainian letters.
# Established from ziyouz_6999.pdf: "ÁÓËÁÓË £¤ØÈ¢È" -> "БУЛБУЛ ҚЎШИҒИ".
LEGACY_BYTES = {0xA2: "Ғ", 0xA3: "Қ", 0xA4: "Ў", 0xA5: "Ҳ", 0xB2: "ғ", 0xB3: "қ", 0xB4: "ў", 0xB5: "ҳ"}
# The same slots after a plain CP1251 decode (what OCRia produced for body text).
LEGACY_CP1251 = {"і": "қ", "ґ": "ў", "І": "ғ", "µ": "ҳ", "Ј": "Қ", "¤": "Ў", "Ґ": "Ҳ"}
LEGACY_AMBIGUOUS = {"ў": "Ғ"}  # CP1251 0xA2: a real ў elsewhere, so only with lexicon support
_LATIN1_WORD = re.compile(r"(?<![\w\u00a0-\u00ff])[\u00a2-\u00a5\u00a8\u00aa\u00af\u00b2-\u00b5\u00b8\u00ba\u00bf\u00c0-\u00ff]{2,}(?![\w\u00a0-\u00ff])")
_CYR = "\u0400-\u04ff"
_PARTIAL_WORD = re.compile(rf"(?<![\w¤µ])[{_CYR}µ¤]*[іґІµЈ¤Ґ][{_CYR}µ¤]*(?![\w¤µ])")
_UTF8_MOJIBAKE = re.compile(r"(?:Ð[\x80-\xbf]|Ñ[\x80-\xbf]|Ã[\x80-\xbf]|Â[\xa0-\xbf]){2,}")

# ---- confusables (one direction per script) ---------------------------------
CYR_TO_LAT = str.maketrans("аеорсухіјѕАВЕКМНОРСТХІЈЅ", "aeopcyxijsABEKMHOPCTXIJS")
LAT_TO_CYR = str.maketrans("aeopcyxABEKMHOPCTX", "аеорсухАВЕКМНОРСТХ")
_LAT_LETTER = re.compile(r"[A-Za-z]")
_CYR_LETTER = re.compile(rf"[{_CYR}]")
_PROTECT = re.compile(r"(\$\$[\s\S]*?\$\$|\$[^$\n]+\$|```[\s\S]*?```|`[^`\n]+`|(?:https?://|www\.)\S+|\S+@\S+\.\w+)")

_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\u2060\u00ad\ufeff\u202a-\u202e\u2066-\u2069]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_PUA = re.compile(r"[\ue000-\uf8ff\U000f0000-\U0010fffd]")
_LABEL_LEAK = re.compile(r'(?:"(?:page|blocks|type|text|issues|continues_[a-z_]+)"\s*:|```json|\bNEEDS_[A-Z_]{4,}\b|\b(?:LAYOUT_ARTIFACT|READING_ORDER_REVIEW|ARTIFACT_REMOVED)\b|<\|[a-z_]+\|>)')
_APOS_BAD_OG = re.compile(r"(?<![A-Za-z])([OoGg])['’‘`´ʼ](?=[a-z])")
_TUTUQ_BAD = re.compile(r"(?<=[a-zA-Z])['’‘`´ʻ](?=[a-z])")


@lru_cache(maxsize=1)
def lexicon():
    try:
        return json.loads(LEXICON_PATH.read_text(encoding="utf-8"))["words"]
    except (OSError, ValueError, KeyError):
        return {}


def words(text):
    return WORD_RE.findall(text)


def norm_word(w):
    return unicodedata.normalize("NFC", w).casefold().replace("’", "ʼ").replace("‘", "ʻ")


def known(w):
    return lexicon().get(norm_word(w), 0)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# =============================================================================
# Legacy font decoding
# =============================================================================
def _decode_latin1_word(w):
    try:
        raw = w.encode("latin-1")
    except UnicodeEncodeError:
        return None
    out = "".join(LEGACY_BYTES.get(b) or bytes([b]).decode("cp1251", "replace") for b in raw)
    return out if all(_CYR_LETTER.match(ch) for ch in out if ch.isalpha()) and "\ufffd" not in out else None


def _decode_partial_word(w):
    out = "".join(LEGACY_CP1251.get(ch, ch) for ch in w)
    return out if all(_CYR_LETTER.match(ch) for ch in out if ch.isalpha()) else None


def legacy_candidates(text):
    """[(start, end, original, decoded, kind)] for words that look like legacy-font text."""
    cands = []
    for m in _LATIN1_WORD.finditer(text):
        dec = _decode_latin1_word(m.group())
        if dec and sum(ch.isalpha() for ch in dec) >= 2:
            cands.append((m.start(), m.end(), m.group(), dec, "latin1"))
    for m in _PARTIAL_WORD.finditer(text):
        dec = _decode_partial_word(m.group())
        if dec and dec != m.group():
            cands.append((m.start(), m.end(), m.group(), dec, "cp1251"))
    return sorted(cands)


def legacy_evidence(text):
    """Linguistic evidence that a page's text uses a legacy font mapping."""
    cands = legacy_candidates(text)
    if not cands:
        return None
    scored = [c for c in cands if len(c[3]) >= 3]
    hits = sum(1 for c in scored if known(c[3]))
    rate = hits / len(scored) if scored else 0.0
    return {"candidates": len(cands), "scored": len(scored), "lexicon_hits": hits, "hit_rate": round(rate, 3)}


def repair_legacy_font(text, doc_established=False):
    """Decode legacy-font words when the page (or document) evidence is strong."""
    ev = legacy_evidence(text)
    if not ev:
        return text, None
    accepted = (ev["scored"] >= 3 and ev["hit_rate"] >= 0.6) or (doc_established and ev["hit_rate"] >= 0.4)
    if not accepted:
        return text, {"rule": "LEGACY_FONT_DECODE", "applied": False, "evidence": ev}
    out, pos, samples, n = [], 0, [], 0
    for s, e, orig, dec, kind in legacy_candidates(text):
        if s < pos:
            continue
        out.append(text[pos:s])
        out.append(dec)
        pos = e
        n += 1
        if len(samples) < 4:
            samples.append([orig, dec])
    out.append(text[pos:])
    fixed = "".join(out)
    # A CP1251 'ў' in a legacy page is Ғ only where the lexicon prefers it.
    def amb(m):
        w = m.group()
        alt = w.replace("ў", "ғ").replace("Ў", "Ғ") if len(w) > 1 else w
        return alt if known(alt) > max(2, 3 * known(w)) else w
    fixed = re.sub(rf"[{_CYR}]*[ўЎ][{_CYR}]*", amb, fixed)
    return fixed, {"rule": "LEGACY_FONT_DECODE", "applied": True, "count": n, "evidence": ev, "samples": samples}


# =============================================================================
# Other deterministic repairs
# =============================================================================
def _split_protected(text):
    pos = 0
    for m in _PROTECT.finditer(text):
        yield text[pos:m.start()], False
        yield m.group(), True
        pos = m.end()
    yield text[pos:], False


_SUB_APOS_WORD = re.compile(r"[^\W\d_]*[OoGg][‗\"][^\W\d_]+(?:[‗\"][^\W\d_]+)*")


def repair_substitute_apostrophes(text):
    """‗ and " used as the oʻ/gʻ sign; replaced only where the lexicon knows the result."""
    n, samples = 0, []

    def fix(m):
        nonlocal n
        w = m.group()
        new = re.sub(r"(?<=[OoGg])[‗\"]", "ʻ", w)
        if new != w and "‗" not in new and '"' not in new and known(new) >= 3:
            n += 1
            if len(samples) < 4:
                samples.append([w, new])
            return new
        return w

    out = _SUB_APOS_WORD.sub(fix, text)
    return out, ({"rule": "UZBEK_APOSTROPHE_SUBSTITUTE", "count": n, "samples": samples} if n else None)


_APOS_WORD = re.compile(r"[A-Za-z]+(?:['’‘`´][A-Za-z]+)+")
_EN_CONTRACTION = re.compile(r"['’‘`´](?:t|s|re|ll|ve|d|m)$", re.I)


def repair_ascii_apostrophes(text):
    """o'/g' -> oʻ/gʻ and other in-word apostrophes -> ʼ, each word confirmed by the lexicon."""
    n, samples = 0, []

    def fix(m):
        nonlocal n
        w = m.group()
        if _EN_CONTRACTION.search(w):
            return w
        new = re.sub(r"(?<=[OoGg])['’‘`´]", "ʻ", w)
        new = re.sub(r"['’‘`´]", "ʼ", new)
        alt = re.sub(r"['’‘`´ʻ]", "ʼ", w)  # e.g. moʼjiza: tutuq after o
        if alt != new and known(alt) > known(new):
            new = alt
        if new != w and known(new) >= 3:
            n += 1
            if len(samples) < 4:
                samples.append([w, new])
            return new
        return w

    out = "".join(p if prot else _APOS_WORD.sub(fix, p) for p, prot in _split_protected(text))
    return out, ({"rule": "UZBEK_APOSTROPHE_LEXICON", "count": n, "samples": samples} if n else None)


# OCR letter confusions seen in the backlog (not visual homoglyphs): "Fулом" for Ғулом,
# "дu" for ди, "хизmat"... Each candidate word must be known to the lexicon; the original must not.
OCR_LAT_TO_CYR_STRICT = {"F": "Ғ", "f": "ғ"}  # near-identical glyphs: lexicon evidence is enough
# Looser confusions need the candidate word in the page's own source (text layer or OCR input).
OCR_LAT_TO_CYR = {"F": "Ғ", "f": "ғ", "u": "и", "U": "И", "m": "т", "n": "п", "r": "г", "h": "ҳ"}
OCR_CYR_TO_LAT = {"ќ": "q", "Ќ": "Q", "ы": "y", "Ы": "Y", "и": "u", "т": "m", "п": "n", "ғ": "g'"}
LEGACY_CHOICES = {"і": ("и", "қ", "й"), "І": ("И", "Ғ", "Қ"), "ґ": ("ў", "г"), "µ": ("ҳ",), "Ґ": ("Ҳ", "Г")}
_MIXED_WORD = re.compile(r"[^\W\d_]+(?:[ʻʼ'’-][^\W\d_]+)*")


MIN_FIX_LETTERS = 4  # short tokens are abbreviations, variables, units or symbols far too often
UNIT_TOKENS = {"mm", "cm", "km", "kg", "mg", "ml", "kw", "kwh", "hz", "khz", "mhz", "ghz", "mol", "kpa", "mpa",
               "мм", "см", "км", "кг", "мг", "мл", "квт", "гц", "моль", "кпа", "мпа"}


def _fixable(w):
    return len(re.findall(r"[^\W\d_]", w)) >= MIN_FIX_LETTERS and w.casefold() not in UNIT_TOKENS


def _best_known(candidates, original):
    """The lexicon was built from model output, so errors can be 'known' too: a mixed-script or
    legacy-residue original is never evidence, and otherwise the fix must be 10x more frequent."""
    best = max(candidates, key=lambda w: known(w), default=None)
    if not best or best == original or known(best) < 3:
        return None
    orig_is_error = bool(_LAT_LETTER.search(original) and _CYR_LETTER.search(original)) or \
        any(ch in LEGACY_CHOICES for ch in original)
    return best if orig_is_error or known(best) >= 10 * known(original) else None


def _confusion_candidates(w, strict):
    lat, cyr = len(_LAT_LETTER.findall(w)), len(_CYR_LETTER.findall(w))
    l2c = OCR_LAT_TO_CYR_STRICT if strict else OCR_LAT_TO_CYR
    cands = []
    if lat and cyr:
        if cyr >= lat:
            cands.append("".join(l2c.get(ch, ch) for ch in w).translate(LAT_TO_CYR))
        if lat >= cyr and not strict:
            cands.append("".join(OCR_CYR_TO_LAT.get(ch, ch) for ch in w).translate(CYR_TO_LAT))
    if not strict and cyr and any(ch in LEGACY_CHOICES for ch in w):
        variants = [w]
        for i in [i for i, ch in enumerate(w) if ch in LEGACY_CHOICES][:3]:
            variants = [v[:i] + alt + v[i + 1:] for v in variants for alt in LEGACY_CHOICES[w[i]]]
        cands += variants
    return [c for c in cands if c != w and not (_LAT_LETTER.search(c) and _CYR_LETTER.search(c))]


def repair_ocr_confusions_from_source(blocks, source_text):
    """Mixed-script / legacy-residue words: accept a reading only if the page's source has it."""
    src = set(w.casefold() for w in _ANY_WORD.findall(unicodedata.normalize("NFC", source_text or "")))
    if not src:
        return blocks, None
    n, samples, out = 0, [], []

    def fix(m):
        nonlocal n
        w = m.group()
        if not _fixable(w) or w.casefold() in src:
            return w
        hits = {c for c in _confusion_candidates(w, strict=False) if c.casefold() in src}
        if len(hits) == 1:
            c = hits.pop()
            n += 1
            if len(samples) < 4:
                samples.append([w, c])
            return c
        return w

    for b in blocks:
        if b.get("type") in ("formula", "code", "table") or not b.get("text"):
            out.append(b); continue
        t = "".join(p if prot else _MIXED_WORD.sub(fix, p) for p, prot in _split_protected(b["text"]))
        out.append({**b, "text": t} if t != b["text"] else b)
    return out, ({"rule": "OCR_CONFUSION_SOURCE_EVIDENCE", "count": n, "samples": samples} if n else None)


def repair_ocr_confusions(text):
    """Strict glyph confusions (Latin F for Ғ) resolved when the lexicon confirms one reading."""
    n, samples = 0, []

    def fix(m):
        nonlocal n
        w = m.group()
        if not _fixable(w):
            return w
        best = _best_known(_confusion_candidates(w, strict=True), w)
        if best:
            n += 1
            if len(samples) < 4:
                samples.append([w, best])
            return best
        return w

    out = "".join(p if prot else _MIXED_WORD.sub(fix, p) for p, prot in _split_protected(text))
    return out, ({"rule": "OCR_CONFUSION_LEXICON", "count": n, "samples": samples} if n else None)


_VOWELS = set("aeiou")
_OK_ONSETS = {"sh", "ch", "ng", "tr", "pr", "kr", "gr", "br", "dr", "fr", "vr", "bl", "kl", "pl", "fl", "gl",
              "sl", "st", "sp", "sk", "sm", "sn", "sv", "kv", "ts", "zv", "sf", "ps", "kh", "ph", "th"}


def _impossible_onset(w):
    w = w.lower()
    return len(w) >= 2 and w[0] not in _VOWELS and w[1] not in _VOWELS and w[:2] not in _OK_ONSETS


_SPLIT_OG = re.compile(r"\b([A-Za-z]*[OoGg]) ([a-z]{3,})\b")


def repair_split_apostrophe(text):
    """'ko rsatkichi' -> 'koʻrsatkichi' when the joined word is known and the tail is not a word."""
    n, samples = 0, []

    def fix(m):
        nonlocal n
        joined = f"{m.group(1)}ʻ{m.group(2)}"
        # The lexicon holds the broken fragments too ("zbekiston"), so frequency cannot decide;
        # an impossible Uzbek word onset ("zb", "rs", "lg", "yl") can.
        if known(joined) >= 3 and _impossible_onset(m.group(2)):
            n += 1
            if len(samples) < 4:
                samples.append([m.group(), joined])
            return joined
        return m.group()

    out = "".join(p if prot else _SPLIT_OG.sub(fix, p) for p, prot in _split_protected(text))
    return out, ({"rule": "UZBEK_APOSTROPHE_SPLIT_JOIN", "count": n, "samples": samples} if n else None)


def repair_homoglyphs(text):
    """Intra-word script mixing: convert the minority confusable letters to the word's script."""
    n, samples = 0, []
    lat_all, cyr_all = len(_LAT_LETTER.findall(text)), len(_CYR_LETTER.findall(text))

    def fix(m):
        nonlocal n
        w = m.group()
        lat, cyr = len(_LAT_LETTER.findall(w)), len(_CYR_LETTER.findall(w))
        if not lat or not cyr:
            return w
        if lat > cyr:
            new = w.translate(CYR_TO_LAT)
        elif cyr > lat:
            new = w.translate(LAT_TO_CYR)
        else:
            new = w.translate(CYR_TO_LAT) if lat_all >= cyr_all else w.translate(LAT_TO_CYR)
        if _LAT_LETTER.search(new) and _CYR_LETTER.search(new):
            return w  # a non-confusable letter remains: not a homoglyph case
        n += 1
        if len(samples) < 4:
            samples.append([w, new])
        return new

    out = "".join(p if prot else re.sub(r"\w+", fix, p) for p, prot in _split_protected(text))
    return out, ({"rule": "HOMOGLYPH_SCRIPT", "count": n, "samples": samples} if n else None)


def repair_invisible(text):
    t = unicodedata.normalize("NFC", text).replace("\u00a0", " ")
    t2 = _CONTROL.sub("", _INVISIBLE.sub("", t))
    n = len(t) - len(t2)
    return t2, ({"rule": "INVISIBLE_CONTROL_REMOVED", "count": n} if n else None)


def _join_hyphen(left, right):
    """Line-end hyphen: join only when the lexicon prefers the joined word."""
    a = re.search(r"(\w+)-$", left).group(1)
    b = re.match(r"\w+", right).group()
    joined, hyph = a + b, f"{a}-{b}"
    if known(joined) > known(hyph):
        return left[:-1] + right, "joined"
    return left + right, "kept"


def unwrap_block(text, btype):
    """Join hard-wrapped lines inside prose; keep poetry, lists, tables, code and formulas."""
    if btype not in ("paragraph", "footnote", "caption") or "\n" not in text:
        return text, 0, 0
    if is_verse(text) or len(re.findall(r"(?:[.…·_]{3,}|\s{3,})\s*\d+(?:\s*[-–]\s*\d+)?\s*$", text, re.M)) >= 2:
        return text, 0, 0
    out_paras, joins, hy = [], 0, 0
    for para in text.split("\n\n"):
        lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
        if len(lines) < 2 or any(re.match(r"^(?:[-•●▪–—]\s|\d+[.)]\s|[a-zа-я][.)]\s|\|)", ln) for ln in lines):
            out_paras.append(para.strip())
            continue
        cur = lines[0]
        for nxt in lines[1:]:
            if re.search(r"\d-$", cur) and nxt[:1].isalnum():
                cur = cur + nxt
            elif re.search(r"\w-$", cur) and nxt[:1].isalpha() and nxt[:1].islower():
                cur, how = _join_hyphen(cur, nxt)
                hy += how == "joined"
            else:
                cur = cur + " " + nxt
            joins += 1
        out_paras.append(re.sub(r"[ \t]{2,}", " ", cur))
    return "\n\n".join(out_paras), joins, hy


def is_verse(text):
    """Verse lines mostly start with a capital; hard-wrapped prose continues in lowercase."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) < 3:
        return False
    avg = sum(map(len, lines)) / len(lines)
    lower = sum(1 for ln in lines[1:] if ln[:1].islower()) / (len(lines) - 1)
    return avg <= 60 and lower <= 0.3


def is_page_number(text, page, label=None):
    t = text.strip().strip("-–— ").strip()
    return t in {str(page), str(label or "")} and t != ""


# =============================================================================
# Detection (findings before repair, on the stored model output)
# =============================================================================
UZ_FUNC = {"va", "bu", "bilan", "uchun", "ham", "bir", "deb", "esa", "emas", "yoki", "kabi", "ushbu", "har", "edi",
           "qilib", "boʻlib", "bo'lib", "lekin", "biroq", "agar", "shu", "u", "ular", "men", "sen", "biz", "nima", "qanday"}
DE_FUNC = {"und", "der", "die", "das", "ist", "nicht", "mit", "ein", "eine", "zu", "im", "auf", "sie", "ich", "du", "den",
           "dem", "des", "von", "wir", "es", "sind", "aus", "auch", "wie", "was", "wo", "für"}
FR_FUNC = {"le", "la", "les", "des", "est", "et", "une", "dans", "pour", "pas", "que", "qui", "sur", "avec", "je", "vous"}
TR_FUNC = {"ve", "bir", "bu", "için", "ile", "olan", "çok", "daha", "gibi", "değil", "ama", "olarak"}


def latin_foreign(text):
    """Name of a Latin-script foreign language when function words clearly outweigh Uzbek ones."""
    toks = [w.casefold() for w in re.findall(r"[A-Za-zÀ-ÿĞğİıŞşÇçÖöÜü'ʻʼ]+", text)]
    if len(toks) < 25:
        return None
    uz = sum(t in UZ_FUNC for t in toks)
    for name, fw in (("foreign_german", DE_FUNC), ("foreign_french", FR_FUNC), ("foreign_turkish", TR_FUNC)):
        k = sum(t in fw for t in toks)
        if k >= 5 and k > 3 * max(uz, 1):
            return name
    return None


def script_share(text):
    lat = len(_LAT_LETTER.findall(text))
    cyr = len(_CYR_LETTER.findall(text))
    tot = lat + cyr
    return (lat / tot, cyr / tot) if tot else (0.0, 0.0)


def align_words(src, dst):
    a = [norm_word(w).translate(CYR_TO_LAT) for w in words(src)]
    b = [norm_word(w).translate(CYR_TO_LAT) for w in words(dst)]
    return a, b, SequenceMatcher(None, a, b, autojunk=False)


def source_agreement(raw, final, artifacts=(), layer=None):
    """Compare the model output with the model's own input (raw OCR after preprocessing).

    An added word is unsupported only if it is absent from the nearby raw OCR and is also
    unknown to the lexicon or (when a usable text layer exists) absent from the PDF text.
    Omitted spans count only when they are mostly real words (not OCR noise)."""
    for art in artifacts:
        raw = raw.replace(art, " ")
    final = re.sub(r"\\[A-Za-z]+", " ", final)  # LaTeX commands are markup, not added words
    a, b, sm = align_words(raw, final)
    a_orig, b_orig = words(raw), words(final)
    layer_set = None
    if layer and text_layer_quality(layer)["usable"]:
        layer_set = {norm_word(w).translate(CYR_TO_LAT) for w in words(layer)}
    omissions, additions = [], []
    src_set = set(a)
    src_pool = [x for x in src_set if len(x) > 3]
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op in ("delete", "replace") and (i2 - i1) >= 12 and (j2 - j1) < 0.3 * (i2 - i1):
            gone = [w for w in a_orig[i1:i2] if len(w) > 2]
            if gone and sum(1 for w in gone if known(w)) / len(gone) >= 0.5:
                omissions.append({"words": i2 - i1, "sample": " ".join(a_orig[i1:i1 + 12])})
        if op in ("insert", "replace"):
            span = a[max(0, i1 - 3):i2 + 3]
            for k in range(j1, j2):
                t = b[k]
                if len(t) <= 3 or t in src_set or t.isdigit():
                    continue
                if max((fuzz.ratio(t, s) for s in span), default=0) >= 60:
                    continue
                # order-independent: tables and columns are often reordered by layout repair
                if src_pool and process.extractOne(t, src_pool, scorer=fuzz.ratio, score_cutoff=70):
                    continue
                if layer_set is not None and t in layer_set:
                    continue
                if layer_set is None and known(b_orig[k]):
                    continue
                additions.append(b_orig[k])
    recall = sum((Counter(a) & Counter(b)).values()) / len(a) if a else 1.0
    return {"recall": round(recall, 4), "omissions": omissions, "additions": additions[:20],
            "src_words": len(a), "out_words": len(b)}


def detect(final_text, blocks, raw_text, page, label=None, artifacts=(), layer=None):
    f = []

    def add(code, sev, count=1, sample=None):
        f.append({"code": code, "severity": sev, "count": count, **({"sample": sample} if sample else {})})

    t = final_text
    if not t.strip():
        add("EMPTY_OUTPUT", "critical")
        return f
    ev = legacy_evidence(t)
    if ev and ev["scored"] >= 3 and ev["hit_rate"] >= 0.4:
        add("LEGACY_FONT_MOJIBAKE", "critical", ev["candidates"], legacy_candidates(t)[0][2])
    if _UTF8_MOJIBAKE.search(t):
        add("UTF8_MOJIBAKE", "critical")
    if "\ufffd" in t:
        add("REPLACEMENT_CHARACTER", "critical", t.count("\ufffd"))
    if _PUA.search(t):
        add("PRIVATE_USE_CHARACTER", "critical", len(_PUA.findall(t)))
    if _CONTROL.search(t):
        add("CONTROL_CHARACTER", "warning", len(_CONTROL.findall(t)))
    if _INVISIBLE.search(t):
        add("INVISIBLE_CHARACTER", "warning", len(_INVISIBLE.findall(t)))
    if unicodedata.normalize("NFC", t) != t:
        add("NOT_NFC", "warning")
    mixed = [w for w in re.findall(r"\w+", _PROTECT.sub(" ", t)) if _LAT_LETTER.search(w) and _CYR_LETTER.search(w)]
    if mixed:
        add("MIXED_SCRIPT_WORD", "critical", len(mixed), mixed[0])
    bad_og = _APOS_BAD_OG.findall(t)
    if bad_og:
        add("APOSTROPHE_NONCANONICAL", "warning", len(bad_og))
    if _TUTUQ_BAD.search(t):
        add("TUTUQ_NONCANONICAL", "warning", len(_TUTUQ_BAD.findall(t)))
    if "\\n" in t and re.search(r"\\n(?![a-z]{2,})", t):
        add("LITERAL_NEWLINE", "critical")
    if _LABEL_LEAK.search(t):
        add("LABEL_LEAK", "critical", sample=_LABEL_LEAK.search(t).group())
    wrapped = sum(b["text"].count("\n") for b in blocks if b.get("type") == "paragraph"
                  and "\n" in b["text"] and not is_verse(b["text"]))
    if wrapped:
        add("HARD_WRAP", "warning", wrapped)
    if re.search(r"\w-\n\w", t):
        add("LINEBREAK_HYPHEN", "warning", len(re.findall(r"\w-\n\w", t)))
    if any(ln.strip().casefold() in KNOWN_WATERMARKS for ln in t.replace("\u00a0", " ").splitlines()):
        add("WATERMARK_LEFT", "warning")
    if blocks and (is_page_number(blocks[0]["text"], page, label) or is_page_number(blocks[-1]["text"], page, label)):
        add("PAGE_NUMBER_LEFT", "warning")
    for b in blocks:
        if b.get("type") == "table" and "|" in b["text"]:
            counts = {ln.count("|") for ln in b["text"].splitlines() if ln.strip().startswith("|")}
            if len(counts) > 1:
                add("TABLE_MALFORMED", "warning", sample=b["text"][:80])
        if b.get("type") in ("formula", "paragraph") and "$" in b["text"]:
            errs = validate_latex_formulas(b["text"], block_type=b.get("type"))
            if errs:
                add("FORMULA_INVALID", "warning", len(errs), errs[0])
    paras = [b["text"].strip() for b in blocks if len(b["text"].strip()) > 40]
    dup = len(paras) - len(set(paras))
    if dup:
        add("REPEATED_PARAGRAPH", "critical", dup)
    toks = [norm_word(w) for w in words(t)]
    grams = Counter(tuple(toks[i:i + 6]) for i in range(max(0, len(toks) - 5)))
    if grams and grams.most_common(1)[0][1] >= 4:
        add("REPETITION_LOOP", "critical", grams.most_common(1)[0][1], " ".join(grams.most_common(1)[0][0]))
    if len(toks) >= 40:
        lex = lexicon()
        oov = sum(1 for w in toks if len(w) > 2 and w not in lex) / len(toks)
        if oov > 0.35:
            add("SPELLING_CORRUPTION_REVIEW", "warning", sample=f"oov={oov:.2f}")
    if raw_text and raw_text.strip():
        sa = source_agreement(raw_text, t, artifacts, layer=layer)
        if sa["omissions"]:
            add("CONTENT_OMISSION", "critical", sum(o["words"] for o in sa["omissions"]), sa["omissions"][0]["sample"])
        if sa["additions"]:
            add("UNSUPPORTED_ADDITION", "critical" if len(sa["additions"]) >= 3 else "warning",
                len(sa["additions"]), " ".join(sa["additions"][:5]))
        rl, rc = script_share(raw_text)
        fl, fc = script_share(t)
        if (rc > 0.7 and fl > 0.7) or (rl > 0.7 and fc > 0.7):
            add("SCRIPT_CHANGED", "critical", sample=f"source lat/cyr {rl:.2f}/{rc:.2f} -> {fl:.2f}/{fc:.2f}")
        dr = sorted(re.findall(r"\d+", raw_text))
        df = sorted(re.findall(r"\d+", t))
        if dr != df:
            miss = list((Counter(dr) - Counter(df)).elements())
            extra = list((Counter(df) - Counter(dr)).elements())
            miss = [m for m in miss if m not in (str(page), str(label or ""))]
            if miss or extra:
                add("NUMBER_MISMATCH", "warning", len(miss) + len(extra), f"missing {miss[:5]} extra {extra[:5]}")
    return f


# =============================================================================
# Source text (PDF text layer) and paragraphing of source lines
# =============================================================================
def text_layer(pdf_doc, page):
    try:
        return pdf_doc[page - 1].get_text()
    except Exception:
        return ""


def text_layer_quality(text):
    """Lexicon coverage of a source text (decoded first if it is legacy-font text)."""
    text = re.sub(r"(?<=[OoGg])[‗\"](?=[a-z])", "ʻ", text)
    ws = [w for w in words(text) if len(w) > 2]
    if len(ws) < 30:
        return {"usable": False, "words": len(ws), "coverage": None}
    cov = sum(1 for w in ws if known(w)) / len(ws)
    return {"usable": cov >= 0.75, "words": len(ws), "coverage": round(cov, 3)}


def strip_edge_lines(lines, repeated):
    """Drop repeated running header/footer lines among the first and last two text lines."""
    if not repeated:
        return lines, 0
    idx = [i for i, ln in enumerate(lines) if ln.strip()]
    edge = set(idx[:2] + idx[-2:])
    kept = [ln for i, ln in enumerate(lines) if not (i in edge and ln.strip() in repeated)]
    return kept, len(lines) - len(kept)


def paragraphs_from_source(raw, page, label=None, repeated=()):
    """Rebuild blocks from source lines: blank lines and indentation start paragraphs."""
    lines, _ = strip_edge_lines(raw.replace("\u00a0", " ").split("\n"), set(repeated))
    indents = Counter(len(ln) - len(ln.lstrip()) for ln in lines if ln.strip())
    base = indents.most_common(1)[0][0] if indents else 0
    paras, cur = [], []
    for ln in lines:
        s = ln.strip()
        if len(re.findall(r" {3,}", s)) < 2:  # keep spacing only where it looks tabular
            s = re.sub(r" {2,}", " ", s)
        if not s or s.casefold() in KNOWN_WATERMARKS or is_page_number(s, page, label):
            if cur:
                paras.append(cur)
                cur = []
            continue
        if cur and len(ln) - len(ln.lstrip()) >= base + 2 and cur[-1].endswith(TERMINAL):
            paras.append(cur)
            cur = []
        cur.append(s)
    if cur:
        paras.append(cur)
    blocks = []
    for p in paras:
        text = "\n".join(p)
        if len(p) == 1 and len(text) < 90 and not text.endswith(TERMINAL[:4]) and (text.isupper() or text.istitle()):
            blocks.append({"type": "heading", "text": text})
        else:
            blocks.append({"type": "paragraph", "text": text})
    return blocks


# =============================================================================
# Page repair
# =============================================================================
def repair_blocks(blocks, page, label=None, doc_legacy=False, repeated=()):
    """Deterministic repairs on model blocks. Returns (blocks, repairs)."""
    reps = Counter()
    log = []
    out = []
    if repeated and blocks:  # running headers/footers: page-edge lines only, before unwrapping
        flat = [(i, ln) for i, b in enumerate(blocks) for ln in b.get("text", "").split("\n")]
        kept, n = strip_edge_lines([ln for _, ln in flat], set(repeated))
        if n:
            gone = Counter(ln for _, ln in flat) - Counter(kept)
            rebuilt = {}
            for i, ln in flat:
                if gone.get(ln, 0) and ln.strip() in repeated:
                    gone[ln] -= 1
                    continue
                rebuilt.setdefault(i, []).append(ln)
            blocks = [{**b, "text": "\n".join(rebuilt[i])} for i, b in enumerate(blocks) if "".join(rebuilt.get(i, [])).strip()]
            reps["RUNNING_HEADER_REMOVED"] += n
            log.append({"rule": "RUNNING_HEADER_REMOVED", "count": n})

    def note(r):
        if r:
            reps[r["rule"]] += r.get("count", 1) if r.get("applied", True) else 0
            if r.get("applied", True):
                log.append(r)

    for i, b in enumerate(blocks):
        t, btype = b.get("text", ""), b.get("type", "paragraph")
        if (i in (0, len(blocks) - 1)) and is_page_number(t, page, label):
            note({"rule": "PAGE_NUMBER_REMOVED", "count": 1, "samples": [[t, ""]]})
            continue
        lines = t.replace("\u00a0", " ").split("\n")
        kept = [ln for ln in lines if ln.strip().casefold() not in KNOWN_WATERMARKS]
        if len(kept) != len(lines):
            note({"rule": "WATERMARK_REMOVED", "count": len(lines) - len(kept)})
            if not "".join(kept).strip():
                continue
            t = "\n".join(kept)
        t, r = repair_invisible(t)
        note(r)
        if btype not in ("formula", "code"):
            t2, n = repair_literal_newlines(t, block_type=btype)
            if t2 != t:
                note({"rule": "LITERAL_NEWLINE_REPAIRED", "count": max(1, n if isinstance(n, int) else 1)})
                t = t2
        t, r = repair_legacy_font(t, doc_established=doc_legacy)
        note(r)
        if btype not in ("code",):
            t, r = repair_homoglyphs(t)
            note(r)
            t, r = repair_ocr_confusions(t)
            note(r)
            t, r = repair_split_apostrophe(t)
            note(r)
        if btype not in ("formula", "code"):
            t, r = repair_substitute_apostrophes(t)
            note(r)
            t, r = repair_ascii_apostrophes(t)
            note(r)
        if btype not in ("formula", "code"):
            t2 = normalize_uzbek_apostrophes(t)
            if t2 != t:
                diff = sum(1 for x, y in zip(t, t2) if x != y)
                note({"rule": "UZBEK_APOSTROPHE", "count": diff})
                t = t2
        t, joins, hy = unwrap_block(t, btype)
        if joins:
            note({"rule": "PARAGRAPH_UNWRAP", "count": joins})
        if hy:
            note({"rule": "HYPHENATION_JOIN", "count": hy})
        t = unicodedata.normalize("NFC", t).strip()
        if t:
            out.append({**b, "text": t})
    return out, reps, log


def page_text(blocks):
    return "\n\n".join(b["text"] for b in blocks if b.get("text"))


_L2C_DI = (("oʻ", "ў"), ("o'", "ў"), ("o‘", "ў"), ("gʻ", "ғ"), ("g'", "ғ"), ("g‘", "ғ"), ("sh", "ш"),
           ("ch", "ч"), ("yo", "ё"), ("yu", "ю"), ("ya", "я"), ("ye", "е"))
_L2C = dict(zip("abdefghijklmnopqrstuvxyzʼ'", "абдефгҳижклмнопқрстувхйзъъ"))
_C2L = {"ш": "sh", "ч": "ch", "ё": "yo", "ю": "yu", "я": "ya", "ў": "oʻ", "ғ": "gʻ", "қ": "q", "ҳ": "h",
        "х": "x", "ц": "ts", "й": "y", "ъ": "ʼ", "э": "e", "ж": "j", **dict(zip("абвгдезиклмнопрстуф", "abvgdeziklmnoprstuf"))}
_ANY_WORD = re.compile(r"[^\W\d_]+(?:[ʻʼ'‘][^\W\d_]+)*")


def _case_like(src, out):
    return out.upper() if src.isupper() and len(src) > 1 else out[:1].upper() + out[1:] if src[:1].isupper() else out


def uz_lat_to_cyr(w):
    t, out, i = w.lower(), [], 0
    while i < len(t):
        for a, b in _L2C_DI:
            if t.startswith(a, i):
                out.append(b); i += len(a); break
        else:
            out.append("э" if t[i] == "e" and i == 0 else _L2C.get(t[i], t[i])); i += 1
    return _case_like(w, "".join(out))


def uz_cyr_to_lat(w):
    t = w.lower()
    out = "".join(("ye" if ch == "е" and i == 0 else _C2L.get(ch, ch)) for i, ch in enumerate(t))
    return _case_like(w, out)


def repair_script_island(blocks, source_text):
    """'Тўкин Quyosh нурида' -> 'Тўкин Қуёш нурида' only when the source (PDF text layer or OCR
    input) contains the converted word and not the emitted one. Without source evidence nothing changes."""
    if not source_text:
        return blocks, None
    src = set(w.casefold() for w in _ANY_WORD.findall(unicodedata.normalize("NFC", source_text)))
    n, samples = 0, []
    out = []
    for b in blocks:
        text = b.get("text", "")
        if b.get("type") in ("formula", "code", "table") or not text:
            out.append(b); continue
        toks = list(_ANY_WORD.finditer(text))
        repl = []
        for i, m in enumerate(toks):
            w = m.group()
            lat, cyr = bool(_LAT_LETTER.search(w)), bool(_CYR_LETTER.search(w))
            if lat == cyr or not _fixable(w) or w.casefold() in src:
                continue
            nb = [x.group() for x in toks[max(0, i - 2):i] + toks[i + 1:i + 3]]
            if not nb or not all(bool(_CYR_LETTER.search(x)) == lat for x in nb):
                continue  # only a single-script island inside the other script
            cand = uz_lat_to_cyr(w) if lat else uz_cyr_to_lat(w)
            if cand.casefold() in src:
                repl.append((m.start(), m.end(), cand))
                n += 1
                if len(samples) < 4:
                    samples.append([w, cand])
        for a, z, c in reversed(repl):
            text = text[:a] + c + text[z:]
        out.append({**b, "text": text} if repl else b)
    return out, ({"rule": "SCRIPT_ISLAND_SOURCE_EVIDENCE", "count": n, "samples": samples} if n else None)


def process_page(page_obj, raw_page, layer_text, page, doc_legacy=False, repeated=(), force_source=None):
    """Detect, repair and if needed recover one page. Returns a record (no I/O)."""
    blocks = page_obj.get("blocks", [])
    label = (raw_page or {}).get("page_label")
    raw = (raw_page or {}).get("text", "") or ""
    final = page_text(blocks)
    found = detect(final, blocks, raw, page, label, layer=repair_legacy_font(layer_text or "", doc_established=doc_legacy)[0])
    ev = legacy_evidence(final)
    doc_legacy = doc_legacy or bool(ev and ev["scored"] >= 3 and ev["hit_rate"] >= 0.6)
    codes = {x["code"] for x in found}

    new_blocks, reps, log = repair_blocks(blocks, page, label, doc_legacy, repeated)
    source_text = "\n".join([repair_legacy_font(layer_text or "", doc_established=doc_legacy)[0], raw])
    for fn in (repair_script_island, repair_ocr_confusions_from_source):
        new_blocks, rec_ = fn(new_blocks, source_text)
        if rec_:
            reps[rec_["rule"]] += rec_["count"]
            log = log + [rec_]
    method = "deterministic"
    evidence = {}

    # Source recovery when the model output lost or changed source content.
    needs_source = {x["code"] for x in found if x["severity"] == "critical"} & {
        "CONTENT_OMISSION", "SCRIPT_CHANGED", "UNSUPPORTED_ADDITION", "REPETITION_LOOP",
        "LABEL_LEAK", "EMPTY_OUTPUT", "REPEATED_PARAGRAPH"}
    soft = {"UNSUPPORTED_ADDITION"} & codes  # small additions: recover when the source allows, else keep
    if force_source:  # e.g. validator deviation against a complete text layer; kept only if it validates
        soft = soft | {force_source}
    if (needs_source or soft) and raw.strip():
        src_raw, r = repair_legacy_font(raw, doc_established=doc_legacy)
        src_layer, _ = repair_legacy_font(layer_text or "", doc_established=doc_legacy)
        q = text_layer_quality(src_layer)
        agree = None
        if q["usable"]:
            a, b, sm = align_words(src_layer, src_raw)
            agree = round(sm.ratio(), 4)
        evidence = {"text_layer": q, "raw_vs_text_layer": agree, "trigger": sorted(needs_source or soft)}
        if agree is not None and agree >= 0.90:
            rec_blocks, reps2, log2 = repair_blocks(paragraphs_from_source(src_raw, page, label, repeated), page, label, doc_legacy)
            new_blocks, reps, log = rec_blocks, reps2, log2 + ([r] if r and r.get("applied") else [])
            reps["SOURCE_RECOVERY"] += 1
            method = "source_recovered"
        elif needs_source:
            method = "unresolved"
    return {"page": page, "found": found, "legacy": doc_legacy, "repairs": dict(reps), "repair_log": log[:12],
            "blocks": new_blocks, "method": method, "evidence": evidence,
            "continues_to_next": page_obj.get("continues_to_next"),
            "continues_from_previous": page_obj.get("continues_from_previous")}


# =============================================================================
# Independent validation
# =============================================================================
# Written separately from the detectors and repairs above on purpose: it compares
# the repaired text with the PDF's own text layer through a confusable-folding,
# punctuation-folding skeleton, and runs its own residual checks.
_V_APOS = str.maketrans({c: "'" for c in "'’‘`´ʻʼ′‗"})
_V_QUOTE = str.maketrans({c: '"' for c in "„“”«»‟"})
_V_DASH = str.maketrans({c: "-" for c in "–—−‒"})
_V_LEGACY_LEFT = re.compile(r"[іґІµЈ¤Ґ]|[\u00c0-\u00ff]{3,}")
_V_RESIDUAL = re.compile(r"[\ufffd\ue000-\uf8ff]|\\n(?![a-z]{2})|\"blocks\"\s*:")


def _skeleton(text):
    t = unicodedata.normalize("NFC", text).replace("\u00ad", "")
    t = t.translate(_V_APOS).translate(_V_QUOTE).translate(_V_DASH).translate(CYR_TO_LAT)
    t = re.sub(r"(?<=[OoGg])\"(?=[a-z])", "'", t)
    t = re.sub(r"(?<=\w)-\s*(?=\w)", "", t)  # hyphenation/compound choice is not scored
    # A dropped Oʻ/Gʻ apostrophe may be missing in the text layer as well; score both sides alike.
    t = _SPLIT_OG.sub(lambda m: f"{m.group(1)}'{m.group(2)}" if _impossible_onset(m.group(2)) else m.group(), t)
    return re.sub(r"\s+", " ", t).strip()


_NUM_TOKEN = re.compile(r"(?<![\d.,])\d{1,3}(?:[ \u00a0\u202f\u2009]\d{3})+(?![\d])|\d+(?:[.,]\d+)?")


def numeric_tokens(text):
    """Numbers as written values: '1 000' == '1000' and '0,15' == '0.15', while leading zeros,
    digit order and exponents stay significant ('005' != '5', '0.15' != '0.51', 'x^2' != 'x^3')."""
    out = []
    for m in _NUM_TOKEN.finditer(text):
        t = re.sub(r"[ \u00a0\u202f\u2009]", "", m.group())
        out.append(t.replace(",", "."))
    return out


def numbers_score(ref, hyp):
    """Share of source numbers present in the output. Plain digit runs and grouped values are both
    scored and the better one kept: table cells '12 345' must not merge, yet '1 000' == '1000'."""
    best = 1.0
    for tok in (lambda t: re.findall(r"\d+", t), numeric_tokens):
        rn, hn = Counter(tok(ref)), Counter(tok(hyp))
        if not rn:
            return 1.0
        sc = sum((rn & hn).values()) / sum(rn.values())
        best = sc if tok is not numeric_tokens else max(best, sc)
    return round(best, 4)


def reference_lines(layer, page, label, repeated):
    keep = []
    for ln in layer.replace("\u00a0", " ").split("\n"):
        s = ln.strip()
        if not s or s.casefold() in KNOWN_WATERMARKS or is_page_number(s, page, label) or s in repeated:
            continue
        keep.append(s)
    return "\n".join(keep)


def repeated_edge_lines(layers):
    """Lines found at the top or bottom of at least 3 pages and 25% of the document."""
    cnt = Counter()
    for t in layers:
        ls = [ln.strip() for ln in t.replace("\u00a0", " ").split("\n") if ln.strip()]
        cnt.update(set(ls[:2] + ls[-2:]))
    need = max(3, int(0.25 * len(layers)))
    return {s for s, k in cnt.items() if k >= need and len(s) <= 120 and re.search(r"[^\W\d_]{2}", s)} if len(layers) >= 5 else set()


def validate(repaired_text, layer_text, page, label=None, repeated=(), method="deterministic", raw_text=None):
    residual = []
    if _V_LEGACY_LEFT.search(repaired_text):
        residual.append("LEGACY_OR_MOJIBAKE_LEFT")
    if _V_RESIDUAL.search(repaired_text):
        residual.append("RESIDUAL_CORRUPTION")
    if re.search(rf"[A-Za-z][{_CYR}]|[{_CYR}][A-Za-z]", repaired_text):
        residual.append("MIXED_SCRIPT_LEFT")
    if not repaired_text.strip():
        residual.append("EMPTY")
    ref_raw, _ = repair_legacy_font(layer_text or "", doc_established=True)
    q = text_layer_quality(ref_raw)
    out = {"residual": residual, "reference": "none", "cer": None, "wer": None, "numbers": None}
    if not q["usable"]:
        out["status"] = "unverifiable" if not residual else "review"
        out["reference_quality"] = q
        return out
    ref = _skeleton(reference_lines(ref_raw, page, label, set(repeated)))
    hyp = _skeleton(repaired_text)
    out["reference"] = "pdf_text_layer"
    out["reference_quality"] = q
    if raw_text:  # the text layer can miss image regions that OCR read
        raw_sk = _skeleton(reference_lines(raw_text, page, label, set(repeated)))
        cover = len(ref) / len(raw_sk) if raw_sk else 1.0
        out["reference_coverage"] = round(cover, 3)
        if cover < 0.85:
            out["reference"] = "pdf_text_layer_partial"
            out["status"] = "unverifiable" if not residual else "review"
            return out
    out["cer"] = round(Levenshtein.normalized_distance(ref, hyp), 4)
    rw, hw = ref.split(), hyp.split()
    out["wer"] = round(Levenshtein.normalized_distance(rw, hw), 4)
    out["numbers"] = numbers_score(ref, hyp)
    ok = not residual and out["cer"] <= 0.03 and out["wer"] <= 0.08 and out["numbers"] >= 0.98
    if method == "source_recovered":
        out["status"] = "source_verified" if ok else "review"
    else:
        out["status"] = "validated" if ok else "review"
    return out
