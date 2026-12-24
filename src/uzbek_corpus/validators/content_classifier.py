"""
Document/Script Detection, Adaptive Content Classification, and Multilingual /
Uzbek Cyrillic / Arabic RTL-LTR / Numerical Reference / 2-Up Page-Number Validators.

Implements Sections 2A, 2B, 2C, 2D, 2I, 2K, and 3 without mutating source text
or performing unsafe unconditional replacements.
"""

import re
import unicodedata
from collections import Counter

from uzbek_corpus.validators.text_normalizer import (
    detect_poetry_or_columns,
    normalize_math_digits,
)

# Unicode script ranges
_ARABIC_CORE_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_ARABIC_PRES_FORM_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
_ARABIC_DIACRITIC_RE = re.compile(r"[\u064B-\u065F\u0670]")
_ARABIC_INDIC_DIGIT_RE = re.compile(r"[\u0660-\u0669\u06F0-\u06F9]")
_BIDI_CTRL_RE = re.compile(r"[\u200E\u200F\u202A-\u202E\u2066-\u2069]")
_BIDI_EMBED_OPEN = set("\u202A\u202B\u202D\u202E\u2066\u2067\u2068")
_BIDI_EMBED_CLOSE = set("\u202C\u2069")

_CYRILLIC_RE = re.compile(r"[\u0400-\u052F]")
_UZ_CYR_SPECIAL_RE = re.compile(r"[ҚқҲҳҒғЎў]")
_RU_ONLY_LETTERS_RE = re.compile(r"[ЫыЩщЭэ]")
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z\u02BB\u02BC]{2,}\b")
_UZ_LATIN_MARKER_RE = re.compile(r"(?:[OoGg]\u02bb|\b(?:va|bilan|uchun|bo\u02bbl|o\u02bbzbek|qilish|etish)\b)", re.IGNORECASE)

# Legitimate Russian stopwords to avoid misflagging Russian text as Uzbek Cyrillic corruption
_RUSSIAN_STOPWORDS = {
    "что", "как", "для", "или", "при", "под", "над", "без", "про", "через",
    "между", "после", "перед", "этого", "этой", "этом", "было", "были", "быть",
    "может", "также", "более", "только", "своей", "своих", "которые", "который",
    "которая", "которое", "является", "году", "года", "века", "области", "страны",
}

# Verified Uzbek Cyrillic stems where OCR frequently drops Қ/қ, Ҳ/ҳ, Ғ/ғ, Ў/ў
# (Only checked on predominantly Uzbek Cyrillic passages, NEVER on Russian passages!)
_UZBEK_CYRILLIC_CORRUPTION_RE = re.compile(
    r"\b(?:"
    # к -> қ
    r"кил(?:ди|ган|иш|мок|увчи|ади|инг|май|иб|инган)"
    r"|олмок|бермок|этмок|тузмок|изламок|кидирмок|англамок|кайт(?:иб|мок)"
    r"|кабул|кудрат|кисм(?:и|ида|дан)?|орка(?:си|га|дан)?|факат|халк(?:и|нинг)?"
    r"|тадкикот(?:лар|и)?|иктисод(?:ий|иёт)?|тараккиёт|вакт(?:да|ида|и)?|нукта(?:и|си)?"
    r"|кишлок|уйку(?:дан|си)?|иссик|совук|юкори(?:да|ги)?|якин(?:да)?|хукук(?:ий)?"
    # х -> ҳ
    r"|хакида(?:ги)?|хукм(?:рон|и)?|мухтож|махсулот(?:лар)?|шахар(?:да|и)?|хоким(?:ият|лик)?"
    r"|ахвол|мухим|мехнат|рухий|ахоли(?:си)?|маънавий"
    r"|хамда|хамма|хар\s+бир|холат|хисоб(?:ла|га|и)?"
    # г -> ғ
    r"|огиз|ёгоч|чўг|ўгли|тугри(?:сида)?|тўгри(?:сида)?|боглан(?:ган|иш)?|соглик|бўгилиш"
    r"|ёруглик|маблаг|козогистон|фаргона"
    # у -> ў
    r"|узбекистон\w*|укувчи\w*|укитувчи\w*|булиб|булган|буйича|куйидаги|сузлар(?:и|дан)?"
    r"|кулланил\w*|уртасида|урин(?:да|га)?|узи(?:ни|нинг|га)?"
    r")\b",
    re.IGNORECASE,
)

# Dictionary numerical references like 40:27, 113:1, 114:1 (ASCII or Arabic-Indic)
_NUM_REF_RE = re.compile(r"(?<!\d)(\d{1,3})\s*:\s*(\d{1,3})(?!\d)")
_GLUED_REF_RE = re.compile(r"[A-Za-z\u0400-\u052F\u0600-\u06FF]\d{1,3}:\d{1,3}|\d{1,3}:\d{1,3}[A-Za-z\u0400-\u052F\u0600-\u06FF]")
_ARABIC_CYR_GLUE_RE = re.compile(
    r"[\u0600-\u06FF][\u0400-\u052FA-Za-z]|[\u0400-\u052FA-Za-z][\u0600-\u06FF]"
)
_ARABIC_OCR_GARBLE_RE = re.compile(
    r"(?:[\u0600-\u06FF]\s*(?:[A-Z]{2,}\d|\d[a-zäöü]{1,2}\b)|(?:[A-Z]{2,}\d|\d[äöü])\s*[\u0600-\u06FF])"
)
_ALL_CAPS_HEADWORD_RE = re.compile(
    r"^(?:[\u0600-\u06FF\s\(\)—\-]+)?[А-ЯЎҚҒҲA-Z]{3,}(?:[:'’\-][А-ЯЎҚҒҲA-Z]{2,})*"
)
_MATH_SPAN_RE = re.compile(r"(\$\$[\s\S]*?\$\$|\$(?:\\.|[^$\\])+\$)")


def is_russian_passage(text):
    """Distinguish legitimate Russian prose from Uzbek Cyrillic text."""
    cyr_words = [w.casefold() for w in re.findall(r"\b[\u0400-\u052F]{2,}\b", text)]
    if len(cyr_words) < 6:
        return False
    uz_special = len(_UZ_CYR_SPECIAL_RE.findall(text))
    ru_stops = sum(1 for w in cyr_words if w in _RUSSIAN_STOPWORDS)
    ru_letters = len(_RU_ONLY_LETTERS_RE.findall(text))
    # Russian text has multiple Russian stopwords / ы,щ,э and almost zero Uzbek қ,ҳ,ғ,ў
    return (ru_stops >= 3 or (ru_letters >= 4 and ru_stops >= 2)) and (
        uz_special <= max(1, len(cyr_words) // 40)
    )


def detect_scripts_and_rtl(text):
    """
    Detect scripts present in a page and check for Arabic / RTL-LTR corruption
    without ever reversing Arabic strings or flagging valid multilingual text.
    """
    ar_core = _ARABIC_CORE_RE.findall(text)
    ar_pres = _ARABIC_PRES_FORM_RE.findall(text)
    ar_digits = _ARABIC_INDIC_DIGIT_RE.findall(text)
    bidi_chars = _BIDI_CTRL_RE.findall(text)
    cyr_chars = _CYRILLIC_RE.findall(text)
    lat_words = _LATIN_WORD_RE.findall(_MATH_SPAN_RE.sub(" ", text))

    scripts = []
    if len(cyr_chars) >= 10:
        if is_russian_passage(text):
            scripts.append("russian")
        else:
            scripts.append("uzbek_cyrillic")
    if len(lat_words) >= 5:
        if _UZ_LATIN_MARKER_RE.search(text):
            scripts.append("uzbek_latin")
        else:
            scripts.append("latin")
    if len(ar_core) + len(ar_pres) >= 3:
        scripts.append("arabic")
    if not scripts:
        scripts.append("unknown")

    arabic_errors = []
    rtl_ltr_issues = []

    has_arabic = (len(ar_core) + len(ar_pres)) >= 3

    if ar_pres:
        arabic_errors.append("ARABIC_PRESENTATION_FORM_CORRUPTION")

    if has_arabic:
        # Check for dangling diacritics at start of token (not preceded by an Arabic base letter)
        for m in _ARABIC_DIACRITIC_RE.finditer(text):
            idx = m.start()
            if idx == 0 or not _ARABIC_CORE_RE.match(text[idx - 1]):
                arabic_errors.append("ARABIC_DANGLING_DIACRITIC")
                break

        # Check for U+FFFD or PUA inside/near Arabic runs
        if re.search(r"[\u0600-\u06FF].{0,3}\ufffd|\ufffd.{0,3}[\u0600-\u06FF]", text):
            arabic_errors.append("ARABIC_REPLACEMENT_CHAR")

        # Check for OCR garble glued to Arabic text (e.g. "UL3", "1ä", "ATAPA@")
        if _ARABIC_OCR_GARBLE_RE.search(text):
            arabic_errors.append("ARABIC_OCR_GARBLE")

        # RTL/LTR collision: Arabic script directly glued to Cyrillic/Latin without whitespace
        if _ARABIC_CYR_GLUE_RE.search(text):
            rtl_ltr_issues.append("RTL_LTR_SCRIPT_COLLISION")

    # Check unbalanced Bidi embedding/isolate control characters
    if bidi_chars:
        opens = sum(1 for c in bidi_chars if c in _BIDI_EMBED_OPEN)
        closes = sum(1 for c in bidi_chars if c in _BIDI_EMBED_CLOSE)
        if opens != closes:
            rtl_ltr_issues.append("UNBALANCED_BIDI_CONTROL")
        # Stray invisible bidi overrides (LRO/RLO U+202D/U+202E) can corrupt logical order
        if "\u202d" in text or "\u202e" in text:
            rtl_ltr_issues.append("BIDI_OVERRIDE_CHARACTER")

    return {
        "scripts": scripts,
        "has_arabic": has_arabic,
        "arabic_char_count": len(ar_core) + len(ar_pres),
        "arabic_indic_digits": len(ar_digits),
        "bidi_control_count": len(bidi_chars),
        "is_multilingual": len(scripts) >= 2,
        "arabic_errors": sorted(set(arabic_errors)),
        "rtl_ltr_issues": sorted(set(rtl_ltr_issues)),
    }


def detect_uzbek_cyrillic_corruption(text):
    """
    Contextually detect likely Uzbek Cyrillic OCR drops (Қ/қ->К/к, Ҳ/ҳ->Х/х,
    Ғ/ғ->Г/г, Ў/ў->У/у) while skipping legitimate Russian passages.
    Does NOT perform unconditional character replacement.
    """
    clean = _MATH_SPAN_RE.sub(" ", text)
    if is_russian_passage(clean):
        return {"flagged": False, "is_russian": True, "count": 0, "samples": []}

    cyr_words = re.findall(r"\b[\u0400-\u052F]{3,}\b", clean)
    if len(cyr_words) < 6:
        return {"flagged": False, "is_russian": False, "count": 0, "samples": []}

    matches = [m.group(0) for m in _UZBEK_CYRILLIC_CORRUPTION_RE.finditer(clean)]
    # Ignore false triggers on Russian-loanword contexts by requiring >= 2 distinct hits
    # or >= 3 total hits on a page (single historical spelling variant shouldn't flood queue)
    unique_hits = sorted(set(m.casefold() for m in matches))
    flagged = len(matches) >= 3 or len(unique_hits) >= 2
    return {
        "flagged": flagged,
        "is_russian": False,
        "count": len(matches),
        "samples": unique_hits[:8],
    }


def validate_numerical_references(raw_ocr_text, restored_text):
    """
    Validate dictionary / scripture numerical references (e.g. 40:27, 113:1, 114:1)
    between OCR input and restored output (Section 2D).

    Detects:
      - Missing references
      - Changed or invented references
      - Suspicious separator corruption or digit-glue (e.g. 'а10:18', '2:2492')
      - Reordered reference lists
    """
    raw_norm = normalize_math_digits(raw_ocr_text or "")
    res_norm = normalize_math_digits(restored_text or "")

    raw_refs = [f"{a}:{b}" for a, b in _NUM_REF_RE.findall(raw_norm)]
    res_refs = [f"{a}:{b}" for a, b in _NUM_REF_RE.findall(res_norm)]

    issues = []

    if not raw_refs and not res_refs:
        return {"has_references": False, "issues": [], "raw_count": 0, "restored_count": 0}

    c_raw = Counter(raw_refs)
    c_res = Counter(res_refs)
    missing = c_raw - c_res
    added = c_res - c_raw

    if missing:
        issues.append({
            "reason": "NUMERICAL_REFERENCE_MISSING",
            "detail": f"missing={dict(list(missing.items())[:8])}",
        })
    if added:
        issues.append({
            "reason": "NUMERICAL_REFERENCE_CHANGED",
            "detail": f"added={dict(list(added.items())[:8])}",
        })
    if not missing and not added and raw_refs != res_refs and len(raw_refs) >= 3:
        issues.append({
            "reason": "NUMERICAL_REFERENCE_REORDERED",
            "detail": f"count={len(raw_refs)}",
        })

    # Detect glued letters/references (e.g. 'а10:18', 'нъбдхм39:3') or merged verse numbers (> 300)
    glued = _GLUED_REF_RE.findall(res_norm)
    if glued:
        issues.append({
            "reason": "NUMERICAL_REFERENCE_GLUED",
            "detail": f"samples={glued[:5]}",
        })

    # In dense reference pages (>= 5 colon refs), flag likely merged verse digits like 2:2492
    if len(res_refs) >= 5:
        merged_refs = [
            f"{a}:{b}" for a, b in re.findall(r"(?<!\d)(\d{1,3}):(\d{4,})(?!\d)", res_norm)
        ]
        if merged_refs:
            issues.append({
                "reason": "NUMERICAL_REFERENCE_CORRUPTED",
                "detail": f"merged={merged_refs[:5]}",
            })

    return {
        "has_references": True,
        "raw_count": len(raw_refs),
        "restored_count": len(res_refs),
        "issues": issues,
    }


def detect_two_up_page_numbers(raw_text, page_id=None, neighbors=None):
    """
    Detect verified printed page numbers on 2-up scanned PDFs (where 1 physical
    PDF page contains 2 scanned book pages, e.g. 428/429, 430/431, 356/357).

    Uses edge-line placement + consecutive-pair / 2*page_id sequence evidence.
    Never matches colon references (40:27) or mid-body content numbers.
    Returns set of verified printed page-number strings.
    """
    if not raw_text:
        return set()

    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return set()

    edge_lines = lines[:3] + lines[-3:]
    edge_ints = []
    for ln in edge_lines:
        # Skip lines containing colon references like "40:27"
        if _NUM_REF_RE.search(ln):
            continue
        # Standalone integer line (e.g. "468", "469")
        m_solo = re.fullmatch(r"[-—–·•\s]*(\d{1,4})[-—–·•.\s]*", ln)
        if m_solo:
            edge_ints.append(int(m_solo.group(1)))
            continue
        # Running 2-up header line like "356   فوق   قوم   قيل   357" or "312 عامل ... 313"
        m_pair = re.match(r"^(\d{1,4})\b.*\b(\d{1,4})$", ln)
        if m_pair:
            a, b = int(m_pair.group(1)), int(m_pair.group(2))
            if b == a + 1:
                edge_ints.extend([a, b])

    verified = set()
    unique_ints = sorted(set(edge_ints))

    # 1. Consecutive pair (n, n+1) on edge lines matching ~2*page_id (2-up scan!)
    for n in unique_ints:
        if (n + 1) in unique_ints:
            if page_id is None or abs(n - 2 * int(page_id)) <= 50:
                verified.add(str(n))
                verified.add(str(n + 1))

    # 2. Neighbor-verified printed page number sequence (offset +/-1 or +/-2 on page_id +/-1)
    if neighbors and page_id is not None:
        neigh_edge_nums = set()
        for nb in neighbors:
            if abs(nb.get("page", -999) - int(page_id)) != 1:
                continue
            nb_lines = [l.strip() for l in nb.get("text", "").splitlines() if l.strip()]
            for nl in nb_lines[:3] + nb_lines[-3:]:
                for tok in re.findall(r"(?<!\d)(\d{1,4})(?!\d)", nl):
                    neigh_edge_nums.add(int(tok))
        for n in unique_ints:
            if any((n + d) in neigh_edge_nums for d in (-2, -1, 1, 2)):
                verified.add(str(n))

    return verified


def classify_page_content(page_obj, ocr_page=None):
    """
    Adaptive page content & script classifier (Section 3).
    Routes downstream validation and recovery according to document structure
    rather than treating every page as ordinary prose.
    """
    blocks = page_obj.get("blocks", [])
    restored_text = "\n\n".join(b["text"] for b in blocks)
    script_info = detect_scripts_and_rtl(restored_text)

    has_tables = any(b["type"] == "table" for b in blocks)
    has_formulas = any(b["type"] == "formula" for b in blocks) or len(_MATH_SPAN_RE.findall(restored_text)) >= 3
    ref_count = len(_NUM_REF_RE.findall(normalize_math_digits(restored_text)))
    headword_blocks = sum(
        1 for b in blocks if _ALL_CAPS_HEADWORD_RE.match(b.get("text", "").strip())
    )
    is_dictionary = (
        ref_count >= 4
        or (script_info["has_arabic"] and (ref_count >= 2 or headword_blocks >= 3))
        or headword_blocks >= 5
    )

    poetry_hits = sum(
        1 for b in blocks
        if b["type"] == "paragraph" and detect_poetry_or_columns(b["text"])["is_poetry"]
    )
    is_poetry = poetry_hits >= 1 and not is_dictionary and not has_tables

    specialized = []
    if is_dictionary:
        specialized.append("dictionary")
    if script_info["has_arabic"]:
        specialized.append("arabic_multilingual")
    if has_tables:
        specialized.append("table")
    if has_formulas:
        specialized.append("formula")
    if is_poetry:
        specialized.append("poetry")

    if len(specialized) == 0:
        content_type = "prose"
    elif len(specialized) == 1:
        content_type = specialized[0]
    elif "dictionary" in specialized:
        content_type = "dictionary"
    else:
        content_type = "mixed"

    return {
        "content_type": content_type,
        "scripts": script_info["scripts"],
        "has_arabic": script_info["has_arabic"],
        "is_dictionary": is_dictionary,
        "is_poetry": is_poetry,
        "has_tables": has_tables,
        "has_formulas": has_formulas,
        "is_russian": "russian" in script_info["scripts"],
        "script_info": script_info,
    }
