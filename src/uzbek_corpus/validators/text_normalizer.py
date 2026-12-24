import re
import unicodedata
from collections import Counter

# Uzbek Latin character standard
LETTER_APOSTROPHE = "\u02bb"  # ʻ (Oʻ, Gʻ)
TUTUQ = "\u02bc"              # ʼ (tutuq sign)

APOSTROPHES = "'’‘`ʻʼ‟‗„"

# Standard Microsoft Symbol font PUA mapping (U+F020..U+F0FF) used by Word Equation 3.0 PDFs
SYMBOL_FONT_PUA_MAP = {
    "\uf020": " ", "\uf021": "!", "\uf022": "∀", "\uf023": "#", "\uf024": "∃",
    "\uf025": "%", "\uf026": "&", "\uf028": "(", "\uf029": ")", "\uf02a": "*",
    "\uf02b": "+", "\uf02c": ",", "\uf02d": "−", "\uf02e": ".", "\uf02f": "/",
    "\uf030": "0", "\uf031": "1", "\uf032": "2", "\uf033": "3", "\uf034": "4",
    "\uf035": "5", "\uf036": "6", "\uf037": "7", "\uf038": "8", "\uf039": "9",
    "\uf03a": ":", "\uf03b": ";", "\uf03c": "<", "\uf03d": "=", "\uf03e": ">",
    "\uf03f": "?", "\uf040": "≅", "\uf041": "Α", "\uf042": "Β", "\uf043": "Χ",
    "\uf044": "Δ", "\uf045": "Ε", "\uf046": "Φ", "\uf047": "Γ", "\uf048": "Η",
    "\uf049": "Ι", "\uf04b": "Κ", "\uf04c": "Λ", "\uf04d": "Μ", "\uf04e": "Ν",
    "\uf04f": "Ο", "\uf050": "Π", "\uf051": "Θ", "\uf052": "Ρ", "\uf053": "Σ",
    "\uf054": "Τ", "\uf055": "Υ", "\uf057": "Ω", "\uf058": "Ξ", "\uf059": "Ψ",
    "\uf05a": "Ζ", "\uf05b": "[", "\uf05d": "]", "\uf05e": "⊥", "\uf05f": "_",
    "\uf061": "α", "\uf062": "β", "\uf063": "χ", "\uf064": "δ", "\uf065": "ε",
    "\uf066": "φ", "\uf067": "γ", "\uf068": "η", "\uf069": "ι", "\uf06a": "φ",
    "\uf06b": "κ", "\uf06c": "λ", "\uf06d": "μ", "\uf06e": "ν", "\uf06f": "ο",
    "\uf070": "π", "\uf071": "θ", "\uf072": "ρ", "\uf073": "σ", "\uf074": "τ",
    "\uf075": "υ", "\uf076": "ϖ", "\uf077": "ω", "\uf078": "ξ", "\uf079": "ψ",
    "\uf07a": "ζ", "\uf07b": "{", "\uf07c": "|", "\uf07d": "}", "\uf07e": "~",
    "\uf0a3": "≤", "\uf0a4": "/", "\uf0a5": "∞", "\uf0a7": "♣", "\uf0ab": "↔",
    "\uf0ac": "←", "\uf0ad": "↑", "\uf0ae": "→", "\uf0af": "↓", "\uf0b0": "°",
    "\uf0b1": "±", "\uf0b2": "″", "\uf0b3": "≥", "\uf0b4": "×", "\uf0b5": "∝",
    "\uf0b6": "∂", "\uf0b7": "•", "\uf0b8": "÷", "\uf0b9": "≠", "\uf0ba": "≡",
    "\uf0bb": "≈", "\uf0bc": "…", "\uf0c5": "⊕", "\uf0c6": "∅", "\uf0c7": "∩",
    "\uf0c8": "∪", "\uf0c9": "⊃", "\uf0ca": "⊇", "\uf0cb": "⊄", "\uf0cc": "⊂",
    "\uf0cd": "⊆", "\uf0ce": "∈", "\uf0cf": "∉", "\uf0d0": "∠", "\uf0d1": "∇",
    "\uf0d5": "∏", "\uf0d6": "√", "\uf0d7": "·", "\uf0d8": "¬", "\uf0d9": "∧",
    "\uf0da": "∨", "\uf0db": "⇔", "\uf0dc": "⇐", "\uf0de": "⇒", "\uf0e5": "∑",
    "\uf0f2": "∫",
}
# Tall multi-row Equation 3.0 parenthesis/bracket pieces (always indicate 2D stacked fractions/matrices!)
SYMBOL_TALL_DELIM_PUA = frozenset(
    "\uf0e6\uf0e7\uf0e8\uf0e9\uf0ea\uf0eb\uf0ec\uf0ed\uf0ee\uf0ef"
    "\uf0f6\uf0f7\uf0f8\uf0f9\uf0fa\uf0fb\uf0fc\uf0fd\uf0fe"
)
_MOJIBAKE_RE = re.compile(r"(?:Ð[\x80-\xbf]|Ñ[\x80-\xbf]|Ã[\x80-\xbf]|Â[\xa0-\xbf]){2,}")
_INVISIBLE_BAD_RE = re.compile(r"[\u200b\u200c\u200d\u2060\u00ad\ufeff]")
_SUPP_PUA_RE = re.compile(r"[\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd]")
_SUSPICIOUS_NL_ARTIFACT_RE = re.compile(r"(?:[;,.]|\"|»)\s*n(?=\s+[A-ZА-ЯЎҚҒҲa-zа-яўқғҳ\\(\[])")
_HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z\u0400-\u052F\u02BB\u02BC]{2,})-\n([a-z\u0430-\u045F\u0491\u049B\u04B3\u045E]{2,})")

# Math superscript/subscript & Arabic-Indic digit normalization for numerical audits
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# Conservative verified Uzbek Cyrillic OCR fixes (whole-word only)
CYRILLIC_CORRECTIONS = {
    "Узбекистонда": "Ўзбекистонда",
    "Узбекистон": "Ўзбекистон",
    "Узбекистоннинг": "Ўзбекистоннинг",
    "Узбекистонни": "Ўзбекистонни",
    "Узбекистондан": "Ўзбекистондан",
    "узбекистон": "ўзбекистон",
    "узбекистонда": "ўзбекистонда",
}

KNOWN_WATERMARKS = {
    "www.ziyouz.com kutubxonasi",
    "www.ziyouz.com",
    "ziyouz.com kutubxonasi",
}

# LaTeX commands starting with \n that must NEVER be converted to newlines
_LATEX_N_COMMANDS = (
    "nabla", "natural", "nearrow", "neg", "neq", "ne", "newline",
    "nexists", "ngeq", "ngtr", "ni", "nleq", "nless", "nmid",
    "noindent", "nonumber", "normalsize", "not", "notin", "nparallel",
    "nprec", "nsim", "nsubseteq", "nsucc", "nsupseteq", "ntriangleleft",
    "ntriangleright", "nu", "nwarrow", "nvdash", "nVdash", "ncong",
)
_LATEX_N_PATTERN = re.compile(
    r"\\n(?!(?:" + "|".join(sorted(_LATEX_N_COMMANDS, key=len, reverse=True)) + r")(?![A-Za-z]))"
)

# Common valid Latin tokens inside Cyrillic scientific/technical text
_VALID_LATIN_IN_CYRILLIC = {
    "mm", "cm", "km", "mg", "kg", "ml", "Hz", "kHz", "MHz", "GHz",
    "kW", "MW", "eV", "MeV", "GeV", "mol", "rad", "sin", "cos",
    "tan", "tg", "ctg", "log", "ln", "exp", "lim", "max", "min",
    "const", "det", "mod", "pH", "DNA", "RNA", "ATP", "CO", "NO",
    "SO", "Fe", "Cu", "Zn", "Na", "Ca", "Mg", "Al", "Si", "Ag",
    "Au", "Hg", "Pb", "Cl", "Br", "He", "Ne", "Ar", "Kr", "Xe",
    "HTTP", "HTTPS", "URL", "PDF", "HTML", "JSON", "ISBN", "ISSN",
    "DOI", "UNESCO", "NATO", "UNICEF", "WHO", "USA", "USSR", "SSR",
    "CPU", "GPU", "RAM", "ROM", "USB", "API", "SQL", "AI", "ML",
}

_ROMAN_NUMERAL_RE = re.compile(r"^[IVXLCDM]+$")
_MATH_SPAN_RE = re.compile(r"(\$\$[\s\S]*?\$\$|\$(?:\\.|[^$\\])+\$)")
_THOUSANDS_SPACE_RE = re.compile(r"(?<![\d,.])(\d{1,3})[ \u00a0](\d{3})(?![\d])")
_LEADING_ZERO_RE = re.compile(r"\b0\d+\b")
_LATEX_EXP_SUB_RE = re.compile(r"[\^_]\{([^}]+)\}|[\^_]([A-Za-z0-9])")
_PROSE_WORD_RE = re.compile(r"\b[A-Za-z\u0400-\u052F\u02BB\u02BC]{4,}\b")
_KNOWN_MATH_WORDS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "log", "exp", "lim", "sup", "inf", "max", "min",
    "det", "dim", "ker", "deg", "gcd", "lcm", "arg", "mod", "const", "text",
    "mathrm", "mathbf", "mathit", "mathcal", "mathbb", "operatorname", "frac",
    "dfrac", "tfrac", "sqrt", "sum", "prod", "int", "iint", "iiint", "oint",
    "left", "right", "begin", "end", "cdot", "times", "div", "pm", "mp",
    "leq", "geq", "neq", "approx", "equiv", "sim", "simeq", "cong", "propto",
    "infty", "partial", "nabla", "forall", "exists", "in", "notin", "subset",
    "subseteq", "supset", "supseteq", "cup", "cap", "setminus", "emptyset",
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta",
    "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi",
    "rho", "sigma", "tau", "upsilon", "phi", "varphi", "chi", "psi", "omega",
    "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Phi", "Psi",
    "Omega", "rightarrow", "leftarrow", "Rightarrow", "Leftarrow", "leftrightarrow",
    "Leftrightarrow", "to", "mapsto", "quad", "qquad", "hline", "array", "matrix",
    "pmatrix", "bmatrix", "vmatrix", "cases", "aligned", "align", "over",
    "overline", "underline", "hat", "bar", "vec", "tilde", "dot", "ddot",
    "binom", "choose", "limits", "nolimits", "displaystyle", "textstyle",
    "bigr", "bigl", "Bigr", "Bigl", "biggr", "biggl", "mathrm", "text", "mbox",
}


def normalize_unicode(text):
    return unicodedata.normalize("NFC", text)


def normalize_math_digits(text):
    return (
        text.translate(_SUPERSCRIPTS)
        .translate(_SUBSCRIPTS)
        .translate(_ARABIC_INDIC_DIGITS)
    )


def extract_normalized_numbers(text):
    return re.findall(r"\d+", normalize_math_digits(text))


def numbers_equivalent(raw_text, restored_text):
    return extract_normalized_numbers(raw_text) == extract_normalized_numbers(restored_text)


def _strip_verified_artifacts_from_raw(raw_text, removed_artifacts):
    if not removed_artifacts:
        return raw_text
    cleaned = raw_text
    for art in removed_artifacts:
        orig = art.get("original") if isinstance(art, dict) else None
        if orig and orig in cleaned:
            cleaned = cleaned.replace(orig, "", 1)
    return cleaned


def _extract_edge_standalone_numbers(raw_text):
    """
    Return standalone integer tokens appearing on the first 2 or last 2
    non-empty lines of raw OCR text (typical un-preprocessed page headers/footers).
    """
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return set()
    edge_lines = lines[:2] + lines[-2:]
    edge_nums = set()
    for ln in edge_lines:
        # Match standalone page numbers like "13", "- 13 -", "— 13 —", "13."
        m = re.fullmatch(r"[-—–·•\s]*(\d{1,5})[-—–·•.\s]*", ln)
        if m:
            edge_nums.add(m.group(1))
    return edge_nums


def _normalize_thousands_spaces(text):
    # Apply repeatedly so "1 000 000" -> "1000000"
    prev = None
    cur = text
    while cur != prev:
        prev = cur
        cur = _THOUSANDS_SPACE_RE.sub(r"\1\2", cur)
    return cur


def _extract_exponent_tokens(text):
    """Extract superscript/exponent digit groups so x^2 vs x^3 is never masked."""
    exps = []
    for ch in text:
        if ch in "⁰¹²³⁴⁵⁶⁷⁸⁹":
            exps.append(ch.translate(_SUPERSCRIPTS))
    for m in re.finditer(r"\^\{(\d+)\}|\^(\d)", text):
        exps.append(m.group(1) or m.group(2))
    return exps


def compare_numbers(
    raw_text,
    restored_text,
    page_id=None,
    removed_artifacts=None,
    has_tables=False,
    has_formulas=False,
    verified_printed_page_nums=None,
):
    """
    Precision-improved numerical comparison between OCR input and restored text.

    Distinguishes:
      - verified removed page numbers (from preprocessing_artifacts or edge-line page numbers)
      - math superscript/subscript Unicode <-> LaTeX formatting (b² <-> $b^{2}$)
      - thousands space grouping (1 000 <-> 1000) without collapsing leading zeros (005 != 5)
      - decimal separator formatting (1,5 <-> 1.5 preserves identical digit sequences)
      - pure reading-order / table reordering (exact multiset match)
    Never masks:
      - changed numerical values (14 -> 1)
      - dropped leading zeros (005 -> 5)
      - changed exponents (x^2 -> x^3)
      - dropped or invented numbers
    """
    raw_clean = _strip_verified_artifacts_from_raw(raw_text, removed_artifacts)

    raw_math = normalize_math_digits(raw_clean)
    res_math = normalize_math_digits(restored_text)
    raw_math_joined = _normalize_thousands_spaces(raw_math)
    res_math_joined = _normalize_thousands_spaces(res_math)

    # 1. Leading-zero technical identifiers (e.g. 005, 010) must be preserved verbatim
    #    Check AFTER thousands-space joining so "1 000" -> "1000" is not misread as "000"
    raw_lz_id = Counter(re.findall(r"(?<![,.])\b0\d{1,}\b", raw_math_joined))
    res_lz_id = Counter(re.findall(r"(?<![,.])\b0\d{1,}\b", res_math_joined))
    leading_zero_lost = bool(raw_lz_id - res_lz_id)

    # 2. Exact match after superscript/subscript normalization
    raw_digits = re.findall(r"\d+", raw_math)
    res_digits = re.findall(r"\d+", res_math)
    if raw_digits == res_digits and not leading_zero_lost:
        return {
            "equivalent": True,
            "reason": "EXACT_OR_MATH_FORMAT_MATCH",
            "removed": {},
            "added": {},
            "leading_zero_mismatch": False,
        }

    # 3. Thousands-separator grouping normalization (1 000 <-> 1000)
    raw_joined = re.findall(r"\d+", raw_math_joined)
    res_joined = re.findall(r"\d+", res_math_joined)
    if raw_joined == res_joined and not leading_zero_lost:
        return {
            "equivalent": True,
            "reason": "THOUSANDS_SEPARATOR_FORMAT_MATCH",
            "removed": {},
            "added": {},
            "leading_zero_mismatch": False,
        }

    # 4. Multiset diff
    c_raw = Counter(raw_joined)
    c_res = Counter(res_joined)
    diff_rm = c_raw - c_res
    diff_add = c_res - c_raw

    # Check exact multiset match (reordered numbers, e.g. table/column reading order)
    if not diff_rm and not diff_add and not leading_zero_lost:
        # Verify exponent multiset didn't silently change (e.g. x^2 + y^3 -> x^3 + y^2)
        if has_formulas:
            raw_exp = Counter(_extract_exponent_tokens(raw_clean))
            res_exp = Counter(_extract_exponent_tokens(restored_text))
            if raw_exp and res_exp and raw_exp != res_exp:
                return {
                    "equivalent": False,
                    "reason": "EXPONENT_MISMATCH",
                    "removed": dict(raw_exp - res_exp),
                    "added": dict(res_exp - raw_exp),
                    "leading_zero_mismatch": leading_zero_lost,
                }
        return {
            "equivalent": True,
            "reason": "REORDERED_SAME_NUMBERS",
            "removed": {},
            "added": {},
            "leading_zero_mismatch": False,
        }

    # 5. Check if the ONLY removed number is a verified edge page number
    if not diff_add and not leading_zero_lost and len(diff_rm) == 1:
        only_num, cnt = next(iter(diff_rm.items()))
        if cnt == 1:
            edge_nums = _extract_edge_standalone_numbers(raw_clean)
            is_exact_page = page_id is not None and only_num == str(page_id)
            is_near_edge_page = (
                page_id is not None
                and only_num in edge_nums
                and only_num.isdigit()
                and abs(int(only_num) - int(page_id)) <= 15
            )
            if is_exact_page and (only_num in edge_nums or len(raw_clean.splitlines()) >= 3):
                # Extra guard: confirm page_id appeared on an edge line or standalone token
                lines = [ln.strip() for ln in raw_clean.splitlines() if ln.strip()]
                edge_blob = " ".join(lines[:2] + lines[-2:])
                if re.search(rf"(?<!\d){re.escape(only_num)}(?!\d)", edge_blob):
                    return {
                        "equivalent": True,
                        "reason": "EDGE_PAGE_NUMBER_REMOVED",
                        "removed": dict(diff_rm),
                        "added": {},
                        "leading_zero_mismatch": False,
                    }
            if is_near_edge_page:
                return {
                    "equivalent": True,
                    "reason": "BOOK_PAGE_NUMBER_REMOVED",
                    "removed": dict(diff_rm),
                    "added": {},
                    "leading_zero_mismatch": False,
                }

    # 6. Check if removing verified edge / 2-up printed page numbers leaves exact match
    if (page_id is not None or verified_printed_page_nums) and not leading_zero_lost:
        edge_nums = _extract_edge_standalone_numbers(raw_clean)
        verified_set = set(verified_printed_page_nums or ())
        for cand in list(diff_rm.keys()):
            if diff_rm[cand] != 1:
                continue
            if cand in verified_set:
                del diff_rm[cand]
            elif (
                page_id is not None
                and cand in edge_nums
                and cand.isdigit()
                and abs(int(cand) - int(page_id)) <= 15
            ):
                del diff_rm[cand]
        if not diff_rm and not diff_add:
            return {
                "equivalent": True,
                "reason": "VERIFIED_PRINTED_PAGE_NUMBER_REMOVED" if verified_set else "EDGE_PAGE_NUMBER_REMOVED",
                "removed": {},
                "added": {},
                "leading_zero_mismatch": False,
            }

    return {
        "equivalent": False,
        "reason": "LEADING_ZERO_MISMATCH" if leading_zero_lost else "GENUINE_NUMBER_MISMATCH",
        "removed": dict(diff_rm),
        "added": dict(diff_add),
        "leading_zero_mismatch": leading_zero_lost,
    }


def compute_length_ratio(raw_text, restored_text, removed_artifacts=None, has_tables=False):
    """
    Artifact-aware, whitespace-normalized length ratio.
    Eliminates LiteParse horizontal space-padding false positives while preserving
    genuine omission and hallucination detection.
    """
    raw_clean = _strip_verified_artifacts_from_raw(raw_text, removed_artifacts)
    raw_ws = re.sub(r"\s+", " ", raw_clean).strip()
    res_ws = re.sub(r"\s+", " ", restored_text).strip()

    # For Markdown tables, subtract synthetic separator lines (|---|---|) and excess pipes
    res_eff = res_ws
    if has_tables:
        lines_no_sep = [
            ln for ln in restored_text.splitlines()
            if not re.fullmatch(r"\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*", ln)
        ]
        res_eff = re.sub(r"\s+", " ", " ".join(lines_no_sep)).replace("|", " ")
        res_eff = re.sub(r"\s+", " ", res_eff).strip()

    raw_ratio = len(restored_text) / max(len(raw_text), 1)
    ws_ratio = len(res_eff) / max(len(raw_ws), 1)

    low_thresh = 0.70
    high_thresh = 1.45 if has_tables else 1.40
    # Short pages (< 80 non-space chars, e.g. title/chapter pages) have noisier ratios
    if len(raw_ws) < 80:
        low_thresh = 0.55
        high_thresh = 1.65

    within_bounds = low_thresh <= ws_ratio <= high_thresh
    return {
        "raw_ratio": round(raw_ratio, 3),
        "ws_ratio": round(ws_ratio, 3),
        "raw_ws_chars": len(raw_ws),
        "restored_ws_chars": len(res_eff),
        "within_bounds": within_bounds,
    }


def repair_literal_newlines(text, block_type="paragraph"):
    """
    Convert literal '\\n' escape artifacts (e.g. 'босди,\\nБир') into real
    newlines without damaging LaTeX commands (\\neq, \\nabla, \\nu) or math blocks.
    """
    if block_type == "formula" or "\\n" not in text:
        return text, 0

    conversions = 0

    def _replace_outside_math(segment):
        nonlocal conversions

        def _sub(match):
            nonlocal conversions
            start = match.start()
            bs = 0
            i = start - 1
            while i >= 0 and segment[i] == "\\":
                bs += 1
                i -= 1
            if bs % 2 == 1:
                return match.group(0)
            after = segment[match.end():match.end() + 1]
            if not after or after in " \t\n\"'«(“-—0123456789" or after.isalpha():
                conversions += 1
                return "\n"
            return match.group(0)

        return _LATEX_N_PATTERN.sub(_sub, segment)

    parts = _MATH_SPAN_RE.split(text)
    rebuilt = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            rebuilt.append(part)
        else:
            rebuilt.append(_replace_outside_math(part))

    return "".join(rebuilt), conversions


# Keep technical spans intact when a page arrives as undifferentiated text.
_UZ_MARKS = APOSTROPHES + "\"´ʹ′＇‛_"
_UZ_MARK_CLASS = re.escape(_UZ_MARKS)
_UZ_MARKED_WORD = re.compile(rf"(?<!\w)[A-Za-z]+(?:[{_UZ_MARK_CLASS}][A-Za-z]+)+(?!\w)")
_UZ_FINAL_LETTER = re.compile(
    rf"(?<![\w'‘’\"])(tog|bog|sog|yog|dog|chog|qulog|tug)[{_UZ_MARK_CLASS}](?![\w'‘’\"])", re.I,
)
_UZ_PROTECTED_SPANS = re.compile(
    _MATH_SPAN_RE.pattern + r"|(?:```[\s\S]*?```|~~~[\s\S]*?~~~|(?<!\w)`[^`\n]+`(?!\w)"
    r"|(?:https?://|www\.)[^\s<>]+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
    r"|^[ \t]*(?:(?:def|class|import|from|return|const|let|var|print|function)\b[^\n]*"
    r"|[^\n]*(?:=>|:=|\b[A-Za-z_]\w*\s*=\s*['\"])[^\n]*|[{}]\s*\"[^\n]*)$)",
    re.M,
)
_INITIAL_O_SUFFIXES = ('zbekiston', 'zbek', 'quvchi', 'qituvchi', 'quv', 'rganish', 'rgan', 'simlik', 'lka', 'tish', 'rtacha', 'rni', 'ynay', 'zvaqt',
 'rta', 'rin', 'zgarish', 'zgar', 'ziga', 'zaro', 'zini', 'zlari', 'zlashtir', 'lchov', 'lcham', 'rmon',
 'gʻil', "g'il", 'ylab', 'ylash', 'ynoq', 'shanda', 'sha', 'ng', 'qish', 'qib', 'qigan', 'qituv', 'tkaz',
 'tgan', 'tadi', 'tmoq', 'lim', 'zining', 'ovakl', 'rinish', 'rsat', 'taril', 'lib', 'lgan', 'lsa',
 'lmoq', 'lish', 'ladi', 'yicha', 'qil', 'ri', 'lan', 'shliq', 'sim', 'gʻil', 'z', 'q', 'n', 'yin', 't',
 'ch', 'chiril', 'sil', 'pir', 'zlashtir', 'qit', 'quvchi', 'tgan')
_INITIAL_G_SUFFIXES = ('oya', 'alaba', 'amxor', 'arb', 'arbiy', 'azab', 'azal', 'isht', 'olib', 'oyat', 'oyaviy', 'unaj',
 'urur', 'alla', 'oyib', 'oz', 'ovak', 'ulgʻula', 'oʻza', 'uncha', 'adir')
_TUTUQ_ROOTS = {'a': ['lo', 'zo'],
 'an': ['ana'],
 'ba': ['zi', 'zan'],
 'bid': ['at'],
 'da': ['vat', 'vo'],
 'daf': ['atan'],
 'e': ['lon', 'tibor', 'tirof', 'tiqod'],
 'fe': ['l'],
 'jur': ['at'],
 'ma': ['no', 'lumot', 'lum', 'naviy', 'rifat', 'muriy', 'qul', 'ruza'],
 'mas': ['uliyat', 'ul'],
 'mash': ['al'],
 'me': ['yor', 'mor'],
 'mo': ['jiza', 'tabar', 'tadil', 'min', 'jaz'],
 'mu': ['jiza', 'tabar', 'tadil', 'min', 'jaz'],
 'na': ['ra'],
 'ne': ['mat'],
 'qal': ['a'],
 'qat': ['iy'],
 'qit': ['a'],
 'ra': ['no', 'y'],
 'san': ['at'],
 'she': ['r'],
 'sun': ['iy'],
 'sur': ['at'],
 'ta': ['lim', 'sir', 'min', 'rif', 'kid', 'sis'],
 'tab': ['iy'],
 'va': ['da'],
 'ya': ['ni']}
_OG_ROOTS = {
    "bo": ("yicha", "yov", "ylab", "y", "g", "za", "sh", "l"), "ko": ("p", "ch", "k", "l", "ngil", "ngl", "rigi", "rik", "lam", "pay", "plab", "raklinik", "ra", "rsatkich", "rsat", "r", "z"),
    "to": ("liq", "rt", "g", "l", "n", "p", "q", "r", "s", "y"),
    "yo": ("l", "ldosh", "ri", "nal", "qot", "qol", "qlig", "q", "tal", "sin"),
    "so": ("ral", "rov", "z", "ng", "r", "n", "l"), "qo": ("llan", "lansa", "l", "sh", "r", "n", "z", "y", "q"),
    "cho": ("ntak", "ntagi", "qqi", "k", "l", "m", "q", "z"), "mo": ("l",), "po": ("k", "lat", "st"),
    "ro": ("mol", "zgʻor", "zg'or"), "no": ("rin",), "do": ("st", "l"),
    "sho": ("r", "x"), "bog": ("liq", "lon", "lan", "l", "i", "a"), "tog": ("i", "a", "r"),
    "sog": ("liq", "lig", "lom", "l", "in", "ay", "i"), "yog": ("och", "i", "in", "du"),
    "qulog": ("i",), "oyog": ("i",), "yurog": ("i",), "boʻg": ("im", "iz", "in", "i", "z"),
    "tug": ("il", "ma", "ri", "dir", "ruq", "ib"), "og": ("ir", "iz", "ri", "zaki", "a"),
    "ug": ("il",), "sig": ("im", "in"), "goʻro": ("g",), "yig": ("ish", "indi"),
    "jag": ("lar", "da", "i", "a"), "dog": ("lar", "i"), "yorug": ("lik",), "chizig": ("i",),
    "boʻshlig": ("i",), "sogʻlig": ("i",), "tarmog": ("i",), "yolg": ("iz",),
}
_UZ_FLEXION = re.compile(
    r"(?:lar|ning|ni|ga|ka|qa|dagi|dan|da|dek|siz|lik|lig|chi|chan|chilik|li|roq|"
    r"miz|ingiz|ngiz|ing|im|si|i|a|ib|di|gan|lik|lash|la|moq|yap|moqda|"
    r"ildi|il|in|ar|at|adi|may|ma|sa|dir|tir|ish|uv|uvchi|adigan|gacha|chalik|iyat|ib|gan|a|vchi|inchi)*$"
)
_FOREIGN_APOSTROPHE = re.compile(
    r"^(?:o['’](?:brien|connor|reilly|neill|hare|malley|sullivan|donnell|keefe|leary|toole|shea)"
    r"|[a-z]+['’](?:s|t|m|re|ve|ll|d)|[dl]['’][a-z]+)$", re.I,
)
_UZ_REVIEW_CONTEXT = re.compile(r"\b(?:bilan|uchun|hamda|boʻl\w*|oʻzbek\w*|qilish|"
                                r"masal\w*|orqali|asosida|tashkil|muammo\w*)\b", re.I)


def normalize_uzbek_apostrophes(text, *, audit=None):
    """Normalize recognized Uzbek words and optionally audit decoded text punctuation."""
    if not any(mark in text for mark in _UZ_MARKS):
        return text

    def apply_word(match, uzbek_context):
        word = match.group()
        if _FOREIGN_APOSTROPHE.fullmatch(word):
            if audit is not None:
                audit["foreign_punctuation_preserved"] += 1
            return word

        pieces = re.split(rf"([{_UZ_MARK_CLASS}])", word)
        prefix = pieces[0]
        for index in range(1, len(pieces), 2):
            mark, suffix = pieces[index:index + 2]
            left, right = prefix.casefold(), suffix.casefold()
            roots = _TUTUQ_ROOTS.get(left, ())
            target = None
            if any(right.startswith(root) and _UZ_FLEXION.fullmatch(right[len(root):]) for root in roots):
                target = TUTUQ
            else:
                roots = {"o": _INITIAL_O_SUFFIXES, "g": _INITIAL_G_SUFFIXES}.get(left, _OG_ROOTS.get(left, ()))
                joined = "".join(pieces[index + 1:]).casefold()
                if any(joined.startswith(root) or (
                    right.startswith(root) and _UZ_FLEXION.fullmatch(right[len(root):])
                ) for root in roots if len(root) > 1):
                    target = LETTER_APOSTROPHE
                elif any(right.startswith(root) and _UZ_FLEXION.fullmatch(right[len(root):])
                         for root in roots if len(root) == 1):
                    target = LETTER_APOSTROPHE

            if audit is not None:
                if target and mark != target:
                    audit["apostrophe_corrections"] += 1
                    audit[f"variant_U+{ord(mark):04X}"] += 1
                elif not target and uzbek_context:
                    letter_position = left.endswith(("o", "g"))
                    canonical_position = mark == (LETTER_APOSTROPHE if letter_position else TUTUQ)
                    if not canonical_position and (letter_position or mark in "ʻʼ‛ʹ＇‗"):
                        audit["ambiguous_uzbek_apostrophes"] += 1
                elif not target and mark in "'’‘`´":
                    audit["unclassified_internal_punctuation_preserved"] += 1
            prefix += (target or mark) + suffix
        return prefix

    def apply_final(match):
        mark = match.group()[-1]
        if audit is not None and mark != LETTER_APOSTROPHE:
            audit["apostrophe_corrections"] += 1
            audit[f"variant_U+{ord(mark):04X}"] += 1
        return match.group(1) + LETTER_APOSTROPHE

    def apply_prose(part):
        part = _UZ_FINAL_LETTER.sub(apply_final, part)
        uzbek_context = audit is not None and bool(_UZ_REVIEW_CONTEXT.search(part))
        return _UZ_MARKED_WORD.sub(lambda match: apply_word(match, uzbek_context), part)

    parts = []
    end = 0
    for protected in _UZ_PROTECTED_SPANS.finditer(text):
        parts.append(apply_prose(text[end:protected.start()]))
        parts.append(protected.group())
        if audit is not None:
            audit["technical_punctuation_preserved"] += sum(c in _UZ_MARKS for c in protected.group())
        end = protected.end()
    parts.append(apply_prose(text[end:]))
    result = "".join(parts)
    if audit is not None:
        audit["letter_u02bb"] += result.count(LETTER_APOSTROPHE)
        audit["tutuq_u02bc"] += result.count(TUTUQ)
        audit["quotation_marks_preserved"] += len(re.findall(r"(?<!\w)[\"‘’“”«»]|[\"‘’“”«»](?!\w)", result))
    return result


_WRAP_PRESERVE_LINE_RE = re.compile(
    r"^\s*(?:[-•●▪◦–—]\s+|\d+[.)]\s+|[a-zа-я][.)]\s+|\|.*\|"
    r"|(?:def |class |import |from |for |while |if |else:|elif |return |#include|public |private ))"
)


def repair_wrapped_paragraph_lines(text, block_type="paragraph"):
    """Join artificial PDF line-wraps inside prose paragraphs while preserving \\n\\n,
    lists, dialogue, poetry, code, tables, and formulas."""
    if block_type not in {"paragraph", "caption", "footnote"} or "\n" not in text:
        return text

    paras = text.split("\n\n")
    out_paras = []
    for para in paras:
        if "\n" not in para:
            out_paras.append(para)
            continue
        if detect_poetry_or_columns(para).get("is_poetry"):
            out_paras.append(para)
            continue
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        if len(lines) <= 1:
            out_paras.append(para.strip())
            continue
        if any(_WRAP_PRESERVE_LINE_RE.match(ln) for ln in lines):
            out_paras.append(para)
            continue
        joined = lines[0]
        for nxt in lines[1:]:
            if re.search(r"[A-Za-z\u0400-\u052F\u02BB\u02BC]{2}-$", joined) and nxt and nxt[0].islower():
                joined = joined[:-1] + nxt
            else:
                joined = joined + " " + nxt
        out_paras.append(re.sub(r"[ \t]{2,}", " ", joined).strip())
    return "\n\n".join(out_paras)


def repair_hyphenated_linebreaks(text, block_type="paragraph"):
    """Safely rejoin words broken across lines by soft/line-end hyphenation (e.g. Timu-\\nrid)."""
    if block_type in {"formula", "table", "poetry"} or "-\n" not in text:
        return text, 0
    repaired, count = _HYPHEN_LINEBREAK_RE.subn(r"\1\2", text)
    return repaired, count


def inspect_unicode_encoding(text):
    """Distinguish recoverable Symbol-font PUA (U+F020..F0FF), tall 2D math PUA,
    unknown PUA/supp-PUA, U+FFFD, invalid controls, invisible chars, and mojibake."""
    pua_chars = _SUPP_PUA_RE.findall(text)
    symbol_pua = [c for c in pua_chars if c in SYMBOL_FONT_PUA_MAP]
    tall_math_pua = [c for c in pua_chars if c in SYMBOL_TALL_DELIM_PUA]
    unknown_pua = [c for c in pua_chars if c not in SYMBOL_FONT_PUA_MAP and c not in SYMBOL_TALL_DELIM_PUA]
    has_fffd = "\ufffd" in text
    has_ctrl = any(unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in text)
    has_mojibake = bool(_MOJIBAKE_RE.search(text))
    # Invisible chars except normal BOM at char 0
    invis = _INVISIBLE_BAD_RE.findall(text[1:] if text.startswith("\ufeff") else text)
    return {
        "has_fffd": has_fffd,
        "symbol_pua_count": len(symbol_pua),
        "tall_math_pua_count": len(tall_math_pua),
        "unknown_pua_count": len(unknown_pua),
        "has_control": has_ctrl,
        "has_mojibake": has_mojibake,
        "invisible_count": len(invis),
        "needs_visual_math_recovery": bool(tall_math_pua) or (len(symbol_pua) >= 2),
        "sample_codepoints": sorted({f"U+{ord(c):04X}" for c in pua_chars})[:12],
    }


def decode_symbol_font_pua_simple(text):
    """Deterministically decode isolated inline Symbol-font PUA characters when NO 2D
    tall-delimiter structure is present (e.g. inline τ_пр = Ptg φ). Never deletes unknown chars."""
    if not text or not any(c in SYMBOL_FONT_PUA_MAP for c in text):
        return text, 0
    if any(c in SYMBOL_TALL_DELIM_PUA for c in text):
        # Tall multi-row math delimiters require 2D visual/Vision recovery
        return text, 0
    count = 0
    out = []
    for ch in text:
        if ch in SYMBOL_FONT_PUA_MAP:
            out.append(SYMBOL_FONT_PUA_MAP[ch])
            count += 1
        else:
            out.append(ch)
    return "".join(out), count


def normalize_cyrillic(text):
    for original, corrected in CYRILLIC_CORRECTIONS.items():
        text = re.sub(rf"\b{re.escape(original)}\b", corrected, text)
    return text


def repair_latex_delimiters_and_syntax(text, block_type="paragraph"):
    """Deterministic safe syntax fixes for minor LLM LaTeX/Markdown typos without altering math meaning:
    - Fixes asymmetric `$$...$` delimiter at end of display math (`$$...$$`) or inline prose (`$...$`).
    - Inserts missing space after `\\cdot` before ASCII letters (`\\cdotctg` -> `\\cdot ctg`).
    - Normalizes 2-dash Markdown table separator cells (`|--|` -> `|---|`) in table blocks.
    """
    changes = 0
    if block_type == "table":
        lines = text.splitlines()
        if len(lines) >= 2 and "|" in lines[1]:
            sep_cells = [c.strip() for c in lines[1].strip().strip("|").split("|")]
            if sep_cells and all(re.fullmatch(r":?-{1,}:?", c) for c in sep_cells):
                fixed_cells = []
                changed_sep = False
                for c in sep_cells:
                    if len(c.replace(":", "")) < 3:
                        left = ":" if c.startswith(":") else ""
                        right = ":" if c.endswith(":") else ""
                        fixed_cells.append(f"{left}---{right}")
                        changed_sep = True
                    else:
                        fixed_cells.append(c)
                if changed_sep:
                    lines[1] = "| " + " | ".join(fixed_cells) + " |"
                    text = "\n".join(lines)
                    changes += 1
        return text, changes

    # Fix missing space after \cdot when glued to alphabetic function name (e.g. \cdotctg -> \cdot ctg)
    text, n_cdot = re.subn(r"\\cdot([A-Za-z])", r"\\cdot \1", text)
    changes += n_cdot

    # Fix asymmetric $$...$ delimiter
    s = text.strip()
    if block_type == "formula" and s.startswith("$$") and s.endswith("$") and not s.endswith("$$"):
        if s.count("$$") == 1:
            text = s + "$"
            changes += 1
    elif "$$" in text:
        # Inside prose/mixed blocks, convert asymmetric `$$expr$` (where no matching `$$` follows) to `$expr$`
        def _fix_asym(m):
            nonlocal changes
            changes += 1
            return "$" + m.group(1) + "$"
        text = re.sub(r"(?<!\$)\$\$([^$\n]+)\$(?!\$)", _fix_asym, text)

    return text, changes


def normalize_text(text, block_type="paragraph"):
    text = normalize_unicode(text)
    if block_type == "code":
        return text
    text, _ = repair_literal_newlines(text, block_type=block_type)
    if block_type != "formula":
        text = normalize_uzbek_apostrophes(text)
        text = normalize_cyrillic(text)
        from uzbek_corpus.validators.engineering_validator import repair_uzbek_technical_encoding_glitches
        text, _ = repair_uzbek_technical_encoding_glitches(text)
    text, _ = repair_hyphenated_linebreaks(text, block_type=block_type)
    text = repair_wrapped_paragraph_lines(text, block_type=block_type)
    text, _ = repair_latex_delimiters_and_syntax(text, block_type=block_type)
    return normalize_unicode(text)


def is_watermark_text(text):
    stripped = text.strip().casefold()
    if stripped in KNOWN_WATERMARKS:
        return True
    lines = [ln.strip().casefold() for ln in stripped.splitlines() if ln.strip()]
    return bool(lines) and all(ln in KNOWN_WATERMARKS for ln in lines)


def strip_watermark_lines(text):
    lines = text.splitlines()
    kept = []
    removed = []
    for ln in lines:
        if ln.strip().casefold() in KNOWN_WATERMARKS:
            removed.append(ln.strip())
        else:
            kept.append(ln)
    return "\n".join(kept).strip(), removed


def detect_repeated_running_headers(pages_blocks):
    """
    Detect genuine repeated running headers/footers across a multi-page document.
    Only marks short non-chapter text appearing at the top or bottom of >= 3 pages
    (and >= 25% of pages in documents with >= 5 pages).
    """
    total_pages = len(pages_blocks)
    if total_pages < 5:
        return set()

    edge_counts = Counter()
    for blocks in pages_blocks:
        if not blocks:
            continue
        candidates = set()
        first = blocks[0]["text"].strip()
        last = blocks[-1]["text"].strip()
        for cand in (first, last):
            if 2 <= len(cand) <= 100 and "\n" not in cand:
                if re.match(r"^(?:\d+(?:\.\d+)*\.?\s+|Bob\b|БОБ\b|[IVXLCDM]+\.\s+)", cand, re.I):
                    continue
                candidates.add(cand)
        for cand in candidates:
            edge_counts[cand] += 1

    min_count = max(3, int(total_pages * 0.25))
    return {
        text for text, cnt in edge_counts.items()
        if cnt >= min_count
    }


def _tokenize_latex_math(expr):
    """Lightweight recursive-descent tokenizer for real LaTeX structural validation."""
    tokens = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "\\":
            if i + 1 >= n:
                tokens.append(("TRAILING_BS", "\\"))
                i += 1
            elif expr[i + 1].isalpha():
                j = i + 2
                while j < n and expr[j].isalpha():
                    j += 1
                tokens.append(("CMD", expr[i:j]))
                i = j
            else:
                tokens.append(("ESC", expr[i:i + 2]))
                i += 2
        elif ch in "{}[]()^_":
            tokens.append((ch, ch))
            i += 1
        else:
            tokens.append(("CHAR", ch))
            i += 1
    return tokens


def _consume_latex_arg(tokens, pos):
    """Consume one valid LaTeX argument (a balanced { ... } group, single non-delimiter CMD, or single CHAR).
    Returns (ok: bool, next_pos: int, arg_tokens: list)."""
    if pos >= len(tokens):
        return False, pos, []
    kind, val = tokens[pos]
    # Structural delimiters cannot be consumed as a \frac numerator/denominator!
    if kind in {"}", "]", ")"} or val in {r"\right", r"\end", r"\left", r"\begin"}:
        return False, pos, []
    if kind == "{":
        depth = 0
        start = pos
        cur = pos
        while cur < len(tokens):
            if tokens[cur][0] == "{":
                depth += 1
            elif tokens[cur][0] == "}":
                depth -= 1
                if depth == 0:
                    inner = tokens[start + 1:cur]
                    return (len(inner) > 0), cur + 1, inner
            cur += 1
        return False, cur, []
    if kind == "CMD" or kind == "CHAR":
        return True, pos + 1, [tokens[pos]]
    return False, pos, []


def _validate_latex_ast(inner):
    """Real token/AST structural validation of a LaTeX math expression (beyond regex)."""
    errs = []
    tokens = _tokenize_latex_math(inner)
    if not tokens:
        return ["EMPTY_MATH_EXPRESSION"]

    # Track binary-argument commands (\frac, \dfrac, \tfrac, \binom) and unary (\sqrt, ^, _)
    frac_signatures = []
    for idx, (kind, val) in enumerate(tokens):
        if kind == "TRAILING_BS":
            errs.append("INVALID_LATEX_ESCAPE")
            continue

        if kind == "CMD" and val in {r"\frac", r"\dfrac", r"\tfrac", r"\binom"}:
            # Strict check: \frac MUST have 2 valid arguments; unbraced multi-token expressions
            # like `\frac 90 + \phi` or `\frac \phi \right` or `\frac \right` MUST be caught!
            ok1, p1, a1 = _consume_latex_arg(tokens, idx + 1)
            ok2, p2, a2 = _consume_latex_arg(tokens, p1) if ok1 else (False, p1, [])
            if not (ok1 and ok2):
                errs.append("INCOMPLETE_LATEX_FRAC")
            else:
                # Reject bare unbraced `\frac` followed by operator/delimiter where numerator wasn't braced
                first_was_braced = (idx + 1 < len(tokens) and tokens[idx + 1][0] == "{")
                second_was_braced = (p1 < len(tokens) and tokens[p1][0] == "{")
                if not first_was_braced and not second_was_braced:
                    # e.g. `\frac 90 + \phi` (9 and 0 consumed as num/den!) or `\frac \phi \right`
                    errs.append("INCOMPLETE_LATEX_FRAC")
                elif first_was_braced and not second_was_braced:
                    errs.append("INCOMPLETE_LATEX_FRAC")
                else:
                    sig = "".join(t[1] for t in a1) + "/" + "".join(t[1] for t in a2)
                    frac_signatures.append((idx, p2, sig))

        if kind == "CMD" and val == r"\sqrt":
            nxt = idx + 1
            if nxt < len(tokens) and tokens[nxt][0] == "[":
                while nxt < len(tokens) and tokens[nxt][0] != "]":
                    nxt += 1
                nxt += 1
            ok_s, _, _ = _consume_latex_arg(tokens, nxt)
            if not ok_s:
                errs.append("INCOMPLETE_LATEX_COMMAND")

        if kind in {"^", "_"}:
            ok_sc, _, _ = _consume_latex_arg(tokens, idx + 1)
            if not ok_sc:
                errs.append("MISSING_SCRIPT_ARGUMENT")

    # Detect LITERALLY adjacent identical fractions back-to-back (e.g. `\frac{P}{P2} \frac{P}{P2}`),
    # while allowing legitimate multi-equation reuse like `BC = \frac{P_1-P_2}{2}; OC = P_1 - \frac{P_1-P_2}{2}`
    if len(frac_signatures) >= 2:
        for (_s1, end1, sig1), (start2, _e2, sig2) in zip(frac_signatures, frac_signatures[1:]):
            if sig1 == sig2 and len(sig1) >= 3 and start2 == end1:
                errs.append("REPEATED_FORMULA_FRAGMENT")
                break

    # Detect repeated empty `\left(\frac\right)` or `\cdot \cdot` OCR/LLM garble
    if re.search(r"\\cdot\s*\\cdot", inner):
        errs.append("CORRUPTED_MATH_OPERATOR")

    # Detect OCR-corrupted physical/engineering formula patterns (Case B/C: E o6, mu o, Ptgo, P2t8, P218)
    if re.search(r"\b(?:E\s*o6|mu\s*o\b|Ptgo\b|P2t8\b|P218[²2]|\\Delta\s*ez\b)", inner):
        errs.append("CORRUPTED_FORMULA_SYMBOLS")

    return errs


def validate_latex_formulas(text, block_type="paragraph"):
    """
    Deterministic AST + structural validation of LaTeX formulas inside ANY block
    (formula, paragraph, table, caption, footnote).
    """
    errors = []

    if block_type == "formula":
        if not text.strip():
            return ["EMPTY_FORMULA_BLOCK"]

    unescaped = re.sub(r"(?<!\\)\\\$", "", text)
    display_count = unescaped.count("$$")
    if display_count % 2 != 0:
        errors.append("UNBALANCED_DISPLAY_MATH")

    without_display = re.sub(r"\$\$[\s\S]*?\$\$", " ", unescaped)
    inline_count = without_display.count("$")
    if inline_count % 2 != 0:
        errors.append("UNBALANCED_INLINE_MATH")

    spans = _MATH_SPAN_RE.findall(text)
    if block_type == "formula" and not spans:
        spans = [text]
        has_math_signal = bool(
            re.search(r"[=<>+\-*/^_\\∑∫√∞±×÷≤≥≠≈∈∉⊂⊃∪∩α-ωΑ-Ω⁰-⁹₀-₉\uf020-\uf0ff]", text)
        )
        words = _PROSE_WORD_RE.findall(text)
        if not has_math_signal and len(words) >= 8:
            errors.append("MISCLASSIFIED_FORMULA_BLOCK")

    # Also detect undelimited raw LaTeX commands or Symbol-font math PUA inside paragraphs/tables!
    if block_type != "formula" and not spans:
        if re.search(r"\\(?:frac|dfrac|tfrac|sqrt|left|right|Delta|phi|sigma|theta|alpha|beta|gamma|sum|int|begin\{)", text):
            spans = [text]
        elif re.search(r"\b(?:E\s*o6\s*=|Ptgo\s|P2t8\b|P218[²2])", text):
            errors.append("CORRUPTED_FORMULA_SYMBOLS")

    for span in spans:
        is_delimited = span.startswith("$")
        inner = span.strip("$").strip()
        if not inner:
            errors.append("EMPTY_MATH_EXPRESSION")
            continue

        if "\ufffd" in inner or any(unicodedata.category(c) == "Co" for c in inner):
            errors.append("FORMULA_UNICODE_CORRUPTION")

        # Real token/AST validation
        errors.extend(_validate_latex_ast(inner))

        # Trailing lone backslash (invalid escape)
        if re.search(r"(?<!\\)\\$", inner):
            errors.append("INVALID_LATEX_ESCAPE")

        # Balanced braces (ignoring \{ and \})
        depth = 0
        i = 0
        while i < len(inner):
            ch = inner[i]
            if ch == "\\" and i + 1 < len(inner):
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    errors.append("UNBALANCED_MATH_BRACES")
                    break
            i += 1
        if depth > 0:
            errors.append("UNBALANCED_MATH_BRACES")

        # \begin{env} / \end{env} balance
        begins = re.findall(r"\\begin\{([^}]+)\}", inner)
        ends = re.findall(r"\\end\{([^}]+)\}", inner)
        if Counter(begins) != Counter(ends):
            errors.append("UNBALANCED_LATEX_ENVIRONMENT")

        # \left / \right balance
        lefts = len(re.findall(r"\\left(?![A-Za-z])", inner))
        rights = len(re.findall(r"\\right(?![A-Za-z])", inner))
        if lefts != rights:
            errors.append("UNBALANCED_LEFT_RIGHT")

        # Unexpected long prose inside delimited math (ignoring \text{...} / \mathrm{...})
        if is_delimited:
            stripped_cmds = re.sub(r"\\(?:text|mathrm|mathbf|mbox)\{[^}]*\}", " ", inner)
            stripped_cmds = re.sub(r"\\[A-Za-z]+", " ", stripped_cmds)
            prose_words = [
                w for w in _PROSE_WORD_RE.findall(stripped_cmds)
                if w not in _KNOWN_MATH_WORDS
            ]
            if len(prose_words) >= 10 and not re.search(r"[=<>+\-*/^_\\]", stripped_cmds):
                errors.append("PROSE_INSIDE_MATH_DELIMITERS")

    return sorted(set(errors))


def detect_contextual_mixed_script(text):
    """
    Detect both intra-word script mixing (e.g. Cyrillic+Latin in one token)
    and suspicious isolated Latin words embedded inside Cyrillic Uzbek prose
    (e.g. 'Тўкин Quyosh нурида'), while ignoring math spans, Roman numerals,
    and standard technical units/symbols.
    """
    flags = []
    clean = _MATH_SPAN_RE.sub(" ", text)

    if re.search(r"[A-Za-z][\u0400-\u052F]|[\u0400-\u052F][A-Za-z]", clean):
        flags.append("INTRA_WORD_MIXED_SCRIPT")

    cyr_words = re.findall(r"\b[\u0400-\u052F]{3,}\b", clean)
    lat_words = re.findall(r"\b[A-Za-z]{3,}\b", clean)
    if len(cyr_words) >= 6 and 0 < len(lat_words) <= max(2, len(cyr_words) // 5):
        suspicious = [
            w for w in lat_words
            if w not in _VALID_LATIN_IN_CYRILLIC
            and not _ROMAN_NUMERAL_RE.fullmatch(w)
            and not w.isupper()
        ]
        if suspicious:
            flags.append("CONTEXTUAL_MIXED_SCRIPT_REVIEW")

    return flags


def detect_poetry_or_columns(text):
    """
    Detect poetry verse structure and suspicious horizontally-interleaved
    two-column lines (wide internal whitespace gaps on multiple lines).
    """
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    is_poetry = False
    has_horizontal_columns = False

    if len(lines) >= 4:
        short_lines = sum(1 for ln in lines if 10 <= len(ln.strip()) <= 65)
        avg_len = sum(len(ln.strip()) for ln in lines) / len(lines)
        if short_lines >= len(lines) * 0.75 and avg_len <= 55:
            is_poetry = True

        wide_gap_lines = sum(
            1 for ln in lines
            if re.search(r"\S\s{5,}\S", ln.strip())
        )
        if wide_gap_lines >= 3 and wide_gap_lines >= len(lines) * 0.4:
            has_horizontal_columns = True

    return {
        "is_poetry": is_poetry,
        "horizontal_column_risk": has_horizontal_columns,
    }


def detect_corruption(text, block_type="paragraph"):
    flags = []

    if "\ufffd" in text:
        flags.append("REPLACEMENT_CHARACTER")

    u_info = inspect_unicode_encoding(text)
    if u_info["unknown_pua_count"] > 0 or u_info["tall_math_pua_count"] > 0 or u_info["symbol_pua_count"] > 0:
        flags.append("PRIVATE_USE_CHARACTER")

    if u_info["has_control"]:
        flags.append("INVALID_CONTROL_CHARACTER")

    if u_info["has_mojibake"]:
        flags.append("MOJIBAKE_CORRUPTION")

    if u_info["invisible_count"] >= 2:
        flags.append("INVISIBLE_CHARACTER_CORRUPTION")

    if block_type != "formula" and _SUSPICIOUS_NL_ARTIFACT_RE.search(text):
        flags.append("LITERAL_NEWLINE_ARTIFACT")

    flags.extend(detect_contextual_mixed_script(text))

    clean = _MATH_SPAN_RE.sub(" ", text)
    if re.search(
        r"\b[\u0410-\u042F\u040E\u0492\u049A\u04B2][\u0430-\u044F\u045E\u0493\u049B\u04B3]+[\u0410-\u042F\u040E\u0492\u049A\u04B2]\b",
        clean,
    ):
        flags.append("CYRILLIC_CASE_CORRUPTION_REVIEW")

    stripped = text.strip()
    if block_type == "paragraph" and re.match(r"^(?:\.\.\.|…)[a-zа-яўқғҳ]", stripped):
        flags.append("INCOMPLETE_SENTENCE_START")

    formula_errors = validate_latex_formulas(text, block_type=block_type)
    flags.extend(formula_errors)

    if block_type == "paragraph":
        layout_info = detect_poetry_or_columns(text)
        if layout_info["horizontal_column_risk"]:
            flags.append("HORIZONTAL_COLUMN_MERGE_REVIEW")

    return sorted(set(flags))


def postprocess_page_blocks(page_obj, running_headers=None):
    """
    Deterministic, non-mutating post-processing of a single Qwen corrected page.
    Applies ONLY safe, unambiguous transformations and records every change
    for full provenance auditing.

    Returns (new_page_obj, transformations, post_block_flags).
    """
    running_headers = running_headers or set()
    transformations = []
    post_flags = []
    new_blocks = []

    blocks = page_obj.get("blocks", [])
    total = len(blocks)

    for idx, blk in enumerate(blocks):
        btype = blk["type"]
        orig_text = blk["text"]
        text = orig_text

        # 1. Strip standalone verified watermarks
        if is_watermark_text(text):
            transformations.append({
                "block_index": idx,
                "action": "watermark_block_removed",
                "original": orig_text[:120],
            })
            continue

        text, wm_lines = strip_watermark_lines(text)
        if wm_lines:
            transformations.append({
                "block_index": idx,
                "action": "watermark_lines_removed",
                "count": len(wm_lines),
            })

        # 2. Strip verified repeated running header/footer at page edges only
        if running_headers and (idx == 0 or idx == total - 1):
            if text.strip() in running_headers:
                transformations.append({
                    "block_index": idx,
                    "action": "running_header_removed",
                    "original": text.strip()[:120],
                })
                continue

        # 3. Unicode NFC normalization
        nfc = normalize_unicode(text)
        if nfc != text:
            transformations.append({
                "block_index": idx,
                "action": "unicode_nfc_normalized",
            })
            text = nfc

        # 4. Safe block-aware literal \n repair (protects LaTeX \neq, \nabla, \nu & math spans)
        repaired, nl_count = repair_literal_newlines(text, block_type=btype)
        if nl_count > 0:
            transformations.append({
                "block_index": idx,
                "action": "literal_newline_repaired",
                "count": nl_count,
            })
            text = repaired

        # 5. Safe Uzbek apostrophes & verified Cyrillic whole-word normalization
        if btype != "formula":
            ap_text = normalize_uzbek_apostrophes(text)
            if ap_text != text:
                transformations.append({
                    "block_index": idx,
                    "action": "uzbek_apostrophe_normalized",
                })
                text = ap_text

            cyr_text = normalize_cyrillic(text)
            if cyr_text != text:
                transformations.append({
                    "block_index": idx,
                    "action": "cyrillic_normalized",
                })
                text = cyr_text

            from uzbek_corpus.validators.engineering_validator import repair_uzbek_technical_encoding_glitches
            eng_text, eng_fixes = repair_uzbek_technical_encoding_glitches(text)
            if eng_fixes:
                transformations.append({
                    "block_index": idx,
                    "action": "uzbek_intra_word_encoding_repaired",
                    "fixes": eng_fixes[:5],
                })
                text = eng_text

        text = normalize_unicode(text).strip()
        if not text:
            continue

        new_blocks.append({"type": btype, "text": text})

        # Detect any residual deterministic corruption/formula/column issues on normalized text
        for cf in detect_corruption(text, block_type=btype):
            post_flags.append({
                "page": page_obj["page"],
                "block_index": len(new_blocks) - 1,
                "reason": cf,
            })

    new_page = {
        "page": page_obj["page"],
        "blocks": new_blocks,
        "continues_from_previous": bool(page_obj.get("continues_from_previous", False)),
        "continues_to_next": bool(page_obj.get("continues_to_next", False)),
    }
    return new_page, transformations, post_flags
