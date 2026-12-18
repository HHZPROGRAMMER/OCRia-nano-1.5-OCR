import re
import unicodedata
from collections import Counter

# Uzbek Latin character standard
LETTER_APOSTROPHE = "\u02bb"  # ʻ (Oʻ, Gʻ)
TUTUQ = "\u02bc"              # ʼ (tutuq sign)

APOSTROPHES = "'’‘`ʻʼ"

# Math superscript/subscript normalization for numerical audits
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")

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
    return text.translate(_SUPERSCRIPTS).translate(_SUBSCRIPTS)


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

    # 1. Leading-zero technical identifiers (e.g. 005, 010) must be preserved verbatim
    raw_lz = Counter(_LEADING_ZERO_RE.findall(raw_math))
    res_lz = Counter(_LEADING_ZERO_RE.findall(res_math))
    # Ignore leading-zero tokens only if they are decimal fractional parts like 0,05 (preceded by , or .)
    raw_lz_id = Counter(re.findall(r"(?<![,.])\b0\d{1,}\b", raw_math))
    res_lz_id = Counter(re.findall(r"(?<![,.])\b0\d{1,}\b", res_math))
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
    raw_joined = re.findall(r"\d+", _normalize_thousands_spaces(raw_math))
    res_joined = re.findall(r"\d+", _normalize_thousands_spaces(res_math))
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

    # 6. Check if removing verified edge page number leaves exact match
    if page_id is not None and not leading_zero_lost:
        edge_nums = _extract_edge_standalone_numbers(raw_clean)
        for cand in list(diff_rm.keys()):
            if cand in edge_nums and cand.isdigit() and abs(int(cand) - int(page_id)) <= 15:
                if diff_rm[cand] == 1:
                    del diff_rm[cand]
        if not diff_rm and not diff_add:
            return {
                "equivalent": True,
                "reason": "EDGE_PAGE_NUMBER_REMOVED",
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


def normalize_uzbek_apostrophes(text):
    """
    Normalize Uzbek Latin Oʻ/Gʻ (U+02BB) and tutuq (U+02BC) on verified Uzbek
    lexical patterns without modifying English contractions, code, or math primes.
    """
    letter_words = [
        "zbekiston", "zbek", "quvchi", "qituvchi", "rganish", "rgan",
        "simlik", "oya", "alaba", "lka", "tish", "rtacha", "rta",
        "rin", "zgarish", "zgar", "ziga", "zaro", "zini", "zlari",
        "lchov", "lcham", "rmon", "gʻil", "g'il", "ylab", "ylash",
        "ynoq", "shanda", "sha", "ng", "qish", "qib", "qigan",
        "qituv", "tkaz", "tgan", "tadi", "tmoq", "lim", "zining",
        "amxor", "arb", "arbiy", "azab", "azal", "isht", "olib",
        "oyat", "oyaviy", "unaj", "urur", "alla", "oyib", "oz",
    ]

    for suffix in letter_words:
        pattern = rf"\b([OoGg])[{re.escape(APOSTROPHES)}]({suffix}\w*)\b"
        text = re.sub(
            pattern,
            lambda m: m.group(1) + LETTER_APOSTROPHE + m.group(2),
            text,
            flags=re.IGNORECASE,
        )

    known_tutuq_words = [
        ("ta", "lim"), ("ma", "no"), ("ma", "lumot"), ("ma", "lum"),
        ("ma", "naviy"), ("ma", "rifat"), ("ma", "muriy"), ("ma", "qul"),
        ("ma", "ruza"), ("san", "at"), ("e", "lon"), ("e", "tibor"),
        ("e", "tirof"), ("e", "tiqod"), ("mas", "ul"), ("sun", "iy"),
        ("a", "lo"), ("a", "zo"), ("da", "vat"), ("da", "vo"),
        ("fa", "ol"), ("qal", "a"), ("qat", "iy"), ("sur", "at"),
        ("tab", "iy"), ("ta", "sir"), ("ta", "min"), ("ta", "rif"),
        ("ta", "kid"), ("ta", "sis"), ("me", "yor"), ("me", "mor"),
        ("ne", "mat"), ("she", "r"), ("fe", "l"), ("ba", "zi"),
        ("ba", "zan"), ("va", "da"), ("ya", "ni"), ("mash", "al"),
        ("an", "ana"), ("mo", "jiza"), ("mo", "tabar"), ("to", "gʻri"),
        ("jur", "at"), ("shijoat", "li"), ("qit", "a"), ("bid", "at"),
        ("istisno", "siz"), ("rasm", "an"),
    ]

    for left, right in known_tutuq_words:
        pattern = rf"\b({left})[{re.escape(APOSTROPHES)}]({right}\w*)\b"
        text = re.sub(
            pattern,
            lambda m: m.group(1) + TUTUQ + m.group(2),
            text,
            flags=re.IGNORECASE,
        )

    return text


def normalize_cyrillic(text):
    for original, corrected in CYRILLIC_CORRECTIONS.items():
        text = re.sub(rf"\b{re.escape(original)}\b", corrected, text)
    return text


def normalize_text(text, block_type="paragraph"):
    text = normalize_unicode(text)
    text, _ = repair_literal_newlines(text, block_type=block_type)
    if block_type != "formula":
        text = normalize_uzbek_apostrophes(text)
        text = normalize_cyrillic(text)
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


def validate_latex_formulas(text, block_type="paragraph"):
    """
    Deterministic validation of LaTeX formulas inside a block.
    Checks:
      - Balanced math delimiters ($ / $$)
      - Balanced braces ({})
      - Balanced \\begin/\\end environments and \\left/\\right pairs
      - Incomplete \\frac / \\sqrt structures and invalid escape sequences
      - Unicode replacement / PUA corruption inside math
      - Unexpected long prose inside mathematical delimiters
      - Misclassified pure-prose formula blocks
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
        # Check if a "formula" block contains only plain prose with zero math operators/symbols
        has_math_signal = bool(
            re.search(r"[=<>+\-*/^_\\∑∫√∞±×÷≤≥≠≈∈∉⊂⊃∪∩α-ωΑ-Ω⁰-⁹₀-₉]", text)
        )
        words = _PROSE_WORD_RE.findall(text)
        if not has_math_signal and len(words) >= 8:
            errors.append("MISCLASSIFIED_FORMULA_BLOCK")

    for span in spans:
        is_delimited = span.startswith("$")
        inner = span.strip("$").strip()
        if not inner:
            errors.append("EMPTY_MATH_EXPRESSION")
            continue

        if "\ufffd" in inner or any(unicodedata.category(c) == "Co" for c in inner):
            errors.append("FORMULA_UNICODE_CORRUPTION")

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

        # Incomplete \frac (must have two braced or single-char arguments)
        for m in re.finditer(r"\\[dt]?frac\b", inner):
            tail = inner[m.end():].lstrip()
            if not tail or (tail[0] == "{" and "}{" not in tail and tail.count("{") < 2):
                # More accurate balanced check for \frac{...}{...}
                if tail.startswith("{"):
                    d = 0
                    end_first = -1
                    for j, c in enumerate(tail):
                        if c == "{":
                            d += 1
                        elif c == "}":
                            d -= 1
                            if d == 0:
                                end_first = j
                                break
                    if end_first == -1 or not tail[end_first + 1:].lstrip():
                        errors.append("INCOMPLETE_LATEX_FRAC")
                elif len(tail) < 2:
                    errors.append("INCOMPLETE_LATEX_FRAC")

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

    if any(unicodedata.category(c) == "Co" for c in text):
        flags.append("PRIVATE_USE_CHARACTER")

    if any(
        unicodedata.category(c) == "Cc" and c not in "\n\r\t"
        for c in text
    ):
        flags.append("INVALID_CONTROL_CHARACTER")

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
