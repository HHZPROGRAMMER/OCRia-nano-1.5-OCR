"""All-Block Scientific, Mathematical, Unit, Chemical, Numerical & Exercise Integrity Validator.

Scans EVERY block type (FORMULA, PARAGRAPH, LIST, TABLE, CAPTION, FOOTNOTE, HEADING)
to detect:
  1. Mathematical integrity: broken equation chains (`= 8314 = 8314 = 260`), undelimited
     LaTeX inside prose/lists/tables, orphaned numerators/denominators, missing operators.
  2. Physical quantities & measurement units: case-sensitive unit checks (`MPa` vs `mPa`),
     flattened temperature degree artifacts (`280 0 S`, `150 S`, `200 C`), flattened/broken
     unit exponents (`m3/kg`, `kg/m3`, `m /kg`), and PUA inside units (`J/kg\\uf0d7K`).
  3. Chemical formulas: flattened subscripts (`O2 gazi`, `CO2`, `H2O`, `SO2`) and
     source-verification flags for ambiguous bare formulas (e.g. `SO gazi` — never blindly
     mutating without verifying original source PDF!).
  4. Scientific notation & numerical integrity: broken powers of ten (`1 10\\uf0d7 5`, `1 10 5`),
     lost scientific notation compared against OCR/native source.
  5. Exercise, answer & content completeness: missing exercise numbers (`7..13`), missing
     `Javob:` answers, missing equation tags `(2.13)`, `(3.1)..(3.4)`, and genuine half-page
     content truncation (e.g. `LENGTH_RATIO_REVIEW = 0.391` dropping an entire section!).

Policy: Never invent solutions, never alter author textbook values, never blindly guess
missing exponents or chemical subscripts without original PDF source verification.
"""

from __future__ import annotations

import re
from typing import Any

from uzbek_corpus.validators.text_normalizer import (
    inspect_unicode_encoding,
    validate_latex_formulas,
)

# Canonical measurement units (case-sensitive!)
CANONICAL_UNITS_RE = re.compile(
    r"\b(?:MPa|kPa|mPa|Pa|MJ|kJ|J|MW|kW|W|kg/m[³3]|m[³3]/kg|m[²2]|m[³3]|kg|mg|g|km|cm|mm|sm[²2³3]?|m|bar|atm|mmHg|mm\s*sim\.?\s*ust\.?|J/\(?kg[·⋅*\u00b7\uf0d7]K\)?|J/kg[·⋅*\u00b7\uf0d7]K|N/m[²2]|N|K)\b"
    r"|°[CFK]"
)

# 1. Broken equation chains / repeated equalities (`= 8314 = 8314 = 260`, `v= P = 1 10 5`)
_REPEATED_EQ_VAL_RE = re.compile(r"=\s*(\d+(?:[.,]\d+)?)\s*=\s*\1(?:\s*=|\b)")
_BROKEN_EQ_ASSIGN_RE = re.compile(r"\b[A-Za-z]\w{0,5}\s*=\s*[A-Za-z]\s*=\s*\d")
_ORPHAN_DENOM_AFTER_UNIT_RE = re.compile(
    r"(?:kg/m[³3]|m[³3]/kg|J/kg[·⋅\uf0d7]?K|MPa|kPa|mPa|Pa)\s+\d+(?:[.,]\d+)?(?:\s+(?:rho|ρ|mu|μ)|$)"
)
_UNDELIMITED_LATEX_ANY_BLOCK_RE = re.compile(
    r"(?<!\$)\\(?:frac|dfrac|tfrac|sqrt|left|right|cdot|times|Delta|varphi|phi|sigma|tau|theta|alpha|beta|gamma|mu|rho|omega|sum|int)\b"
)

# 2. Temperature degree OCR corruption: `280 0 S`, `70 0 S`, `-20 0 S`, `+20 0S`, `t=200 C`, `harorati 150 S`
_TEMP_ZERO_S_RE = re.compile(r"(?:[+-]?\d+)\s+0\s*[SCС]\b|[+-]?\d+\s*0[SCС]\b")
_TEMP_CONTEXT_FLAT_ZERO_RE = re.compile(
    r"(?:harorat\w*|t\s*=)\s*[+-]?\d{2,3}\s*[SCС]\b",
    re.IGNORECASE,
)
# Specific false-positive check: `t=150 C=288 K` or `harorati 150 S` where 15°C = 288 K!
_KELVIN_CELSIUS_MISMATCH_RE = re.compile(
    r"t\s*=\s*([+-]?\d+)\s*[°0]?\s*[SCС]\s*=\s*(\d+)\s*K\b",
    re.IGNORECASE,
)

# 3. Flattened/broken measurement unit exponents & PUA inside units (number-anchored for bare m2/m3 so variable `m2` isn't misflagged!)
_BROKEN_UNIT_EXP_RE = re.compile(
    r"\b(?:m3\s*/\s*kg|kg\s*/\s*m3|m\s+/kg|sm3\s*/\s*sek|cm3\s*/\s*s|m\s*3\s*/\s*kg|kg\s*/\s*m\s*3|sm2(?=\b|\s|[.,;)]))"
    r"|\b\d+(?:[.,]\d+)?\s*(?:m3|m2)(?=\b|\s|[.,;)])"
)
_UNIT_PUA_RE = re.compile(r"(?:J/kg|kg|m|N|Pa|W)[\ue000-\uf8ff][A-Za-z0-9]|[\ue000-\uf8ff]\s*(?:K|kg|m|Pa|s|C|S)\b")

# 4. Broken scientific notation (`1 10 5`, `1 10\uf0d7 5`, `2,5 10 -3`)
_BROKEN_SCI_NOT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s+10[\s\uf0d7\uf0b4*×·]+[+-]?\d{1,2}\b"
    r"|\b10[\uf0d7\uf0b4]\s*[+-]?\d{1,2}\b"
)

# 5. Chemical formulas (flattened subscripts like `O2 gazi`, `CO2`, `H2O`, `SO2`, or ambiguous `SO gazi`)
_FLATTENED_CHEM_RE = re.compile(
    r"\b(?:O2|N2|H2|Cl2|CO2|H2O|SO2|SO3|NO2|NH3|CH4|H2SO4|HNO3|CaCO3|NaCl|Fe2O3)\b"
)
_AMBIGUOUS_BARE_CHEM_RE = re.compile(r"\b(SO|NO|CO)\s+(?:gazi|gaz\w*|molekul\w*)\b", re.IGNORECASE)
_CHEM_DELIMITED_RE = re.compile(r"\$(?:O_2|N_2|H_2|CO_2|H_2O|SO_2|SO_3|NO_2|NH_3|CH_4|H_2SO_4|CO|SO)\$")

# 6. Exercise / Equation / Section structural anchors for completeness verification
_EXERCISE_NUM_RE = re.compile(r"(?:^|\n)\s*(\d{1,3})\.\s+[A-ZА-ЯЎҚҒҲ0-9+-]")
_EQ_TAG_RE = re.compile(r"\((\d{1,2}\.\d{1,3})\)")
_JAVOB_RE = re.compile(r"\b(?:Javob|Жавоб|Ответ)\s*:", re.IGNORECASE)
_MAJOR_SECTION_RE = re.compile(
    r"(?:^|\n)\s*(?:\d+\s*[-–—]\s*(?:AMALIY\s+MASHG|BOB|BO[ʻʼ'‘`]?LIM|MAVZU|LABARATORIYA|LABORATORIYA)|MASALALAR\b)",
    re.IGNORECASE,
)


def _strip_math_spans(text: str) -> str:
    # Preserve semantic tokens for delimited degree/superscript math so `m$^3$/kg` or `20$^0$ C`
    # does NOT turn into false-positive `m /kg` or `20 C` when stripping math spans!
    s = re.sub(r"\$\s*\^\s*(?:\{?(?:\\circ|0)\}?)?\s*\$", "°", text)
    s = re.sub(r"\$\s*\^\s*\{?3\}?\s*\$", "³", s)
    s = re.sub(r"\$\s*\^\s*\{?2\}?\s*\$", "²", s)
    s = re.sub(r"\$\$[\s\S]*?\$\$", " <DMATH> ", s)
    s = re.sub(r"\$(?:\\.|[^$\\])+\$", " <IMATH> ", s)
    return s


def _extract_scientific_snippets(text: str) -> list[str]:
    """Extract key mathematical/scientific expressions from text for provenance logging."""
    snips = []
    for m in re.finditer(r"\$\$[\s\S]*?\$\$|\$(?:\\.|[^$\\])+\$", text):
        snips.append(m.group(0)[:140])
    for ln in text.splitlines():
        s = ln.strip()
        if not s or len(s) > 220:
            continue
        if ("=" in s and re.search(r"\d", s)) or _BROKEN_SCI_NOT_RE.search(s) or _UNIT_PUA_RE.search(s):
            if s not in snips:
                snips.append(s[:160])
    return snips[:12]


def evaluate_scientific_integrity(
    page_obj: dict[str, Any],
    *,
    raw_ocr_text: str = "",
    native_pdf_text: str = "",
) -> dict[str, Any]:
    """Run all-block scientific integrity, unit, chemical, numerical, and content completeness checks.

    Never mutates `page_obj`. Returns structured findings, counts, and recovery flags.
    """
    page_id = int(page_obj.get("page") or 0)
    blocks = page_obj.get("blocks") or []
    full_restored = "\n\n".join(b.get("text", "") for b in blocks)

    flags: list[dict[str, Any]] = []
    counts = {
        "math_expressions_detected": 0,
        "corrupted_formulas": 0,
        "invalid_latex_expressions": 0,
        "corrupted_measurement_units": 0,
        "chemical_formula_errors": 0,
        "numerical_discrepancies": 0,
        "scientific_notation_errors": 0,
        "incomplete_exercise_content": 0,
        "content_completeness_loss": 0,
    }
    is_scientific_page = False

    has_mpa_upper = False
    has_mpa_lower = False

    for idx, blk in enumerate(blocks):
        btype = (blk.get("type") or "paragraph").lower()
        txt = blk.get("text") or ""
        if not txt.strip():
            continue

        # Detect scientific content presence across ALL block types
        math_spans = re.findall(r"\$\$[\s\S]*?\$\$|\$(?:\\.|[^$\\])+\$", txt)
        unit_hits = CANONICAL_UNITS_RE.findall(txt)
        chem_hits = _FLATTENED_CHEM_RE.findall(txt) + _CHEM_DELIMITED_RE.findall(txt)
        has_eq = bool(re.search(r"[A-Za-zα-ωΑ-Ω]\w{0,5}\s*=\s*[\d\\A-Za-z]", txt))
        if btype == "formula" or math_spans or unit_hits or chem_hits or has_eq:
            is_scientific_page = True
        counts["math_expressions_detected"] += max(len(math_spans), 1 if (btype == "formula" or has_eq) else 0)

        if "MPa" in txt:
            has_mpa_upper = True
        if "mPa" in txt:
            has_mpa_lower = True

        # A. LaTeX AST validation across ALL block types (not only formula!)
        l_errs = validate_latex_formulas(txt, block_type=btype)
        if l_errs:
            counts["invalid_latex_expressions"] += len(l_errs)
            counts["corrupted_formulas"] += 1
            for le in l_errs:
                flags.append({"page": page_id, "block_index": idx, "reason": le, "detail": f"block={btype}"})

        # Undelimited LaTeX commands inside non-formula blocks (`Ro = \frac{2}{32}` in paragraph/list!)
        outside_math = _strip_math_spans(txt)
        if btype != "formula" and _UNDELIMITED_LATEX_ANY_BLOCK_RE.search(outside_math):
            counts["corrupted_formulas"] += 1
            counts["invalid_latex_expressions"] += 1
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "UNDELIMITED_LATEX_IN_PROSE",
                "detail": outside_math[:120],
            })

        # B. Broken equation chains & repeated numeric equalities (`= 8314 = 8314 = 260`, `v= P = 1`)
        if _REPEATED_EQ_VAL_RE.search(txt) or _BROKEN_EQ_ASSIGN_RE.search(outside_math) or _ORPHAN_DENOM_AFTER_UNIT_RE.search(txt):
            counts["corrupted_formulas"] += 1
            counts["numerical_discrepancies"] += 1
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "BROKEN_EQUATION_CHAIN",
                "detail": txt[:140],
            })

        # C. PUA / Unicode corruption inside scientific/unit expressions (`J/kg\uf0d7K`, `10\uf0d7 5`)
        u_info = inspect_unicode_encoding(txt)
        if _UNIT_PUA_RE.search(txt) or (u_info["symbol_pua_count"] > 0 and (unit_hits or has_eq)):
            counts["corrupted_measurement_units"] += 1
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "MEASUREMENT_UNIT_CORRUPTION",
                "detail": f"PUA_IN_UNIT:{u_info['sample_codepoints'][:4]}",
            })

        # D. Flattened / broken unit exponents (`m3/kg`, `kg/m3`, `m /kg`) outside delimited math
        broken_u = _BROKEN_UNIT_EXP_RE.findall(outside_math)
        if broken_u:
            counts["corrupted_measurement_units"] += len(broken_u)
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "MEASUREMENT_UNIT_CORRUPTION",
                "detail": f"FLATTENED_UNIT:{','.join(sorted(set(broken_u))[:4])}",
            })

        # E. Temperature degree OCR corruption (`280 0 S`, `70 0 S`, `-20 0 S`, `t=150 C=288 K`)
        temp_bad = _TEMP_ZERO_S_RE.findall(outside_math)
        kelvin_bad = False
        for m_kc in _KELVIN_CELSIUS_MISMATCH_RE.finditer(txt):
            c_val = int(m_kc.group(1))
            k_val = int(m_kc.group(2))
            # Classic `15^0 C = 288 K` flattened to `150 C = 288 K` (c_val ends in 0 and c_val//10 + 273 == k_val!)
            if abs((c_val + 273) - k_val) > 2 and c_val % 10 == 0 and abs(((c_val // 10) + 273) - k_val) <= 2:
                kelvin_bad = True
        if temp_bad or kelvin_bad or _TEMP_CONTEXT_FLAT_ZERO_RE.search(outside_math):
            counts["corrupted_measurement_units"] += 1
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "TEMPERATURE_DEGREE_CORRUPTION",
                "detail": txt[:140],
            })

        # F. Broken scientific notation (`1 10 5`, `1 10\uf0d7 5`)
        sci_bad = _BROKEN_SCI_NOT_RE.findall(outside_math)
        if sci_bad:
            counts["scientific_notation_errors"] += len(sci_bad)
            counts["numerical_discrepancies"] += len(sci_bad)
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "SCIENTIFIC_NOTATION_CORRUPTION",
                "detail": ",".join(sci_bad[:4]),
            })

        # G. Chemical formula flattening (`O2 gazi` -> should verify `$O_2$`) & ambiguous bare formulas (`SO gazi`)
        flat_chem = _FLATTENED_CHEM_RE.findall(outside_math)
        ambig_chem = _AMBIGUOUS_BARE_CHEM_RE.findall(outside_math)
        if flat_chem:
            counts["chemical_formula_errors"] += len(flat_chem)
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "CHEMICAL_FORMULA_CORRUPTION",
                "detail": f"FLATTENED_CHEM:{','.join(sorted(set(flat_chem))[:4])}",
            })
        elif ambig_chem and (btype == "list" or has_eq or unit_hits):
            # Flag for source verification ONLY — never auto-mutate `SO` -> `SO_2`!
            counts["chemical_formula_errors"] += len(ambig_chem)
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "CHEMICAL_FORMULA_SOURCE_CHECK",
                "detail": f"AMBIGUOUS_CHEM:{','.join(sorted(set(ambig_chem))[:3])}",
            })

    # H. Page-level unit case inconsistency (`MPa` and `mPa` on same scientific page -> source verification!)
    if has_mpa_upper and has_mpa_lower:
        counts["corrupted_measurement_units"] += 1
        flags.append({
            "page": page_id,
            "reason": "UNIT_CASE_INCONSISTENCY_REVIEW",
            "detail": "Both MPa and mPa appear on page; verify exact case against original PDF",
        })

    # I. Source-comparative Content Completeness & Exercise/Equation Accounting
    source_ref = raw_ocr_text or native_pdf_text or ""
    completeness_info = {
        "source_nonws_chars": 0,
        "restored_nonws_chars": 0,
        "nonws_coverage_ratio": 1.0,
        "missing_exercises": [],
        "missing_equation_tags": [],
        "missing_major_sections": [],
        "missing_answers_count": 0,
    }
    if source_ref.strip():
        src_nonws = len(re.sub(r"\s+", "", source_ref))
        rst_nonws = len(re.sub(r"\s+", "", full_restored))
        cov_ratio = rst_nonws / max(src_nonws, 1)
        completeness_info["source_nonws_chars"] = src_nonws
        completeness_info["restored_nonws_chars"] = rst_nonws
        completeness_info["nonws_coverage_ratio"] = round(cov_ratio, 3)

        # Compare numbered exercises
        src_ex = sorted(set(_EXERCISE_NUM_RE.findall(source_ref)), key=int)
        rst_ex = set(_EXERCISE_NUM_RE.findall(full_restored))
        if len(src_ex) >= 2:
            missing_ex = [n for n in src_ex if n not in rst_ex]
            if missing_ex:
                completeness_info["missing_exercises"] = missing_ex
                counts["incomplete_exercise_content"] += len(missing_ex)
                flags.append({
                    "page": page_id,
                    "reason": "EXERCISE_CONTENT_INCOMPLETE",
                    "detail": f"MISSING_EXERCISE_NUMS:{','.join(missing_ex[:8])}",
                })

        # Compare `Javob:` answer count
        src_ans = len(_JAVOB_RE.findall(source_ref))
        rst_ans = len(_JAVOB_RE.findall(full_restored))
        if src_ans >= 2 and rst_ans < src_ans:
            completeness_info["missing_answers_count"] = src_ans - rst_ans
            counts["incomplete_exercise_content"] += (src_ans - rst_ans)
            flags.append({
                "page": page_id,
                "reason": "EXERCISE_CONTENT_INCOMPLETE",
                "detail": f"MISSING_ANSWERS:src={src_ans},rst={rst_ans}",
            })

        # Compare numbered equation tags `(2.13)`, `(3.1)`, `(3.2)`, `(3.3)`, `(3.4)`
        src_eqs = sorted(set(_EQ_TAG_RE.findall(source_ref)))
        rst_eqs = set(_EQ_TAG_RE.findall(full_restored))
        if src_eqs:
            missing_eqs = [t for t in src_eqs if t not in rst_eqs]
            if missing_eqs:
                completeness_info["missing_equation_tags"] = missing_eqs
                counts["corrupted_formulas"] += len(missing_eqs)
                flags.append({
                    "page": page_id,
                    "reason": "EQUATION_NUMBER_MISSING",
                    "detail": f"MISSING_EQ_TAGS:{','.join(missing_eqs[:8])}",
                })

        # Compare major section banners (`3 - AMALIY MASHG'ULOT`, `MASALALAR`)
        src_secs = [m.group(0).strip() for m in _MAJOR_SECTION_RE.finditer(source_ref)]
        rst_low = re.sub(r"\s+", " ", full_restored).casefold()
        missing_secs = []
        for s_hdr in src_secs:
            norm_h = re.sub(r"\s+", " ", s_hdr).casefold()
            # Match core words so minor apostrophe diffs don't false-trigger
            key_words = [w for w in re.findall(r"[a-z\u0400-\u052f]{4,}", norm_h)][:2]
            if key_words and not all(w in rst_low for w in key_words):
                missing_secs.append(s_hdr)
        if missing_secs:
            completeness_info["missing_major_sections"] = missing_secs
            counts["content_completeness_loss"] += len(missing_secs)
            flags.append({
                "page": page_id,
                "reason": "CONTENT_COMPLETENESS_LOSS",
                "detail": f"MISSING_SECTIONS:{','.join(missing_secs[:4])}",
            })

        # Genuine non-whitespace coverage loss (ignores LiteParse ASCII space padding!)
        if src_nonws >= 400 and cov_ratio < 0.72:
            counts["content_completeness_loss"] += 1
            flags.append({
                "page": page_id,
                "reason": "CONTENT_COMPLETENESS_LOSS",
                "detail": f"NONWS_COVERAGE_LOW:{cov_ratio:.3f} ({rst_nonws}/{src_nonws})",
            })

    # Deduplicate flags
    dedup = []
    seen = set()
    for f in flags:
        k = (f.get("reason"), f.get("block_index"), (f.get("detail") or "")[:60])
        if k not in seen:
            seen.add(k)
            dedup.append(f)

    # Hard-blocking critical scientific errors that MUST block CPT JSONL export until verified
    critical_reasons = {
        "BROKEN_EQUATION_CHAIN",
        "UNDELIMITED_LATEX_IN_PROSE",
        "MEASUREMENT_UNIT_CORRUPTION",
        "TEMPERATURE_DEGREE_CORRUPTION",
        "SCIENTIFIC_NOTATION_CORRUPTION",
        "EXERCISE_CONTENT_INCOMPLETE",
        "EQUATION_NUMBER_MISSING",
        "CONTENT_COMPLETENESS_LOSS",
        "INCOMPLETE_LATEX_FRAC",
        "UNBALANCED_DISPLAY_MATH",
        "UNBALANCED_INLINE_MATH",
        "UNBALANCED_MATH_BRACES",
        "FORMULA_UNICODE_CORRUPTION",
    }
    has_critical_error = any(f["reason"] in critical_reasons for f in dedup)

    return {
        "is_scientific_page": is_scientific_page or bool(dedup),
        "flags": dedup,
        "counts": counts,
        "completeness": completeness_info,
        "has_critical_error": has_critical_error,
        "scientific_expressions_sample": _extract_scientific_snippets(full_restored),
    }
