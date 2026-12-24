"""
Evidence-based recovery routing policy, grouped flag aggregation, and canonical
status mapping (Sections 6, 10, 19).
"""

from collections import defaultdict

VISION_REASONS = {
    "NEEDS_IMAGE_REVIEW",
    "READING_ORDER_REVIEW",
    "MARKDOWN_TABLE_REVIEW",
    "NEEDS_TABLE_RECOVERY",
    "NEEDS_FORMULA_RECOVERY",
    "TABLE_MERGED_CELL_REVIEW",
    "TABLE_MISSING_CELLS_REVIEW",
    "TABLE_ROW_ALIGNMENT_REVIEW",
    "TABLE_LEADING_ZERO_LOST",
    "TABLE_HEADER_SPLIT_ERROR",
    "TABLE_MISPLACED_CELL_COLUMN",
    "PROBABLE_MISSED_TABLE",
    "HORIZONTAL_COLUMN_MERGE_REVIEW",
    "UNBALANCED_DISPLAY_MATH",
    "UNBALANCED_INLINE_MATH",
    "UNBALANCED_MATH_BRACES",
    "UNBALANCED_LATEX_ENVIRONMENT",
    "UNBALANCED_LEFT_RIGHT",
    "INCOMPLETE_LATEX_FRAC",
    "INCOMPLETE_LATEX_COMMAND",
    "MISSING_SCRIPT_ARGUMENT",
    "REPEATED_FORMULA_FRAGMENT",
    "CORRUPTED_MATH_OPERATOR",
    "CORRUPTED_FORMULA_SYMBOLS",
    "INVALID_LATEX_ESCAPE",
    "FORMULA_UNICODE_CORRUPTION",
    "SYMBOL_FONT_PUA_MATH",
    "EMPTY_FORMULA_BLOCK",
    "EMPTY_MATH_EXPRESSION",
    "PROSE_INSIDE_MATH_DELIMITERS",
    "MISCLASSIFIED_FORMULA_BLOCK",
    "ARABIC_OCR_GARBLE",
    "ARABIC_REPLACEMENT_CHAR",
    "ARABIC_PRESENTATION_FORM_CORRUPTION",
    "RTL_LTR_SCRIPT_COLLISION",
    "BROKEN_EQUATION_CHAIN",
    "UNDELIMITED_LATEX_IN_PROSE",
    "MEASUREMENT_UNIT_CORRUPTION",
    "TEMPERATURE_DEGREE_CORRUPTION",
    "SCIENTIFIC_NOTATION_CORRUPTION",
    "CHEMICAL_FORMULA_CORRUPTION",
    "EXERCISE_CONTENT_INCOMPLETE",
    "EQUATION_NUMBER_MISSING",
    "CONTENT_COMPLETENESS_LOSS",
    "FRAGMENTED_MOLECULAR_STRUCTURE",
    "MISCLASSIFIED_CHEMICAL_LABEL",
    "INVALID_SMILES_SYNTAX",
    "MALFORMED_CHEMICAL_FORMULA_TYPO",
    "TABLE_PROSE_CONTAMINATION_UNPIPED",
    "TABLE_PROSE_CONTAMINATION_TRAILING",
    "TABLE_CONTAINS_TITLE_BLOCK_ARTIFACT",
    "MALFORMED_ENGINEERING_TABLE",
    "TECHNICAL_TEMPERATURE_NOTATION_CORRUPTION",
    "TECHNICAL_PM_NOTATION_CORRUPTION",
    "TECHNICAL_INDEX_FLATTENED",
    "ENGINEERING_TITLE_BLOCK_ARTIFACT",
    "NUMERICAL_CONSISTENCY_CONFLICT",
    "BORDERLESS_TABLE_DETECTED",
    "PARALLEL_QA_INTERLEAVED",
    "MIXED_LAYOUT_READING_ORDER_CORRUPTION",
}

TEXT_REASONS = {
    "NEEDS_CONTEXT",
    "NEEDS_ENCODING_RECOVERY",
    "CONTEXTUAL_MIXED_SCRIPT_REVIEW",
    "INTRA_WORD_MIXED_SCRIPT",
    "CYRILLIC_CASE_CORRUPTION_REVIEW",
    "UZBEK_CYRILLIC_CORRUPTION",
    "INCOMPLETE_SENTENCE_START",
    "ARABIC_DANGLING_DIACRITIC",
    "UNBALANCED_BIDI_CONTROL",
    "BIDI_OVERRIDE_CHARACTER",
    "MOJIBAKE_CORRUPTION",
    "INVISIBLE_CHARACTER_CORRUPTION",
    "LITERAL_NEWLINE_ARTIFACT",
    "UZBEK_INTRA_WORD_ENCODING_GLITCH",
}

CROSS_PAGE_REASONS = {
    "CONTINUITY_MISMATCH",
    "CROSS_PAGE_CONTINUATION",
}

SOURCE_VERIFICATION_REASONS = {
    "NUMBER_REVIEW",
    "LENGTH_RATIO_REVIEW",
    "EMPTY_PAGE_VERIFICATION",
    "DYNAMIC_SPLIT_REQUIRED",
    "TABLE_UNIT_OR_SYMBOL_MISMATCH",
    "TABLE_CONTINUATION_HEADER_REVIEW",
    "INCOMPLETE",
    "CANDIDATE_CONFLICT",
    "NUMERICAL_REFERENCE_MISSING",
    "NUMERICAL_REFERENCE_CHANGED",
    "NUMERICAL_REFERENCE_REORDERED",
    "NUMERICAL_REFERENCE_GLUED",
    "NUMERICAL_REFERENCE_CORRUPTED",
    "CHEMICAL_FORMULA_SOURCE_CHECK",
    "UNIT_CASE_INCONSISTENCY_REVIEW",
}

QUARANTINE_REASONS = {
    "EMPTY_OUTPUT",
    "UNICODE_REPLACEMENT",
    "REPLACEMENT_CHARACTER",
    "PRIVATE_USE_CHARACTER",
    "CONTROL_CHARACTER",
    "INVALID_CONTROL_CHARACTER",
    "SEMANTIC_CORRUPTED",
    "QUARANTINE",
    "RECOVERY_EXHAUSTED",
}

METADATA_REASONS = {
    "LAYOUT_ARTIFACT_VERIFICATION",
    "ARTIFACT_REMOVED",
}

# Backwards-compatible legacy groupings
_LEGACY_VISION = {
    "NEEDS_IMAGE_REVIEW",
    "READING_ORDER_REVIEW",
    "MARKDOWN_TABLE_REVIEW",
    "NEEDS_TABLE_RECOVERY",
    "NEEDS_FORMULA_RECOVERY",
    "EMPTY_PAGE_VERIFICATION",
    "SEMANTIC_CORRUPTED",
}
_LEGACY_TEXT = {
    "NEEDS_CONTEXT",
    "NEEDS_ENCODING_RECOVERY",
    "CONTINUITY_MISMATCH",
}
_LEGACY_CRITICAL = {
    "NUMBER_REVIEW",
    "LENGTH_RATIO_REVIEW",
    "INCOMPLETE",
    "EMPTY_OUTPUT",
    "UNICODE_REPLACEMENT",
    "PRIVATE_USE_CHARACTER",
    "CONTROL_CHARACTER",
    "QUARANTINE",
}


def route_recovery(flags):
    """Legacy flag router preserved for backwards compatibility."""
    reasons = {flag["reason"] for flag in flags}
    known = _LEGACY_VISION | _LEGACY_TEXT | _LEGACY_CRITICAL | METADATA_REASONS
    if reasons - known:
        return "UNKNOWN_ERROR_REVIEW"
    if reasons & _LEGACY_VISION:
        return "VISION_RECOVERY"
    if reasons & _LEGACY_CRITICAL:
        return "SOURCE_AWARE_RECOVERY"
    if reasons & _LEGACY_TEXT:
        return "TEXT_RECOVERY"
    if reasons & METADATA_REASONS:
        return "LAYOUT_VERIFICATION"
    return "UNFLAGGED_CANDIDATE"


def route_page_category(remaining_flags, transformations=None, had_cleared_false_positives=False):
    """Route a single page into one of the 7 canonical recovery categories."""
    reasons = {f.get("reason", "UNKNOWN") for f in (remaining_flags or [])}
    actionable = reasons - METADATA_REASONS

    if not actionable:
        if transformations or had_cleared_false_positives:
            return "DETERMINISTIC_FIX"
        return "CLEAN_CANDIDATE"

    if actionable & QUARANTINE_REASONS:
        return "QUARANTINE"

    if actionable & VISION_REASONS:
        return "VISION_RECOVERY"

    if actionable & SOURCE_VERIFICATION_REASONS:
        return "SOURCE_VERIFICATION"

    if actionable & TEXT_REASONS:
        return "TEXT_RECOVERY"

    if actionable <= CROSS_PAGE_REASONS:
        return "CROSS_PAGE_RECONCILIATION"

    return "SOURCE_VERIFICATION"


def canonical_status_for_route(
    route,
    source_verified=False,
    final_approved=False,
    conflict=False,
):
    """
    Map internal routing + verification state to exact Section 10 statuses:
      FINAL_APPROVED
      SOURCE_VERIFIED
      DETERMINISTICALLY_RESOLVED
      STRUCTURALLY_VALID
      CANDIDATE_CONFLICT
      VISION_RECOVERY_REQUIRED
      TEXT_RECOVERY_REQUIRED
      SOURCE_VERIFICATION_REQUIRED
      QUARANTINED
    """
    if final_approved:
        return "FINAL_APPROVED"
    if conflict:
        return "CANDIDATE_CONFLICT"
    if route == "QUARANTINE":
        return "QUARANTINED"
    if source_verified and route in {"CLEAN_CANDIDATE", "DETERMINISTIC_FIX"}:
        return "SOURCE_VERIFIED"
    if route == "DETERMINISTIC_FIX":
        return "DETERMINISTICALLY_RESOLVED"
    if route == "CLEAN_CANDIDATE":
        return "STRUCTURALLY_VALID"
    if route == "VISION_RECOVERY":
        return "VISION_RECOVERY_REQUIRED"
    if route == "TEXT_RECOVERY":
        return "TEXT_RECOVERY_REQUIRED"
    if route in {"SOURCE_VERIFICATION", "CROSS_PAGE_RECONCILIATION"}:
        return "SOURCE_VERIFICATION_REQUIRED"
    return "SOURCE_VERIFICATION_REQUIRED"


def aggregate_page_flags(flags, max_examples_per_reason=8):
    """
    Aggregate & deduplicate many per-page flags (e.g. 58 or 92 NEEDS_IMAGE_REVIEW
    issues on one Arabic-Uzbek dictionary page) into ONE compact grouped page
    recovery payload so recovery creates 1 task per page instead of 92.
    """
    by_reason = defaultdict(list)
    seen = set()
    total_raw = 0

    for f in (flags or []):
        reason = f.get("reason", "UNKNOWN")
        detail = (f.get("original") or f.get("detail") or "").strip()
        key = (reason, detail[:100])
        total_raw += 1
        if key in seen:
            continue
        seen.add(key)
        if len(by_reason[reason]) < max_examples_per_reason:
            entry = {"reason": reason}
            if detail:
                entry["detail"] = detail[:160]
            if f.get("block_index") is not None:
                entry["block_index"] = f["block_index"]
            by_reason[reason].append(entry)

    grouped = []
    for reason, items in sorted(by_reason.items()):
        grouped.append({
            "reason": reason,
            "unique_examples": len(items),
            "samples": items,
        })

    return {
        "total_raw_flags": total_raw,
        "unique_flag_count": len(seen),
        "reason_count": len(grouped),
        "grouped_reasons": grouped,
    }
