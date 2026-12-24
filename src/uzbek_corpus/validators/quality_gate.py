import difflib
import re
from collections import Counter

from uzbek_corpus.config import get_schema_validator
from uzbek_corpus.validators.block_classifier import classify_page_blocks
from uzbek_corpus.validators.chemical_validator import evaluate_chemical_integrity
from uzbek_corpus.validators.engineering_validator import evaluate_engineering_integrity
from uzbek_corpus.validators.content_classifier import (
    classify_page_content,
    detect_two_up_page_numbers,
    detect_uzbek_cyrillic_corruption,
    validate_numerical_references,
)
from uzbek_corpus.validators.layout_analyzer import (
    analyze_layout,
    detect_probable_ocr_table,
    locate_region_bbox,
)
from uzbek_corpus.validators.recovery_router import (
    METADATA_REASONS,
    aggregate_page_flags,
    canonical_status_for_route,
    route_page_category,
)
from uzbek_corpus.validators.scientific_validator import evaluate_scientific_integrity
from uzbek_corpus.validators.table_validator import (
    table_quality_flags,
    validate_table_against_source,
)
from uzbek_corpus.validators.text_normalizer import (
    compare_numbers,
    compute_length_ratio,
    decode_symbol_font_pua_simple,
    inspect_unicode_encoding,
    postprocess_page_blocks,
)

_VISUAL_HINT_RE = re.compile(
    r"(?:rasm|sxema|chizma|jadval|diagramma|grafik|formula|расм|схема|чизма|жадвал|диаграмма|✓|□|■|\ufffd)",
    re.IGNORECASE,
)


def validate_continuity(pages):
    """Check continues_to_next == next.continues_from_previous on consecutive pages."""
    errors = []
    for current, following in zip(pages, pages[1:]):
        if following["page"] != current["page"] + 1:
            continue
        outgoing = current["continues_to_next"]
        incoming = following["continues_from_previous"]
        if outgoing != incoming:
            errors.append({
                "page": current["page"],
                "next_page": following["page"],
                "left_continues": outgoing,
                "right_continues": incoming,
                "reason": "CONTINUITY_MISMATCH",
            })
    return errors


def validate_output(original, corrected, include_table_verification=True):
    """
    Canonical quality gate for Qwen V7 JSON responses.
    Preserved backwards-compatible for active correction worker and existing tests.
    """
    get_schema_validator().validate(corrected)

    expected = [p["page"] for p in original]
    actual = [p["page"] for p in corrected["pages"]]

    if expected != actual:
        raise ValueError("PAGE_COVERAGE_MISMATCH")

    raw_pages = {p["page"]: p["text"] for p in original}
    flags = []

    for page in corrected["pages"]:
        page_id = page["page"]
        raw = raw_pages[page_id]
        restored = "\n\n".join(b["text"] for b in page["blocks"])
        ratio = len(restored) / max(len(raw), 1)

        if not restored.strip():
            flags.append({"page": page_id, "reason": "EMPTY_OUTPUT"})

        if ratio < 0.70 or ratio > 1.40:
            flags.append({
                "page": page_id,
                "reason": "LENGTH_RATIO_REVIEW",
                "ratio": round(ratio, 3),
            })

        if "\ufffd" in restored:
            flags.append({"page": page_id, "reason": "UNICODE_REPLACEMENT"})

        if re.search(r"[\ue000-\uf8ff]", restored):
            flags.append({"page": page_id, "reason": "PRIVATE_USE_CHARACTER"})

        if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", restored):
            flags.append({"page": page_id, "reason": "CONTROL_CHARACTER"})

        if re.findall(r"\d+", raw) != re.findall(r"\d+", restored):
            flags.append({"page": page_id, "reason": "NUMBER_REVIEW"})

    flags.extend(validate_continuity(corrected["pages"]))

    for issue in corrected["issues"]:
        flags.append({
            "page": issue["page"],
            "reason": issue["status"],
            "original": issue["original"],
        })

    if include_table_verification:
        flags.extend(table_quality_flags(corrected))

    return flags


def _best_window_similarity(needle, haystack):
    """
    Compute best fuzzy similarity of a short snippet `needle` inside `haystack`
    without scanning huge strings quadratically.
    """
    if not needle or not haystack:
        return 0.0, ""
    n_low = re.sub(r"\s+", " ", needle.strip()).casefold()
    h_low = re.sub(r"\s+", " ", haystack).casefold()
    if n_low in h_low:
        return 1.0, needle.strip()

    n_words = n_low.split()
    h_words = h_low.split()
    if not n_words or not h_words:
        return 0.0, ""

    wlen = len(n_words)
    # Only compare windows that share at least one 3-char prefix or word anchor
    anchors = {w[:3] for w in n_words if len(w) >= 3}
    best_r = 0.0
    best_cand = ""
    limit = max(1, len(h_words) - wlen + 1)
    for i in range(limit):
        window = h_words[i:i + wlen]
        if anchors and not any(w[:3] in anchors for w in window):
            continue
        cand = " ".join(window)
        r = difflib.SequenceMatcher(None, n_low, cand).ratio()
        if r > best_r:
            best_r = r
            best_cand = cand
            if best_r >= 0.96:
                break
    return best_r, best_cand


def _is_boundary_fragment(orig, page_obj, restored_text):
    """Check if an INCOMPLETE / NEEDS_CONTEXT snippet sits at the page start/end continuation."""
    if not orig:
        return False
    low = orig.casefold()
    if "continues on next page" in low or "continues from previous" in low:
        return True

    stripped = re.sub(r"\s+", " ", restored_text).strip()
    orig_clean = re.sub(r"\s+", " ", orig).strip()
    if not stripped or not orig_clean:
        return False

    head = stripped[:max(160, len(orig_clean) + 40)]
    tail = stripped[-max(160, len(orig_clean) + 40):]

    if page_obj.get("continues_from_previous"):
        sim, _ = _best_window_similarity(orig_clean, head)
        if sim >= 0.78:
            return True
    if page_obj.get("continues_to_next"):
        sim, _ = _best_window_similarity(orig_clean, tail)
        if sim >= 0.78:
            return True
    return False


def _evaluate_model_issue(issue, page_obj, restored_text, native_pdf_text=None):
    """
    Evaluate a single Qwen-emitted issue conservatively.
    Returns (disposition, remaining_flag_or_None, clearance_reason_or_None).

    Never blindly drops real corruption:
      - Keeps all table/formula/encoding/semantic/quarantine issues.
      - Keeps garbled OCR, missing content, numeric changes, or unchanged uncertain text.
      - Reclassifies verified boundary continuations to CROSS_PAGE_CONTINUATION.
      - Resolves ONLY minor non-numeric <= 6-word spelling/punctuation typos already cleanly
        corrected (sim >= 0.86) OR verbatim confirmed by clean native PDF text.
    """
    status = issue.get("status") or issue.get("reason")
    orig = (issue.get("original") or "").strip()
    page_id = page_obj["page"]

    if status == "ARTIFACT_REMOVED":
        return "metadata_only", None, "ARTIFACT_REMOVED_METADATA"

    if status in {"NEEDS_TABLE_RECOVERY", "NEEDS_FORMULA_RECOVERY", "SEMANTIC_CORRUPTED", "QUARANTINE", "NEEDS_ENCODING_RECOVERY"}:
        return "keep", {"page": page_id, "reason": status, "original": orig}, None

    if status == "INCOMPLETE":
        if not _VISUAL_HINT_RE.search(orig) and _is_boundary_fragment(orig, page_obj, restored_text):
            return "cross_page", {
                "page": page_id,
                "reason": "CROSS_PAGE_CONTINUATION",
                "original": orig[:120],
            }, "BOUNDARY_INCOMPLETE_TO_CROSS_PAGE"
        return "keep", {"page": page_id, "reason": "INCOMPLETE", "original": orig}, None

    if status in {"NEEDS_IMAGE_REVIEW", "NEEDS_CONTEXT"}:
        # Always keep if empty, contains visual/figure/garble markers, or contains digits
        if not orig or _VISUAL_HINT_RE.search(orig):
            return "keep", {"page": page_id, "reason": status, "original": orig}, None

        # Cross-page boundary fragment for NEEDS_CONTEXT
        if status == "NEEDS_CONTEXT" and _is_boundary_fragment(orig, page_obj, restored_text):
            return "cross_page", {
                "page": page_id,
                "reason": "CROSS_PAGE_CONTINUATION",
                "original": orig[:120],
            }, "BOUNDARY_CONTEXT_TO_CROSS_PAGE"

        # Check native PDF text verbatim verification if available
        words = orig.split()
        has_digits = bool(re.search(r"\d", orig))
        sim, matched = _best_window_similarity(orig, restored_text)

        if native_pdf_text and matched and len(matched) >= 4:
            nat_low = re.sub(r"\s+", " ", native_pdf_text).casefold()
            if matched.casefold() in nat_low and not has_digits:
                return "cleared", None, f"{status}_CONFIRMED_BY_NATIVE_PDF"

        # If model already cleanly fixed a short (<= 6 words) non-numeric OCR spelling typo
        # (e.g. 'tashkilotsi' -> 'tashkiloti', 'ekoloik-iqtisodiy' -> 'ekologik-iqtisodiy')
        # with high similarity (0.86 <= sim < 1.0) and zero garbling/digits:
        if (
            not has_digits
            and 1 <= len(words) <= 6
            and 0.86 <= sim < 1.0
            and not re.search(r"[^\w\s\u0400-\u052F\u02BB\u02BC'’`.,:;!?«»\"()\-–—]", orig)
        ):
            return "cleared", None, f"{status}_MINOR_TYPO_ALREADY_CORRECTED"

        return "keep", {"page": page_id, "reason": status, "original": orig}, None

    return "keep", {"page": page_id, "reason": status, "original": orig}, None


def evaluate_page_quality(
    page_obj,
    original_flags,
    ocr_page=None,
    removed_artifacts=None,
    running_headers=None,
    native_pdf_text=None,
):
    """
    Improved Page-Level Quality Gate & Deterministic Post-Processor.

    Never mutates `page_obj` or original Qwen outputs.
    Returns a rich audit dict:
      - postprocessed_page: deterministically normalized page dict
      - transformations: list of applied safe transformations
      - original_reasons: list of original flag reasons on this page
      - cleared_false_positives: list of {reason, clearance}
      - remaining_flags: list of unresolved actionable flags
      - route: canonical Section 19 category
      - layout_v2: line-grouped layout classification
      - formula_crop_bboxes: optional targeted bounding boxes for formula Vision recovery
      - metadata_only: bool
      - source_verified: bool
      - structural_valid: bool
    """
    page_id = page_obj["page"]
    removed_artifacts = removed_artifacts or []

    # Step 1: Deterministic post-processing (non-mutating) + 18-class structural block classification
    norm_page, transformations, post_block_flags = postprocess_page_blocks(
        page_obj, running_headers=running_headers
    )
    norm_page["blocks"], struct_counts = classify_page_blocks(
        norm_page, running_headers=running_headers
    )
    if struct_counts["false_headings_corrected"]:
        transformations.append({
            "action": "FALSE_HEADING_RECLASSIFIED",
            "count": struct_counts["false_headings_corrected"],
        })
    if struct_counts["captions_reclassified"]:
        transformations.append({
            "action": "CAPTION_RECLASSIFIED",
            "count": struct_counts["captions_reclassified"],
        })

    # Decode safe isolated inline Symbol-font PUA (only when NO 2D tall math delimiters exist)
    sym_decoded_total = 0
    for blk in norm_page["blocks"]:
        dec, cnt = decode_symbol_font_pua_simple(blk["text"])
        if cnt > 0:
            blk["text"] = dec
            sym_decoded_total += cnt
    if sym_decoded_total > 0:
        transformations.append({"action": "SYMBOL_FONT_PUA_DECODED", "count": sym_decoded_total})

    restored_text = "\n\n".join(b["text"] for b in norm_page["blocks"])
    content_meta = classify_page_content(norm_page, ocr_page=ocr_page)
    script_info = content_meta["script_info"]
    has_tables = content_meta["has_tables"]
    has_formulas = content_meta["has_formulas"]

    raw_ocr_text = ocr_page.get("text", "") if ocr_page else ""
    verified_2up_nums = detect_two_up_page_numbers(raw_ocr_text, page_id=page_id) if raw_ocr_text else set()

    original_reasons = sorted({f.get("reason", "UNKNOWN") for f in (original_flags or [])})
    cleared_fp = []
    remaining = []
    formula_crops = []

    # Step 2: Core structural, Unicode, Symbol-font PUA, Arabic/RTL, Uzbek Cyrillic, and Reference checks
    if not restored_text.strip():
        remaining.append({"page": page_id, "reason": "EMPTY_OUTPUT"})

    u_info = inspect_unicode_encoding(restored_text)
    if u_info["has_fffd"]:
        remaining.append({"page": page_id, "reason": "UNICODE_REPLACEMENT"})
    if u_info["tall_math_pua_count"] > 0:
        # Route Microsoft Equation 3.0 stacked Symbol PUA to targeted Vision Recovery (not dead quarantine!)
        remaining.append({
            "page": page_id,
            "reason": "SYMBOL_FONT_PUA_MATH",
            "detail": ",".join(u_info["sample_codepoints"][:8]),
        })
    elif u_info["unknown_pua_count"] > 0:
        remaining.append({"page": page_id, "reason": "PRIVATE_USE_CHARACTER"})
    if u_info["has_control"]:
        remaining.append({"page": page_id, "reason": "CONTROL_CHARACTER"})
    if u_info["has_mojibake"]:
        remaining.append({"page": page_id, "reason": "MOJIBAKE_CORRUPTION"})
    if u_info["invisible_count"] >= 2:
        remaining.append({"page": page_id, "reason": "INVISIBLE_CHARACTER_CORRUPTION"})

    # Add deterministic post-block checks (suppress stale PRIVATE_USE_CHARACTER when all PUA
    # were Microsoft Symbol chars either decoded deterministically or routed to SYMBOL_FONT_PUA_MATH)
    for pf in post_block_flags:
        if pf.get("reason") == "PRIVATE_USE_CHARACTER" and u_info["unknown_pua_count"] == 0 and (
            u_info["tall_math_pua_count"] > 0 or (sym_decoded_total > 0 and u_info["symbol_pua_count"] == 0)
        ):
            continue
        remaining.append(pf)

    # Arabic script & RTL/LTR validation (Section 2C)
    for ae in script_info["arabic_errors"]:
        remaining.append({"page": page_id, "reason": ae})
    for re_err in script_info["rtl_ltr_issues"]:
        remaining.append({"page": page_id, "reason": re_err})

    # Contextual Uzbek Cyrillic corruption check (Section 2A; skips legitimate Russian)
    uz_cyr = detect_uzbek_cyrillic_corruption(restored_text)
    if uz_cyr["flagged"]:
        remaining.append({
            "page": page_id,
            "reason": "UZBEK_CYRILLIC_CORRUPTION",
            "detail": ",".join(uz_cyr["samples"][:5]),
        })

    # Dictionary / scripture numerical reference validation (Section 2D)
    ref_check = validate_numerical_references(raw_ocr_text, restored_text)
    for ri in ref_check["issues"]:
        remaining.append({"page": page_id, "reason": ri["reason"], "detail": ri["detail"]})

    # All-block Scientific, Mathematical, Unit, Chemical, Numerical & Exercise Completeness validation
    sci_audit = evaluate_scientific_integrity(
        norm_page,
        raw_ocr_text=raw_ocr_text,
        native_pdf_text=native_pdf_text or "",
    )
    for sf in sci_audit["flags"]:
        remaining.append(sf)

    # Organic/Inorganic Chemical Structure & Diagram Fragmentation validation
    chem_audit = evaluate_chemical_integrity(norm_page, raw_ocr_text=raw_ocr_text)
    for cf in chem_audit["flags"]:
        remaining.append(cf)

    # Technical & Engineering Document Integrity validation (multi-level tables, boundaries, title blocks, consistency)
    eng_audit = evaluate_engineering_integrity(norm_page)
    for ef in eng_audit["flags"]:
        remaining.append(ef)

    # Step 3: Re-evaluate layout using V2 line-grouped gutter detector
    layout_v2 = analyze_layout(ocr_page) if ocr_page else {"layout": "UNKNOWN", "requires_layout_context": False}
    had_reading_order_flag = any(f.get("reason") == "READING_ORDER_REVIEW" for f in (original_flags or []))

    if layout_v2["layout"] in {"MULTI_COLUMN", "POETRY_MULTI_COLUMN"}:
        # True multi-column or 2-column poetry: require layout/Vision review unless clean
        remaining.append({
            "page": page_id,
            "reason": "READING_ORDER_REVIEW",
            "layout": layout_v2["layout"],
            "gutter_x": layout_v2.get("gutter_x"),
        })
    elif layout_v2["layout"] == "MIXED_LAYOUT":
        # If page has a true mixed layout AND no table explains the gutter, keep READING_ORDER_REVIEW
        if not has_tables:
            remaining.append({
                "page": page_id,
                "reason": "READING_ORDER_REVIEW",
                "layout": "MIXED_LAYOUT",
                "gutter_x": layout_v2.get("gutter_x"),
            })
        elif had_reading_order_flag:
            cleared_fp.append({
                "reason": "READING_ORDER_REVIEW",
                "clearance": "MIXED_LAYOUT_EXPLAINED_BY_TABLE_BLOCK",
            })
    elif had_reading_order_flag:
        cleared_fp.append({
            "reason": "READING_ORDER_REVIEW",
            "clearance": f"V2_LAYOUT_{layout_v2['layout']}",
        })

    # Step 4: Source-comparative table verification & probable missed-table detection
    had_table_verif = any(
        f.get("reason") == "NEEDS_IMAGE_REVIEW" and f.get("detail") == "TABLE_CELL_SOURCE_VERIFICATION"
        for f in (original_flags or [])
    )
    table_issues_found = []
    for idx, blk in enumerate(norm_page["blocks"]):
        if blk["type"] != "table":
            continue
        t_issues = validate_table_against_source(
            blk["text"], ocr_text=raw_ocr_text, page_blocks=norm_page["blocks"]
        )
        for ti in t_issues:
            table_issues_found.append({
                "page": page_id,
                "block_index": idx,
                "reason": ti["code"],
                "detail": ti["detail"],
            })

    if table_issues_found:
        remaining.extend(table_issues_found)
    elif had_table_verif:
        cleared_fp.append({
            "reason": "NEEDS_IMAGE_REVIEW::TABLE_VERIF",
            "clearance": "TABLE_STRUCTURALLY_AND_SOURCE_CONSISTENT",
        })

    # Check if OCR bounding boxes strongly indicate a table that Qwen failed to tag as a table
    if ocr_page and not has_tables:
        missed = detect_probable_ocr_table(ocr_page)
        if missed["probable_table"]:
            remaining.append({
                "page": page_id,
                "reason": "PROBABLE_MISSED_TABLE",
                "detail": f"rows={missed['tabular_rows']}, aligned_cols={missed['aligned_columns']}",
            })

    # Step 5: Artifact-aware, whitespace-normalized length ratio check
    had_len_flag = any(f.get("reason") == "LENGTH_RATIO_REVIEW" for f in (original_flags or []))
    len_info = None
    if raw_ocr_text:
        len_info = compute_length_ratio(
            raw_ocr_text, restored_text, removed_artifacts=removed_artifacts, has_tables=has_tables
        )
        if not len_info["within_bounds"]:
            remaining.append({
                "page": page_id,
                "reason": "LENGTH_RATIO_REVIEW",
                "ratio": len_info["ws_ratio"],
                "raw_ratio": len_info["raw_ratio"],
            })
        elif had_len_flag:
            cleared_fp.append({
                "reason": "LENGTH_RATIO_REVIEW",
                "clearance": f"WS_NORM_RATIO_OK:{len_info['ws_ratio']}",
            })

    # Step 6: Precision-improved numerical verification
    had_num_flag = any(f.get("reason") == "NUMBER_REVIEW" for f in (original_flags or []))
    num_info = None
    if raw_ocr_text:
        num_info = compare_numbers(
            raw_ocr_text,
            restored_text,
            page_id=page_id,
            removed_artifacts=removed_artifacts,
            has_tables=has_tables,
            has_formulas=has_formulas,
            verified_printed_page_nums=verified_2up_nums,
        )
        if not num_info["equivalent"]:
            remaining.append({
                "page": page_id,
                "reason": "NUMBER_REVIEW",
                "detail": num_info["reason"],
                "removed": num_info["removed"],
                "added": num_info["added"],
            })
        elif had_num_flag:
            cleared_fp.append({
                "reason": "NUMBER_REVIEW",
                "clearance": num_info["reason"],
            })

    # Step 7: Re-evaluate metadata, continuity, and model-emitted issues
    native_verified_any = False
    for flag in (original_flags or []):
        reason = flag.get("reason", "UNKNOWN")
        if reason in {
            "NUMBER_REVIEW",
            "LENGTH_RATIO_REVIEW",
            "READING_ORDER_REVIEW",
            "MARKDOWN_TABLE_REVIEW",
            "EMPTY_OUTPUT",
            "UNICODE_REPLACEMENT",
            "PRIVATE_USE_CHARACTER",
            "CONTROL_CHARACTER",
        }:
            # Already re-evaluated deterministically above
            continue

        if reason == "NEEDS_IMAGE_REVIEW" and flag.get("detail") == "TABLE_CELL_SOURCE_VERIFICATION":
            # Already re-evaluated via source-comparative table validator above
            continue

        if reason == "LAYOUT_ARTIFACT_VERIFICATION":
            cleared_fp.append({
                "reason": "LAYOUT_ARTIFACT_VERIFICATION",
                "clearance": "PREPROCESSOR_VERIFIED_ARTIFACT",
            })
            continue

        if reason == "CONTINUITY_MISMATCH":
            remaining.append({
                "page": page_id,
                "reason": "CONTINUITY_MISMATCH",
                "next_page": flag.get("next_page"),
            })
            continue

        # Model-emitted issue
        disp, kept_flag, clear_reason = _evaluate_model_issue(
            flag, norm_page, restored_text, native_pdf_text=native_pdf_text
        )
        if disp == "cleared" or disp == "metadata_only":
            cleared_fp.append({"reason": reason, "clearance": clear_reason})
            if clear_reason and "NATIVE_PDF" in clear_reason:
                native_verified_any = True
        elif kept_flag is not None:
            remaining.append(kept_flag)
            if clear_reason:
                cleared_fp.append({"reason": reason, "clearance": clear_reason})
            # If formula recovery needed, try locating targeted bounding box crop
            if kept_flag["reason"] == "NEEDS_FORMULA_RECOVERY" and ocr_page and kept_flag.get("original"):
                bbox = locate_region_bbox(ocr_page, kept_flag["original"])
                if bbox:
                    formula_crops.append({
                        "original": kept_flag["original"][:160],
                        "bbox": bbox,
                    })

    # Also locate targeted crops for deterministic formula syntax errors
    if ocr_page:
        for pf in post_block_flags:
            if "MATH" in pf["reason"] or "LATEX" in pf["reason"] or "FORMULA" in pf["reason"]:
                bidx = pf.get("block_index")
                if bidx is not None and 0 <= bidx < len(norm_page["blocks"]):
                    bbox = locate_region_bbox(ocr_page, norm_page["blocks"][bidx]["text"])
                    if bbox:
                        formula_crops.append({
                            "block_index": bidx,
                            "reason": pf["reason"],
                            "bbox": bbox,
                        })

    # Deduplicate remaining flags by (reason, detail/original)
    dedup_remaining = []
    seen_keys = set()
    for f in remaining:
        key = (f.get("reason"), f.get("block_index"), (f.get("original") or f.get("detail") or "")[:80])
        if key not in seen_keys:
            seen_keys.add(key)
            dedup_remaining.append(f)

    orig_set = set(original_reasons)
    metadata_only = bool(orig_set) and (orig_set <= METADATA_REASONS) and not dedup_remaining

    route = route_page_category(
        dedup_remaining,
        transformations=transformations,
        had_cleared_false_positives=bool(cleared_fp),
    )

    rem_reasons = {f["reason"] for f in dedup_remaining}
    structural_valid = not bool(
        rem_reasons & {
            "EMPTY_OUTPUT",
            "UNICODE_REPLACEMENT",
            "PRIVATE_USE_CHARACTER",
            "CONTROL_CHARACTER",
            "MARKDOWN_TABLE_REVIEW",
            "UNBALANCED_DISPLAY_MATH",
            "UNBALANCED_INLINE_MATH",
            "UNBALANCED_MATH_BRACES",
            "UNBALANCED_LATEX_ENVIRONMENT",
        }
    )

    is_source_verified = native_verified_any and route in {"CLEAN_CANDIDATE", "DETERMINISTIC_FIX"}
    canonical_status = canonical_status_for_route(route, source_verified=is_source_verified)

    # Exact Section 12 granular error categories (measured booleans per page)
    error_categories = {
        "unicode_error": bool(rem_reasons & {
            "UNICODE_REPLACEMENT", "REPLACEMENT_CHARACTER", "PRIVATE_USE_CHARACTER",
            "CONTROL_CHARACTER", "INVALID_CONTROL_CHARACTER", "FORMULA_UNICODE_CORRUPTION",
        }),
        "cyrillic_error": bool(rem_reasons & {
            "UZBEK_CYRILLIC_CORRUPTION", "CYRILLIC_CASE_CORRUPTION_REVIEW",
        }),
        "arabic_script_error": bool(rem_reasons & {
            "ARABIC_PRESENTATION_FORM_CORRUPTION", "ARABIC_DANGLING_DIACRITIC",
            "ARABIC_REPLACEMENT_CHAR", "ARABIC_OCR_GARBLE",
        }),
        "mixed_script_error": bool(rem_reasons & {
            "INTRA_WORD_MIXED_SCRIPT", "CONTEXTUAL_MIXED_SCRIPT_REVIEW",
        }),
        "rtl_ltr_issue": bool(rem_reasons & {
            "RTL_LTR_SCRIPT_COLLISION", "UNBALANCED_BIDI_CONTROL", "BIDI_OVERRIDE_CHARACTER",
        }),
        "table_error": bool(rem_reasons & {
            "MARKDOWN_TABLE_REVIEW", "NEEDS_TABLE_RECOVERY", "TABLE_MERGED_CELL_REVIEW",
            "TABLE_MISSING_CELLS_REVIEW", "TABLE_ROW_ALIGNMENT_REVIEW",
            "TABLE_LEADING_ZERO_LOST", "TABLE_UNIT_OR_SYMBOL_MISMATCH",
            "TABLE_CONTINUATION_HEADER_REVIEW", "TABLE_HEADER_SPLIT_ERROR",
            "TABLE_MISPLACED_CELL_COLUMN", "PROBABLE_MISSED_TABLE",
        }),
        "formula_error": bool(rem_reasons & {
            "NEEDS_FORMULA_RECOVERY", "UNBALANCED_DISPLAY_MATH", "UNBALANCED_INLINE_MATH",
            "UNBALANCED_MATH_BRACES", "UNBALANCED_LATEX_ENVIRONMENT", "UNBALANCED_LEFT_RIGHT",
            "INCOMPLETE_LATEX_FRAC", "INCOMPLETE_LATEX_COMMAND", "MISSING_SCRIPT_ARGUMENT",
            "REPEATED_FORMULA_FRAGMENT", "CORRUPTED_MATH_OPERATOR", "CORRUPTED_FORMULA_SYMBOLS",
            "INVALID_LATEX_ESCAPE", "FORMULA_UNICODE_CORRUPTION", "SYMBOL_FONT_PUA_MATH",
            "EMPTY_FORMULA_BLOCK", "EMPTY_MATH_EXPRESSION", "PROSE_INSIDE_MATH_DELIMITERS",
            "MISCLASSIFIED_FORMULA_BLOCK", "BROKEN_EQUATION_CHAIN", "UNDELIMITED_LATEX_IN_PROSE",
            "EQUATION_NUMBER_MISSING",
        }),
        "unit_error": bool(rem_reasons & {
            "MEASUREMENT_UNIT_CORRUPTION", "TEMPERATURE_DEGREE_CORRUPTION",
            "UNIT_CASE_INCONSISTENCY_REVIEW",
        }),
        "chemical_error": bool(rem_reasons & {
            "CHEMICAL_FORMULA_CORRUPTION", "CHEMICAL_FORMULA_SOURCE_CHECK",
            "FRAGMENTED_MOLECULAR_STRUCTURE", "MISCLASSIFIED_CHEMICAL_LABEL",
            "INVALID_SMILES_SYNTAX",
        }),
        "scientific_notation_error": bool(rem_reasons & {"SCIENTIFIC_NOTATION_CORRUPTION"}),
        "exercise_completeness_error": bool(rem_reasons & {
            "EXERCISE_CONTENT_INCOMPLETE", "CONTENT_COMPLETENESS_LOSS",
        }),
        "multi_column_error": bool(rem_reasons & {
            "READING_ORDER_REVIEW", "HORIZONTAL_COLUMN_MERGE_REVIEW",
        }),
        "poetry_error": bool(
            (not content_meta["is_dictionary"])
            and (not content_meta["has_tables"])
            and (content_meta["is_poetry"] or layout_v2["layout"] == "POETRY_MULTI_COLUMN")
            and (rem_reasons & {"READING_ORDER_REVIEW", "HORIZONTAL_COLUMN_MERGE_REVIEW"})
        ),
        "numerical_reference_error": bool(rem_reasons & {
            "NUMERICAL_REFERENCE_MISSING", "NUMERICAL_REFERENCE_CHANGED",
            "NUMERICAL_REFERENCE_REORDERED", "NUMERICAL_REFERENCE_GLUED",
            "NUMERICAL_REFERENCE_CORRUPTED",
        }),
    }

    grouped_payload = aggregate_page_flags(dedup_remaining)

    return {
        "page": page_id,
        "postprocessed_page": norm_page,
        "transformations": transformations,
        "original_reasons": original_reasons,
        "cleared_false_positives": cleared_fp,
        "remaining_flags": dedup_remaining,
        "grouped_recovery_payload": grouped_payload,
        "route": route,
        "canonical_status": canonical_status,
        "content_type": content_meta["content_type"],
        "scripts": content_meta["scripts"],
        "error_categories": error_categories,
        "structure_counts": struct_counts,
        "scientific_audit": sci_audit,
        "chemical_audit": chem_audit,
        "layout_v2": layout_v2["layout"],
        "length_info": len_info,
        "number_info": num_info,
        "formula_crop_bboxes": formula_crops,
        "metadata_only": metadata_only,
        "structural_valid": structural_valid,
        "source_verified": is_source_verified,
    }
