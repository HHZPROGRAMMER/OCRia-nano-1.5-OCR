import re

from uzbek_corpus.config import get_schema_validator
from uzbek_corpus.validators.table_validator import table_quality_flags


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
    Validates strict schema, exact page coverage, length ratio, Unicode/control chars,
    numerical consistency, Markdown table structure, cross-page continuity, and issues.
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
