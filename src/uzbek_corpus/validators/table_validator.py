import re
from collections import Counter

from uzbek_corpus.validators.text_normalizer import normalize_math_digits

_LEADING_ZERO_TOKEN_RE = re.compile(r"(?<![,.])\b0\d+\b")
_UNIT_SYMBOL_RE = re.compile(
    r"(?:%|°|Ø|ø|×|±|≤|≥|mm\b|cm\b|km\b|kg\b|mg\b|ml\b|сўм\b|so['ʻʼ]m\b|Hz\b|kW\b|MW\b|M\d+[×x]\d)"
)
_TABLE_CAPTION_RE = re.compile(
    r"(?:\d+(?:\.\d+)*\s*[-–—]?\s*(?:jadval|жадвал)|(?:jadval|жадвал|table)\s*№?\s*\d+)",
    re.IGNORECASE,
)


def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith(r"\|"):
        line = line[:-1]
    return re.split(r"(?<!\\)\|", line)


def validate_table(text):
    """Syntactic Markdown table validation."""
    errors = []

    rows = [
        line.strip()
        for line in text.splitlines()
        if line.strip().startswith("|")
    ]

    if len(rows) < 3:
        return ["INCOMPLETE_TABLE_STRUCTURE"]

    expected_columns = len(split_row(rows[0]))
    if expected_columns < 2:
        errors.append("INVALID_COLUMN_COUNT")

    for index, row in enumerate(rows, 1):
        actual_columns = len(split_row(row))
        if actual_columns != expected_columns:
            errors.append(
                f"ROW_{index}: expected={expected_columns}, actual={actual_columns}"
            )

    separator = split_row(rows[1])
    if not all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in separator):
        errors.append("INVALID_MARKDOWN_SEPARATOR")

    return errors


def extract_table_structure(table_text, caption=None):
    """
    Parse a Markdown table into an internal structured representation preserving
    explicit cell grid and inferred merged-cell spans (rowspan/colspan) for
    audit and downstream reconstruction without inventing missing values.
    """
    rows = [
        line.strip()
        for line in table_text.splitlines()
        if line.strip().startswith("|")
    ]
    if len(rows) < 3:
        return None

    headers = [c.strip() for c in split_row(rows[0])]
    ncols = len(headers)
    data_rows = []
    for raw_row in rows[2:]:
        cells = [c.strip() for c in split_row(raw_row)]
        if len(cells) < ncols:
            cells.extend([""] * (ncols - len(cells)))
        elif len(cells) > ncols:
            cells = cells[:ncols]
        data_rows.append(cells)

    # Detect potential vertical merged-cell groups (parent row has value in column j,
    # followed by consecutive sub-rows where column j is empty while another column has data)
    merged_candidates = []
    if len(data_rows) >= 2 and ncols >= 3:
        for col_idx in range(ncols):
            r = 0
            while r < len(data_rows):
                val = data_rows[r][col_idx]
                if not val:
                    r += 1
                    continue
                span = 1
                while r + span < len(data_rows) and not data_rows[r + span][col_idx]:
                    # Only count as continuation if row has content in other columns
                    if any(data_rows[r + span][c] for c in range(ncols) if c != col_idx):
                        span += 1
                    else:
                        break
                if span >= 3:
                    merged_candidates.append({
                        "row": r + 1,
                        "column": col_idx + 1,
                        "text": val,
                        "rowspan": span,
                        "colspan": 1,
                    })
                r += span

    # Detect table numbering/caption if embedded above or provided
    numbering = None
    if caption:
        m = _TABLE_CAPTION_RE.search(caption)
        if m:
            numbering = m.group(0)

    return {
        "headers": headers,
        "column_count": ncols,
        "row_count": len(data_rows),
        "rows": data_rows,
        "merged_cells": merged_candidates,
        "caption": caption,
        "numbering": numbering,
    }


def render_structured_table_markdown(table_struct, propagate_merged=False):
    """
    Render an internal structured table back to consistent Markdown.
    By default preserves empty cells faithfully (never invents values);
    when propagate_merged=True and merged_cells are source-verified,
    annotates parent scope explicitly without corrupting numeric cells.
    """
    headers = table_struct["headers"]
    rows = [list(r) for r in table_struct["rows"]]
    if propagate_merged:
        for mc in table_struct.get("merged_cells", []):
            r0 = mc["row"] - 1
            c0 = mc["column"] - 1
            for dr in range(1, mc.get("rowspan", 1)):
                if r0 + dr < len(rows) and c0 < len(rows[r0 + dr]) and not rows[r0 + dr][c0]:
                    rows[r0 + dr][c0] = mc["text"]

    def _esc(val):
        return str(val).replace("|", r"\|").replace("\n", " ").strip()

    out = [
        "| " + " | ".join(_esc(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(_esc(c) for c in row) + " |")
    return "\n".join(out)


def validate_table_against_source(table_text, ocr_text="", page_blocks=None):
    """
    Source-comparative table verification going far beyond Markdown syntax.
    Checks:
      1. Markdown syntax & column consistency.
      2. Sparse / vertically merged-cell structure risk (e.g. operation tables like ziyonet_107812 p.13).
      3. Preservation of leading-zero codes (005, 010) and technical units/symbols (Ø, °, ×, mm, %).
      4. Missing numeric values or unexpected cell omissions compared with OCR source.
      5. Cross-page table continuation cues.
    Returns list of structured issue dicts {code, severity, detail}.
    """
    issues = []
    syntax_errors = validate_table(table_text)
    if syntax_errors:
        issues.append({
            "code": "MARKDOWN_TABLE_REVIEW",
            "severity": "vision",
            "detail": "; ".join(syntax_errors[:4]),
        })
        return issues

    struct = extract_table_structure(table_text)
    if not struct:
        issues.append({
            "code": "MARKDOWN_TABLE_REVIEW",
            "severity": "vision",
            "detail": "UNPARSEABLE_TABLE",
        })
        return issues

    rows = struct["rows"]
    ncols = struct["column_count"]
    total_cells = max(len(rows) * ncols, 1)
    empty_cells = sum(1 for r in rows for c in r if not c)
    empty_ratio = empty_cells / total_cells

    # 1. Detect vertically merged-cell / sparse multi-column structure ambiguity
    #    (e.g. ziyonet_107812 p.13 where 40%+ cells are empty and grouped under parent rows)
    if struct["merged_cells"] and empty_ratio >= 0.30:
        issues.append({
            "code": "TABLE_MERGED_CELL_REVIEW",
            "severity": "vision",
            "detail": f"merged_candidates={len(struct['merged_cells'])}, empty_ratio={empty_ratio:.2f}",
        })
    elif empty_ratio >= 0.45 and len(rows) >= 4:
        issues.append({
            "code": "TABLE_MISSING_CELLS_REVIEW",
            "severity": "vision",
            "detail": f"high_empty_cell_ratio={empty_ratio:.2f}",
        })

    # 2. Detect shifted / misaligned single-column rows (e.g. machine name split across rows)
    single_filled_rows = sum(
        1 for r in rows if sum(1 for c in r if c) == 1
    )
    if len(rows) >= 4 and single_filled_rows >= max(2, len(rows) // 3):
        issues.append({
            "code": "TABLE_ROW_ALIGNMENT_REVIEW",
            "severity": "vision",
            "detail": f"single_cell_rows={single_filled_rows}/{len(rows)}",
        })

    # 2b. Detect merged header tokens (e.g. Case A p.280: `Topshiriqni Izoh` merged into one header cell)
    hdr_joined = " | ".join(struct["headers"])
    if any(len(h) >= 45 and re.search(r"\b(?:Izoh|Eslatma|Baho|Natija)\b", h) for h in struct["headers"]):
        issues.append({
            "code": "TABLE_HEADER_SPLIT_ERROR",
            "severity": "vision",
            "detail": f"merged_header={hdr_joined[:100]}",
        })
    # Detect misplaced instruction prose inside an empty-intended 'Izoh' / 'Eslatma' notes column
    for c_idx, h in enumerate(struct["headers"]):
        if re.fullmatch(r"(?:Izoh|Eslatma|Примечание|Notes?)\.?", h.strip(), re.IGNORECASE):
            notes_vals = [r[c_idx] for r in rows if c_idx < len(r) and r[c_idx].strip()]
            if notes_vals and any(len(v) >= 28 for v in notes_vals):
                # Check if previous column (ko'rsatma / instruction) is mostly empty while notes has prose!
                if c_idx > 0:
                    prev_filled = sum(1 for r in rows if r[c_idx - 1].strip())
                    if prev_filled == 0:
                        issues.append({
                            "code": "TABLE_MISPLACED_CELL_COLUMN",
                            "severity": "vision",
                            "detail": f"col={h} has prose while col={struct['headers'][c_idx - 1]} is empty",
                        })

    # 3. Source comparison against OCR text (when provided)
    if ocr_text:
        full_restored = (
            "\n\n".join(b["text"] for b in page_blocks)
            if page_blocks
            else table_text
        )
        ocr_norm = normalize_math_digits(ocr_text)
        res_norm = normalize_math_digits(full_restored)

        # Check leading-zero technical identifiers (005, 010)
        ocr_lz = Counter(_LEADING_ZERO_TOKEN_RE.findall(ocr_norm))
        res_lz = Counter(_LEADING_ZERO_TOKEN_RE.findall(res_norm))
        lost_lz = ocr_lz - res_lz
        if lost_lz:
            issues.append({
                "code": "TABLE_LEADING_ZERO_LOST",
                "severity": "vision",
                "detail": f"lost={dict(lost_lz)}",
            })

        # Check technical symbols/units preserved
        ocr_units = Counter(_UNIT_SYMBOL_RE.findall(ocr_text))
        res_units = Counter(_UNIT_SYMBOL_RE.findall(full_restored))
        lost_units = {
            u: cnt for u, cnt in (ocr_units - res_units).items()
            if cnt >= 2 or u in {"Ø", "ø", "°", "±", "%"}
        }
        if lost_units:
            issues.append({
                "code": "TABLE_UNIT_OR_SYMBOL_MISMATCH",
                "severity": "source_verification",
                "detail": f"lost_units={lost_units}",
            })

        # Check if header row looks like data (possible cross-page continuation without header)
        first_hdr = struct["headers"]
        if all(re.fullmatch(r"[\d,.\s%-]+", h) for h in first_hdr if h) and any(first_hdr):
            issues.append({
                "code": "TABLE_CONTINUATION_HEADER_REVIEW",
                "severity": "source_verification",
                "detail": "numeric_only_header_row",
            })

    return issues


def table_quality_flags(corrected, include_unconditional_source_flag=True):
    """
    Backwards-compatible table flag generator used by quality_gate.validate_output.
    When include_unconditional_source_flag=False (used by the improved page-level
    quality gate), only genuine structural/merged-cell/source discrepancies emit flags.
    """
    flags = []

    for page in corrected.get("pages", []):
        for index, block in enumerate(page.get("blocks", [])):
            if block["type"] != "table":
                continue

            errors = validate_table(block["text"])
            if errors:
                flags.append({
                    "page": page["page"],
                    "reason": "MARKDOWN_TABLE_REVIEW",
                    "block_index": index,
                    "errors": errors,
                })

            if include_unconditional_source_flag:
                flags.append({
                    "page": page["page"],
                    "reason": "NEEDS_IMAGE_REVIEW",
                    "block_index": index,
                    "detail": "TABLE_CELL_SOURCE_VERIFICATION",
                })

    return flags
