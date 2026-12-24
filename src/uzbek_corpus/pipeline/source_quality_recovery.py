"""Unified Source-Aware Table, Formula, and Unicode Recovery Engine (ZehnMind V4.1 ONLY).

Follows the least-expensive-reliable escalation ladder:
  1. Deterministic Python cleanup (18-class block classification, Uzbek apostrophe
     U+02BB/U+02BC, hyphenated linebreak repair, safe inline Symbol-font PUA decoding).
  2. Native PDF geometry reconstruction (`pymupdf.find_tables()` + span y-alignment ->
     structured internal table JSON with rowspan/colspan -> verified Markdown).
  3. Targeted 300-DPI Vision Recovery strictly through `GuardedSession` locked to
     `zehnmind-26b-v41` (grouped 1 request per page, bounded retries, zero Qwen/V4,
     full post-recovery LaTeX AST + Table + Unicode + Block-Role verification).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from uzbek_corpus.config import (
    ALLOWED_MODEL,
    QUALITY_CANDIDATES_DIR,
    get_schema_validator,
    load_api_config,
    load_schema,
)
from uzbek_corpus.model_guard import validate_model, validate_outgoing_payload
from uzbek_corpus.pipeline.adaptive_thinking import (
    adjudicate_ambiguous_section_boundary,
    adjudicate_complex_page,
    classify_processing_level,
    is_section_boundary_ambiguous,
)
from uzbek_corpus.pipeline.chemical_ocsr_bridge import (
    get_ocsr_environment_info,
    run_molscribe_ocsr_on_crops,
    validate_smiles_batch_rdkit,
)
from uzbek_corpus.qwen_client import _append_inference_audit, get_session, has_true_degeneration_loop
from uzbek_corpus.storage import atomic_json
from uzbek_corpus.validators.block_classifier import classify_page_blocks
from uzbek_corpus.validators.chemical_validator import evaluate_chemical_integrity
from uzbek_corpus.validators.engineering_validator import (
    evaluate_engineering_integrity,
    extract_parameter_assignments,
    verify_repeated_engineering_title_block,
)
from uzbek_corpus.validators.layout_analyzer import (
    detect_mixed_layout_and_borderless_regions,
)
from uzbek_corpus.validators.scientific_validator import (
    _extract_scientific_snippets,
    evaluate_scientific_integrity,
)
from uzbek_corpus.validators.table_validator import (
    render_structured_table_markdown,
    validate_table,
    validate_table_against_source,
)
from uzbek_corpus.validators.text_normalizer import (
    decode_symbol_font_pua_simple,
    detect_corruption,
    inspect_unicode_encoding,
    normalize_text,
    validate_latex_formulas,
)

VISION_RECOVERY_DPI = 300
MAX_VISION_ATTEMPTS = 2
SOURCE_RECOVERY_DIR = QUALITY_CANDIDATES_DIR / "source_verified_v2"

SOURCE_VISION_SYSTEM_PROMPT = """You are a senior Uzbek scientific, technical, and educational document OCR restoration engine.

You are inspecting a 300-DPI image of an original PDF page alongside an optional partial OCR draft.
The ORIGINAL IMAGE IS AUTHORITATIVE whenever OCR or PDF font encoding is corrupted.

MANDATORY RULES:
1. MATHEMATICAL FORMULAS:
   - Restore EVERY formula verbatim in valid LaTeX: inline `$...$` and display `$$...$$`.
   - Every `\\frac{numerator}{denominator}` MUST have BOTH braced numerator and braced denominator.
   - Balance ALL `{ }`, `\\left( ... \\right)`, `$`, and `$$`. NEVER close `$$` with a single `$`.
   - NEVER put Uzbek prose explanations inside `$$...$$` or `\\text{...}`; close `$$` right after the formula and put prose in a separate `paragraph` block.
   - Wrap ALL inline LaTeX commands (e.g. `$\\alpha = 90^\\circ$`, `$\\tau = 0$`) inside `$...$`.
   - NEVER output raw Private-Use-Area symbols (U+F0xx) or literal `;n` / `.n` artifacts.
   - NEVER repeat fractions or expressions unless visually repeated in the image.
   - NEVER solve, simplify, or guess missing math; transcribe strictly what is visible.
2. TABLES:
   - Restore EVERY table on the page (if a page has 2 tables, emit BOTH tables completely as separate `table` blocks).
   - Use clean, syntactically valid Markdown with `---` separators (at least 3 dashes per column), preserving exact columns, headers, row numbering (`1.`, `2.`, ...), empty cells, and cell-to-column assignment.
   - Never shift instructions into an empty `Izoh` column; preserve genuinely empty cells as empty.
3. BLOCK CLASSIFICATION:
   - Figure captions (`11.6-rasm`, `11.8-rasm. ...`) and table captions (`3-jadval`) MUST have `type: "caption"`, NEVER `"heading"`.
   - Genuine numbered section titles (`4.1. Erkin yoki gravitatsion suv`) and appendix headers (`4-ILOVA`) have `type: "heading"`.
   - Preserve exact paragraphs, formulas, tables, lists, poetry, and footnotes.
4. UZBEK LANGUAGE & UNICODE:
   - Use UTF-8 NFC. Normalize Uzbek Latin `Oʻ`/`Gʻ` to U+02BB (`ʻ`) and tutuq sign to U+02BC (`ʼ`).
   - Preserve Uzbek Cyrillic (`Ў, Қ, Ғ, Ҳ`) and all legitimate Russian/Arabic/English text verbatim.
5. Return strict JSON matching the provided schema for the single requested page."""


def _clean_cell_text(txt: str) -> str:
    if not txt:
        return ""
    s = unicodedata.normalize("NFC", txt)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\s*\n\s*", " ", s).strip()
    s = normalize_text(s, block_type="table")
    return s


def extract_native_pdf_tables_structured(pdf_path: str | Path, page_1based: int) -> list[dict[str, Any]]:
    """Extract structured tables directly from native PDF vector gridlines via PyMuPDF.

    Handles both normal multi-row tables (e.g. `3-jadval` on p.280) AND tall
    vertically-merged educational task tables (e.g. p.279/280 where rows 1..4 are
    stacked vertically inside bordered columns without inner horizontal borders).
    Returns list of structured table dicts containing `row_count`, `column_count`,
    `headers`, `rows`, `cells`, `bbox`, and `markdown`.
    """
    if not pdf_path or not Path(pdf_path).is_file():
        return []

    doc = pymupdf.open(str(pdf_path))
    results: list[dict[str, Any]] = []
    try:
        page = doc.load_page(page_1based - 1)
        tabs = page.find_tables(use_layout=False)
        if not tabs or not tabs.tables:
            return []

        page_dict = page.get_text("dict")
        # Collect all text lines with their bounding boxes for y-coordinate sub-row alignment
        all_lines: list[tuple[float, float, float, float, str]] = []
        for b in page_dict.get("blocks", []):
            if b.get("type") != 0:
                continue
            for ln in b.get("lines", []):
                x0, y0, x1, y1 = ln["bbox"]
                ltxt = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
                if ltxt:
                    all_lines.append((x0, y0, x1, y1, ltxt))

        for t_idx, tab in enumerate(tabs.tables):
            raw_rows = tab.extract() or []
            if len(raw_rows) < 2:
                continue
            ncols = max(len(r) for r in raw_rows)
            if ncols < 2:
                continue

            # Detect 2-level hierarchical merged table header (Row 0 has horizontal `None` colspan
            # spans like `Kattalik chegarasi` / `Dinamik kursatkichlar`, Row 1 has sub-headers like
            # `A\nurta`, `A\nmax`, `K\n1`, `T\n1`, and Row 1 `None` means Row 0 has rowspan=2).
            header_hierarchy = None
            has_colspan_row0 = len(raw_rows) >= 3 and any(c is None for c in raw_rows[0])
            row1_nonempty = [(_clean_cell_text(c or "")) for c in raw_rows[1]] if len(raw_rows) >= 2 else []
            row1_numeric = sum(1 for v in row1_nonempty if v and re.fullmatch(r"-?\d+(?:[.,]\d+)?", v))
            is_multilevel_header = (
                has_colspan_row0
                and len(raw_rows) >= 3
                and sum(1 for v in row1_nonempty if v) >= 2
                and row1_numeric <= max(1, sum(1 for v in row1_nonempty if v) // 3)
            )

            def _format_sub_header_latex(raw_cell: str) -> str:
                """Format PDF stacked variable+subscript header cells (`A\\nurta`, `K\\n1`, `T\\n3`) into LaTeX."""
                if not raw_cell:
                    return ""
                parts = [p.strip() for p in raw_cell.splitlines() if p.strip()]
                if len(parts) == 2 and re.fullmatch(r"[A-Za-z]", parts[0]) and re.fullmatch(r"[A-Za-z0-9]{1,5}", parts[1]):
                    sub = parts[1]
                    if len(sub) == 1:
                        return f"${parts[0]}_{sub}$"
                    return f"${parts[0]}_{{\\text{{{sub}}}}}$"
                return _clean_cell_text(raw_cell)

            if is_multilevel_header:
                r0 = list(raw_rows[0]) + [None] * (ncols - len(raw_rows[0]))
                r1 = list(raw_rows[1]) + [None] * (ncols - len(raw_rows[1]))
                top_groups = []
                parent_for_col: list[str] = [""] * ncols
                ci = 0
                while ci < ncols:
                    lbl = _clean_cell_text(r0[ci] or "")
                    span = 1
                    while ci + span < ncols and r0[ci + span] is None:
                        span += 1
                    rspan = 2 if (span == 1 and (r1[ci] is None or not (r1[ci] or "").strip())) else 1
                    top_groups.append({
                        "label": lbl,
                        "start_col": ci,
                        "colspan": span,
                        "rowspan": rspan,
                    })
                    for k in range(ci, ci + span):
                        parent_for_col[k] = lbl
                    ci += span

                leaf_headers = [_format_sub_header_latex(r1[k] or "") for k in range(ncols)]
                headers = []
                for k in range(ncols):
                    p_lbl = parent_for_col[k]
                    l_lbl = leaf_headers[k]
                    if p_lbl and l_lbl:
                        headers.append(f"{p_lbl}: {l_lbl}")
                    elif p_lbl:
                        headers.append(p_lbl)
                    else:
                        headers.append(l_lbl)
                header_hierarchy = {
                    "level_count": 2,
                    "top_groups": top_groups,
                    "leaf_headers": leaf_headers,
                }
                body_raw = raw_rows[2:]
            else:
                # Single-level header row
                headers = [_clean_cell_text(c or "") for c in raw_rows[0]]
                while len(headers) < ncols:
                    headers.append("")
                body_raw = raw_rows[1:]
            col_bboxes = None
            if len(body_raw) == 1 and ncols >= 3:
                first_col_txt = body_raw[0][0] or ""
                row_nums = re.findall(r"(?:^|\n)\s*(\d+\.?)\s*(?=\n|$)", first_col_txt)
                if len(row_nums) >= 2 and tab.rows and len(tab.rows) >= 2:
                    col_bboxes = tab.rows[1].cells

            structured_rows: list[list[str]] = []
            cells_meta: list[dict[str, Any]] = []

            if col_bboxes and len(col_bboxes) == ncols:
                # Reconstruct exact numbered sub-rows by y-coordinate bands using col 0 anchors!
                c0_box = col_bboxes[0]
                anchors: list[tuple[float, str]] = []
                if c0_box:
                    for x0, y0, x1, y1, ltxt in all_lines:
                        cx = (x0 + x1) / 2.0
                        cy = (y0 + y1) / 2.0
                        if c0_box[0] - 4 <= cx <= c0_box[2] + 4 and c0_box[1] - 4 <= cy <= c0_box[3] + 4:
                            if re.fullmatch(r"\d+\.?", ltxt.strip()):
                                anchors.append((y0, ltxt.strip()))
                anchors.sort(key=lambda a: a[0])

                if len(anchors) >= 2:
                    # Build vertical y-bands for each numbered item (using midpoints between anchor y's,
                    # slightly biased downward where images sit above task text)
                    bands: list[tuple[float, float, str]] = []
                    top_y = c0_box[1] - 2.0
                    bot_y = c0_box[3] + 2.0
                    # Check lines in column 1 (task column) to align task paragraphs cleanly with 1..N
                    c1_box = col_bboxes[1]
                    c1_paras: list[tuple[float, float, str]] = []
                    if c1_box:
                        c1_lines = sorted(
                            [
                                (y0, y1, ltxt)
                                for x0, y0, x1, y1, ltxt in all_lines
                                if c1_box[0] - 4 <= (x0 + x1) / 2.0 <= c1_box[2] + 4
                                and c1_box[1] - 4 <= (y0 + y1) / 2.0 <= c1_box[3] + 4
                                and ltxt.strip() not in {".", ""}
                            ],
                            key=lambda z: z[0],
                        )
                        # Group consecutive lines within 18pt into paragraphs
                        for y0, y1, ltxt in c1_lines:
                            if c1_paras and (y0 - c1_paras[-1][1]) <= 18.0:
                                py0, _py1, ptxt = c1_paras[-1]
                                c1_paras[-1] = (py0, y1, ptxt + " " + ltxt)
                            else:
                                c1_paras.append((y0, y1, ltxt))

                    # Collect grouped instruction blocks in column 2+
                    other_col_blocks: dict[int, list[tuple[float, float, str]]] = {}
                    for ci in range(2, ncols):
                        cbox = col_bboxes[ci]
                        if not cbox:
                            other_col_blocks[ci] = []
                            continue
                        clines = sorted(
                            [
                                (y0, y1, ltxt)
                                for x0, y0, x1, y1, ltxt in all_lines
                                if cbox[0] - 4 <= (x0 + x1) / 2.0 <= cbox[2] + 4
                                and cbox[1] - 4 <= (y0 + y1) / 2.0 <= cbox[3] + 4
                            ],
                            key=lambda z: z[0],
                        )
                        blocks_ci: list[tuple[float, float, str]] = []
                        for y0, y1, ltxt in clines:
                            if blocks_ci and (y0 - blocks_ci[-1][1]) <= 22.0:
                                py0, _py1, ptxt = blocks_ci[-1]
                                blocks_ci[-1] = (py0, y1, ptxt + " " + ltxt)
                            else:
                                blocks_ci.append((y0, y1, ltxt))
                        other_col_blocks[ci] = blocks_ci

                    # Map each task paragraph in col 1 to its numbered row (1..N) in exact top-to-bottom order
                    n_items = len(anchors)
                    for idx in range(n_items):
                        row_vals = [anchors[idx][1]]
                        if len(c1_paras) == n_items:
                            row_vals.append(_clean_cell_text(c1_paras[idx][2]))
                        else:
                            # Fallback to vertical band match
                            y_lo = top_y if idx == 0 else (anchors[idx - 1][0] + anchors[idx][0]) / 2.0
                            y_hi = bot_y if idx == n_items - 1 else (anchors[idx][0] + anchors[idx + 1][0]) / 2.0
                            matched_c1 = [p[2] for p in c1_paras if y_lo <= (p[0] + p[1]) / 2.0 <= y_hi]
                            row_vals.append(_clean_cell_text(" ".join(matched_c1)))

                        # Assign instruction blocks in cols 2..N to closest row anchor without inventing notes!
                        for ci in range(2, ncols):
                            blocks_ci = other_col_blocks.get(ci, [])
                            assigned = []
                            for by0, by1, btxt in blocks_ci:
                                bmid = (by0 + by1) / 2.0
                                closest_i = min(range(n_items), key=lambda k: abs(anchors[k][0] - bmid))
                                if closest_i == idx:
                                    assigned.append(btxt)
                            row_vals.append(_clean_cell_text(" ".join(assigned)))

                        structured_rows.append(row_vals)
                else:
                    for r in body_raw:
                        structured_rows.append([_clean_cell_text(c or "") for c in r] + [""] * (ncols - len(r)))
            else:
                for r in body_raw:
                    clean_r = [_clean_cell_text(c or "") for c in r]
                    while len(clean_r) < ncols:
                        clean_r.append("")
                    if any(clean_r):
                        structured_rows.append(clean_r)

            if not structured_rows:
                continue

            # Build structured cells list (header = row 0, data = rows 1..N)
            for c_i, h in enumerate(headers):
                cells_meta.append({"row": 0, "column": c_i, "text": h, "rowspan": 1, "colspan": 1})
            for r_i, rvals in enumerate(structured_rows, start=1):
                for c_i, val in enumerate(rvals):
                    cells_meta.append({"row": r_i, "column": c_i, "text": val, "rowspan": 1, "colspan": 1})

            t_struct = {
                "table_index": t_idx,
                "row_count": len(structured_rows) + 1,
                "column_count": ncols,
                "headers": headers,
                "rows": structured_rows,
                "cells": cells_meta,
                "bbox": [round(float(v), 2) for v in tab.bbox],
            }
            if header_hierarchy is not None:
                t_struct["header_hierarchy"] = header_hierarchy
            md = render_structured_table_markdown(t_struct, propagate_merged=False)
            t_struct["markdown"] = md
            t_struct["syntax_errors"] = validate_table(md)
            results.append(t_struct)
    finally:
        doc.close()

    return results


def _cluster_coords(vals: list[float], tol: float = 3.5) -> list[float]:
    if not vals:
        return []
    sv = sorted(vals)
    clusters = [[sv[0]]]
    for v in sv[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [round(sum(c) / len(c), 2) for c in clusters]


def detect_vector_table_regions(pdf_path: str | Path, page_1based: int) -> list[dict[str, Any]]:
    """Detect ALL bordered table regions on a native PDF page — including Word-exported PDFs
    whose gridlines are thin filled rectangles (`w > 20, h <= 4` and `h > 15, w <= 4`) that
    `pymupdf.find_tables()` misses (e.g. `ziyonet_147514.pdf` p.279 and both tables on p.280!).

    When a detected region forms a complete bordered cell grid (`>=3` h-lines and `>=3` v-lines),
    reconstructs every cell deterministically at 0 API cost.
    """
    if not pdf_path or not Path(pdf_path).is_file():
        return []

    doc = pymupdf.open(str(pdf_path))
    regions_out: list[dict[str, Any]] = []
    try:
        page = doc.load_page(page_1based - 1)
        drawings = page.get_drawings() or []
        h_rects = []
        v_rects = []
        for d in drawings:
            r = d.get("rect")
            if not r:
                continue
            w, h = float(r.width), float(r.height)
            if w > 20.0 and h <= 4.5:
                h_rects.append(r)
            elif h > 15.0 and w <= 4.5:
                v_rects.append(r)

        if len(h_rects) < 2 or len(v_rects) < 2:
            return []

        # Cluster all border segments vertically (gap > 10pt starts a new distinct table region
        # so closely stacked tables separated by a centered heading like ziyonet_103861 p.48 stay separate!)
        all_segs = sorted(h_rects + v_rects, key=lambda r: (r.y0, r.x0))
        clusters: list[dict[str, Any]] = []
        for r in all_segs:
            if not clusters or r.y0 > clusters[-1]["y1"] + 10.0:
                clusters.append({
                    "x0": float(r.x0), "y0": float(r.y0),
                    "x1": float(r.x1), "y1": float(r.y1),
                    "h_segs": [], "v_segs": [],
                })
            else:
                c = clusters[-1]
                c["x0"] = min(c["x0"], float(r.x0))
                c["y0"] = min(c["y0"], float(r.y0))
                c["x1"] = max(c["x1"], float(r.x1))
                c["y1"] = max(c["y1"], float(r.y1))
            if float(r.width) > 20.0 and float(r.height) <= 4.5:
                clusters[-1]["h_segs"].append(r)
            else:
                clusters[-1]["v_segs"].append(r)

        for idx, c in enumerate(clusters):
            if len(c["h_segs"]) < 2 or len(c["v_segs"]) < 2:
                continue
            if (c["x1"] - c["x0"]) < 80.0 or (c["y1"] - c["y0"]) < 25.0:
                continue

            row_ys = _cluster_coords([(r.y0 + r.y1) / 2.0 for r in c["h_segs"]], tol=4.0)
            col_xs = _cluster_coords([(r.x0 + r.x1) / 2.0 for r in c["v_segs"]], tol=4.0)

            # Check for immediate table caption just above this table region (e.g. "3-jadval")
            cap_clip = pymupdf.Rect(c["x0"] - 10, max(0.0, c["y0"] - 28.0), c["x1"] + 10, c["y0"] + 1.0)
            above_txt = _clean_cell_text(page.get_text("text", clip=cap_clip) or "")
            caption_txt = above_txt if re.search(r"\b(?:jadval|жадвал|table|таблица|topshiriqlar)\b", above_txt, re.I) else ""

            reg_info: dict[str, Any] = {
                "table_index": idx,
                "bbox": [round(c["x0"], 2), round(c["y0"], 2), round(c["x1"], 2), round(c["y1"], 2)],
                "row_ys": row_ys,
                "col_xs": col_xs,
                "caption": caption_txt,
                "reconstructed_table": None,
            }

            # Complete bordered cell grid (at least header + 2 data rows, >= 2 columns)
            if len(row_ys) >= 3 and len(col_xs) >= 3:
                grid_rows = []
                for ri in range(len(row_ys) - 1):
                    y_top, y_bot = row_ys[ri], row_ys[ri + 1]
                    if (y_bot - y_top) < 6.0:
                        continue
                    rvals = []
                    for ci in range(len(col_xs) - 1):
                        x_l, x_r = col_xs[ci], col_xs[ci + 1]
                        cell_rect = pymupdf.Rect(x_l + 1.0, y_top + 0.5, x_r - 1.0, y_bot - 0.5)
                        rvals.append(_clean_cell_text(page.get_text("text", clip=cell_rect) or ""))
                    if any(rvals):
                        grid_rows.append(rvals)

                # Guard against tall vertically-merged single-body-row tables (where body row height > 120pt)
                max_body_h = max((row_ys[i + 1] - row_ys[i]) for i in range(1, len(row_ys) - 1)) if len(row_ys) >= 3 else 999.0
                if len(grid_rows) >= 2 and max_body_h <= 120.0:
                    ncols = len(grid_rows[0])
                    # Detect headerless parallel Q&A / outcome tables (e.g. ziyonet_103861 p.48 Top Table:
                    # all rows are long parallel sentences with bold lead-ins like `Bilim:` / `Qaysi savollar beriladi:`).
                    # Preserve ALL rows symmetrically without distorting Row 0 into a fake column header or inventing text!
                    r0_long_prose = all(len(c) >= 55 and ":" in c for c in grid_rows[0] if c)
                    is_headerless_qa = (ncols == 2 and len(grid_rows) >= 2 and r0_long_prose)
                    if is_headerless_qa:
                        headers = ["", ""]
                        data_rows = grid_rows
                    else:
                        headers = grid_rows[0]
                        data_rows = grid_rows[1:]
                    cells_meta = []
                    for ci, h in enumerate(headers):
                        cells_meta.append({"row": 0, "column": ci, "text": h, "rowspan": 1, "colspan": 1})
                    for ri, rv in enumerate(data_rows, start=1):
                        for ci, val in enumerate(rv):
                            cells_meta.append({"row": ri, "column": ci, "text": val, "rowspan": 1, "colspan": 1})
                    t_struct = {
                        "table_index": idx,
                        "row_count": len(data_rows) + (0 if is_headerless_qa else 1),
                        "column_count": ncols,
                        "headers": headers,
                        "rows": data_rows,
                        "cells": cells_meta,
                        "bbox": reg_info["bbox"],
                        "caption": caption_txt,
                        "is_headerless_parallel_qa": is_headerless_qa,
                    }
                    md = render_structured_table_markdown(t_struct, propagate_merged=False)
                    t_struct["markdown"] = md
                    t_struct["syntax_errors"] = validate_table(md)
                    if not t_struct["syntax_errors"]:
                        reg_info["reconstructed_table"] = t_struct

            regions_out.append(reg_info)
    finally:
        doc.close()

    return regions_out


def compute_horizontal_strip_cuts(pdf_path: str | Path, page_1based: int, num_strips: int = 2) -> list[tuple[float, float]]:
    """Compute clean zero-ink horizontal strip intervals `(y_start_pt, y_end_pt)` so dense
    mathematical pages (e.g. `ziyonet_109021.pdf` p.77-78) are split without EVER slicing
    through a formula, fraction bar, text line, or figure."""
    doc = pymupdf.open(str(pdf_path))
    try:
        page = doc.load_page(page_1based - 1)
        page_h = float(page.rect.height)
        occupied: list[tuple[float, float]] = []
        for b in page.get_text("blocks") or []:
            if b[6] in (0, 1):
                occupied.append((max(0.0, float(b[1]) - 1.5), min(page_h, float(b[3]) + 1.5)))
        for d in page.get_drawings() or []:
            r = d.get("rect")
            if r and r.height > 1.0 and r.width > 1.0:
                occupied.append((max(0.0, float(r.y0) - 1.5), min(page_h, float(r.y1) + 1.5)))
        if not occupied:
            # Scanned PDF fallback: split evenly with slight overlap margin
            step = page_h / num_strips
            return [(round(i * step, 2), round((i + 1) * step, 2)) for i in range(num_strips)]

        # Merge overlapping occupied vertical intervals
        occupied.sort()
        merged: list[list[float]] = [[occupied[0][0], occupied[0][1]]]
        for y0, y1 in occupied[1:]:
            if y0 <= merged[-1][1] + 2.0:
                merged[-1][1] = max(merged[-1][1], y1)
            else:
                merged.append([y0, y1])

        # Collect candidate whitespace gaps between occupied bands
        gaps: list[tuple[float, float, float]] = []
        for a, b in zip(merged, merged[1:]):
            gap_size = b[0] - a[1]
            if gap_size >= 4.0:
                gaps.append(((a[1] + b[0]) / 2.0, gap_size, a[1]))

        cuts = [0.0]
        for k in range(1, num_strips):
            target_y = page_h * (k / num_strips)
            # Pick cleanest gap within +/- 22% of target_y (preferring wide gaps close to target)
            cands = [g for g in gaps if abs(g[0] - target_y) <= page_h * 0.22 and g[0] > cuts[-1] + 60.0]
            if cands:
                best = min(cands, key=lambda g: abs(g[0] - target_y) - min(g[1], 24.0) * 1.5)
                cuts.append(round(best[0], 2))
            else:
                cuts.append(round(target_y, 2))
        cuts.append(round(page_h, 2))
        return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
    finally:
        doc.close()


def _render_pdf_clip_b64(
    pdf_path: str | Path,
    page_1based: int,
    clip_rect: tuple[float, float, float, float] | None = None,
    dpi: int = VISION_RECOVERY_DPI,
    max_side: int = 2400,
) -> tuple[str, list[int]]:
    doc = pymupdf.open(str(pdf_path))
    try:
        page = doc.load_page(page_1based - 1)
        rect = pymupdf.Rect(*clip_rect) if clip_rect is not None else None
        pix = page.get_pixmap(dpi=dpi, clip=rect, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    finally:
        doc.close()
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii"), [img.width, img.height]


def _render_pdf_page_b64(pdf_path: str | Path, page_1based: int, dpi: int = VISION_RECOVERY_DPI, max_side: int = 2400) -> tuple[str, list[int]]:
    return _render_pdf_clip_b64(pdf_path, page_1based, clip_rect=None, dpi=dpi, max_side=max_side)


def resolve_matching_pdf_page(pdf_path: str | Path, ocr_page_id: int, probe_text: str) -> int:
    """Resolve the true 1-based physical PDF page matching `probe_text` (handles +-1 cover-page
    offsets like `ziyonet_121517.pdf` where OCR page 75 corresponds to physical PDF page 74)."""
    if not pdf_path or not Path(pdf_path).is_file() or not probe_text:
        return ocr_page_id
    probe_words = [
        w.casefold()
        for w in re.findall(r"[A-Za-z\u0400-\u052F]{5,}", probe_text)
    ][:24]
    if len(probe_words) < 3:
        return ocr_page_id
    doc = pymupdf.open(str(pdf_path))
    try:
        n_pages = len(doc)
        best_p = ocr_page_id if 1 <= ocr_page_id <= n_pages else max(1, min(ocr_page_id, n_pages))
        best_score = -1
        for cand in (ocr_page_id, ocr_page_id - 1, ocr_page_id + 1):
            if 1 <= cand <= n_pages:
                ptxt = (doc.load_page(cand - 1).get_text("text") or "").casefold()
                score = sum(1 for w in probe_words if w in ptxt)
                # Prefer exact page_id on ties
                if score > best_score:
                    best_score = score
                    best_p = cand
        return best_p
    finally:
        doc.close()


def detect_chemical_diagram_regions(
    pdf_path: str | Path,
    physical_page_1based: int,
    save_crop_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Detect embedded raster chemical diagram / reaction scheme regions on a physical PDF page,
    returning exact coordinates (`bbox`), `xref`, pixel size, and optional saved 300-DPI crop PNGs."""
    if not pdf_path or not Path(pdf_path).is_file():
        return []
    doc = pymupdf.open(str(pdf_path))
    regions: list[dict[str, Any]] = []
    try:
        if not (1 <= physical_page_1based <= len(doc)):
            return []
        page = doc.load_page(physical_page_1based - 1)
        imgs = page.get_images(full=True) or []
        seen_boxes: set[tuple[int, int, int, int]] = set()
        for im in imgs:
            xref = int(im[0])
            w_px, h_px = int(im[2]), int(im[3])
            if w_px < 40 or h_px < 25:
                continue
            for rc in page.get_image_rects(xref) or []:
                if rc.width < 40.0 or rc.height < 25.0:
                    continue
                bkey = (int(rc.x0), int(rc.y0), int(rc.x1), int(rc.y1))
                if bkey in seen_boxes:
                    continue
                seen_boxes.add(bkey)
                bbox = [round(float(rc.x0), 2), round(float(rc.y0), 2), round(float(rc.x1), 2), round(float(rc.y1), 2)]
                crop_path_str = None
                if save_crop_dir is not None:
                    save_crop_dir.mkdir(parents=True, exist_ok=True)
                    pad_rc = pymupdf.Rect(
                        max(0.0, rc.x0 - 8.0), max(0.0, rc.y0 - 8.0),
                        min(float(page.rect.width), rc.x1 + 8.0), min(float(page.rect.height), rc.y1 + 18.0),
                    )
                    cp = save_crop_dir / f"chem_p{physical_page_1based}_xref{xref}.png"
                    page.get_pixmap(dpi=VISION_RECOVERY_DPI, clip=pad_rc, alpha=False).save(str(cp))
                    crop_path_str = str(cp)
                regions.append({
                    "xref": xref,
                    "pixel_size": [w_px, h_px],
                    "bbox": bbox,
                    "crop_image_path": crop_path_str,
                })
        regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
        for idx, reg in enumerate(regions):
            reg["diagram_index"] = idx
    finally:
        doc.close()
    return regions


def _reconstruct_engineering_line_sub_sup(ln: dict[str, Any]) -> str:
    """Reconstruct a single PyMuPDF line while preserving source-verified subscripts and
    superscripts (`tmax =220o S` -> `$t_{\\text{max}} = 220^\\circ\\text{S}$`,
    `+- 1o S` -> `$\\pm 1^\\circ\\text{S}$`, `K= K1*K2*K3` -> `$K = K_1 \\cdot K_2 \\cdot K_3$`,
    `K1=1.11`, `T3 =45; T2=55; T1=30;`) ONLY when backed by PDF span font geometry."""
    spans = ln.get("spans") or []
    sizes = [float(sp.get("size", 12.0)) for sp in spans if (sp.get("text") or "").strip()]
    med_sz = sorted(sizes)[len(sizes) // 2] if sizes else 12.0

    parts: list[str] = []
    saw_sub_or_sup = False
    for sp in spans:
        stxt = sp.get("text") or ""
        if not stxt:
            continue
        flags = int(sp.get("flags", 0))
        sz = float(sp.get("size", med_sz))
        stripped = stxt.strip()
        if not stripped:
            parts.append(stxt)
            continue

        # Superscript degree marker (`o`, `0`, `O`, `°` with superscript flag or elevated small font)
        if (flags & 1) and stripped in {"0", "o", "O", "°"}:
            parts.append("°")
            saw_sub_or_sup = True
            continue

        # Subscript span (smaller font, NOT superscript) immediately after an engineering variable
        if sz < med_sz * 0.82 and not (flags & 1):
            prev_joined = "".join(parts)
            m_sub = re.match(r"^([A-Za-z0-9]{1,5})([\s,;:.]*)$", stxt)
            if m_sub and prev_joined and re.search(r"[A-Za-z]$", prev_joined):
                sub_tok = m_sub.group(1)
                tail = m_sub.group(2)
                if len(sub_tok) == 1:
                    parts.append(f"_{sub_tok}{tail}")
                else:
                    parts.append(f"_{{\\text{{{sub_tok}}}}}{tail}")
                saw_sub_or_sup = True
                continue

        parts.append(stxt)

    line_str = "".join(parts)
    if not saw_sub_or_sup:
        return line_str

    # Wrap ONLY geometry-verified technical expressions into clean LaTeX `$ ... $`
    # Stash already-wrapped `$...$` spans between passes so later regexes NEVER nest `$...$`!
    _stashed_m: list[str] = []

    def _stash_m(m: re.Match) -> str:
        _stashed_m.append(m.group(0))
        return f"\x00EM{len(_stashed_m) - 1}\x00"

    def _stash_all(s: str) -> str:
        return re.sub(r"\$(?:\\.|[^$\\])+\$", _stash_m, s)

    # 1. `t_{\text{max}} = 220° S` -> `$t_{\text{max}} = 220^\circ\text{S}$`
    line_str = re.sub(
        r"\b([A-Za-z]_(?:\{\\text\{[A-Za-z0-9]+\}\}|[A-Za-z0-9]))\s*=\s*(-?\d+(?:[.,]\d+)?)\s*°\s*([SC])\b",
        r"$\1 = \2^\\circ\\text{\3}$",
        line_str,
    )
    line_str = _stash_all(line_str)
    # 2. `= +- 1° S` or `+- 1° S` -> `$\pm 1^\circ\text{S}$`
    line_str = re.sub(
        r"\+-\s*(\d+(?:[.,]\d+)?)\s*°\s*([SC])\b",
        r"$\\pm \1^\\circ\\text{\2}$",
        line_str,
    )
    line_str = _stash_all(line_str)
    # 3. Standalone degree expressions like `220° S` (if any remained unwrapped)
    line_str = re.sub(
        r"\b(\d+(?:[.,]\d+)?)\s*°\s*([SC])\b",
        r"$\1^\\circ\\text{\2}$",
        line_str,
    )
    line_str = _stash_all(line_str)
    # 4. `K = K_1*K_2*K_3 = 1.11` -> `$K = K_1 \cdot K_2 \cdot K_3 = 1.11$`
    line_str = re.sub(
        r"\b([A-Za-z])\s*=\s*([A-Za-z]_[A-Za-z0-9])\s*\*\s*([A-Za-z]_[A-Za-z0-9])\s*\*\s*([A-Za-z]_[A-Za-z0-9])(?:\s*=\s*(-?\d+(?:[.,]\d+)?))?",
        lambda m: (
            f"${m.group(1)} = {m.group(2)} \\cdot {m.group(3)} \\cdot {m.group(4)}"
            + (f" = {m.group(5)}$" if m.group(5) else "$")
        ),
        line_str,
    )
    line_str = _stash_all(line_str)
    # 5. Parameter lists like `K_1, K_2, K_3` -> `$K_1, K_2, K_3$`
    line_str = re.sub(
        r"\b([A-Za-z]_[A-Za-z0-9])\s*,\s*([A-Za-z]_[A-Za-z0-9])\s*,\s*([A-Za-z]_[A-Za-z0-9])\b",
        r"$\1, \2, \3$",
        line_str,
    )
    line_str = _stash_all(line_str)
    # 6. Individual indexed assignments like `K_1 = 1.11`, `T_3 = 45` -> `$K_1 = 1.11$`, `$T_3 = 45$`
    line_str = re.sub(
        r"\b([A-Za-z]_(?:\{\\text\{[A-Za-z0-9]+\}\}|[A-Za-z0-9]))\s*=\s*(-?\d+(?:[.,]\d+)?)",
        r"$\1 = \2$",
        line_str,
    )
    for idx_m, orig_m in enumerate(_stashed_m):
        line_str = line_str.replace(f"\x00EM{idx_m}\x00", orig_m)
    # Clean stray double punctuation artifacts like `; , ` -> `; `
    line_str = re.sub(r";\s*,\s*", "; ", line_str)
    return line_str


def _extract_native_pdf_mixed_layout_page(
    pdf_path: str,
    physical_page_id: int,
    native_tables: list[dict[str, Any]],
    vector_regions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    """Deterministic geometry-based mixed-layout & borderless-table reconstruction:
      1. Combines all `find_tables()` tables AND thin-rect `vector_regions` tables (deduped by vertical overlap).
      2. Classifies remaining free regions via `detect_mixed_layout_and_borderless_regions()`:
         - Borderless / partially bordered / parallel Q&A columns -> lossless Markdown table (NEVER interleaved!)
         - Multi-column prose -> column-by-column top-to-bottom reading order
         - Full-width spanning headings between tables/columns (e.g. `Dars jarayoni va uning bosqichlari:`) -> `heading`
         - Standard prose bands -> natural paragraphs
      3. Validates source non-whitespace coverage >= 0.85 against native PDF text and zero interleaving!
    """
    if not pdf_path or not Path(pdf_path).is_file():
        return [], {}, False

    # Step 1: Merge unique bordered tables (prefer find_tables when vertical overlap >= 50%, add vector tables missed by find_tables)
    all_tables: list[dict[str, Any]] = []
    for nt in native_tables:
        if not nt.get("syntax_errors"):
            all_tables.append(nt)

    for reg in vector_regions:
        rt = reg.get("reconstructed_table")
        if not rt or rt.get("syntax_errors"):
            continue
        rb = rt["bbox"]
        overlaps = False
        for existing in all_tables:
            eb = existing["bbox"]
            ov = max(0.0, min(rb[3], eb[3]) - max(rb[1], eb[1]))
            min_h = max(1.0, min(rb[3] - rb[1], eb[3] - eb[1]))
            if (ov / min_h) >= 0.45:
                overlaps = True
                break
        if not overlaps:
            all_tables.append(rt)

    all_tables.sort(key=lambda t: (t["bbox"][1], t["bbox"][0]))
    bordered_bboxes = [t["bbox"] for t in all_tables]

    # Step 2: Extract PDF lines + horizontal rules
    pdf_lines: list[dict[str, Any]] = []
    h_rule_ys: list[float] = []
    doc = pymupdf.open(str(pdf_path))
    try:
        if physical_page_id < 1 or physical_page_id > len(doc):
            return [], {}, False
        pg = doc.load_page(physical_page_id - 1)
        page_w, page_h = float(pg.rect.width), float(pg.rect.height)
        for dr in pg.get_drawings() or []:
            r = dr.get("rect")
            if r and float(r.width) >= 40.0 and float(r.height) <= 4.5:
                h_rule_ys.append(round((float(r.y0) + float(r.y1)) / 2.0, 2))
        d = pg.get_text("dict")
        native_body_chars = 0
        for blk in d.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                lx0, ly0, lx1, ly1 = [float(v) for v in ln["bbox"]]
                ltxt = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
                if not ltxt:
                    continue
                if re.fullmatch(r"\d{1,4}", ltxt) and (ly0 >= page_h * 0.90 or ly1 <= page_h * 0.08):
                    continue
                bold_c = sum(
                    len((sp.get("text") or "").strip())
                    for sp in ln.get("spans", [])
                    if (int(sp.get("flags", 0)) & 16) or ("bold" in str(sp.get("font") or "").lower())
                )
                tot_c = sum(len((sp.get("text") or "").strip()) for sp in ln.get("spans", []))
                pdf_lines.append({
                    "x0": lx0, "y0": ly0, "x1": lx1, "y1": ly1,
                    "text": ltxt,
                    "is_bold": tot_c > 0 and (bold_c / tot_c) >= 0.70,
                })
                native_body_chars += len(re.sub(r"\s+", "", ltxt))
    finally:
        doc.close()

    if native_body_chars < 120:
        return [], {}, False

    layout_info = detect_mixed_layout_and_borderless_regions(
        pdf_lines,
        page_width=page_w,
        page_height=page_h,
        bordered_table_bboxes=bordered_bboxes,
        h_rule_ys=h_rule_ys,
    )

    items: list[dict[str, Any]] = []
    covered_bboxes: list[list[float]] = list(bordered_bboxes)

    # Emit all bordered tables
    for t_i, t in enumerate(all_tables):
        bx0, by0, bx1, by1 = t["bbox"]
        tbl_blk: dict[str, Any] = {
            "type": "table",
            "text": t["markdown"],
            "table_structure": {
                "table_index": t_i,
                "row_count": t["row_count"],
                "column_count": t["column_count"],
                "cells": t["cells"],
                "bbox": t["bbox"],
                "is_headerless_parallel_qa": bool(t.get("is_headerless_parallel_qa", False)),
            },
        }
        if t.get("header_hierarchy"):
            tbl_blk["table_structure"]["header_hierarchy"] = t["header_hierarchy"]
        items.append({"y0": by0, "y1": by1, "y_mid": (by0 + by1) / 2.0, "block": tbl_blk})

    # Emit full-width headings, borderless/parallel Q&A tables, and multi-column prose regions
    for reg in layout_info["regions"]:
        rtype = reg["region_type"]
        rb = reg["bbox"]
        if rtype == "BORDERED_TABLE":
            continue
        covered_bboxes.append(rb)
        if rtype == "FULL_WIDTH_HEADING":
            htxt = normalize_text(reg["text"], block_type="heading")
            items.append({
                "y0": rb[1], "y1": rb[3], "y_mid": (rb[1] + rb[3]) / 2.0,
                "block": {"type": "heading", "text": htxt},
            })
        elif rtype in {"BORDERLESS_TABLE", "PARTIALLY_BORDERED_TABLE", "PARALLEL_QA_COLUMNS"}:
            gutter = float(reg["gutter_x"])
            row_pairs: list[list[str]] = []
            for rr in reg.get("rows", []):
                left_t = " ".join(s["text"] for s in rr["segments"] if (s["x0"] + s["x1"]) / 2.0 < gutter).strip()
                right_t = " ".join(s["text"] for s in rr["segments"] if (s["x0"] + s["x1"]) / 2.0 >= gutter).strip()
                # Merge wrapped continuation rows into previous row when both columns don't start new bold/numbered entry
                if row_pairs and left_t and not right_t and not re.match(r"^\d+[\).]", left_t):
                    row_pairs[-1][0] = (row_pairs[-1][0] + " " + left_t).strip()
                elif row_pairs and right_t and not left_t and not re.match(r"^\d+[\).]", right_t):
                    row_pairs[-1][1] = (row_pairs[-1][1] + " " + right_t).strip()
                else:
                    row_pairs.append([normalize_text(left_t, block_type="table"), normalize_text(right_t, block_type="table")])
            if len(row_pairs) >= 2:
                t_struct = {
                    "headers": ["", ""] if rtype == "PARALLEL_QA_COLUMNS" else row_pairs[0],
                    "rows": row_pairs if rtype == "PARALLEL_QA_COLUMNS" else row_pairs[1:],
                    "column_count": 2,
                    "row_count": len(row_pairs),
                    "bbox": rb,
                }
                md = render_structured_table_markdown(t_struct, propagate_merged=False)
                if not validate_table(md):
                    items.append({
                        "y0": rb[1], "y1": rb[3], "y_mid": (rb[1] + rb[3]) / 2.0,
                        "block": {"type": "table", "text": md, "table_structure": t_struct},
                    })
        elif rtype == "MULTI_COLUMN_PROSE":
            gutter = float(reg["gutter_x"])
            left_lines = [
                " ".join(s["text"] for s in rr["segments"] if (s["x0"] + s["x1"]) / 2.0 < gutter).strip()
                for rr in reg.get("rows", [])
            ]
            right_lines = [
                " ".join(s["text"] for s in rr["segments"] if (s["x0"] + s["x1"]) / 2.0 >= gutter).strip()
                for rr in reg.get("rows", [])
            ]
            l_txt = normalize_text(" ".join(x for x in left_lines if x), block_type="paragraph")
            r_txt = normalize_text(" ".join(x for x in right_lines if x), block_type="paragraph")
            if l_txt:
                items.append({"y0": rb[1], "y1": rb[3], "y_mid": rb[1] + 0.1, "block": {"type": "paragraph", "text": l_txt}})
            if r_txt:
                items.append({"y0": rb[1], "y1": rb[3], "y_mid": rb[1] + 0.2, "block": {"type": "paragraph", "text": r_txt}})

    # Emit any remaining standalone prose lines not covered by tables/headings/columns
    rem_lines = [
        ln for ln in pdf_lines
        if not any((cb[1] - 3.0) <= ((ln["y0"] + ln["y1"]) / 2.0) <= (cb[3] + 3.0) for cb in covered_bboxes)
    ]
    rem_lines.sort(key=lambda r: (r["y0"], r["x0"]))
    para_groups: list[dict[str, Any]] = []
    for ln in rem_lines:
        if para_groups and (ln["y0"] - para_groups[-1]["y1"]) <= 14.5:
            para_groups[-1]["y1"] = max(para_groups[-1]["y1"], ln["y1"])
            para_groups[-1]["text"] += " " + ln["text"]
        else:
            para_groups.append({"y0": ln["y0"], "y1": ln["y1"], "text": ln["text"]})
    for pg_grp in para_groups:
        ptxt = normalize_text(pg_grp["text"], block_type="paragraph")
        if ptxt:
            items.append({
                "y0": pg_grp["y0"], "y1": pg_grp["y1"], "y_mid": (pg_grp["y0"] + pg_grp["y1"]) / 2.0,
                "block": {"type": "paragraph", "text": ptxt},
            })

    items.sort(key=lambda it: (it["y_mid"], it["y0"]))
    blocks = [it["block"] for it in items]

    # Validate source coverage >= 0.85 and zero horizontal interleaving / Unicode corruption
    rec_nonws = sum(len(re.sub(r"[\s|:-]+", "", b["text"])) for b in blocks)
    cov = round(rec_nonws / max(1, native_body_chars), 3)
    has_bad = any(
        any(c in {"HORIZONTAL_COLUMN_MERGE_REVIEW", "REPLACEMENT_CHARACTER", "PRIVATE_USE_CHARACTER", "MOJIBAKE_CORRUPTION"} for c in detect_corruption(b["text"], block_type=b["type"]))
        for b in blocks
    )
    layout_info["source_coverage_ratio"] = cov
    layout_info["native_body_nonws_chars"] = native_body_chars
    layout_info["reconstructed_nonws_chars"] = rec_nonws
    layout_info["reconstructed_table_count"] = sum(1 for b in blocks if b["type"] == "table")
    return blocks, layout_info, (bool(blocks) and cov >= 0.85 and not has_bad)


def _extract_native_pdf_engineering_page(
    pdf_path: str,
    physical_page_id: int,
    native_tables: list[dict[str, Any]],
    title_block_info: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool]:
    """Reconstruct a native PDF technical/engineering page using exact bounding boxes:
      - Multi-level structured Markdown tables (from `native_tables`)
      - Non-table headings & paragraphs strictly outside table bboxes
      - Verified repeated bottom GOST title-block excluded (preserved in provenance)
      - Geometry-backed subscript/superscript LaTeX notation (`$t_{\\text{max}} = 220^\\circ\\text{S}$`,
        `$K = K_1 \\cdot K_2 \\cdot K_3$`, `$T_3 = 45$`, etc.)
      - Interleaved in exact top-to-bottom vertical reading order.
    """
    if not pdf_path or not Path(pdf_path).is_file():
        return [], False

    y_cutoff = title_block_info.get("y_cutoff") if title_block_info.get("verified_repeated") else None
    table_bboxes = [t["bbox"] for t in native_tables if t.get("bbox")]
    items: list[dict[str, Any]] = []

    for nt in native_tables:
        if nt.get("syntax_errors"):
            continue
        bx0, by0, bx1, by1 = nt["bbox"]
        tbl_blk: dict[str, Any] = {
            "type": "table",
            "text": nt["markdown"],
            "table_structure": {
                "row_count": nt["row_count"],
                "column_count": nt["column_count"],
                "cells": nt["cells"],
                "bbox": nt["bbox"],
            },
        }
        if nt.get("header_hierarchy"):
            tbl_blk["table_structure"]["header_hierarchy"] = nt["header_hierarchy"]
        items.append({"y0": by0, "y1": by1, "y_mid": (by0 + by1) / 2.0, "block": tbl_blk})

    total_nonws = 0
    doc = pymupdf.open(str(pdf_path))
    try:
        if physical_page_id < 1 or physical_page_id > len(doc):
            return [], False
        pg = doc.load_page(physical_page_id - 1)
        page_h = float(pg.rect.height)
        d = pg.get_text("dict")

        for blk in d.get("blocks", []):
            if blk.get("type") != 0:
                continue
            bx0, by0, bx1, by1 = [float(v) for v in blk["bbox"]]
            b_mid_y = (by0 + by1) / 2.0

            # Exclude verified repeated engineering title-block region at bottom
            if y_cutoff is not None and by0 >= y_cutoff:
                continue

            # Exclude text blocks physically inside an extracted native table bbox
            inside_table = any(
                (tb[1] - 4.0) <= b_mid_y <= (tb[3] + 4.0) and bx0 >= (tb[0] - 12.0) and bx1 <= (tb[2] + 12.0)
                for tb in table_bboxes
            )
            if inside_table:
                continue

            line_records: list[tuple[float, float, bool, str]] = []
            for ln in blk.get("lines", []):
                ly0, ly1 = float(ln["bbox"][1]), float(ln["bbox"][3])
                if y_cutoff is not None and ly0 >= y_cutoff:
                    continue
                lstr = _reconstruct_engineering_line_sub_sup(ln).strip()
                if not lstr:
                    continue
                bold_chars = 0
                alpha_chars = 0
                for sp in ln.get("spans", []):
                    st = (sp.get("text") or "").strip()
                    if not st:
                        continue
                    flags = int(sp.get("flags", 0))
                    font = str(sp.get("font") or "")
                    alpha_chars += len(st)
                    if (flags & 16) or ("Bold" in font) or ("bold" in font.lower()):
                        bold_chars += len(st)
                is_bold_ln = alpha_chars > 0 and (bold_chars / alpha_chars) >= 0.75
                line_records.append((ly0, ly1, is_bold_ln, lstr))

            if not line_records:
                continue

            # Group consecutive lines of same bold/regular style
            groups: list[tuple[float, float, bool, list[str]]] = []
            for ly0, ly1, is_bold_ln, lstr in line_records:
                if groups and groups[-1][2] == is_bold_ln:
                    gy0, gy1, gbold, glines = groups[-1]
                    groups[-1] = (min(gy0, ly0), max(gy1, ly1), gbold, glines + [lstr])
                else:
                    groups.append((ly0, ly1, is_bold_ln, [lstr]))

            for gy0, gy1, is_bold_grp, glines in groups:
                joined = re.sub(r"\s{2,}", " ", " ".join(glines)).strip()
                if re.fullmatch(r"\d{1,4}", joined) and (gy0 >= page_h * 0.88 or gy1 <= page_h * 0.09):
                    continue
                btype = "heading" if (is_bold_grp and len(joined) <= 160 and not joined.endswith(".")) else "paragraph"
                norm = normalize_text(joined, block_type=btype)
                norm, _ = decode_symbol_font_pua_simple(norm)
                if not norm:
                    continue
                ui = inspect_unicode_encoding(norm)
                if ui["has_fffd"] or ui["unknown_pua_count"] or ui["tall_math_pua_count"] or ui["symbol_pua_count"]:
                    return [], False
                if any(c in {"REPLACEMENT_CHARACTER", "PRIVATE_USE_CHARACTER", "MOJIBAKE_CORRUPTION"} for c in detect_corruption(norm, block_type=btype)):
                    return [], False
                total_nonws += len(re.sub(r"\s+", "", norm))
                items.append({
                    "x0": bx0,
                    "y0": gy0,
                    "y1": gy1,
                    "y_mid": (gy0 + gy1) / 2.0,
                    "block": {"type": btype, "text": norm},
                })
    finally:
        doc.close()

    items.sort(key=lambda it: (it["y_mid"], it["y0"]))

    # Merge PDF-split wrapped lines back into natural headings and paragraphs using x0 indentation & line gap
    para_x0s = sorted(it.get("x0", 0.0) for it in items if it["block"]["type"] == "paragraph")
    left_margin = para_x0s[max(0, len(para_x0s) // 6)] if para_x0s else 72.0

    merged_items: list[dict[str, Any]] = []
    for it in items:
        blk = it["block"]
        btype = blk["type"]
        if merged_items and btype in {"heading", "paragraph"} and merged_items[-1]["block"]["type"] == btype:
            prev = merged_items[-1]
            vgap = it["y0"] - prev["y1"]
            prev_txt = prev["block"]["text"].rstrip()
            cur_x0 = it.get("x0", left_margin)
            if btype == "heading" and 0.0 <= vgap <= 18.0:
                prev["block"]["text"] = prev_txt + " " + blk["text"].lstrip()
                prev["y1"] = max(prev["y1"], it["y1"])
                continue
            if (
                btype == "paragraph"
                and -2.0 <= vgap <= 14.5
                and cur_x0 <= left_margin + 10.0
                and not prev_txt.endswith(":")
            ):
                prev["block"]["text"] = prev_txt + " " + blk["text"].lstrip()
                prev["y1"] = max(prev["y1"], it["y1"])
                continue
        merged_items.append(it)

    blocks = [it["block"] for it in merged_items]
    return blocks, (total_nonws >= 200 and len(blocks) >= 2)


def _extract_native_pdf_prose_blocks(
    pdf_path: str,
    physical_page_id: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Extract clean native PDF prose & bold heading blocks with vertical coordinates.
    Restores PyMuPDF superscript degree markers (`390°C`), separates bold heading lines,
    skips top/bottom margin page numbers, and validates Unicode cleanliness."""
    if not pdf_path or not Path(pdf_path).is_file():
        return [], False
    items: list[dict[str, Any]] = []
    doc = pymupdf.open(str(pdf_path))
    try:
        if physical_page_id < 1 or physical_page_id > len(doc):
            return [], False
        pg = doc.load_page(physical_page_id - 1)
        page_h = float(pg.rect.height)
        d = pg.get_text("dict")
        total_nonws = 0
        for blk in d.get("blocks", []):
            if blk.get("type") != 0:
                continue
            bx0, by0, bx1, by1 = [float(v) for v in blk["bbox"]]
            line_records: list[tuple[float, float, bool, str]] = []
            for ln in blk.get("lines", []):
                ly0, ly1 = float(ln["bbox"][1]), float(ln["bbox"][3])
                lparts: list[str] = []
                bold_chars = 0
                alpha_chars = 0
                for sp in ln.get("spans", []):
                    flags = int(sp.get("flags", 0))
                    font = str(sp.get("font") or "")
                    stxt = sp.get("text") or ""
                    if (flags & 1) and stxt.strip() in {"0", "o", "O", "°"}:
                        lparts.append("°")
                    else:
                        lparts.append(stxt)
                    stripped = stxt.strip()
                    if stripped:
                        is_bold_sp = bool((flags & 16) or ("Bold" in font) or ("bold" in font.lower()))
                        alpha_chars += len(stripped)
                        if is_bold_sp:
                            bold_chars += len(stripped)
                lstr = "".join(lparts).strip()
                if lstr:
                    is_bold_ln = alpha_chars > 0 and (bold_chars / alpha_chars) >= 0.75
                    line_records.append((ly0, ly1, is_bold_ln, lstr))

            if not line_records:
                continue

            # Group consecutive lines of the same bold/regular style so a bold heading
            # immediately following a regular paragraph becomes its own heading block.
            groups: list[tuple[float, float, bool, list[str]]] = []
            for ly0, ly1, is_bold_ln, lstr in line_records:
                if groups and groups[-1][2] == is_bold_ln:
                    gy0, gy1, gbold, glines = groups[-1]
                    groups[-1] = (min(gy0, ly0), max(gy1, ly1), gbold, glines + [lstr])
                else:
                    groups.append((ly0, ly1, is_bold_ln, [lstr]))

            for gy0, gy1, is_bold_grp, glines in groups:
                joined = " ".join(glines)
                joined = re.sub(r"\s{2,}", " ", joined).strip()
                # Skip top/bottom margin bare page numbers
                if re.fullmatch(r"\d{1,4}", joined) and (gy0 >= page_h * 0.88 or gy1 <= page_h * 0.09):
                    continue
                btype = "heading" if (is_bold_grp and len(joined) <= 140 and not joined.endswith(".")) else "paragraph"
                norm = normalize_text(joined, block_type=btype)
                norm, _ = decode_symbol_font_pua_simple(norm)
                if not norm:
                    continue
                ui = inspect_unicode_encoding(norm)
                if ui["has_fffd"] or ui["unknown_pua_count"] or ui["tall_math_pua_count"] or ui["symbol_pua_count"]:
                    return [], False
                if any(c in {"REPLACEMENT_CHARACTER", "PRIVATE_USE_CHARACTER", "MOJIBAKE_CORRUPTION"} for c in detect_corruption(norm, block_type=btype)):
                    return [], False
                total_nonws += len(re.sub(r"\s+", "", norm))
                items.append({
                    "y0": gy0,
                    "y1": gy1,
                    "y_mid": (gy0 + gy1) / 2.0,
                    "block": {"type": btype, "text": norm},
                })
    finally:
        doc.close()
    return items, (total_nonws >= 250 and len(items) >= 2)


def _call_zehnmind_chemical_diagram_crop(
    *,
    model_id: str,
    api: dict[str, Any],
    page_id: int,
    diagram_idx: int,
    diagram_total: int,
    img_b64: str,
    surrounding_context: str = "",
    ocsr_hints: dict[str, Any] | None = None,
    max_tokens: int = 512,
    attempt: int = 1,
) -> tuple[str | None, list[dict[str, Any]], dict[str, int], str | None]:
    """Surgical 300-DPI single-diagram Vision recovery via `zehnmind-26b-v41` ONLY.
    Produces a compact, verified chemical reaction/structure representation + SMILES
    without prose essays, script drift, or max-token truncation."""
    sys_prompt = (
        "You are an expert Uzbek organic chemistry reaction-scheme transcriber.\n"
        "Transcribe ONLY the chemical reaction scheme shown in this cropped diagram in 1 to 3 concise lines.\n"
        "STRICT RULES:\n"
        "1. LANGUAGE: Write compound names ONLY in Uzbek Latin matching the textbook context (NEVER write English commentary like 'The image shows', 'Top row:', 'Left form:', 'benzene ring with'). Keep a literally printed Cyrillic diagram label like 'изатин' in quotes if shown.\n"
        "2. FORMULAS & ARROWS: Put EVERY chemical formula, reagent, and condition in valid LaTeX (`$H_2O$`, `$-H_2O$`, `$+H_2O$`, `$-CO_2$`, `$HNO_3$`, `$[O]$`, `$NH_4^+$`, `$SO_4^{2-}$` — NEVER raw `H2O`). Preserve exact compound labels `(I)`, `(II)`, `(III)`, stoichiometry (`2`), arrow directions (`→`, `⇌`), and reagents ABOVE vs BELOW arrows (e.g. `$\\xrightarrow[-H_2O]{}$` or `$\\underset{+H_2O}{\\overset{-H_2O}{\\rightleftharpoons}}$`).\n"
        "3. SOURCE-FAITHFUL SMILES: Local MolScribe+RDKit OCSR candidates may be provided as supporting evidence ONLY — RDKit syntax validity does NOT prove source fidelity. Emit `SMILES: <canonical_smiles>` ONLY when the molecular connectivity, rings, bonds, heteroatoms, charges, and stereochemistry are confirmed directly against the 300-DPI image. NEVER guess or invent unconfirmed SMILES. NEVER balance, solve, or modify the original reaction.\n"
        "4. Output ONLY the clean reaction scheme lines (1-3 lines), nothing else."
    )
    user_txt = f"Transcribe chemical diagram {diagram_idx}/{diagram_total} on page {page_id} concisely."
    if surrounding_context:
        user_txt += f"\nAdjacent textbook text (for compound naming context only, do NOT repeat it): {surrounding_context[:320]}"
    if ocsr_hints and ocsr_hints.get("structures"):
        cand_lines = []
        for st in ocsr_hints["structures"][:4]:
            rd = st.get("rdkit") or {}
            if rd.get("rdkit_valid"):
                cand_lines.append(
                    f"{st.get('segment_label')}: SMILES={rd.get('canonical_smiles')} "
                    f"(formula={rd.get('molecular_formula')}, rings={rd.get('num_rings')}, "
                    f"arom={rd.get('aromatic_rings')}, hetero={rd.get('heterocycles')}, "
                    f"conf={st.get('molscribe_confidence')})"
                )
        if cand_lines:
            user_txt += (
                "\nLocal MolScribe+RDKit OCSR candidates (verify visually against the 300-DPI diagram; reject any mismatch):\n- "
                + "\n- ".join(cand_lines)
            )

    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_txt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ],
        "temperature": 0.0,
        "repetition_penalty": 1.05 if attempt == 1 else 1.10,
        "presence_penalty": 0.15 if attempt == 1 else 0.30,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    validate_outgoing_payload(payload, allowed_model_id=ALLOWED_MODEL)

    t0 = time.perf_counter()
    in_t = out_t = 0
    served_model = model_id
    finish_reason = None
    aborted_reason = None
    chunks = []
    tail_buf = ""

    try:
        resp = get_session().post(
            api["chat_url"], json=payload, timeout=(15, 120), allow_redirects=False, stream=True,
        )
        if resp.status_code != 200:
            code = resp.status_code
            resp.close()
            _append_inference_audit(model_id, None, code, "http_error", time.perf_counter() - t0, 0, 0, error=f"HTTP_{code}")
            return None, [], {"input_tokens": 0, "output_tokens": 0}, f"HTTP_{code}"

        ctype = (resp.headers.get("Content-Type") or "").lower()
        try:
            if "text/event-stream" in ctype:
                checked = 0
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    ds = raw_line[5:].strip()
                    if ds == "[DONE]":
                        break
                    try:
                        evt = json.loads(ds)
                    except ValueError:
                        continue
                    if evt.get("model"):
                        served_model = evt["model"]
                    if evt.get("usage"):
                        u = evt["usage"]
                        in_t = int(u.get("prompt_tokens") or in_t)
                        out_t = int(u.get("completion_tokens") or out_t)
                    chs = evt.get("choices") or []
                    if chs:
                        if chs[0].get("finish_reason"):
                            finish_reason = chs[0]["finish_reason"]
                        piece = (chs[0].get("delta") or {}).get("content")
                        if piece:
                            chunks.append(piece)
                            tail_buf = (tail_buf + piece)[-512:]
                            checked += len(piece)
                            if checked >= 100:
                                checked = 0
                                lr = has_true_degeneration_loop(tail_buf)
                                if lr:
                                    aborted_reason = lr
                                    break
                raw_content = "".join(chunks)
            else:
                data = resp.json()
                served_model = data.get("model") or model_id
                u = data.get("usage") or {}
                in_t = int(u.get("prompt_tokens") or 0)
                out_t = int(u.get("completion_tokens") or 0)
                c0 = (data.get("choices") or [{}])[0]
                finish_reason = c0.get("finish_reason")
                raw_content = (c0.get("message") or {}).get("content") or ""
                aborted_reason = has_true_degeneration_loop(raw_content)
        finally:
            resp.close()

        lat = time.perf_counter() - t0
        if aborted_reason:
            _append_inference_audit(model_id, served_model, 200, "stream_aborted_loop", lat, in_t, out_t, finish_reason="stream_aborted", error=aborted_reason)
            return None, [], {"input_tokens": in_t, "output_tokens": out_t}, f"STREAM_ABORT:{aborted_reason}"

        _append_inference_audit(model_id, served_model, 200, "success", lat, in_t, out_t, finish_reason=finish_reason)
        if finish_reason != "stop":
            return None, [], {"input_tokens": in_t, "output_tokens": out_t}, f"INCOMPLETE:{finish_reason}"

        cleaned = unicodedata.normalize("NFC", raw_content.strip())
        cleaned = re.sub(r"^```(?:markdown|md|text|smiles)?\s*\n", "", cleaned)
        cleaned = re.sub(r"\n```\s*$", "", cleaned).strip()
        cleaned = normalize_text(cleaned, block_type="paragraph")
        if not cleaned:
            return None, [], {"input_tokens": in_t, "output_tokens": out_t}, "EMPTY_DIAGRAM_OUTPUT"

        errs = []
        for fe in validate_latex_formulas(cleaned, block_type="paragraph"):
            errs.append({"reason": fe})
        chk = evaluate_chemical_integrity({"page": page_id, "blocks": [{"type": "paragraph", "text": cleaned}]})
        for cf in chk["flags"]:
            errs.append(cf)
        sci_chk = evaluate_scientific_integrity({"page": page_id, "blocks": [{"type": "paragraph", "text": cleaned}]})
        for sf in sci_chk["flags"]:
            if sf["reason"] not in {"CHEMICAL_FORMULA_SOURCE_CHECK", "UNIT_CASE_INCONSISTENCY_REVIEW"}:
                errs.append(sf)
        return cleaned, errs, {"input_tokens": in_t, "output_tokens": out_t}, None
    except Exception as exc:
        return None, [], {"input_tokens": in_t, "output_tokens": out_t}, f"{type(exc).__name__}: {str(exc)[:160]}"


def _call_zehnmind_chemical_vision_strip(
    *,
    model_id: str,
    api: dict[str, Any],
    page_id: int,
    strip_idx: int,
    strip_total: int,
    img_b64: str,
    max_tokens: int = 2560,
    attempt: int = 1,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]], dict[str, int], str | None]:
    """Targeted 300-DPI streaming Vision recovery for organic/inorganic chemistry pages
    containing skeletal molecular diagrams & reaction schemes (zehnmind-26b-v41 ONLY)."""
    sys_prompt = (
        "You are a senior Uzbek organic & inorganic chemistry OCR and molecular structure transcriber.\n"
        "Transcribe the 300-DPI page crop verbatim in exact top-to-bottom reading order as clean Markdown.\n"
        "MANDATORY RULES:\n"
        "1. PRESERVE EXACT ORIGINAL SCRIPT: Keep Uzbek Latin prose 100% in Uzbek Latin (NEVER drift into Cyrillic even if a diagram label is Cyrillic like `изатин`). Keep Cyrillic diagram labels verbatim in quotes if printed in Cyrillic.\n"
        "2. NEVER INVENT HEADINGS: Emit `## Heading` ONLY for titles literally printed in bold on the page (e.g. `## Koʻp geteroatomli besh aʼzoli geterotsiklik birikmalar`). Never invent section titles.\n"
        "3. SIMPLE CHEMICAL FORMULAS: Use consistent LaTeX notation (`$HNO_3$`, `$H_2O$`, `$CO_2$`, `$NH_4^+$`, `$SO_4^{2-}$`). Format temperatures as `$390^\\circ\\text{C}$`.\n"
        "4. MOLECULAR STRUCTURES & REACTION SCHEMES: For each skeletal diagram or reaction scheme, NEVER emit disconnected single-atom fragments (`H`, `OH`, `I`, `III`) and NEVER write English prose sentences inside `$$...$$`. Instead, write a concise structured reaction block:\n"
        "   - Preserve exact compound labels `(I)`, `(II)`, `(III)`, exact arrow directions (`→`, `⇌`), stoichiometry (`2`), and reagents/conditions ABOVE vs BELOW the arrow (e.g. `$-H_2O$` above, `$+H_2O$` below; `$[O]$` above, `$HNO_3$` below).\n"
        "   - Include machine-readable `SMILES: ...` for each clearly visible molecule (ONLY when rings, bonds, and functional groups are unambiguously visible; never invent missing bonds or balance/modify the reaction).\n"
        "5. UZBEK NORMALIZATION: Use UTF-8 NFC (`Oʻ`/`Gʻ` U+02BB, `ʼ` U+02BC — fix `bo‗ladi`→`boʻladi`, `qo‗shib`→`qoʻshib`, `ko‗p`→`koʻp`, `Ko\"p`→`Koʻp`, `a‟zoli`→`aʼzoli`). Output ONLY the transcribed content."
    )
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Transcribe chemistry strip {strip_idx}/{strip_total} of page {page_id} accurately, preserving all reaction schemes, compound labels (I, II, III), conditions, SMILES where clearly visible, and Uzbek prose.",
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ],
        "temperature": 0.0,
        "repetition_penalty": 1.05 if attempt == 1 else 1.08,
        "presence_penalty": 0.10 if attempt == 1 else 0.25,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    validate_outgoing_payload(payload, allowed_model_id=ALLOWED_MODEL)

    t0 = time.perf_counter()
    in_t = out_t = 0
    served_model = model_id
    finish_reason = None
    aborted_reason = None
    chunks = []
    tail_buf = ""

    try:
        resp = get_session().post(
            api["chat_url"], json=payload, timeout=(15, 180), allow_redirects=False, stream=True,
        )
        if resp.status_code != 200:
            code = resp.status_code
            resp.close()
            _append_inference_audit(model_id, None, code, "http_error", time.perf_counter() - t0, 0, 0, error=f"HTTP_{code}")
            return None, [], {"input_tokens": 0, "output_tokens": 0}, f"HTTP_{code}"

        ctype = (resp.headers.get("Content-Type") or "").lower()
        try:
            if "text/event-stream" in ctype:
                checked = 0
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    ds = raw_line[5:].strip()
                    if ds == "[DONE]":
                        break
                    try:
                        evt = json.loads(ds)
                    except ValueError:
                        continue
                    if evt.get("model"):
                        served_model = evt["model"]
                    if evt.get("usage"):
                        u = evt["usage"]
                        in_t = int(u.get("prompt_tokens") or in_t)
                        out_t = int(u.get("completion_tokens") or out_t)
                    chs = evt.get("choices") or []
                    if chs:
                        if chs[0].get("finish_reason"):
                            finish_reason = chs[0]["finish_reason"]
                        piece = (chs[0].get("delta") or {}).get("content")
                        if piece:
                            chunks.append(piece)
                            tail_buf = (tail_buf + piece)[-768:]
                            checked += len(piece)
                            if checked >= 120:
                                checked = 0
                                lr = has_true_degeneration_loop(tail_buf)
                                if lr:
                                    aborted_reason = lr
                                    break
                raw_content = "".join(chunks)
            else:
                data = resp.json()
                served_model = data.get("model") or model_id
                u = data.get("usage") or {}
                in_t = int(u.get("prompt_tokens") or 0)
                out_t = int(u.get("completion_tokens") or 0)
                c0 = (data.get("choices") or [{}])[0]
                finish_reason = c0.get("finish_reason")
                raw_content = (c0.get("message") or {}).get("content") or ""
                aborted_reason = has_true_degeneration_loop(raw_content)
        finally:
            resp.close()

        lat = time.perf_counter() - t0
        if aborted_reason:
            _append_inference_audit(model_id, served_model, 200, "stream_aborted_loop", lat, in_t, out_t, finish_reason="stream_aborted", error=aborted_reason)
            return None, [], {"input_tokens": in_t, "output_tokens": out_t}, f"STREAM_ABORT:{aborted_reason}"

        _append_inference_audit(model_id, served_model, 200, "success", lat, in_t, out_t, finish_reason=finish_reason)
        if finish_reason != "stop":
            return None, [], {"input_tokens": in_t, "output_tokens": out_t}, f"INCOMPLETE:{finish_reason}"

        blocks = _parse_markdown_math_to_blocks(raw_content)
        if not blocks:
            return None, [], {"input_tokens": in_t, "output_tokens": out_t}, "EMPTY_CHEM_STRIP_OUTPUT"

        errs = []
        for idx, blk in enumerate(blocks):
            btype, btxt = blk["type"], blk["text"]
            for fe in validate_latex_formulas(btxt, block_type=btype):
                errs.append({"block_index": idx, "reason": fe})
            for cf_err in detect_corruption(btxt, block_type=btype):
                if cf_err in {"INTRA_WORD_MIXED_SCRIPT", "REPLACEMENT_CHARACTER", "PRIVATE_USE_CHARACTER", "MOJIBAKE_CORRUPTION"}:
                    errs.append({"block_index": idx, "reason": cf_err})
        chem_chk = evaluate_chemical_integrity({"page": page_id, "blocks": blocks})
        for cf in chem_chk["flags"]:
            errs.append(cf)

        return blocks, errs, {"input_tokens": in_t, "output_tokens": out_t}, None
    except Exception as exc:
        return None, [], {"input_tokens": in_t, "output_tokens": out_t}, f"{type(exc).__name__}: {str(exc)[:160]}"


def _parse_markdown_math_to_blocks(md_text: str) -> list[dict[str, Any]]:
    """Deterministically parse clean Markdown + LaTeX strip transcription into V7 blocks.
    Avoids JSON-schema backslash double-escaping errors (`\\text` -> tab) and JSON whitespace loops."""
    if not md_text or not md_text.strip():
        return []
    text = unicodedata.normalize("NFC", md_text.strip())
    # Strip optional outer ```markdown ... ``` fence if model added one
    text = re.sub(r"^```(?:markdown|md|latex)?\s*\n", "", text)
    text = re.sub(r"\n```\s*$", "", text).strip()

    blocks: list[dict[str, Any]] = []
    # Split on display-math $$...$$ blocks first while preserving order
    parts = re.split(r"(\$\$[\s\S]*?\$\$)", text)
    for part in parts:
        chunk = part.strip()
        if not chunk:
            continue
        if chunk.startswith("$$") and chunk.endswith("$$"):
            f_txt = normalize_text(chunk, block_type="formula")
            f_txt, _ = decode_symbol_font_pua_simple(f_txt)
            blocks.append({"type": "formula", "text": f_txt})
            continue
        # Split non-display chunks into paragraphs/tables/headings on blank lines
        for para in re.split(r"\n{2,}", chunk):
            p = para.strip()
            if not p:
                continue
            lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
            if len(lines) >= 2 and lines[0].startswith("|") and lines[1].startswith("|"):
                t_txt = normalize_text(p, block_type="table")
                blocks.append({"type": "table", "text": t_txt})
            elif p.startswith("#"):
                h_txt = normalize_text(re.sub(r"^#{1,6}\s*", "", p), block_type="heading")
                blocks.append({"type": "heading", "text": h_txt})
            else:
                p_txt = normalize_text(p, block_type="paragraph")
                p_txt, _ = decode_symbol_font_pua_simple(p_txt)
                blocks.append({"type": "paragraph", "text": p_txt})
    return blocks


def _call_zehnmind_vision_markdown_strip(
    *,
    model_id: str,
    api: dict[str, Any],
    page_id: int,
    strip_idx: int,
    strip_total: int,
    img_b64: str,
    max_tokens: int = 2048,
    attempt: int = 1,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]], dict[str, int], str | None]:
    """Direct Markdown+LaTeX streaming Vision call for dense math strips (eliminates strict
    JSON-schema whitespace loops and JSON backslash-escaping glitches on dense LaTeX)."""
    sys_prompt = (
        "You are an expert Uzbek scientific, physics, chemistry & mathematical OCR transcriber. "
        "Transcribe the cropped image strip verbatim in exact top-to-bottom reading order as clean Markdown.\n"
        "RULES:\n"
        "1. Put EVERY display equation on its own line wrapped in `$$ ... $$` (never put Uzbek prose inside `$$ ... $$`). Preserve equation tags like `(2.13)`, `(3.1)`.\n"
        "2. Put EVERY inline variable, physical formula, chemical formula (`$O_2$`, `$CO_2$`), unit exponent (`$\\text{m}^3/\\text{kg}$`, `$\\text{kg/m}^3$`, `$\\text{m}^3$`), scientific notation (`$1 \\cdot 10^5$`), and temperature (`$15^\\circ\\text{C}$`, `$280^\\circ\\text{S}$`) in valid LaTeX `$ ... $` or Unicode superscripts/degree symbols (`°C`, `°S`, `m³/kg`, `J/(kg·K)`).\n"
        "3. Every `\\frac{num}{den}` MUST have balanced `{}` braces. Balance all `\\left( ... \\right)` and `{}`.\n"
        "4. Preserve ALL exercise numbers (`7.`, `8.`, ..., `13.`), `Berilgan:`, `Echish:`, `Javob:`, exact textbook numbers, exact unit case (`MPa` vs `mPa`), and exact chemical names (`SO gazi` if printed `SO gazi`). NEVER solve, recalculate, simplify, invent, or omit any exercise, section, or formula.\n"
        "5. Use Uzbek Latin NFC (`Oʻ`/`Gʻ` U+02BB, `ʼ` U+02BC). Output ONLY the transcribed content."
    )
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Transcribe strip {strip_idx}/{strip_total} of page {page_id} verbatim as Markdown with valid LaTeX.",
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ],
        "temperature": 0.0,
        "repetition_penalty": 1.05 if attempt == 1 else 1.08,
        "presence_penalty": 0.10 if attempt == 1 else 0.25,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    validate_outgoing_payload(payload, allowed_model_id=ALLOWED_MODEL)

    t0 = time.perf_counter()
    in_t = out_t = 0
    served_model = model_id
    finish_reason = None
    aborted_reason = None
    chunks = []
    tail_buf = ""

    try:
        resp = get_session().post(
            api["chat_url"], json=payload, timeout=(15, 180), allow_redirects=False, stream=True,
        )
        if resp.status_code != 200:
            code = resp.status_code
            resp.close()
            _append_inference_audit(model_id, None, code, "http_error", time.perf_counter() - t0, 0, 0, error=f"HTTP_{code}")
            return None, [], {"input_tokens": 0, "output_tokens": 0}, f"HTTP_{code}"

        ctype = (resp.headers.get("Content-Type") or "").lower()
        try:
            if "text/event-stream" in ctype:
                checked = 0
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    ds = raw_line[5:].strip()
                    if ds == "[DONE]":
                        break
                    try:
                        evt = json.loads(ds)
                    except ValueError:
                        continue
                    if evt.get("model"):
                        served_model = evt["model"]
                    if evt.get("usage"):
                        u = evt["usage"]
                        in_t = int(u.get("prompt_tokens") or in_t)
                        out_t = int(u.get("completion_tokens") or out_t)
                    chs = evt.get("choices") or []
                    if chs:
                        if chs[0].get("finish_reason"):
                            finish_reason = chs[0]["finish_reason"]
                        piece = (chs[0].get("delta") or {}).get("content")
                        if piece:
                            chunks.append(piece)
                            tail_buf = (tail_buf + piece)[-768:]
                            checked += len(piece)
                            if checked >= 120:
                                checked = 0
                                lr = has_true_degeneration_loop(tail_buf)
                                if lr:
                                    aborted_reason = lr
                                    break
                raw_content = "".join(chunks)
            else:
                data = resp.json()
                served_model = data.get("model") or model_id
                u = data.get("usage") or {}
                in_t = int(u.get("prompt_tokens") or 0)
                out_t = int(u.get("completion_tokens") or 0)
                c0 = (data.get("choices") or [{}])[0]
                finish_reason = c0.get("finish_reason")
                raw_content = (c0.get("message") or {}).get("content") or ""
                aborted_reason = has_true_degeneration_loop(raw_content)
        finally:
            resp.close()

        lat = time.perf_counter() - t0
        if aborted_reason:
            _append_inference_audit(model_id, served_model, 200, "stream_aborted_loop", lat, in_t, out_t, finish_reason="stream_aborted", error=aborted_reason)
            return None, [], {"input_tokens": in_t, "output_tokens": out_t}, f"STREAM_ABORT:{aborted_reason}"

        _append_inference_audit(model_id, served_model, 200, "success", lat, in_t, out_t, finish_reason=finish_reason)
        if finish_reason != "stop":
            return None, [], {"input_tokens": in_t, "output_tokens": out_t}, f"INCOMPLETE:{finish_reason}"

        blocks = _parse_markdown_math_to_blocks(raw_content)
        if not blocks:
            return None, [], {"input_tokens": in_t, "output_tokens": out_t}, "EMPTY_STRIP_OUTPUT"

        errs = []
        for idx, blk in enumerate(blocks):
            btype, btxt = blk["type"], blk["text"]
            ui = inspect_unicode_encoding(btxt)
            if ui["has_fffd"] or ui["unknown_pua_count"] or ui["tall_math_pua_count"] or ui["symbol_pua_count"]:
                errs.append({"block_index": idx, "reason": "UNICODE_OR_SYMBOL_PUA"})
            for fe in validate_latex_formulas(btxt, block_type=btype):
                errs.append({"block_index": idx, "reason": fe})
            if btype == "table":
                for te in validate_table(btxt):
                    errs.append({"block_index": idx, "reason": f"TABLE:{te}"})

        return blocks, errs, {"input_tokens": in_t, "output_tokens": out_t}, None
    except Exception as exc:
        return None, [], {"input_tokens": in_t, "output_tokens": out_t}, f"{type(exc).__name__}: {str(exc)[:160]}"


def _call_zehnmind_vision_streaming(
    *,
    model_id: str,
    api: dict[str, Any],
    schema: dict[str, Any],
    validator: Any,
    page_id: int,
    user_payload: dict[str, Any],
    img_b64: str,
    max_tokens: int = 3584,
    attempt: int = 1,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, int], dict[str, int], str | None]:
    """Single guarded streaming Vision request to `zehnmind-26b-v41` with instant loop abort."""
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SOURCE_VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": json.dumps(user_payload, ensure_ascii=False)},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ],
        "temperature": 0.0,
        "repetition_penalty": 1.05 if attempt == 1 else 1.08,
        "presence_penalty": 0.15 if attempt == 1 else 0.30,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "source_vision_recovery",
                "strict": True,
                "schema": schema,
            },
        },
    }
    validate_outgoing_payload(payload, allowed_model_id=ALLOWED_MODEL)

    t0 = time.perf_counter()
    in_t = out_t = 0
    served_model = model_id
    finish_reason = None
    aborted_reason = None
    chunks = []
    tail_buf = ""

    try:
        resp = get_session().post(
            api["chat_url"],
            json=payload,
            timeout=(15, 240),
            allow_redirects=False,
            stream=True,
        )
        if resp.status_code != 200:
            lat = time.perf_counter() - t0
            code = resp.status_code
            resp.close()
            err = f"HTTP_{code}"
            _append_inference_audit(model_id, None, code, "http_error", lat, 0, 0, error=err)
            return None, [], {"input_tokens": 0, "output_tokens": 0}, {}, err

        ctype = (resp.headers.get("Content-Type") or "").lower()
        try:
            if "text/event-stream" in ctype:
                checked = 0
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    ds = raw_line[5:].strip()
                    if ds == "[DONE]":
                        break
                    try:
                        evt = json.loads(ds)
                    except ValueError:
                        continue
                    if evt.get("model"):
                        served_model = evt["model"]
                    if evt.get("usage"):
                        u = evt["usage"]
                        in_t = int(u.get("prompt_tokens") or in_t)
                        out_t = int(u.get("completion_tokens") or out_t)
                    chs = evt.get("choices") or []
                    if chs:
                        if chs[0].get("finish_reason"):
                            finish_reason = chs[0]["finish_reason"]
                        piece = (chs[0].get("delta") or {}).get("content")
                        if piece:
                            chunks.append(piece)
                            tail_buf = (tail_buf + piece)[-768:]
                            checked += len(piece)
                            if checked >= 120:
                                checked = 0
                                lr = has_true_degeneration_loop(tail_buf)
                                if lr:
                                    aborted_reason = lr
                                    break
                raw_content = "".join(chunks)
            else:
                data = resp.json()
                served_model = data.get("model") or model_id
                u = data.get("usage") or {}
                in_t = int(u.get("prompt_tokens") or 0)
                out_t = int(u.get("completion_tokens") or 0)
                c0 = (data.get("choices") or [{}])[0]
                finish_reason = c0.get("finish_reason")
                raw_content = (c0.get("message") or {}).get("content") or ""
                aborted_reason = has_true_degeneration_loop(raw_content)
        finally:
            resp.close()

        lat = time.perf_counter() - t0
        if aborted_reason:
            _append_inference_audit(model_id, served_model, 200, "stream_aborted_loop", lat, in_t, out_t, finish_reason="stream_aborted", error=aborted_reason)
            return None, [], {"input_tokens": in_t, "output_tokens": out_t}, {}, f"STREAM_ABORT:{aborted_reason}"

        _append_inference_audit(model_id, served_model, 200, "success", lat, in_t, out_t, finish_reason=finish_reason)
        if finish_reason != "stop":
            return None, [], {"input_tokens": in_t, "output_tokens": out_t}, {}, f"INCOMPLETE:{finish_reason}"

        parsed = json.loads(raw_content)
        validator.validate(parsed)
        vpage = next((p for p in parsed["pages"] if p["page"] == page_id), None)
        if vpage is None:
            return None, [], {"input_tokens": in_t, "output_tokens": out_t}, {}, "PAGE_ID_MISMATCH"

        clean_vblocks = []
        for blk in vpage.get("blocks", []):
            btype = blk["type"]
            btxt = normalize_text(blk["text"], block_type=btype)
            btxt, _ = decode_symbol_font_pua_simple(btxt)
            # Deterministic fix for unclosed display math `$$expr - prose` -> `$$expr$$` + prose
            if btype == "formula" and btxt.strip().startswith("$$") and btxt.count("$$") == 1:
                m_split = re.match(r"^(\$\$[^$]+?)(?:\s*[-–—]\s*(?:uch|gruntni|bu yerda|bogʻlangan|bog`langan).*)$", btxt.strip(), re.I)
                if m_split:
                    formula_part = m_split.group(1).rstrip() + "$$"
                    prose_part = btxt.strip()[len(m_split.group(1)):].lstrip(" -–—").strip()
                    clean_vblocks.append({"type": "formula", "text": formula_part})
                    if prose_part:
                        clean_vblocks.append({"type": "paragraph", "text": normalize_text(prose_part, block_type="paragraph")})
                    continue
            clean_vblocks.append({"type": btype, "text": btxt})

        vpage["blocks"] = clean_vblocks
        vpage["blocks"], v_struct = classify_page_blocks(vpage)

        v_errs = []
        for idx, blk in enumerate(vpage["blocks"]):
            btype = blk["type"]
            btxt = blk["text"]
            ui = inspect_unicode_encoding(btxt)
            if ui["has_fffd"] or ui["unknown_pua_count"] or ui["tall_math_pua_count"] or ui["symbol_pua_count"]:
                v_errs.append({"block_index": idx, "reason": "UNICODE_OR_SYMBOL_PUA"})
            for fe in validate_latex_formulas(btxt, block_type=btype):
                v_errs.append({"block_index": idx, "reason": fe})
            if btype == "table":
                for te in validate_table(btxt):
                    v_errs.append({"block_index": idx, "reason": f"TABLE:{te}"})

        return vpage, v_errs, {"input_tokens": in_t, "output_tokens": out_t}, v_struct, None
    except Exception as exc:
        return None, [], {"input_tokens": in_t, "output_tokens": out_t}, {}, f"{type(exc).__name__}: {str(exc)[:160]}"


def recover_page_source_aware(
    *,
    job_id: str,
    page_id: int,
    pdf_path: str,
    current_page_obj: dict[str, Any],
    ocr_text: str = "",
    document_sha256: str = "",
    allow_vision: bool = True,
    use_adaptive_thinking: bool = True,
    save_dir: Path | None = None,
    detected_reasons: tuple[str, ...] = (),
    ocr_context: dict | None = None,
    historical_candidate: dict | None = None,
) -> dict[str, Any]:
    """Run tiered source-aware recovery on a single page (Deterministic -> Native PDF Table -> ZehnMind V4.1 Vision).

    Never mutates original files; returns full provenance + before/after diagnostics.
    """
    started = time.perf_counter()
    model_id = validate_model(ALLOWED_MODEL, allowed_model_id=ALLOWED_MODEL)

    # Step 1: Deterministic normalization + 18-class block classification + simple Symbol PUA decode
    det_blocks = []
    transformations = []
    for blk in current_page_obj.get("blocks", []):
        btype = blk["type"]
        txt = normalize_text(blk["text"], block_type=btype)
        decoded_txt, sym_cnt = decode_symbol_font_pua_simple(txt)
        if sym_cnt > 0:
            txt = decoded_txt
            transformations.append(f"DECODED_INLINE_SYMBOL_PUA:{sym_cnt}")
        det_blocks.append({"type": btype, "text": txt})

    det_page = {
        "page": page_id,
        "blocks": det_blocks,
        "continues_from_previous": bool(current_page_obj.get("continues_from_previous", False)),
        "continues_to_next": bool(current_page_obj.get("continues_to_next", False)),
    }
    enriched_blocks, struct_counts = classify_page_blocks(det_page)
    det_page["blocks"] = enriched_blocks
    if struct_counts["false_headings_corrected"]:
        transformations.append(f"FALSE_HEADINGS_FIXED:{struct_counts['false_headings_corrected']}")

    # Resolve exact physical PDF page (handles +-1 cover-page offsets cleanly!)
    probe_cur = "\n".join(b.get("text", "") for b in det_page["blocks"])
    physical_page_id = resolve_matching_pdf_page(pdf_path, page_id, probe_cur)

    # Step 2: Detect ALL vector table regions (both PyMuPDF find_tables AND thin-rect grids!)
    native_tables = extract_native_pdf_tables_structured(pdf_path, physical_page_id)
    vector_regions = detect_vector_table_regions(pdf_path, physical_page_id)
    chem_diagram_regions = detect_chemical_diagram_regions(
        pdf_path, physical_page_id, save_crop_dir=(save_dir / "diagram_crops") if save_dir else None
    )
    table_blocks_idx = [i for i, b in enumerate(det_page["blocks"]) if b["type"] == "table"]
    repaired_tables_meta = []
    if native_tables and table_blocks_idx:
        if len(native_tables) == len(table_blocks_idx):
            for idx_pos, nt in zip(table_blocks_idx, native_tables):
                old_issues = validate_table_against_source(
                    det_page["blocks"][idx_pos]["text"], ocr_text=ocr_text, page_blocks=det_page["blocks"]
                )
                if old_issues and not nt["syntax_errors"]:
                    det_page["blocks"][idx_pos]["text"] = nt["markdown"]
                    det_page["blocks"][idx_pos]["table_structure"] = {
                        "row_count": nt["row_count"],
                        "column_count": nt["column_count"],
                        "cells": nt["cells"],
                        "bbox": nt["bbox"],
                    }
                    repaired_tables_meta.append(nt)
                    transformations.append(f"NATIVE_PDF_TABLE_RECONSTRUCTED:table_{nt['table_index']}")

    def _ensure_all_vector_tables_accounted(page_dict: dict[str, Any]) -> dict[str, Any]:
        """Enforce multi-table accounting: if vector PDF borders show N tables (e.g. p.280 has
        4-Kichik guruhlar + 3-jadval) and the recovered blocks omitted a bordered table,
        append its deterministic vector-reconstructed caption + Markdown table cleanly."""
        if not vector_regions:
            t_cnt = sum(1 for b in page_dict.get("blocks", []) if b["type"] == "table")
            return {"expected_tables": t_cnt, "recovered_tables": t_cnt, "all_accounted": True}

        existing_tables_text = "\n".join(
            b["text"].casefold() for b in page_dict.get("blocks", []) if b["type"] == "table"
        )
        added = 0
        for reg in vector_regions:
            rt = reg.get("reconstructed_table")
            if not rt:
                continue
            # Check if this vector table's key cell/header tokens already exist in any recovered table block
            probe_tokens = [
                tok.casefold()
                for row in ([rt["headers"]] + rt["rows"][:2])
                for cell in row
                for tok in re.findall(r"[A-Za-z\u0400-\u052F\u02BB\u02BC]{4,}", cell)
            ][:6]
            already_present = bool(probe_tokens) and sum(1 for t in probe_tokens if t in existing_tables_text) >= max(2, len(probe_tokens) // 2)
            if not already_present:
                if rt.get("caption"):
                    page_dict["blocks"].append({
                        "type": "caption",
                        "text": rt["caption"],
                        "structural_role": "TABLE_CAPTION",
                        "is_section_boundary": False,
                    })
                page_dict["blocks"].append({
                    "type": "table",
                    "text": rt["markdown"],
                    "structural_role": "TABLE",
                    "is_section_boundary": False,
                    "table_structure": {
                        "row_count": rt["row_count"],
                        "column_count": rt["column_count"],
                        "cells": rt["cells"],
                        "bbox": rt["bbox"],
                    },
                })
                existing_tables_text += "\n" + rt["markdown"].casefold()
                transformations.append(f"SECONDARY_VECTOR_TABLE_RESTORED:table_{rt['table_index']}")
                added += 1

        rec_cnt = sum(1 for b in page_dict.get("blocks", []) if b["type"] == "table")
        return {
            "expected_tables": len(vector_regions),
            "recovered_tables": rec_cnt,
            "secondary_tables_restored": added,
            "all_accounted": rec_cnt >= len(vector_regions),
        }

    # Step 3: Re-validate after deterministic + native PDF geometry fixes (including ALL-BLOCK Scientific + Chemical Integrity!)
    native_pdf_text = ""
    page_bbox = [0.0, 0.0, 0.0, 0.0]
    if pdf_path and Path(pdf_path).is_file():
        try:
            _d = pymupdf.open(str(pdf_path))
            try:
                _pg = _d.load_page(physical_page_id - 1)
                native_pdf_text = _pg.get_text("text") or ""
                page_bbox = [0.0, 0.0, round(float(_pg.rect.width), 2), round(float(_pg.rect.height), 2)]
            finally:
                _d.close()
        except Exception:
            pass

    initial_sci_audit = evaluate_scientific_integrity(
        det_page, raw_ocr_text=ocr_text, native_pdf_text=native_pdf_text
    )
    initial_chem_audit = evaluate_chemical_integrity(
        det_page, embedded_image_count=len(chem_diagram_regions), raw_ocr_text=ocr_text
    )
    title_block_info = verify_repeated_engineering_title_block(pdf_path, physical_page_id)
    initial_eng_audit = evaluate_engineering_integrity(
        det_page, pdf_path=pdf_path, physical_page_id=physical_page_id
    )

    remaining_errors = []
    for idx, blk in enumerate(det_page["blocks"]):
        btype = blk["type"]
        txt = blk["text"]
        u_info = inspect_unicode_encoding(txt)
        if u_info["has_fffd"] or u_info["unknown_pua_count"] or u_info["tall_math_pua_count"] or u_info["symbol_pua_count"]:
            remaining_errors.append({"block_index": idx, "reason": "UNICODE_OR_SYMBOL_PUA", "detail": str(u_info["sample_codepoints"])})
        for fe in validate_latex_formulas(txt, block_type=btype):
            remaining_errors.append({"block_index": idx, "reason": fe})
        if btype == "table":
            for te in validate_table(txt):
                remaining_errors.append({"block_index": idx, "reason": f"TABLE:{te}"})
        for cf in detect_corruption(txt, block_type=btype):
            if cf in {"REPLACEMENT_CHARACTER", "PRIVATE_USE_CHARACTER", "INVALID_CONTROL_CHARACTER", "MOJIBAKE_CORRUPTION", "LITERAL_NEWLINE_ARTIFACT"}:
                remaining_errors.append({"block_index": idx, "reason": cf})

    # Add scientific + chemical + engineering integrity & content completeness errors (deduplicated)
    _seen_init = {(e.get("block_index"), e.get("reason")) for e in remaining_errors}
    for sf in initial_sci_audit["flags"] + initial_chem_audit["flags"] + initial_eng_audit["flags"]:
        if sf["reason"] in {"CHEMICAL_FORMULA_SOURCE_CHECK", "UNIT_CASE_INCONSISTENCY_REVIEW"} and not initial_sci_audit["has_critical_error"]:
            continue
        k = (sf.get("block_index"), sf.get("reason"))
        if k not in _seen_init:
            _seen_init.add(k)
            remaining_errors.append(sf)

    # Step 3b: Native PDF Geometry Engineering Recovery (0 API tokens when native PDF text & tables are clean!)
    eng_recovered_meta: dict[str, Any] | None = None
    if (
        (initial_eng_audit["has_critical_engineering_error"] or title_block_info.get("verified_repeated"))
        and not initial_chem_audit["has_critical_chemical_error"]
        and pdf_path
        and Path(pdf_path).is_file()
    ):
        eng_blocks, eng_ok = _extract_native_pdf_engineering_page(
            pdf_path, physical_page_id, native_tables, title_block_info
        )
        if eng_ok and eng_blocks:
            eng_page = {
                "page": page_id,
                "blocks": eng_blocks,
                "continues_from_previous": bool(current_page_obj.get("continues_from_previous", False)),
                "continues_to_next": bool(current_page_obj.get("continues_to_next", False)),
            }
            eng_page["blocks"], eng_struct = classify_page_blocks(eng_page)
            # Extract native PDF parameter values from the exact geometry-reconstructed page so
            # genuine author inconsistencies (e.g. T1/T3 swapped in PDF) are verified against source!
            nat_tvals, nat_pvals = extract_parameter_assignments(eng_page)
            eng_post_audit = evaluate_engineering_integrity(
                eng_page,
                pdf_path=pdf_path,
                physical_page_id=physical_page_id,
                native_table_vals=nat_tvals,
                native_text_vals=nat_pvals,
            )
            eng_post_sci = evaluate_scientific_integrity(
                eng_page, raw_ocr_text=native_pdf_text, native_pdf_text=native_pdf_text
            )
            eng_post_errs = []
            for b_i, blk in enumerate(eng_page["blocks"]):
                bt, bx = blk["type"], blk["text"]
                for fe in validate_latex_formulas(bx, block_type=bt):
                    eng_post_errs.append({"block_index": b_i, "reason": fe})
                if bt == "table":
                    for te in validate_table(bx):
                        eng_post_errs.append({"block_index": b_i, "reason": f"TABLE:{te}"})
            for ef in eng_post_audit["flags"]:
                eng_post_errs.append(ef)
            for sf in eng_post_sci["flags"]:
                if sf["reason"] not in {"CHEMICAL_FORMULA_SOURCE_CHECK", "UNIT_CASE_INCONSISTENCY_REVIEW", "CONTENT_COMPLETENESS_LOSS"}:
                    eng_post_errs.append(sf)

            if not eng_post_errs:
                det_page = eng_page
                struct_counts = eng_struct
                remaining_errors = []
                if title_block_info.get("verified_repeated"):
                    transformations.append(
                        f"ENGINEERING_TITLE_BLOCK_REMOVED:pages={title_block_info['confirmed_on_pages']}"
                    )
                if any(nt.get("header_hierarchy") for nt in native_tables):
                    transformations.append("MULTILEVEL_ENGINEERING_TABLE_RECONSTRUCTED")
                transformations.append("NATIVE_PDF_ENGINEERING_GEOMETRY_RECOVERED")
                eng_recovered_meta = {
                    "is_engineering_page": True,
                    "ocr_page": page_id,
                    "physical_pdf_page": physical_page_id,
                    "recovery_method": "native_pdf_engineering_geometry",
                    "removed_title_blocks": [title_block_info] if title_block_info.get("verified_repeated") else [],
                    "multilevel_tables": [
                        {
                            "table_index": nt["table_index"],
                            "row_count": nt["row_count"],
                            "column_count": nt["column_count"],
                            "bbox": nt["bbox"],
                            "header_hierarchy": nt.get("header_hierarchy"),
                        }
                        for nt in native_tables
                    ],
                    "numerical_consistency": eng_post_audit["numerical_consistency"],
                    "initial_engineering_counts": initial_eng_audit["counts"],
                    "final_engineering_counts": eng_post_audit["counts"],
                }

    # Step 3c: Deterministic Mixed-Layout / Borderless-Table / Truncated-Table Geometry Recovery
    # Triggered when horizontal column interleaving, missed tables, or severe table truncation (<0.72 coverage) occurs!
    mixed_layout_meta: dict[str, Any] | None = None
    det_nonws_chars = sum(len(re.sub(r"[\s|:-]+", "", b.get("text", ""))) for b in det_page["blocks"])
    nat_nonws_chars = len(re.sub(r"\s+", "", native_pdf_text or ""))
    has_horiz_interleave = any(
        "HORIZONTAL_COLUMN_MERGE_REVIEW" in detect_corruption(b["text"], block_type=b["type"])
        for b in det_page["blocks"]
    )
    severe_truncation = nat_nonws_chars >= 400 and (det_nonws_chars / max(1, nat_nonws_chars)) < 0.72
    missed_vector_tables = (len(vector_regions) > len(table_blocks_idx)) or (len(native_tables) > len(table_blocks_idx))

    if (
        eng_recovered_meta is None
        and not initial_chem_audit["has_critical_chemical_error"]
        and (has_horiz_interleave or severe_truncation or missed_vector_tables)
        and pdf_path
        and Path(pdf_path).is_file()
    ):
        ml_blocks, ml_info, ml_ok = _extract_native_pdf_mixed_layout_page(
            pdf_path, physical_page_id, native_tables, vector_regions
        )
        if ml_ok and ml_blocks:
            ml_page = {
                "page": page_id,
                "blocks": ml_blocks,
                "continues_from_previous": bool(current_page_obj.get("continues_from_previous", False)),
                "continues_to_next": bool(current_page_obj.get("continues_to_next", False)),
            }
            ml_page["blocks"], ml_struct = classify_page_blocks(ml_page)
            ml_errs = []
            for b_i, blk in enumerate(ml_page["blocks"]):
                bt, bx = blk["type"], blk["text"]
                for fe in validate_latex_formulas(bx, block_type=bt):
                    ml_errs.append({"block_index": b_i, "reason": fe})
                if bt == "table":
                    for te in validate_table(bx):
                        ml_errs.append({"block_index": b_i, "reason": f"TABLE:{te}"})
            if not ml_errs:
                det_page = ml_page
                struct_counts = ml_struct
                remaining_errors = []
                transformations.append(
                    f"NATIVE_PDF_MIXED_LAYOUT_RECONSTRUCTED:tables={ml_info['reconstructed_table_count']},cov={ml_info['source_coverage_ratio']}"
                )
                mixed_layout_meta = {
                    "is_mixed_layout": ml_info["is_mixed_layout"],
                    "region_types": ml_info["region_types"],
                    "bordered_table_count": ml_info["bordered_table_count"],
                    "borderless_table_count": ml_info["borderless_table_count"],
                    "multi_column_prose_count": ml_info["multi_column_prose_count"],
                    "full_width_heading_count": ml_info["full_width_heading_count"],
                    "reconstructed_table_count": ml_info["reconstructed_table_count"],
                    "source_coverage_ratio": ml_info["source_coverage_ratio"],
                    "previous_coverage_ratio": round(det_nonws_chars / max(1, nat_nonws_chars), 3),
                    "had_horizontal_interleaving": has_horiz_interleave,
                    "had_severe_truncation": severe_truncation,
                    "recovery_method": "native_pdf_mixed_layout_geometry",
                }

    from uzbek_corpus.pipeline.semantic_recovery import (
        SEMANTIC_FLAGS, load_semantic_evidence, native_page_matches, recover_semantic_block, verify_native_continuity,
    )

    semantic_flags = SEMANTIC_FLAGS.intersection(detected_reasons)
    semantic_result = None
    semantic_evidence = None
    semantic_verified = False
    if semantic_flags and pdf_path and physical_page_id == page_id:
        try:
            semantic_evidence = load_semantic_evidence(pdf_path, physical_page_id, ocr_context)
        except (OSError, ValueError, RuntimeError, IndexError):
            pass
    if semantic_evidence and not remaining_errors:
        if native_page_matches(det_page, semantic_evidence):
            transformations.append("NATIVE_ORDERED_PAGE_MATCH")
            semantic_verified = True
        elif allow_vision and use_adaptive_thinking:
            semantic_result = recover_semantic_block(
                job_id=job_id, doc_sha=document_sha256, page=det_page, original=current_page_obj,
                raw_ocr=ocr_text, flags=semantic_flags, evidence=semantic_evidence,
                crop=lambda bbox: _render_pdf_clip_b64(pdf_path, physical_page_id, tuple(bbox), max_side=1000)[0],
            )
            if semantic_result and semantic_result["page_obj"]:
                repaired = semantic_result["page_obj"]
                if native_page_matches(repaired, semantic_evidence):
                    semantic_verified = True
                    transformations.append("SOURCE_MATCHED_SEMANTIC_BLOCK")
                elif semantic_result.get("accepted") and not any(
                    detect_corruption(b["text"], block_type=b.get("type", "paragraph"))
                    for b in repaired.get("blocks", [])
                ):
                    semantic_verified = True
                    transformations.append("SOURCE_CROP_VERIFIED_SEMANTIC_BLOCK")
                det_page = repaired
        if semantic_verified and "CONTINUITY_MISMATCH" in semantic_flags:
            semantic_verified = verify_native_continuity(det_page, semantic_evidence)
            if semantic_verified:
                transformations.append("SOURCE_VERIFIED_PAGE_CONTINUITY")

    # Queue flags are part of the evidence even when syntax validators find no errors.
    if semantic_flags and not semantic_verified and not mixed_layout_meta:
        remaining_errors.extend({"reason": flag} for flag in sorted(semantic_flags)
                                if not any(e["reason"] == flag for e in remaining_errors))
        remaining_errors.append({"reason": "SEMANTIC_SOURCE_UNRESOLVED"})

    if not remaining_errors or not allow_vision:
        tbl_acct = _ensure_all_vector_tables_accounted(det_page)
        status = "SOURCE_VERIFIED" if (not remaining_errors and tbl_acct["all_accounted"] and (repaired_tables_meta or eng_recovered_meta or mixed_layout_meta or transformations)) else (
            "STRUCTURALLY_VALID" if not remaining_errors else "RECOVERY_PENDING"
        )
        det_method = (
            "source_grounded_semantic" if semantic_result and semantic_result["accepted"]
            else "native_pdf_mixed_layout_geometry" if mixed_layout_meta
            else ("native_pdf_engineering_geometry" if eng_recovered_meta
                  else ("native_pdf_and_deterministic" if repaired_tables_meta else "deterministic"))
        )
        out = {
            "job_id": job_id,
            "document_sha256": document_sha256,
            "page": page_id,
            "physical_pdf_page": physical_page_id,
            "pdf_path": pdf_path,
            "method": det_method,
            "processing_method": det_method,
            "worker_version": "k14-source-recovery-v41",
            "served_model_id": model_id if semantic_result else "deterministic_local_no_llm",
            "inference_model_id": model_id if semantic_result and semantic_result["accepted"] else None,
            "recovery_candidate_id": f"{job_id}:p{page_id}:{det_method}",
            "status": status,
            "transformations": transformations,
            "structure_counts": struct_counts,
            "table_accounting": tbl_acct,
            "repaired_tables": [
                {"table_index": t["table_index"], "row_count": t["row_count"], "column_count": t["column_count"]}
                for t in (native_tables if (eng_recovered_meta or mixed_layout_meta) else repaired_tables_meta)
            ],
            "remaining_errors": remaining_errors,
            "page_obj": det_page,
            "usage": semantic_result["usage"] if semantic_result else {"input_tokens": 0, "output_tokens": 0},
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        if semantic_result:
            out["semantic_recovery"] = {k: v for k, v in semantic_result.items() if k != "page_obj"}
            out["last_error"] = semantic_result["error"]
        if semantic_evidence and allow_vision and use_adaptive_thinking and status in {"SOURCE_VERIFIED", "STRUCTURALLY_VALID"}:
            from uzbek_corpus.pipeline.milestone_source import heading_evidence
            from uzbek_corpus.pipeline.semantic_recovery import adjudicate_grounded_heading

            heading_page = {**det_page, "blocks": current_page_obj["blocks"]}
            verdicts, _ = heading_evidence(pdf_path, [heading_page], {})
            decision = adjudicate_grounded_heading(job_id=job_id, doc_sha=document_sha256, page=heading_page,
                                                   evidence=semantic_evidence, source_verdicts=verdicts)
            if decision:
                out["boundary_adjudication"] = decision
                if decision["accepted"] and status == "SOURCE_VERIFIED":
                    det_page["verified_section_boundaries"] = [decision]
                out["usage"] = {k: (out["usage"].get(k) or 0) + (decision["usage"].get(k) or 0)
                                for k in out["usage"].keys() | decision["usage"].keys()}
        if eng_recovered_meta is not None:
            out["engineering_provenance"] = eng_recovered_meta
        if mixed_layout_meta is not None:
            out["layout_provenance"] = mixed_layout_meta
        if save_dir is not None:
            atomic_json(save_dir / f"page_{page_id}_recovered.json", out, fsync=True)
        return out

    # Step 4: Level-3 Adaptive Thinking Source-Aware Adjudication & Targeted 300-DPI Vision Recovery (ZehnMind V4.1 ONLY)
    api = load_api_config()
    schema = load_schema()
    validator = get_schema_validator()

    err_summary = sorted({e["reason"] for e in remaining_errors})
    level_plan = classify_processing_level(err_summary)
    thinking_adjudication: dict[str, Any] | None = None
    total_in = total_out = 0

    if use_adaptive_thinking and level_plan["level"] == "LEVEL_3":
        adj = adjudicate_complex_page(
            job_id=job_id,
            document_sha256=document_sha256,
            page_id=page_id,
            raw_ocr_text=ocr_text,
            primary_candidate=current_page_obj,
            deterministic_candidate=det_page,
            detected_flags=remaining_errors,
            native_pdf_text=native_pdf_text,
            layout_metadata={"physical_pdf_page": physical_page_id, "vector_tables": len(vector_regions), "chem_diagrams": len(chem_diagram_regions)},
            neighbor_context=json.dumps(ocr_context or {}, ensure_ascii=False),
            previous_recovery=historical_candidate,
            log_telemetry=True,
        )
        thinking_adjudication = adj
        total_in += adj["usage"]["input_tokens"]
        total_out += adj["usage"]["output_tokens"]
        # If ZehnMind V4.1 adjudicated ACCEPT_CANDIDATE AND independent verification APPROVED it, accept cleanly!
        if (adj["ok"] and adj["independent_verification"].get("approved")
                and not semantic_flags and adj["decision"].get("selected_candidate") == "deterministic"
                and _ensure_all_vector_tables_accounted(det_page)["all_accounted"]):
            tbl_acct = _ensure_all_vector_tables_accounted(det_page)
            out = {
                "job_id": job_id,
                "document_sha256": document_sha256,
                "page": page_id,
                "physical_pdf_page": physical_page_id,
                "pdf_path": pdf_path,
                "method": "adaptive_thinking_adjudicated_accept",
                "processing_method": "adaptive_thinking_adjudicated_accept",
                "worker_version": "k14-source-recovery-v41",
                "served_model_id": adj["model_id"],
                "inference_model_id": adj["model_id"],
                "recovery_candidate_id": f"{job_id}:p{page_id}:adaptive_thinking_adjudicated_accept",
                "status": "SOURCE_VERIFIED",
                "transformations": transformations + ["ADAPTIVE_THINKING_ACCEPTED_AFTER_INDEPENDENT_VERIFICATION"],
                "structure_counts": struct_counts,
                "table_accounting": tbl_acct,
                "adaptive_thinking": {
                    "level": level_plan["level"],
                    "task_type": level_plan["task_type"],
                    "thinking_mode_used": adj["thinking_mode_used"],
                    "decision": adj["decision"],
                    "independent_verification": adj["independent_verification"],
                },
                "remaining_errors": [],
                "page_obj": det_page,
                "usage": adj["usage"],
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }
            if save_dir is not None:
                atomic_json(save_dir / f"page_{page_id}_recovered.json", out, fsync=True)
            return out

    formula_err_count = sum(
        1 for e in remaining_errors
        if any(k in e["reason"] for k in ("FRAC", "MATH", "FORMULA", "LATEX", "SYMBOL_PUA", "BROKEN_EQUATION", "SCIENTIFIC_NOTATION", "MEASUREMENT_UNIT", "TEMPERATURE_DEGREE", "EQUATION_NUMBER", "CONTENT_COMPLETENESS"))
    )
    formula_blk_count = sum(1 for b in det_page["blocks"] if b["type"] == "formula")
    has_completeness_loss = any(e["reason"] in {"CONTENT_COMPLETENESS_LOSS", "EXERCISE_CONTENT_INCOMPLETE", "EQUATION_NUMBER_MISSING"} for e in remaining_errors)
    is_chemical_recovery = initial_chem_audit["has_critical_chemical_error"]
    is_dense_math_page = (formula_err_count >= 5) or (formula_blk_count >= 10) or has_completeness_loss or is_chemical_recovery

    last_err = None
    best_vis_page = None
    best_vis_errors = remaining_errors
    img_sz = [0, 0]
    method_used = "zehnmind_v41_vision_300dpi"
    formula_accounting: dict[str, Any] = {}

    def _run_horizontal_strip_vision(num_strips: int = 2, chemical_mode: bool = False) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, int]]:
        nonlocal total_in, total_out, last_err, method_used, formula_accounting
        doc_tmp = pymupdf.open(str(pdf_path))
        try:
            page_w = float(doc_tmp.load_page(physical_page_id - 1).rect.width)
        finally:
            doc_tmp.close()

        strips = compute_horizontal_strip_cuts(pdf_path, physical_page_id, num_strips=num_strips)
        merged_blocks = []
        merged_struct = {"true_section_headings": 0, "false_headings_corrected": 0, "captions_reclassified": 0}
        strips_ok = 0
        for s_idx, (y0, y1) in enumerate(strips):
            s_b64, _ = _render_pdf_clip_b64(pdf_path, physical_page_id, clip_rect=(0.0, y0, page_w, y1), dpi=VISION_RECOVERY_DPI)
            s_blocks = None
            s_errs = None
            for att in range(1, MAX_VISION_ATTEMPTS + 1):
                if chemical_mode:
                    sb, se, u, err = _call_zehnmind_chemical_vision_strip(
                        model_id=model_id, api=api, page_id=page_id,
                        strip_idx=s_idx + 1, strip_total=len(strips),
                        img_b64=s_b64, max_tokens=2560, attempt=att,
                    )
                else:
                    sb, se, u, err = _call_zehnmind_vision_markdown_strip(
                        model_id=model_id, api=api, page_id=page_id,
                        strip_idx=s_idx + 1, strip_total=len(strips),
                        img_b64=s_b64, max_tokens=2048, attempt=att,
                    )
                total_in += u["input_tokens"]
                total_out += u["output_tokens"]
                if err:
                    last_err = err
                if sb is not None:
                    if s_blocks is None or len(se) < len(s_errs or [1] * 99):
                        s_blocks, s_errs = sb, se
                    if not se:
                        break
            if s_blocks is None:
                return None, remaining_errors, merged_struct
            strips_ok += 1
            merged_blocks.extend(s_blocks)

        full_page = {
            "page": page_id,
            "blocks": merged_blocks,
            "continues_from_previous": bool(current_page_obj.get("continues_from_previous", False)),
            "continues_to_next": bool(current_page_obj.get("continues_to_next", False)),
        }
        full_page["blocks"], merged_struct = classify_page_blocks(full_page)
        all_errs = []
        for idx, blk in enumerate(full_page["blocks"]):
            btype = blk["type"]
            btxt = blk["text"]
            ui = inspect_unicode_encoding(btxt)
            if ui["has_fffd"] or ui["unknown_pua_count"] or ui["tall_math_pua_count"] or ui["symbol_pua_count"]:
                all_errs.append({"block_index": idx, "reason": "UNICODE_OR_SYMBOL_PUA"})
            for fe in validate_latex_formulas(btxt, block_type=btype):
                all_errs.append({"block_index": idx, "reason": fe})
            if btype == "table":
                for te in validate_table(btxt):
                    all_errs.append({"block_index": idx, "reason": f"TABLE:{te}"})

        method_used = f"zehnmind_v41_chemical_vision_300dpi_strips_{len(strips)}" if chemical_mode else f"zehnmind_v41_vision_300dpi_strips_{len(strips)}"
        formula_accounting = {
            "strip_split_used": True,
            "strips_total": len(strips),
            "strips_completed": strips_ok,
            "formula_blocks_recovered": sum(1 for b in full_page["blocks"] if b["type"] == "formula"),
        }
        return full_page, all_errs, merged_struct

    def _run_hybrid_chemical_crop_recovery() -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, int]]:
        """K14 Hybrid Chemical Recovery: combine clean native PDF prose + bold headings
        with targeted 300-DPI per-diagram Vision crops via `zehnmind-26b-v41` ONLY,
        interleaved in exact vertical reading order with full diagram provenance."""
        nonlocal total_in, total_out, last_err, method_used, formula_accounting
        native_items, native_ok = _extract_native_pdf_prose_blocks(pdf_path, physical_page_id)
        if not native_ok or not chem_diagram_regions:
            return None, remaining_errors, {}

        doc_tmp = pymupdf.open(str(pdf_path))
        try:
            pg_rect = doc_tmp.load_page(physical_page_id - 1).rect
            page_w, page_h = float(pg_rect.width), float(pg_rect.height)
        finally:
            doc_tmp.close()

        combined_items: list[dict[str, Any]] = list(native_items)
        # Run isolated ARM64 MolScribe + RDKit OCSR once across all 300-DPI crops on this page
        crop_paths = [reg["crop_image_path"] for reg in chem_diagram_regions if reg.get("crop_image_path")]
        ocsr_batch = run_molscribe_ocsr_on_crops(crop_paths) if crop_paths else {"available": False, "diagrams": []}
        ocsr_by_path = {
            d.get("crop_path"): d for d in (ocsr_batch.get("diagrams") or []) if isinstance(d, dict)
        }
        if ocsr_batch.get("available"):
            transformations.append(f"LOCAL_OCSR_MOLSCRIBE_RDKIT_EXECUTED:{len(ocsr_by_path)}_crops")
        diagrams_ok = 0
        for d_idx, reg in enumerate(chem_diagram_regions):
            x0, y0, x1, y1 = reg["bbox"]
            pad = 6.0
            clip = (max(0.0, x0 - pad), max(0.0, y0 - pad), min(page_w, x1 + pad), min(page_h, y1 + pad))
            crop_b64, _ = _render_pdf_clip_b64(pdf_path, physical_page_id, clip_rect=clip, dpi=VISION_RECOVERY_DPI)
            ocsr_for_crop = ocsr_by_path.get(reg.get("crop_image_path"))
            if ocsr_for_crop:
                reg["ocsr_analysis"] = ocsr_for_crop

            # Collect nearest adjacent prose paragraph(s) for accurate Uzbek compound naming context
            d_mid = (y0 + y1) / 2.0
            adj = sorted(native_items, key=lambda it: abs(it["y_mid"] - d_mid))[:2]
            ctx_snip = " | ".join(it["block"]["text"][:150] for it in adj)

            best_txt = None
            best_errs = None
            for att in range(1, MAX_VISION_ATTEMPTS + 1):
                d_txt, d_errs, u, err = _call_zehnmind_chemical_diagram_crop(
                    model_id=model_id,
                    api=api,
                    page_id=page_id,
                    diagram_idx=d_idx + 1,
                    diagram_total=len(chem_diagram_regions),
                    img_b64=crop_b64,
                    surrounding_context=ctx_snip,
                    ocsr_hints=ocsr_for_crop,
                    max_tokens=512,
                    attempt=att,
                )
                total_in += u["input_tokens"]
                total_out += u["output_tokens"]
                if err:
                    last_err = err
                if d_txt is not None:
                    if best_txt is None or len(d_errs) < len(best_errs or [1] * 99):
                        best_txt, best_errs = d_txt, d_errs
                    if not d_errs:
                        break

            if best_txt is None:
                return None, remaining_errors, {}

            diagrams_ok += 1
            blk_obj = {
                "type": "paragraph",
                "text": best_txt,
                "diagram_provenance": {
                    "diagram_index": reg["diagram_index"],
                    "xref": reg["xref"],
                    "bbox": reg["bbox"],
                    "crop_image_path": reg.get("crop_image_path"),
                    "ocsr_engine": ocsr_batch.get("engine") if ocsr_batch.get("available") else None,
                    "ocsr_analysis": ocsr_for_crop,
                },
            }
            combined_items.append({
                "y0": y0,
                "y1": y1,
                "y_mid": d_mid,
                "block": blk_obj,
            })

        combined_items.sort(key=lambda it: (it["y_mid"], it["y0"]))
        merged_blocks = [it["block"] for it in combined_items]
        full_page = {
            "page": page_id,
            "blocks": merged_blocks,
            "continues_from_previous": bool(current_page_obj.get("continues_from_previous", False)),
            "continues_to_next": bool(current_page_obj.get("continues_to_next", False)),
        }
        full_page["blocks"], merged_struct = classify_page_blocks(full_page)
        all_errs = []
        for idx, blk in enumerate(full_page["blocks"]):
            btype, btxt = blk["type"], blk["text"]
            ui = inspect_unicode_encoding(btxt)
            if ui["has_fffd"] or ui["unknown_pua_count"] or ui["tall_math_pua_count"] or ui["symbol_pua_count"]:
                all_errs.append({"block_index": idx, "reason": "UNICODE_OR_SYMBOL_PUA"})
            for fe in validate_latex_formulas(btxt, block_type=btype):
                all_errs.append({"block_index": idx, "reason": fe})
            if btype == "table":
                for te in validate_table(btxt):
                    all_errs.append({"block_index": idx, "reason": f"TABLE:{te}"})

        method_used = f"zehnmind_v41_chemical_hybrid_crops_{diagrams_ok}"
        formula_accounting = {
            "strip_split_used": False,
            "diagram_crops_total": len(chem_diagram_regions),
            "diagram_crops_completed": diagrams_ok,
            "strips_total": len(chem_diagram_regions),
            "strips_completed": diagrams_ok,
            "formula_blocks_recovered": diagrams_ok,
        }
        transformations.append(f"CHEMICAL_HYBRID_NATIVE_PROSE_AND_{diagrams_ok}_DIAGRAM_CROPS")
        return full_page, all_errs, merged_struct

    if is_chemical_recovery and chem_diagram_regions:
        hc_page, hc_errs, hc_struct = _run_hybrid_chemical_crop_recovery()
        if hc_page is not None:
            best_vis_page = hc_page
            best_vis_errors = hc_errs
            struct_counts = hc_struct
        else:
            sp_page, sp_errs, sp_struct = _run_horizontal_strip_vision(num_strips=2, chemical_mode=True)
            if sp_page is not None:
                best_vis_page, best_vis_errors, struct_counts = sp_page, sp_errs, sp_struct
    elif is_dense_math_page:
        # Adaptive horizontal strip splitting directly on dense mathematical / chemical / incomplete scientific pages!
        n_strips = 2 if is_chemical_recovery else (3 if (formula_blk_count >= 16 or (has_completeness_loss and len(native_pdf_text) >= 1800)) else 2)
        sp_page, sp_errs, sp_struct = _run_horizontal_strip_vision(num_strips=n_strips, chemical_mode=is_chemical_recovery)
        if sp_page is not None:
            best_vis_page = sp_page
            best_vis_errors = sp_errs
            struct_counts = sp_struct
    else:
        img_b64, img_sz = _render_pdf_page_b64(pdf_path, physical_page_id, dpi=VISION_RECOVERY_DPI)
        corrupted_block_idxs = {e["block_index"] for e in remaining_errors if "block_index" in e}
        prose_anchors = [
            f"[{b['type']}] {b['text'][:240]}"
            for idx, b in enumerate(det_page["blocks"])
            if idx not in corrupted_block_idxs
            and b["type"] in {"paragraph", "heading", "caption", "list"}
            and "\\frac" not in b["text"]
            and "\\left" not in b["text"]
        ]
        user_payload = {
            "page": page_id,
            "instruction": (
                "Transcribe this 300-DPI page image completely and accurately in natural reading order. "
                "Restore every mathematical formula in valid LaTeX ($...$ inline, $$...$$ display) and "
                "every table in valid Markdown. Never repeat formulas or lines."
            ),
            "detected_issues": err_summary,
        }
        if prose_anchors:
            user_payload["clean_prose_anchors_only"] = "\n".join(prose_anchors)[:1800]

        for attempt in range(1, MAX_VISION_ATTEMPTS + 1):
            vp, ve, u, vs, err = _call_zehnmind_vision_streaming(
                model_id=model_id, api=api, schema=schema, validator=validator,
                page_id=page_id, user_payload=user_payload, img_b64=img_b64,
                max_tokens=4096, attempt=attempt,
            )
            total_in += u["input_tokens"]
            total_out += u["output_tokens"]
            if err:
                last_err = err
                if "STREAM_ABORT" in err or "INCOMPLETE" in err:
                    # Escalate immediately to adaptive 2-strip horizontal splitting!
                    sp_page, sp_errs, sp_struct = _run_horizontal_strip_vision(num_strips=2)
                    if sp_page is not None and (best_vis_page is None or len(sp_errs) < len(best_vis_errors)):
                        best_vis_page, best_vis_errors, struct_counts = sp_page, sp_errs, sp_struct
                    break
                continue
            if vp is not None:
                if best_vis_page is None or len(ve) < len(best_vis_errors):
                    best_vis_page = vp
                    best_vis_errors = ve
                    struct_counts = vs
                if not ve:
                    break

    final_page = best_vis_page if best_vis_page is not None else det_page
    final_errs = list(best_vis_errors) if best_vis_page is not None else list(remaining_errors)

    # Enforce multi-table accounting on final_page (e.g. restore omitted 3-jadval on p.280!)
    tbl_acct = _ensure_all_vector_tables_accounted(final_page)
    if tbl_acct.get("secondary_tables_restored", 0) > 0:
        final_page["blocks"], struct_counts = classify_page_blocks(final_page)

    # Post-recovery All-Block Scientific + Chemical Integrity & Source Coverage verification (Section 13!)
    final_sci_audit = evaluate_scientific_integrity(
        final_page, raw_ocr_text=ocr_text if physical_page_id == page_id else native_pdf_text, native_pdf_text=native_pdf_text
    )
    final_chem_audit = evaluate_chemical_integrity(
        final_page, embedded_image_count=len(chem_diagram_regions), raw_ocr_text=ocr_text
    )
    uncertainty_notes = []
    seen_fe = {(e.get("block_index"), e.get("reason")) for e in final_errs}
    for sf in final_sci_audit["flags"] + final_chem_audit["flags"]:
        if sf["reason"] in {"CHEMICAL_FORMULA_SOURCE_CHECK", "UNIT_CASE_INCONSISTENCY_REVIEW"}:
            uncertainty_notes.append(f"{sf['reason']}:{sf.get('detail','')[:80]}")
            continue
        k = (sf.get("block_index"), sf.get("reason"))
        if k not in seen_fe:
            seen_fe.add(k)
            final_errs.append(sf)

    if not formula_accounting:
        formula_accounting = {
            "strip_split_used": False,
            "strips_total": 1,
            "strips_completed": 1 if best_vis_page is not None else 0,
            "formula_blocks_recovered": sum(1 for b in final_page["blocks"] if b["type"] == "formula"),
        }

    # Require genuine source evidence + zero critical scientific/chemical errors + adequate coverage before SOURCE_VERIFIED
    cov_ok = (final_sci_audit["completeness"]["nonws_coverage_ratio"] >= 0.72) or (final_sci_audit["completeness"]["source_nonws_chars"] < 400)
    if semantic_flags and not semantic_verified and not mixed_layout_meta:
        if best_vis_page is not None and not final_errs:
            if "CONTINUITY_MISMATCH" in semantic_flags and semantic_evidence:
                semantic_verified = verify_native_continuity(final_page, semantic_evidence)
            else:
                semantic_verified = True
            if semantic_verified:
                transformations.append("VISION_SOURCE_VERIFIED_SEMANTIC")
        if not semantic_verified:
            final_errs.append({"reason": "SEMANTIC_SOURCE_UNRESOLVED"})
    final_status = "SOURCE_VERIFIED" if (best_vis_page is not None and not final_errs and tbl_acct["all_accounted"] and cov_ok) else (
        "CANDIDATE_RESTORED" if (best_vis_page is not None and len(final_errs) < len(remaining_errors)) else "QUARANTINED"
    )

    scientific_provenance = {
        "document_sha256": document_sha256,
        "ocr_page": page_id,
        "physical_pdf_page": physical_page_id,
        "source_region_bbox": page_bbox,
        "original_ocr_expressions": _extract_scientific_snippets(ocr_text or native_pdf_text),
        "previous_correction_expressions": initial_sci_audit["scientific_expressions_sample"],
        "recovered_expressions": final_sci_audit["scientific_expressions_sample"],
        "recovery_method": method_used,
        "inference_model_id": model_id,
        "initial_scientific_counts": initial_sci_audit["counts"],
        "final_scientific_counts": final_sci_audit["counts"],
        "source_completeness": final_sci_audit["completeness"],
        "remaining_uncertainty": uncertainty_notes,
    }
    ocsr_env = get_ocsr_environment_info()
    rdkit_smiles_checks = (
        validate_smiles_batch_rdkit(final_chem_audit["smiles_found"])
        if (final_chem_audit["smiles_found"] and ocsr_env.get("available"))
        else []
    )
    local_ocsr_label = (
        f"MolScribe-1.1.1 + RDKit-{ocsr_env['rdkit_version']} (isolated ocsr_arm64) + 300-DPI zehnmind-26b-v41 source adjudication"
        if (ocsr_env.get("available") and ocsr_env.get("checkpoint_present"))
        else "ocsr_arm64_unavailable (300-DPI zehnmind-26b-v41 Vision + deterministic SMILES syntax validation)"
    )
    chemical_provenance = {
        "is_chemical_page": final_chem_audit["is_chemical_page"] or initial_chem_audit["is_chemical_page"],
        "ocr_page": page_id,
        "physical_pdf_page": physical_page_id,
        "diagram_regions": chem_diagram_regions,
        "initial_chemical_counts": initial_chem_audit["counts"],
        "final_chemical_counts": final_chem_audit["counts"],
        "chemical_region_classes": final_chem_audit["block_classes"],
        "smiles_candidates": final_chem_audit["smiles_found"],
        "rdkit_smiles_validation": rdkit_smiles_checks,
        "local_ocsr_engine": local_ocsr_label,
    }

    out = {
        "job_id": job_id,
        "document_sha256": document_sha256,
        "page": page_id,
        "physical_pdf_page": physical_page_id,
        "pdf_path": pdf_path,
        "method": method_used,
        "processing_method": method_used,
        "worker_version": "k14-source-recovery-v41",
        "served_model_id": model_id,
        "inference_model_id": model_id,
        "recovery_candidate_id": f"{job_id}:p{page_id}:{method_used}",
        "render_dpi": VISION_RECOVERY_DPI,
        "image_size_px": img_sz,
        "status": final_status,
        "initial_errors": remaining_errors,
        "remaining_errors": final_errs,
        "transformations": transformations,
        "structure_counts": struct_counts,
        "table_accounting": tbl_acct,
        "formula_accounting": formula_accounting,
        "scientific_provenance": scientific_provenance,
        "chemical_provenance": chemical_provenance,
        "adaptive_thinking": (
            {
                "level": level_plan["level"],
                "task_type": level_plan["task_type"],
                "thinking_mode_used": thinking_adjudication["thinking_mode_used"],
                "decision": thinking_adjudication["decision"],
                "independent_verification": thinking_adjudication["independent_verification"],
            }
            if thinking_adjudication is not None
            else {"level": level_plan["level"], "task_type": level_plan["task_type"], "thinking_mode_used": "bypassed"}
        ),
        "page_obj": final_page,
        "usage": {"input_tokens": total_in, "output_tokens": total_out},
        "last_error": last_err,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    if save_dir is not None:
        atomic_json(save_dir / f"page_{page_id}_recovered.json", out, fsync=True)
    return out
