import math
import re
from statistics import median
from typing import Any

VERSION = "3.0"

MIN_COLUMN_ITEMS = 3
MIN_VERTICAL_OVERLAP = 0.35
LINE_Y_TOLERANCE = 0.012
MIN_GUTTER_WIDTH = 0.055


def normalize_items(page):
    width = float(page.get("width") or 0)
    height = float(page.get("height") or 0)

    if width <= 0 or height <= 0:
        return []

    items = []

    for index, item in enumerate(page.get("text_items", [])):
        text = str(item.get("text", "")).strip()
        if not text:
            continue

        try:
            x = float(item["x"]) / width
            y = float(item["y"]) / height
            w = float(item["width"]) / width
            h = float(item["height"]) / height
        except (KeyError, TypeError, ValueError):
            continue

        if not all(math.isfinite(v) for v in (x, y, w, h)):
            continue
        if w <= 0 or h <= 0:
            continue
        if x < 0 or y < 0:
            continue
        if x + w > 1.02 or y + h > 1.02:
            continue

        items.append({
            "id": index,
            "text": text,
            "x": round(x, 5),
            "y": round(y, 5),
            "w": round(w, 5),
            "h": round(h, 5),
            "font_size": item.get("font_size"),
            "confidence": item.get("confidence"),
        })

    return items


def group_items_into_lines(items, y_tol=LINE_Y_TOLERANCE):
    """Group normalized OCR text items into visual horizontal lines."""
    if not items:
        return []
    ordered = sorted(items, key=lambda it: (it["y"], it["x"]))
    lines = []
    for it in ordered:
        if lines:
            ref_y = lines[-1][0]["y"]
            ref_h = lines[-1][0]["h"]
            tol = max(y_tol, min(ref_h, it["h"]) * 0.55)
            if abs(it["y"] - ref_y) <= tol:
                lines[-1].append(it)
                continue
        lines.append([it])

    for ln in lines:
        ln.sort(key=lambda it: it["x"])
    return lines


def vertical_overlap(left, right):
    if not left or not right:
        return 0.0

    a0 = min(i["y"] for i in left)
    a1 = max(i["y"] + i["h"] for i in left)
    b0 = min(i["y"] for i in right)
    b1 = max(i["y"] + i["h"] for i in right)

    overlap = max(0.0, min(a1, b1) - max(a0, b0))
    span = min(a1 - a0, b1 - b0)
    return overlap / max(span, 1e-9)


def _find_vertical_gutter(lines):
    """
    Detect a genuine vertical column gutter across body lines.
    Checks whether >= 4 lines have a wide internal horizontal gap (>= MIN_GUTTER_WIDTH)
    or separate left/right segments whose gap centers align around a consistent x-split.
    Returns (gutter_x, gapped_line_count, spanning_line_count).
    """
    if not lines:
        return None, 0, 0

    gap_centers = []
    spanning = 0

    for ln in lines:
        x0 = ln[0]["x"]
        x1 = max(it["x"] + it["w"] for it in ln)
        if len(ln) == 1:
            if (x1 - x0) >= 0.42:
                spanning += 1
            continue

        # Find wide internal gaps between consecutive items on the same visual line
        best_gap = 0.0
        best_center = None
        for a, b in zip(ln, ln[1:]):
            gap = b["x"] - (a["x"] + a["w"])
            if gap > best_gap:
                best_gap = gap
                best_center = (a["x"] + a["w"] + b["x"]) / 2.0

        if best_gap >= MIN_GUTTER_WIDTH and best_center is not None and 0.25 <= best_center <= 0.75:
            gap_centers.append(best_center)
        elif (x1 - x0) >= 0.42:
            spanning += 1

    if len(gap_centers) < 4:
        return None, len(gap_centers), spanning

    # Check if gap centers cluster near a single vertical column split (within +/- 0.08)
    best_split = None
    best_cluster = 0
    for cand in gap_centers:
        cnt = sum(1 for c in gap_centers if abs(c - cand) <= 0.08)
        if cnt > best_cluster:
            best_cluster = cnt
            best_split = cand

    if best_cluster >= 4:
        cluster_vals = [c for c in gap_centers if abs(c - best_split) <= 0.08]
        return round(median(cluster_vals), 4), best_cluster, spanning

    return None, len(gap_centers), spanning


def analyze_layout(page):
    """
    Line-grouped layout classifier.
    Fixes the V1 word-splitting false positive where single-column prose split
    into left/right word tokens was falsely labeled MIXED_LAYOUT.
    """
    items = normalize_items(page)

    if not items:
        return {
            "layout": "UNKNOWN",
            "requires_layout_context": True,
            "items": [],
            "metrics": {"total_items": 0, "total_lines": 0},
            "version": VERSION,
        }

    # Exclude top/bottom running margins from body classification
    body_items = [
        i for i in items
        if 0.04 <= i["y"] <= 0.93 and len(i["text"]) >= 2
    ]
    lines = group_items_into_lines(body_items)

    if len(lines) < 4:
        # Short page (title page, chapter divider, chapter end): single column unless gapped
        return {
            "layout": "SINGLE_COLUMN_SHORT",
            "requires_layout_context": False,
            "items": items,
            "metrics": {
                "total_items": len(items),
                "total_lines": len(lines),
                "gapped_lines": 0,
                "spanning_lines": len(lines),
            },
            "version": VERSION,
        }

    gutter_x, gapped_lines, spanning_lines = _find_vertical_gutter(lines)

    # Also check vertical column overlap strictly among items separated by the detected gutter
    left_lines = []
    right_lines = []
    split_x = gutter_x if gutter_x is not None else 0.50
    for ln in lines:
        ln_x0 = ln[0]["x"]
        ln_x1 = max(it["x"] + it["w"] for it in ln)
        if ln_x1 <= split_x + 0.01:
            left_lines.append({"y": ln[0]["y"], "h": ln[0]["h"]})
        elif ln_x0 >= split_x - 0.01:
            right_lines.append({"y": ln[0]["y"], "h": ln[0]["h"]})

    separate_overlap = vertical_overlap(left_lines, right_lines)
    gapped_ratio = gapped_lines / max(len(lines), 1)

    has_true_columns = (
        (gutter_x is not None and gapped_lines >= 4 and gapped_ratio >= 0.25)
        or (gutter_x is not None and gapped_lines >= 6 and gapped_ratio >= 0.16)
        or (
            gutter_x is not None
            and gapped_lines >= 4
            and (len(left_lines) + len(right_lines)) >= 8
            and separate_overlap >= MIN_VERTICAL_OVERLAP
        )
        or (
            len(left_lines) >= MIN_COLUMN_ITEMS
            and len(right_lines) >= MIN_COLUMN_ITEMS
            and separate_overlap >= MIN_VERTICAL_OVERLAP
            and gapped_lines >= 2
        )
    )

    if has_true_columns:
        # Distinguish poetry two-column vs mixed table/prose vs pure multi-column
        avg_line_chars = sum(
            sum(len(it["text"]) for it in ln) for ln in lines
        ) / max(len(lines), 1)
        if spanning_lines >= max(3, int(len(lines) * 0.20)):
            layout = "MIXED_LAYOUT"
        elif avg_line_chars <= 70 and gapped_ratio >= 0.45:
            layout = "POETRY_MULTI_COLUMN"
        else:
            layout = "MULTI_COLUMN"
    else:
        layout = "SINGLE_COLUMN"

    return {
        "layout": layout,
        "requires_layout_context": layout in {"MULTI_COLUMN", "MIXED_LAYOUT", "POETRY_MULTI_COLUMN"},
        "gutter_x": gutter_x,
        "metrics": {
            "total_items": len(items),
            "total_lines": len(lines),
            "gapped_lines": gapped_lines,
            "gapped_ratio": round(gapped_ratio, 3),
            "spanning_lines": spanning_lines,
            "left_only_lines": len(left_lines),
            "right_only_lines": len(right_lines),
            "vertical_overlap": round(separate_overlap, 3),
            "median_width": round(median(i["w"] for i in body_items), 3) if body_items else 0.0,
        },
        "items": items,
        "version": VERSION,
    }


def reconstruct_column_reading_order(page, gutter_x=None):
    """
    Deterministically reconstruct top-to-bottom column reading order for true
    two-column / poetry pages using OCR bounding boxes.
    Preserves spanning headings above/below columns and stanza breaks within columns.
    Returns dict {reconstructed_text, left_lines, right_lines, spanning_top, spanning_bottom, gutter_x}
    or None if no reliable column gutter exists.
    """
    analysis = analyze_layout(page)
    split_x = gutter_x or analysis.get("gutter_x")
    if split_x is None:
        return None

    body_items = [
        i for i in analysis["items"]
        if 0.03 <= i["y"] <= 0.94
    ]
    lines = group_items_into_lines(body_items)
    if not lines:
        return None

    def _join_line(seg):
        return " ".join(it["text"] for it in sorted(seg, key=lambda t: t["x"])).strip()

    spanning_top = []
    spanning_bottom = []
    left_col = []
    right_col = []

    col_started = False
    for ln in lines:
        left_seg = [it for it in ln if (it["x"] + it["w"] * 0.5) < split_x]
        right_seg = [it for it in ln if (it["x"] + it["w"] * 0.5) >= split_x]

        # Spanning line: single item crossing the gutter or continuous text without wide gap
        crosses_gutter = any(it["x"] < split_x - 0.03 and (it["x"] + it["w"]) > split_x + 0.03 for it in ln)
        if crosses_gutter:
            txt = _join_line(ln)
            if not col_started:
                spanning_top.append((ln[0]["y"], txt))
            else:
                spanning_bottom.append((ln[0]["y"], txt))
            continue

        col_started = True
        if left_seg:
            left_col.append((ln[0]["y"], ln[0]["h"], _join_line(left_seg)))
        if right_seg:
            right_col.append((ln[0]["y"], ln[0]["h"], _join_line(right_seg)))

    def _format_column(col_entries):
        if not col_entries:
            return ""
        out = [col_entries[0][2]]
        heights = [h for _, h, _ in col_entries if h > 0]
        med_h = median(heights) if heights else 0.015
        for prev, cur in zip(col_entries, col_entries[1:]):
            dy = cur[0] - prev[0]
            # Stanza / paragraph gap > 1.9x median line height
            if dy > max(med_h * 2.1, 0.032):
                out.append("")
            out.append(cur[2])
        return "\n".join(out)

    sections = []
    if spanning_top:
        sections.append("\n".join(t for _, t in spanning_top))
    left_text = _format_column(left_col)
    if left_text:
        sections.append(left_text)
    right_text = _format_column(right_col)
    if right_text:
        sections.append(right_text)
    if spanning_bottom:
        sections.append("\n".join(t for _, t in spanning_bottom))

    return {
        "gutter_x": split_x,
        "spanning_top": [t for _, t in spanning_top],
        "left_lines": [t for _, _, t in left_col],
        "right_lines": [t for _, _, t in right_col],
        "spanning_bottom": [t for _, t in spanning_bottom],
        "reconstructed_text": "\n\n".join(s for s in sections if s.strip()),
    }


def detect_probable_ocr_table(page):
    """
    Detect probable tabular regions directly from OCR bounding boxes
    (>= 4 aligned rows with >= 3 distinct x-separated cell clusters and
    numeric/short-cell structure), even if Qwen failed to tag a table block.
    """
    items = normalize_items(page)
    body = [i for i in items if 0.04 <= i["y"] <= 0.93]
    lines = group_items_into_lines(body)
    if len(lines) < 4:
        return {"probable_table": False, "tabular_rows": 0, "max_columns": 0}

    tabular_rows = []
    max_cols = 0
    for ln in lines:
        # Merge adjacent words separated by small normal word spaces (< 0.025)
        cells = []
        for it in ln:
            if cells and (it["x"] - (cells[-1]["x1"])) < 0.025:
                cells[-1]["x1"] = max(cells[-1]["x1"], it["x"] + it["w"])
                cells[-1]["text"] += " " + it["text"]
            else:
                cells.append({
                    "x0": it["x"],
                    "x1": it["x"] + it["w"],
                    "text": it["text"],
                })
        if len(cells) >= 3:
            # Verify cells aren't just long prose phrases (tables have short cells or numbers)
            avg_cell_len = sum(len(c["text"]) for c in cells) / len(cells)
            has_digits = any(re.search(r"\d", c["text"]) for c in cells)
            if avg_cell_len <= 32 and (has_digits or len(cells) >= 4):
                tabular_rows.append((ln[0]["y"], len(cells), [c["x0"] for c in cells]))
                max_cols = max(max_cols, len(cells))

    # Require >= 4 rows AND some column-x alignment across rows
    if len(tabular_rows) < 4:
        return {"probable_table": False, "tabular_rows": len(tabular_rows), "max_columns": max_cols}

    # Check if at least 2 column x-starts repeat across >= 3 tabular rows
    all_xs = [x for _, _, xs in tabular_rows for x in xs]
    aligned_cols = 0
    used = []
    for x in sorted(all_xs):
        if any(abs(x - u) <= 0.04 for u in used):
            continue
        hits = sum(1 for _, _, xs in tabular_rows if any(abs(cx - x) <= 0.04 for cx in xs))
        if hits >= 3:
            aligned_cols += 1
            used.append(x)

    probable = aligned_cols >= 3 and len(tabular_rows) >= 4
    return {
        "probable_table": probable,
        "tabular_rows": len(tabular_rows),
        "aligned_columns": aligned_cols,
        "max_columns": max_cols,
    }


def locate_region_bbox(ocr_page, target_text, padding=0.025):
    """
    Locate the normalized bounding box [x0, y0, x1, y1] of a flagged formula or
    segment in the original OCR page using text_items, for targeted PDF cropping
    before falling back to full-page Vision recovery.
    Returns dict {x0, y0, x1, y1, matched_tokens, coverage} or None if unlocatable.
    """
    if not target_text or not ocr_page:
        return None
    items = normalize_items(ocr_page)
    if not items:
        return None

    # Tokenize target into meaningful substrings (digits, math symbols, words >= 2 chars)
    tokens = [
        t.casefold()
        for t in re.findall(r"[\w\u0400-\u052F]+", target_text)
        if len(t) >= 2 or t.isdigit()
    ]
    if not tokens:
        return None

    token_set = set(tokens)
    matched = []
    for it in items:
        it_tokens = {
            t.casefold()
            for t in re.findall(r"[\w\u0400-\u052F]+", it["text"])
            if len(t) >= 2 or t.isdigit()
        }
        if it_tokens & token_set:
            matched.append((it, len(it_tokens & token_set)))

    if not matched:
        return None

    # Cluster matched items vertically so we grab the densest contiguous region
    matched.sort(key=lambda pair: pair[0]["y"])
    best_cluster = []
    best_score = 0
    for i in range(len(matched)):
        y_start = matched[i][0]["y"]
        cluster = [p for p in matched[i:] if (p[0]["y"] - y_start) <= 0.25]
        score = sum(p[1] for p in cluster)
        if score > best_score:
            best_score = score
            best_cluster = cluster

    coverage = best_score / max(len(token_set), 1)
    if coverage < 0.25 or not best_cluster:
        return None

    x0 = max(0.0, min(p[0]["x"] for p in best_cluster) - padding)
    y0 = max(0.0, min(p[0]["y"] for p in best_cluster) - padding)
    x1 = min(1.0, max(p[0]["x"] + p[0]["w"] for p in best_cluster) + padding)
    y1 = min(1.0, max(p[0]["y"] + p[0]["h"] for p in best_cluster) + padding)

    # Reject degenerate or near-full-page crops (let caller use full-page Vision instead)
    area = (x1 - x0) * (y1 - y0)
    if area <= 0.002 or (y1 - y0) >= 0.85:
        return None

    return {
        "x0": round(x0, 4),
        "y0": round(y0, 4),
        "x1": round(x1, 4),
        "y1": round(y1, 4),
        "matched_items": len(best_cluster),
        "coverage": round(min(1.0, coverage), 3),
    }


def _cluster_1d_peaks(values, bin_width=0.025, min_count=4, min_sep=0.14):
    """Find distinct 1D coordinate cluster peaks separated by at least `min_sep`."""
    if not values:
        return []
    bins = {}
    for v in values:
        b = int(round(v / bin_width))
        bins.setdefault(b, []).append(v)

    # Merge adjacent non-empty bins within 1 bin step
    clusters = []
    for b in sorted(bins):
        if clusters and b - clusters[-1]["last_b"] <= 1:
            clusters[-1]["vals"].extend(bins[b])
            clusters[-1]["last_b"] = b
        else:
            clusters.append({"last_b": b, "vals": list(bins[b])})

    # Keep clusters with enough items, sorted by count desc for greedy NMS by min_sep
    candidates = [
        (len(c["vals"]), median(c["vals"]))
        for c in clusters
        if len(c["vals"]) >= min_count
    ]
    candidates.sort(key=lambda t: (-t[0], t[1]))

    selected = []
    for cnt, pos in candidates:
        if all(abs(pos - s[1]) >= min_sep for s in selected):
            selected.append((cnt, pos))

    selected.sort(key=lambda t: t[1])
    return selected


def _refine_gutters_with_pdf(pdf_path, page_num, approx_gutters, body_y0, body_y1):
    """
    Optionally refine approximate vertical column split x-coordinates using
    the actual PDF page grayscale vertical ink-density projection within
    +/- 0.025 of each estimated gutter.
    """
    if not pdf_path or not approx_gutters:
        return approx_gutters
    try:
        import pymupdf as fitz

        with fitz.open(str(pdf_path)) as doc:
            if not 1 <= page_num <= len(doc):
                return approx_gutters
            pg = doc[page_num - 1]
            pix = pg.get_pixmap(dpi=120, colorspace=fitz.csGRAY, alpha=False)
            W, H = pix.width, pix.height
            buf = pix.samples
            y0 = max(0, int(H * body_y0))
            y1 = min(H, int(H * body_y1))
            if y1 <= y0 or W <= 10:
                return approx_gutters

            refined = []
            for gx in approx_gutters:
                lo = max(1, int((gx - 0.025) * W))
                hi = min(W - 1, int((gx + 0.025) * W))
                best_x = int(gx * W)
                best_ink = float("inf")
                # Check narrow 3-pixel-wide vertical window for lowest ink
                for x in range(lo, hi):
                    ink = 0
                    for y in range(y0, y1, 2):
                        if buf[y * W + x] < 210:
                            ink += 1
                    if ink < best_ink:
                        best_ink = ink
                        best_x = x
                refined.append(round(best_x / W, 4))
            return refined
    except Exception:
        return approx_gutters


def detect_column_layout(page, pdf_path=None, max_columns=5):
    """
    Dynamic N-column layout detector (supports 1, 2, 3, 4, 5, and mixed-column layouts).

    Uses two complementary geometric signals from OCR bounding boxes:
      1. Clean X-occupancy valleys over non-spanning body items (when OCR separates columns).
      2. Left-edge (`x0`) & right-edge (`x1`) cluster peaks (when OCR fused adjacent
         columns into wide horizontal text_items, e.g. 3-column encyclopedias like
         `ziyouz_2554.pdf` page 64).

    Also separates top running headers, bottom footers/watermarks, and full-width
    spanning bands (headings, captions, abstracts) from multi-column body bands.
    """
    items = normalize_items(page)
    page_num = page.get("page", 0)

    if not items:
        return {
            "column_count": 1,
            "layout": "UNKNOWN",
            "columns": [{"index": 0, "x0": 0.0, "x1": 1.0}],
            "gutter_xs": [],
            "ocr_columns_fused": False,
            "header_items": [],
            "footer_items": [],
            "body_y0": 0.0,
            "body_y1": 1.0,
            "spanning_bands": [],
            "version": VERSION,
        }

    # Separate top running margin & bottom margin/watermark
    header_items = [it for it in items if (it["y"] + it["h"]) <= 0.058]
    footer_items = [
        it for it in items
        if it["y"] >= 0.945 or "ziyouz.com" in it["text"].casefold()
    ]
    body_items = [
        it for it in items
        if (it["y"] + it["h"]) > 0.058
        and it["y"] < 0.945
        and "ziyouz.com" not in it["text"].casefold()
    ]
    if not body_items:
        body_items = list(items)

    body_y0 = max(0.0, min(it["y"] for it in body_items) - 0.008)
    raw_y1 = max(it["y"] + it["h"] for it in body_items) + 0.008
    # Keep crop above watermark footer if one exists
    if footer_items:
        wm_y = min(it["y"] for it in footer_items)
        if wm_y > body_y0 + 0.2:
            raw_y1 = min(raw_y1, wm_y - 0.004)
    body_y1 = min(1.0, raw_y1)
    min_x = max(0.0, min(it["x"] for it in body_items) - 0.01)
    max_x = min(1.0, max(it["x"] + it["w"] for it in body_items) + 0.01)

    wide_items = [it for it in body_items if it["w"] >= 0.52]
    narrow_items = [it for it in body_items if it["w"] < 0.52 and len(it["text"]) >= 2]
    wide_ratio = len(wide_items) / max(len(body_items), 1)

    # --- Signal 1: Clean X-occupancy valleys over narrow items ---
    valleys = []
    if len(narrow_items) >= 8:
        nbins = 100
        occ = [0] * nbins
        for it in narrow_items:
            b0 = max(0, min(nbins - 1, int(it["x"] * nbins)))
            b1 = max(0, min(nbins - 1, int((it["x"] + it["w"]) * nbins)))
            for b in range(b0, b1 + 1):
                occ[b] += 1

        peak_occ = max(occ) if occ else 0
        if peak_occ >= 4:
            thresh = max(1, int(peak_occ * 0.14))
            # Find contiguous populated column intervals above thresh
            intervals = []
            in_col = False
            s = 0
            for b in range(nbins):
                if occ[b] > thresh:
                    if not in_col:
                        s = b
                        in_col = True
                else:
                    if in_col:
                        intervals.append((s / nbins, b / nbins))
                        in_col = False
            if in_col:
                intervals.append((s / nbins, 1.0))

            # Merge tiny gaps (< 0.015) and discard tiny noisy slivers (< 0.07 wide)
            merged = []
            for a, b in intervals:
                if merged and (a - merged[-1][1]) < 0.015:
                    merged[-1] = (merged[-1][0], b)
                else:
                    merged.append((a, b))
            valid_cols = []
            for a, b in merged:
                if (b - a) < 0.07:
                    continue
                col_its = [
                    it for it in narrow_items
                    if (it["x"] + it["w"] * 0.5) >= a and (it["x"] + it["w"] * 0.5) <= b
                ]
                if len(col_its) >= 4:
                    valid_cols.append((a, b, col_its))

            # Verify columns actually overlap vertically (not just indented single-col paragraphs!)
            if 2 <= len(valid_cols) <= max_columns:
                overlaps_ok = all(
                    vertical_overlap(valid_cols[i][2], valid_cols[i + 1][2]) >= 0.30
                    for i in range(len(valid_cols) - 1)
                )
                if overlaps_ok:
                    valleys = [
                        round((valid_cols[i][1] + valid_cols[i + 1][0]) / 2.0, 4)
                        for i in range(len(valid_cols) - 1)
                    ]

    # --- Signal 2: Left-edge (`x0`) peak detection for fused multi-column OCR ---
    # e.g. ziyouz_2554.pdf p.64: x0 peaks at 0.055 (72), 0.358 (42), 0.658 (17)
    min_peak_cnt = max(6, int(len(body_items) * 0.08))
    x0_peaks = _cluster_1d_peaks(
        [it["x"] for it in body_items if len(it["text"]) >= 3],
        bin_width=0.022,
        min_count=min_peak_cnt,
        min_sep=0.16,
    )
    # Require that peaks span across page width and that the secondary peaks have genuine vertical overlap
    x0_gutters = []
    if 2 <= len(x0_peaks) <= max_columns:
        peak_xs = [p[1] for p in x0_peaks]
        # Verify items starting near each peak overlap vertically and have non-trivial width
        peak_groups = []
        for idx, px in enumerate(peak_xs):
            nxt = peak_xs[idx + 1] if idx + 1 < len(peak_xs) else 1.0
            grp = [it for it in body_items if abs(it["x"] - px) <= 0.035]
            peak_groups.append((px, nxt, grp))

        overlaps_ok = all(
            vertical_overlap(peak_groups[i][2], peak_groups[i + 1][2]) >= 0.30
            for i in range(len(peak_groups) - 1)
        )
        # Guard against indented prose/bullets: secondary peak must be >= 0.24 from left margin
        spacing_ok = all(
            (peak_xs[i + 1] - peak_xs[i]) >= 0.18 for i in range(len(peak_xs) - 1)
        ) and peak_xs[1] >= 0.26
        if overlaps_ok and spacing_ok:
            # Place each gutter just before the next column's x0 start (using x1 ends if available)
            for i in range(len(peak_xs) - 1):
                left_start = peak_xs[i]
                right_start = peak_xs[i + 1]
                # Look for items ending near right_start - [0.002..0.035]
                ends_before = [
                    it["x"] + it["w"]
                    for it in body_items
                    if (right_start - 0.035) <= (it["x"] + it["w"]) <= (right_start - 0.001)
                    and it["x"] < right_start - 0.08
                ]
                if ends_before:
                    gx = (median(ends_before) + right_start) / 2.0
                else:
                    gx = right_start - 0.006
                x0_gutters.append(round(gx, 4))

    # Choose best column split set (prefer clean valleys if equal/more columns and not fused;
    # otherwise use x0_gutters when OCR fused columns across gutters!)
    ocr_fused = False
    if x0_gutters and (len(x0_gutters) > len(valleys) or wide_ratio >= 0.35):
        gutter_xs = x0_gutters
        # Check how many body items cross a detected gutter
        crossing = sum(
            1 for it in body_items
            if any(it["x"] < gx - 0.02 and (it["x"] + it["w"]) > gx + 0.02 for gx in gutter_xs)
        )
        ocr_fused = (crossing / max(len(body_items), 1)) >= 0.20
    elif valleys:
        gutter_xs = valleys
        crossing = sum(
            1 for it in body_items
            if any(it["x"] < gx - 0.02 and (it["x"] + it["w"]) > gx + 0.02 for gx in gutter_xs)
        )
        ocr_fused = (crossing / max(len(body_items), 1)) >= 0.25
    else:
        gutter_xs = []

    if gutter_xs and pdf_path:
        gutter_xs = _refine_gutters_with_pdf(pdf_path, page_num, gutter_xs, body_y0, body_y1)

    col_count = len(gutter_xs) + 1
    boundaries = [min_x] + gutter_xs + [max_x]
    columns = [
        {
            "index": i,
            "x0": round(boundaries[i], 4),
            "x1": round(boundaries[i + 1], 4),
        }
        for i in range(col_count)
    ]

    # Detect true spanning bands (only when OCR is NOT fused across the whole body)
    spanning_bands = []
    if col_count >= 2 and not ocr_fused:
        lines = group_items_into_lines(body_items)
        for ln in lines:
            crosses = any(
                it["x"] < gutter_xs[0] - 0.03 and (it["x"] + it["w"]) > gutter_xs[-1] + 0.03
                for it in ln
            )
            if crosses:
                spanning_bands.append({
                    "y0": round(min(it["y"] for it in ln), 4),
                    "y1": round(max(it["y"] + it["h"] for it in ln), 4),
                    "text": " ".join(it["text"] for it in ln),
                })

    if col_count == 1:
        layout = "SINGLE_COLUMN_SHORT" if len(body_items) < 6 else "SINGLE_COLUMN"
    elif spanning_bands and len(spanning_bands) >= 2:
        layout = "MIXED_LAYOUT"
    elif col_count == 2:
        layout = "TWO_COLUMN"
    elif col_count == 3:
        layout = "THREE_COLUMN"
    elif col_count == 4:
        layout = "FOUR_COLUMN"
    else:
        layout = f"MULTI_COLUMN_{col_count}"

    return {
        "column_count": col_count,
        "layout": layout,
        "columns": columns,
        "gutter_xs": gutter_xs,
        "ocr_columns_fused": ocr_fused,
        "header_items": header_items,
        "footer_items": footer_items,
        "body_y0": round(body_y0, 4),
        "body_y1": round(body_y1, 4),
        "spanning_bands": spanning_bands,
        "metrics": {
            "total_items": len(items),
            "body_items": len(body_items),
            "wide_ratio": round(wide_ratio, 3),
            "x0_peaks": [(cnt, round(pos, 4)) for cnt, pos in x0_peaks],
        },
        "version": VERSION,
    }


def _slice_column_items_vertically(col_items, col_x0, col_x1, col_index, max_chars=3800):
    """Split an overly dense column vertically along natural y-line boundaries."""
    lines = group_items_into_lines(col_items)
    if not lines:
        return []

    def _line_text(ln):
        return " ".join(it["text"] for it in sorted(ln, key=lambda t: t["x"])).strip()

    chunks = []
    cur_lines = []
    cur_chars = 0
    for ln in lines:
        ltxt = _line_text(ln)
        if cur_lines and (cur_chars + len(ltxt) + 1) > max_chars:
            chunks.append(cur_lines)
            cur_lines = [ln]
            cur_chars = len(ltxt)
        else:
            cur_lines.append(ln)
            cur_chars += len(ltxt) + 1
    if cur_lines:
        chunks.append(cur_lines)

    segments = []
    for sub_idx, chunk in enumerate(chunks):
        flat = [it for ln in chunk for it in ln]
        y0 = max(0.0, min(it["y"] for it in flat) - 0.008)
        y1 = min(1.0, max(it["y"] + it["h"] for it in flat) + 0.008)
        text = "\n".join(_line_text(ln) for ln in chunk)
        segments.append({
            "kind": "column" if len(chunks) == 1 else "column_slice",
            "column_index": col_index,
            "slice_index": sub_idx,
            "bbox": {
                "x0": round(max(0.0, col_x0 - 0.006), 4),
                "y0": round(y0, 4),
                "x1": round(min(1.0, col_x1 + 0.006), 4),
                "y1": round(y1, 4),
            },
            "ocr_text": text,
            "char_count": len(text),
            "requires_vision_crop": False,
        })
    return segments


def segment_dense_page(page, max_segment_chars=3800, pdf_path=None):
    """
    Adaptively segment a dense or multi-column page into ordered logical segments
    suitable for independent Qwen restoration (Thinking OFF by default).

    - Clean N-column OCR: groups items into spanning top, columns 0..N-1 (sub-sliced
      vertically if any column exceeds `max_segment_chars`), and spanning bottom.
    - Fused N-column OCR (e.g. ziyouz_2554.pdf p.64): creates exact per-column PDF
      crop segments (`requires_vision_crop=True`) covering each detected column strip
      (sub-sliced vertically if dense) so each column is read cleanly from the image
      without horizontal interleaving or repetition loops.
    - Dense single-column page: splits horizontally into bounded vertical bands.
    """
    layout_info = detect_column_layout(page, pdf_path=pdf_path)
    items = normalize_items(page)
    body_items = [
        it for it in items
        if (it["y"] + it["h"]) > 0.058 and it["y"] < 0.945
    ] or list(items)

    col_count = layout_info["column_count"]
    columns = layout_info["columns"]
    gutter_xs = layout_info["gutter_xs"]
    ocr_fused = layout_info["ocr_columns_fused"]
    body_y0 = layout_info["body_y0"]
    body_y1 = layout_info["body_y1"]

    segments = []

    # Case 1: Fused multi-column OCR -> Targeted per-column PDF Vision crops
    if col_count >= 2 and ocr_fused:
        raw_page_chars = len(page.get("text", ""))
        approx_chars_per_col = raw_page_chars // max(col_count, 1)
        # Sub-slice vertically if a single column is still very long (> 4,800 chars)
        v_splits = max(1, min(3, math.ceil(approx_chars_per_col / max(max_segment_chars, 2000))))
        y_step = (body_y1 - body_y0) / v_splits

        for col in columns:
            cx0 = max(0.0, col["x0"] - 0.008)
            cx1 = min(1.0, col["x1"] + 0.008)
            for vi in range(v_splits):
                sy0 = max(0.0, body_y0 + vi * y_step - (0.006 if vi > 0 else 0.008))
                sy1 = min(1.0, body_y0 + (vi + 1) * y_step + (0.006 if vi + 1 < v_splits else 0.008))
                # Collect non-fused OCR hints strictly inside this column strip (supporting evidence only)
                hint_items = [
                    it for it in body_items
                    if it["x"] >= col["x0"] - 0.02
                    and (it["x"] + it["w"]) <= col["x1"] + 0.02
                    and it["y"] >= sy0
                    and it["y"] <= sy1
                ]
                hint_lines = group_items_into_lines(hint_items)
                hint_text = "\n".join(
                    " ".join(it["text"] for it in ln) for ln in hint_lines
                )
                segments.append({
                    "kind": "column" if v_splits == 1 else "column_slice",
                    "column_index": col["index"],
                    "slice_index": vi,
                    "bbox": {
                        "x0": round(cx0, 4),
                        "y0": round(sy0, 4),
                        "x1": round(cx1, 4),
                        "y1": round(sy1, 4),
                    },
                    "ocr_text": hint_text,
                    "char_count": approx_chars_per_col // v_splits,
                    "requires_vision_crop": True,
                })

    # Case 2: Cleanly separated N-column OCR -> Deterministic bounding-box column slicing
    elif col_count >= 2:
        spanning_top = []
        spanning_bottom = []
        col_buckets = {c["index"]: [] for c in columns}

        mid_y = (body_y0 + body_y1) / 2.0
        for it in body_items:
            crosses_all = (
                len(gutter_xs) >= 1
                and it["x"] < gutter_xs[0] - 0.03
                and (it["x"] + it["w"]) > gutter_xs[-1] + 0.03
            )
            if crosses_all:
                if it["y"] < mid_y:
                    spanning_top.append(it)
                else:
                    spanning_bottom.append(it)
                continue

            cx = it["x"] + it["w"] * 0.5
            # Assign item to the column containing its center
            assigned = col_count - 1
            for col in columns:
                if cx <= col["x1"]:
                    assigned = col["index"]
                    break
            col_buckets[assigned].append(it)

        if spanning_top:
            top_lines = group_items_into_lines(spanning_top)
            top_txt = "\n".join(" ".join(i["text"] for i in ln) for ln in top_lines)
            segments.append({
                "kind": "spanning_header",
                "column_index": None,
                "slice_index": 0,
                "bbox": {
                    "x0": round(max(0.0, min(i["x"] for i in spanning_top) - 0.01), 4),
                    "y0": round(max(0.0, min(i["y"] for i in spanning_top) - 0.008), 4),
                    "x1": round(min(1.0, max(i["x"] + i["w"] for i in spanning_top) + 0.01), 4),
                    "y1": round(min(1.0, max(i["y"] + i["h"] for i in spanning_top) + 0.008), 4),
                },
                "ocr_text": top_txt,
                "char_count": len(top_txt),
                "requires_vision_crop": False,
            })

        for col in columns:
            c_items = col_buckets[col["index"]]
            if not c_items:
                continue
            segments.extend(
                _slice_column_items_vertically(
                    c_items, col["x0"], col["x1"], col["index"], max_chars=max_segment_chars
                )
            )

        if spanning_bottom:
            bot_lines = group_items_into_lines(spanning_bottom)
            bot_txt = "\n".join(" ".join(i["text"] for i in ln) for ln in bot_lines)
            segments.append({
                "kind": "spanning_footer",
                "column_index": None,
                "slice_index": 0,
                "bbox": {
                    "x0": round(max(0.0, min(i["x"] for i in spanning_bottom) - 0.01), 4),
                    "y0": round(max(0.0, min(i["y"] for i in spanning_bottom) - 0.008), 4),
                    "x1": round(min(1.0, max(i["x"] + i["w"] for i in spanning_bottom) + 0.01), 4),
                    "y1": round(min(1.0, max(i["y"] + i["h"] for i in spanning_bottom) + 0.008), 4),
                },
                "ocr_text": bot_txt,
                "char_count": len(bot_txt),
                "requires_vision_crop": False,
            })

    # Case 3: Dense single-column page -> Vertical band segmentation
    else:
        if body_items:
            segments.extend(
                _slice_column_items_vertically(
                    body_items,
                    columns[0]["x0"],
                    columns[0]["x1"],
                    0,
                    max_chars=max_segment_chars,
                )
            )
        else:
            # Fallback to line splitting on raw text when no bounding boxes exist
            raw_lines = page.get("text", "").splitlines()
            buf = []
            buf_len = 0
            idx = 0
            for ln in raw_lines:
                if buf and buf_len + len(ln) + 1 > max_segment_chars:
                    txt = "\n".join(buf)
                    segments.append({
                        "kind": "vertical_band",
                        "column_index": 0,
                        "slice_index": idx,
                        "bbox": None,
                        "ocr_text": txt,
                        "char_count": len(txt),
                        "requires_vision_crop": False,
                    })
                    buf = [ln]
                    buf_len = len(ln)
                    idx += 1
                else:
                    buf.append(ln)
                    buf_len += len(ln) + 1
            if buf:
                txt = "\n".join(buf)
                segments.append({
                    "kind": "vertical_band",
                    "column_index": 0,
                    "slice_index": idx,
                    "bbox": None,
                    "ocr_text": txt,
                    "char_count": len(txt),
                    "requires_vision_crop": False,
                })

    total = len(segments)
    for i, seg in enumerate(segments):
        seg["segment_index"] = i
        seg["total_segments"] = total

    return {
        "page": page.get("page"),
        "layout_info": layout_info,
        "segments": segments,
    }


# ---------------------------------------------------------------------------
# Mixed-Layout, Borderless Table & Parallel Q&A Region Classifier (K14-V4.1)
# ---------------------------------------------------------------------------
_QA_PARALLEL_CUE_RE = re.compile(
    r"\b(?:savollar\s+beriladi|topshiriqlar\s+beriladi|talaba\s+(?:biladi|tushunadi|bajara\s+oladi)|"
    r"bilim|ko['’ʻʼ]nikma|malaka|savol|javob|topshiriq)\b",
    re.IGNORECASE,
)


def detect_mixed_layout_and_borderless_regions(
    pdf_lines: list[dict[str, Any]],
    *,
    page_width: float,
    page_height: float,
    bordered_table_bboxes: list[list[float]] | None = None,
    h_rule_ys: list[float] | None = None,
) -> dict[str, Any]:
    """Classify vertical page regions into bordered tables, partially bordered tables,
    borderless tables, parallel Q&A columns, multi-column prose, full-width headings,
    and standard prose bands without relying solely on visible table gridlines.

    Each item in `pdf_lines` is `{x0, y0, x1, y1, text, is_bold}`.
    """
    bordered_table_bboxes = bordered_table_bboxes or []
    h_rule_ys = sorted(h_rule_ys or [])
    w = max(float(page_width or 595.0), 1.0)
    h = max(float(page_height or 842.0), 1.0)

    # Filter out margin page numbers and lines inside already-known bordered tables
    free_lines = []
    for ln in pdf_lines:
        txt = (ln.get("text") or "").strip()
        if not txt:
            continue
        x0, y0, x1, y1 = float(ln["x0"]), float(ln["y0"]), float(ln["x1"]), float(ln["y1"])
        ymid = (y0 + y1) / 2.0
        if re.fullmatch(r"\d{1,4}", txt) and (y0 >= h * 0.90 or y1 <= h * 0.08):
            continue
        if any((tb[1] - 3.0) <= ymid <= (tb[3] + 3.0) and x0 >= (tb[0] - 12.0) and x1 <= (tb[2] + 12.0) for tb in bordered_table_bboxes):
            continue
        free_lines.append({
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "ymid": ymid, "text": txt, "is_bold": bool(ln.get("is_bold", False)),
        })

    # Group free_lines into visual horizontal rows (within 5pt y-tolerance)
    free_lines.sort(key=lambda r: (r["y0"], r["x0"]))
    vis_rows: list[list[dict[str, Any]]] = []
    for ln in free_lines:
        if vis_rows and abs(ln["y0"] - vis_rows[-1][0]["y0"]) <= 5.5:
            vis_rows[-1].append(ln)
        else:
            vis_rows.append([ln])
    for vr in vis_rows:
        vr.sort(key=lambda r: r["x0"])

    # Merge adjacent tokens on the same visual row that have small horizontal gap (< 18pt) into cell segments
    row_records: list[dict[str, Any]] = []
    for vr in vis_rows:
        segs: list[dict[str, Any]] = []
        for tok in vr:
            if segs and (tok["x0"] - segs[-1]["x1"]) < 18.0:
                segs[-1]["x1"] = max(segs[-1]["x1"], tok["x1"])
                segs[-1]["y0"] = min(segs[-1]["y0"], tok["y0"])
                segs[-1]["y1"] = max(segs[-1]["y1"], tok["y1"])
                segs[-1]["text"] += " " + tok["text"]
                segs[-1]["is_bold"] = segs[-1]["is_bold"] or tok["is_bold"]
            else:
                segs.append(dict(tok))
        rx0 = min(s["x0"] for s in segs)
        rx1 = max(s["x1"] for s in segs)
        ry0 = min(s["y0"] for s in segs)
        ry1 = max(s["y1"] for s in segs)
        row_records.append({
            "x0": rx0, "y0": ry0, "x1": rx1, "y1": ry1,
            "segments": segs,
            "full_text": "  ".join(s["text"] for s in segs),
            "is_bold": all(s["is_bold"] for s in segs),
        })

    # Detect borderless multi-column / tabular runs among free rows (consecutive rows with >=2 segments
    # or right-column continuations separated by a consistent x-gutter >= 18pt)
    regions: list[dict[str, Any]] = []
    for tb in bordered_table_bboxes:
        regions.append({
            "region_type": "BORDERED_TABLE",
            "bbox": [round(float(v), 2) for v in tb],
        })

    borderless_tables: list[dict[str, Any]] = []
    multi_col_prose_regions: list[dict[str, Any]] = []
    full_width_headings: list[dict[str, Any]] = []

    i = 0
    while i < len(row_records):
        rr = row_records[i]
        # Full-width centered/bold heading between tables or columns
        if (
            len(rr["segments"]) == 1
            and rr["is_bold"]
            and len(rr["full_text"]) <= 140
            and (rr["x0"] >= w * 0.14 or (rr["x1"] - rr["x0"]) >= w * 0.35)
        ):
            full_width_headings.append({
                "region_type": "FULL_WIDTH_HEADING",
                "bbox": [round(rr["x0"], 2), round(rr["y0"], 2), round(rr["x1"], 2), round(rr["y1"], 2)],
                "text": rr["full_text"],
            })
            regions.append(full_width_headings[-1])
            i += 1
            continue

        # Check for a multi-segment columnar band starting at row i
        if len(rr["segments"]) >= 2:
            j = i
            band = []
            while j < len(row_records):
                cur = row_records[j]
                if len(cur["segments"]) >= 2:
                    band.append(cur)
                    j += 1
                elif band and (cur["y0"] - band[-1]["y1"]) <= 12.0 and (cur["x1"] - cur["x0"]) < w * 0.52:
                    # Short single-column continuation line inside a 2-column band
                    band.append(cur)
                    j += 1
                else:
                    break

            multi_seg_rows = [b for b in band if len(b["segments"]) >= 2]
            if len(multi_seg_rows) >= 3:
                # Find consistent vertical split gutter(s)
                splits = []
                for mr in multi_seg_rows:
                    for a, b in zip(mr["segments"], mr["segments"][1:]):
                        if (b["x0"] - a["x1"]) >= 16.0:
                            splits.append((a["x1"] + b["x0"]) / 2.0)
                bx0 = min(b["x0"] for b in band)
                by0 = min(b["y0"] for b in band)
                bx1 = max(b["x1"] for b in band)
                by1 = max(b["y1"] for b in band)
                band_txt = "\n".join(b["full_text"] for b in band)
                has_h_rules = sum(1 for ry in h_rule_ys if (by0 - 6.0) <= ry <= (by1 + 6.0)) >= 2
                qa_hits = len(_QA_PARALLEL_CUE_RE.findall(band_txt))
                # Distinguish parallel Q&A / borderless table vs independent multi-column prose
                gutter = round(median(splits), 2) if splits else round((bx0 + bx1) / 2.0, 2)
                if qa_hits >= 3:
                    rtype = "PARALLEL_QA_COLUMNS"
                elif has_h_rules:
                    rtype = "PARTIALLY_BORDERED_TABLE"
                else:
                    # Short/structured cells with aligned column starts -> BORDERLESS_TABLE; long wrapped sentences -> MULTI_COLUMN_PROSE
                    avg_seg_len = sum(len(s["text"]) for mr in multi_seg_rows for s in mr["segments"]) / max(1, sum(len(mr["segments"]) for mr in multi_seg_rows))
                    rtype = "BORDERLESS_TABLE" if avg_seg_len <= 42.0 else "MULTI_COLUMN_PROSE"

                reg = {
                    "region_type": rtype,
                    "bbox": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
                    "gutter_x": gutter,
                    "row_count": len(band),
                    "rows": band,
                }
                regions.append(reg)
                if rtype in {"BORDERLESS_TABLE", "PARTIALLY_BORDERED_TABLE", "PARALLEL_QA_COLUMNS"}:
                    borderless_tables.append(reg)
                else:
                    multi_col_prose_regions.append(reg)
                i = j
                continue

        i += 1

    regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
    region_types = sorted({r["region_type"] for r in regions})
    is_mixed = len(region_types) >= 2 or (len(bordered_table_bboxes) >= 2) or bool(borderless_tables)
    return {
        "is_mixed_layout": is_mixed,
        "region_types": region_types,
        "regions": regions,
        "bordered_table_count": len(bordered_table_bboxes),
        "borderless_table_count": len(borderless_tables),
        "multi_column_prose_count": len(multi_col_prose_regions),
        "full_width_heading_count": len(full_width_headings),
    }
