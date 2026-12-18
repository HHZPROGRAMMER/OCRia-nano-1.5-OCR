import math
import re
from statistics import median

VERSION = "2.0"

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
