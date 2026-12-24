"""Source evidence used by the milestone section assembler."""

import re
from collections import Counter
from pathlib import Path

from uzbek_corpus.validators.table_validator import render_structured_table_markdown, validate_table
from uzbek_corpus.validators.text_normalizer import detect_corruption


def source_key(text):
    return " ".join(re.findall(r"\w+", re.sub(r"['‘’ʻʼ`]", "", text.casefold())))


def heading_evidence(pdf_path, pages, outline):
    """Check candidate headings against physical PDF lines and nearby contents."""
    if not pdf_path or not Path(pdf_path).is_file():
        return {}, set()
    import pymupdf

    evidence = {}
    toc = {source_key(title) for entries in outline.values() for _, title in entries}
    leader = re.compile(r"^(.{5,150}?)\s*[.·…]{3,}\s*\d{1,5}\s*$")
    with pymupdf.open(pdf_path) as doc:
        toc_pages = set(range(min(12, len(doc)))) | set(range(max(0, len(doc) - 12), len(doc)))
        for i in toc_pages:
            rows = [m[1] for line in doc[i].get_text().splitlines() if (m := leader.match(line.strip()))]
            if len(rows) >= 3:
                toc.update(source_key(title) for title in rows)
        for page in pages:
            n = page["page"]
            candidates = {source_key(b["text"]) for b in page["blocks"] if b["type"] == "heading"}
            candidates.update(source_key(b["text"]) for b in page["blocks"] if len(b["text"]) <= 160
                              and source_key(b["text"]) in toc)
            candidates.discard("")
            if not candidates or not 1 <= n <= len(doc):
                continue
            source = doc[n - 1]
            native = []
            for block in source.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]:
                for line in block.get("lines", []):
                    spans = line["spans"]
                    value = source_key("".join(s["text"] for s in spans))
                    if value:
                        native.append((value, line["bbox"], any(s["flags"] & 16 for s in spans)))
            native.sort(key=lambda line: (line[1][1], line[1][0]))
            for value in candidates:
                evidence[n, value] = "uncertain"
                for i, (line, box, bold) in enumerate(native):
                    centered = abs((box[0] + box[2]) / 2 - source.rect.width / 2) < source.rect.width * .07
                    next_line = native[i + 1] if i + 1 < len(native) else None
                    two_lines = next_line and line + " " + next_line[0] == value and (bold or next_line[2])
                    if (line == value or two_lines) and (value in toc or bold or centered or re.match(r"^\d+ \d+ ", value)):
                        evidence[n, value] = "heading"
                        break
                    if line != value and f" {value} " in f" {line} ":
                        evidence[n, value] = "inline"
    return evidence, toc


def recover_native_gaps(pdf_path, approved_pages, snapshot_pages):
    """Verify small internal gaps from readable native prose or ruled grids."""
    from uzbek_corpus.pipeline.source_quality_recovery import (
        _extract_native_pdf_mixed_layout_page,
        extract_native_pdf_tables_structured,
    )
    import pymupdf

    approved = sorted(p["page"] for p in approved_pages)
    gaps = [n for left, right in zip(approved, approved[1:]) if 1 < right - left <= 5
            for n in range(left + 1, right) if n in snapshot_pages]
    if not gaps or not Path(pdf_path).is_file():
        return []
    recovered = []
    with pymupdf.open(pdf_path) as doc:
        for n in gaps:
            if not 1 <= n <= len(doc):
                continue
            page = doc[n - 1]
            if page.get_images():
                continue
            native_tables = extract_native_pdf_tables_structured(pdf_path, n) if page.get_drawings() else []
            if page.get_drawings() and not native_tables:
                continue
            native = []
            for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]:
                for line in block.get("lines", []):
                    text = "".join(s["text"] for s in line["spans"]).strip()
                    y = line["bbox"][1] / page.rect.height
                    if text.isdecimal() and (y > .89 or y < .08):
                        continue
                    native.append(text)
            source = "\n".join(native)
            if len(source_key(source)) < 250 or detect_corruption(source, block_type="paragraph"):
                continue
            blocks, info, ok = _extract_native_pdf_mixed_layout_page(pdf_path, n, native_tables, [])
            if not ok or info["source_coverage_ratio"] < .98:
                continue
            result = "\n".join(b["text"] for b in blocks)
            numbers = r"\d+(?:[.,]\d+)*"
            if (Counter(source_key(result).split()) != Counter(source_key(source).split())
                    or Counter(re.findall(numbers, result)) != Counter(re.findall(numbers, source))):
                continue
            recovered.append({
                "page": n, "blocks": blocks, "source_tier": "native_pdf_gap_verified",
                "source_verified": True, "inference_model": "deterministic_local_no_llm",
                "candidate_ref": f"{pdf_path}#page={n}",
            })
    return recovered


def repair_vector_table_breaks(pdf_path, pages):
    """Recover a ruled table at a page break when both fragments agree geometrically.

    Reuse the native mixed-layout extractor for these pages only. A possible
    continuation that does not pass the source checks stays deferred.
    """
    if not pdf_path or not Path(pdf_path).is_file():
        return pages, set()
    from uzbek_corpus.pipeline.source_quality_recovery import (
        _extract_native_pdf_mixed_layout_page,
        extract_native_pdf_tables_structured,
    )
    import pymupdf

    by_number = {p["page"]: p for p in pages}
    edge_candidates = {
        p["page"] for p in pages
        if any(b["type"] == "table" for b in p.get("blocks", [])[-3:])
        and p["page"] + 1 in by_number
    }
    if not edge_candidates:
        return pages, set()
    unresolved = set()
    try:
        doc = pymupdf.open(pdf_path)
    except (OSError, ValueError, RuntimeError):
        return pages, edge_candidates
    with doc:
        for n in sorted(edge_candidates):
            if n >= len(doc):
                continue
            left, right = by_number[n], by_number[n + 1]
            a, b = doc[n - 1], doc[n]
            if not a.get_drawings() or not b.get_drawings():
                continue
            tables_a = extract_native_pdf_tables_structured(pdf_path, n)
            tables_b = extract_native_pdf_tables_structured(pdf_path, n + 1)
            if not tables_a or not tables_b:
                continue
            tail = max(tables_a, key=lambda t: t["bbox"][3])
            head = min(tables_b, key=lambda t: t["bbox"][1])
            if tail["bbox"][3] < a.rect.height * .88 or head["bbox"][1] > b.rect.height * .13:
                continue
            if (tail["column_count"] != head["column_count"]
                    or any(abs(tail["bbox"][i] - head["bbox"][i]) > 3 for i in (0, 2))):
                continue
            if any(pg.get_images() for pg in (a, b)) or any(
                block["type"] in {"formula", "poetry", "code"} or "$" in block["text"]
                for page in (left, right) for block in page["blocks"]
            ):
                unresolved.update((n, n + 1))
                continue
            left_blocks, left_info, left_ok = _extract_native_pdf_mixed_layout_page(pdf_path, n, tables_a, [])
            right_blocks, right_info, right_ok = _extract_native_pdf_mixed_layout_page(pdf_path, n + 1, tables_b, [])
            if (not left_ok or not right_ok or left_blocks[-1]["text"] != tail["markdown"]
                    or right_blocks[0]["text"] != head["markdown"]
                    or min(left_info["source_coverage_ratio"], right_info["source_coverage_ratio"]) < .96):
                unresolved.update((n, n + 1))
                continue
            raw_tail = max(a.find_tables(use_layout=False).tables, key=lambda t: t.bbox[3])
            raw_head = min(b.find_tables(use_layout=False).tables, key=lambda t: t.bbox[1])
            if any(
                abs(i[0] - j[0]) > 3 or abs(i[2] - j[2]) > 3
                for i, j in zip(raw_tail.rows[-1].cells, raw_head.rows[0].cells)
                if i is not None and j is not None
            ):
                unresolved.update((n, n + 1))
                continue
            # For a headerless continuation, require a parallel first-column label
            # (for example I, II, III) to distinguish it from a new adjacent table.
            first = head["headers"]
            repeated_header = list(first) == list(tail["headers"])
            last_label = tail["rows"][-1][0] if tail["rows"] else ""
            label_pattern = r"^([IVXLCDM]+|\d+)\s+(\w+)$"
            previous_label = re.fullmatch(label_pattern, last_label)
            next_label = re.fullmatch(label_pattern, first[0])
            if not repeated_header and not (
                previous_label and next_label and previous_label[2] == next_label[2]
                and previous_label[1] != next_label[1]
            ):
                unresolved.update((n, n + 1))
                continue
            structure = {**tail, "rows": tail["rows"] + ([] if repeated_header else [first]) + head["rows"]}
            markdown = render_structured_table_markdown(structure, propagate_merged=False)
            if validate_table(markdown):
                unresolved.update((n, n + 1))
                continue
            left_blocks[-1] = {"type": "table", "text": markdown, "source_end_page": n + 1}
            by_number[n] = {**left, "blocks": left_blocks, "source_tier": "native_pdf_vector_table"}
            by_number[n + 1] = {**right, "blocks": right_blocks[1:], "source_tier": "native_pdf_vector_table"}
    return [by_number[p["page"]] for p in pages], unresolved


def nearby_table_titles(blocks):
    """Mark table titles attached to their caption number or to a native grid."""
    caption = re.compile(r"^\s*\d+(?:\.\d+)*\s*[-–—.]?\s*(?:jadval|жадвал)\b", re.I)
    for index, block in enumerate(blocks[:-1]):
        if block["type"] == "heading" and blocks[index + 1]["type"] == "table":
            before = blocks[index - 1]["text"] if index else ""
            if caption.match(before) or caption.match(block["text"]):
                blocks[index] = {**block, "type": "caption"}
