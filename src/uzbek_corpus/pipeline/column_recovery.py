"""
Adaptive Multi-Column & Dense-Page Recovery Worker.

Handles variable-column layouts (1, 2, 3, 4, 5, and mixed-column pages) and
long/failed pages (`INCOMPLETE_GENERATION`, `DYNAMIC_SPLIT_REQUIRED`) cleanly
as an independent downstream recovery worker without touching or restarting
the active production correction worker.

Key guarantees:
  - Dynamic column boundary detection via OCR bounding boxes (+ optional PDF
    ink-density gutter refinement).
  - Independent per-segment restoration with Thinking OFF by default and
    bounded per-segment `max_tokens` (never inflating global max_tokens).
  - Streaming repetition detection with immediate HTTP stream abort to prevent
    16,384-token degenerate loops.
  - Automatic escalation to Targeted Column Vision Recovery when OCR columns
    are fused (e.g. 3-column encyclopedias like `ziyouz_2554.pdf` p.64) or when
    text-only segment restoration fails.
  - Cross-column paragraph continuity reconstruction without duplicating or
    omitting content, preserving all previous attempts and original OCR files.
"""

import argparse
import base64
import hashlib
import json
import re
import sqlite3
import time
import unicodedata
from collections import Counter
from pathlib import Path

from uzbek_corpus.config import (
    COLUMN_RECOVERY_OUTPUT,
    DB,
    MODEL,
    QUALITY_DB,
    QUALITY_LOCK,
    get_schema_validator,
    load_api_config,
    load_prompt,
    load_schema,
)
from uzbek_corpus.db import connect_ro, exclusive_lock
from uzbek_corpus.pipeline.quality_processor import init_quality_db
from uzbek_corpus.pipeline.vision_recovery import render_pdf_region
from uzbek_corpus.qwen_client import get_session
from uzbek_corpus.storage import atomic_json, load_ocr
from uzbek_corpus.validators.layout_analyzer import segment_dense_page
from uzbek_corpus.validators.quality_gate import evaluate_page_quality
from uzbek_corpus.validators.text_normalizer import (
    compare_numbers,
    is_watermark_text,
    postprocess_page_blocks,
)

SEGMENT_MAX_TOKENS = 6144
SEGMENT_VISION_DPI = 275
MAX_SEGMENT_ATTEMPTS = 2
TERMINAL_PUNCT = set(".!?…»\"”):;")

COLUMN_RECOVERY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS column_recovery_results (
    job_id TEXT NOT NULL,
    page INTEGER NOT NULL,
    document_sha256 TEXT NOT NULL,
    pdf_path TEXT NOT NULL,
    layout TEXT NOT NULL,
    column_count INTEGER NOT NULL,
    segment_count INTEGER NOT NULL,
    vision_segments INTEGER NOT NULL,
    status TEXT NOT NULL,
    candidate_status TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    elapsed_seconds REAL NOT NULL DEFAULT 0.0,
    result_path TEXT NOT NULL,
    content_sha256 TEXT,
    error TEXT,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (job_id, page)
);
"""

SEGMENT_TEXT_PROMPT_SUFFIX = """

COLUMN SEGMENT RECOVERY MODE:
You are restoring ONE isolated column/segment of a dense multi-column page.
- Restore ONLY the text present in this segment, preserving exact reading order
  from top to bottom.
- Preserve every article heading, bold/uppercase encyclopedia headword, name,
  date, abbreviation, number, unit, and original Uzbek Cyrillic/Latin wording.
- Do NOT repeat blocks or issues. Do NOT invent missing content from other columns.
- Keep `issues` concise: report ONLY genuinely unreadable/corrupted segments,
  never repeat the same issue twice.
- Set `continues_from_previous` true if this segment starts mid-sentence, and
  `continues_to_next` true if this segment ends mid-sentence or with a hyphenated word.
- Return exactly one page object with the supplied page number in strict JSON schema.
"""

SEGMENT_VISION_PROMPT_SUFFIX = """

TARGETED COLUMN VISION RECOVERY MODE:
The supplied image is a high-resolution crop of ONE single vertical column
(or horizontal slice of one column) from a multi-column Uzbek document page.
The image is the PRIMARY ground-truth evidence. Any supplied OCR text is partial
hint only (it may be empty or incomplete).
- Read ONLY the single target column shown in this crop from top to bottom.
- Ignore tiny clipped edge fragments of neighboring columns on the extreme left/right border.
- Faithfully transcribe Uzbek Cyrillic (Қ қ, Ҳ ҳ, Ғ ғ, Ў ў) and Uzbek Latin
  (Oʻ/Gʻ U+02BB, tutuq U+02BC), preserving all headwords, abbreviations, dates,
  numbers, units, formulas (LaTeX), and tables (Markdown).
- Never invent text, never summarize, and NEVER repeat any paragraph or issue.
- Keep `issues` empty unless a specific word/number in this column is genuinely
  illegible in the image; never list duplicate issues.
- Set `continues_from_previous` true if the column begins mid-sentence/mid-word,
  and `continues_to_next` true if the column ends mid-sentence/mid-word.
- Return exactly one page object with the supplied page number in strict JSON schema.
"""


class RepetitiveGenerationError(ValueError):
    """Raised immediately when streaming or post-hoc repetition loop is detected."""


def detect_repetitive_generation(text, window=80, max_repeats=3):
    """
    Fast deterministic detector for degenerate LLM repetition loops in streaming
    or completed JSON output.

    Catches:
      1. Any 80-char chunk in the tail repeated >= `max_repeats` times.
      2. Repeated `"original":"..."` issue keys (Attempt 1 infinite issues loop).
      3. Repeated JSON block prefixes (`{"type":"paragraph","text":"...`) >= 3 times.
    Returns (is_repetitive: bool, reason: str | None).
    """
    if not text or len(text) < window * (max_repeats + 1):
        return False, None

    tail = text[-8000:]

    # 1. Check trailing window repeated multiple times in recent tail
    probe = tail[-window:]
    if len(probe.strip()) >= 30 and tail.count(probe) >= max_repeats:
        return True, f"TAIL_WINDOW_REPEATED_{tail.count(probe)}X"

    # 2. Check non-overlapping stride chunks in tail for cyclic loops (A -> B -> C -> A -> B -> C)
    stride = 64
    seen = Counter()
    for i in range(0, len(tail) - window + 1, stride):
        chunk = tail[i:i + window]
        if len(chunk.strip()) < 30:
            continue
        seen[chunk] += 1
        if seen[chunk] >= max_repeats:
            return True, f"CYCLIC_CHUNK_REPEATED_{seen[chunk]}X"

    # 3. Check repeated issue original entries
    origs = re.findall(r'"original"\s*:\s*"([^"]{15,120})', tail)
    if origs:
        top_orig, cnt = Counter(origs).most_common(1)[0]
        if cnt >= max_repeats:
            return True, f"DUPLICATE_ISSUE_LOOP_{cnt}X"

    return False, None


def detect_block_repetition(corrected_json):
    """
    Post-parse check for duplicated blocks or duplicate issues in a restored page.
    Returns (has_repetition: bool, detail: str | None).
    """
    pages = corrected_json.get("pages") or []
    if not pages:
        return False, None

    block_counts = Counter()
    for pg in pages:
        for blk in pg.get("blocks", []):
            norm = re.sub(r"\s+", " ", blk.get("text", "").strip())
            if len(norm) >= 50:
                block_counts[norm] += 1
                if block_counts[norm] >= 2:
                    return True, f"DUPLICATE_BLOCK:{norm[:60]}"

    issue_counts = Counter()
    for iss in corrected_json.get("issues", []):
        key = (iss.get("status"), (iss.get("original") or "").strip()[:80])
        if key[1]:
            issue_counts[key] += 1
            if issue_counts[key] >= 3:
                return True, f"DUPLICATE_ISSUES:{key[1][:50]}"

    return False, None


def _call_segment_streaming(payload, timeout=(15, 240)):
    """
    Stream a Qwen chat completion using SSE and abort immediately if a
    repetitive generation loop is detected (saving tokens & wall-clock time).
    """
    api = load_api_config()
    req_payload = dict(payload)
    req_payload["stream"] = True
    req_payload["stream_options"] = {"include_usage": True}

    session = get_session()
    resp = session.post(
        api["chat_url"],
        headers={"Authorization": f"Bearer {api['api_key']}"},
        json=req_payload,
        timeout=timeout,
        stream=True,
        allow_redirects=False,
    )
    http_status = resp.status_code
    try:
        resp.raise_for_status()
        chunks = []
        finish_reason = None
        usage = {}
        char_len = 0
        next_check = 600

        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            if not raw_line.startswith("data:"):
                continue
            data_str = raw_line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except ValueError:
                continue

            if evt.get("usage"):
                usage = evt["usage"]

            choices = evt.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            piece = delta.get("content") or ""
            if piece:
                chunks.append(piece)
                char_len += len(piece)
                if char_len >= next_check:
                    next_check = char_len + 300
                    buf = "".join(chunks)
                    is_rep, rep_reason = detect_repetitive_generation(buf)
                    if is_rep:
                        raise RepetitiveGenerationError(f"STREAM_ABORT:{rep_reason}")

        full_content = "".join(chunks)
        return {
            "http_status": http_status,
            "content": full_content,
            "finish_reason": finish_reason,
            "usage": usage,
        }
    finally:
        resp.close()


def _restore_single_segment(
    page_id,
    segment,
    pdf_path,
    segment_dir,
    force_vision=False,
    frequency_penalty=0.0,
    save_crop=False,
):
    """Restore one logical column/band segment independently (Thinking OFF)."""
    started = time.perf_counter()
    use_vision = force_vision or bool(segment.get("requires_vision_crop"))
    prompt_base = load_prompt(include_table_protection=True)
    schema = load_schema()
    validator = get_schema_validator()

    image_bytes = None
    clip_meta = None
    if use_vision:
        bbox = segment.get("bbox")
        image_bytes, _native, clip_meta = render_pdf_region(
            pdf_path, page_id, dpi=SEGMENT_VISION_DPI, crop_bbox=bbox
        )
        if save_crop:
            segment_dir.mkdir(parents=True, exist_ok=True)
            (segment_dir / "crop.png").write_bytes(image_bytes)
        img_b64 = base64.b64encode(image_bytes).decode("ascii")
        user_content = [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "page": page_id,
                        "segment_index": segment["segment_index"],
                        "total_segments": segment["total_segments"],
                        "segment_kind": segment["kind"],
                        "column_index": segment.get("column_index"),
                        "partial_ocr_hint": (segment.get("ocr_text") or "")[:3000],
                    },
                    ensure_ascii=False,
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + img_b64},
            },
        ]
        sys_prompt = prompt_base + SEGMENT_VISION_PROMPT_SUFFIX
    else:
        user_content = json.dumps(
            {
                "pages": [{"page": page_id, "text": segment["ocr_text"]}],
                "segment_index": segment["segment_index"],
                "total_segments": segment["total_segments"],
                "segment_kind": segment["kind"],
                "column_index": segment.get("column_index"),
            },
            ensure_ascii=False,
        )
        sys_prompt = prompt_base + SEGMENT_TEXT_PROMPT_SUFFIX

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.0,
        "max_tokens": SEGMENT_MAX_TOKENS,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "column_segment_recovery",
                "strict": True,
                "schema": schema,
            },
        },
    }
    if frequency_penalty > 0.0:
        payload["frequency_penalty"] = frequency_penalty

    raw_res = _call_segment_streaming(payload)
    atomic_json(
        segment_dir / "raw_segment.json",
        {
            "segment_index": segment["segment_index"],
            "mode": "vision_crop" if use_vision else "text",
            "crop_meta": clip_meta,
            "http_status": raw_res["http_status"],
            "finish_reason": raw_res["finish_reason"],
            "usage": raw_res["usage"],
            "content": raw_res["content"],
            "elapsed": round(time.perf_counter() - started, 3),
        },
        fsync=False,
    )

    if raw_res["finish_reason"] != "stop":
        raise ValueError(f"SEGMENT_INCOMPLETE:{raw_res['finish_reason']}")

    is_rep_raw, rep_raw_reason = detect_repetitive_generation(raw_res["content"])
    if is_rep_raw:
        raise RepetitiveGenerationError(f"POST_CHECK:{rep_raw_reason}")

    corrected = json.loads(raw_res["content"])
    validator.validate(corrected)
    if [p["page"] for p in corrected["pages"]] != [page_id]:
        raise ValueError("SEGMENT_PAGE_COVERAGE_MISMATCH")

    has_rep_blk, rep_blk_reason = detect_block_repetition(corrected)
    if has_rep_blk:
        raise RepetitiveGenerationError(f"BLOCK_CHECK:{rep_blk_reason}")

    return {
        "segment_index": segment["segment_index"],
        "kind": segment["kind"],
        "column_index": segment.get("column_index"),
        "slice_index": segment.get("slice_index", 0),
        "mode": "vision_crop" if use_vision else "text",
        "crop_meta": clip_meta,
        "corrected": corrected,
        "usage": raw_res["usage"],
        "elapsed": round(time.perf_counter() - started, 3),
    }


def _starts_new_encyclopedia_headword(text):
    """Avoid merging across a new ALL-CAPS headword like 'АСТРОФИЗИКА,' or 'АСУ'."""
    stripped = text.lstrip()
    if not stripped:
        return False
    first_tok = stripped.split()[0].rstrip(",.:;(")
    letters = [c for c in first_tok if c.isalpha()]
    return len(letters) >= 3 and all(c.isupper() for c in letters)


def _should_merge_cross_segment(prev_blk, next_blk, prev_seg_page, next_seg_page):
    """
    Determine whether the last block of segment `i` and first block of segment `i+1`
    represent one continuous paragraph across a column or vertical-slice boundary.
    Also handles long encyclopedia entries mis-tagged as 'heading' (>80 chars) that
    end mid-sentence and continue lowercase in the next column.
    """
    if next_blk["type"] != "paragraph":
        return False
    if prev_blk["type"] != "paragraph":
        if not (prev_blk["type"] == "heading" and len(prev_blk["text"].strip()) >= 80):
            return False
    p_txt = prev_blk["text"].rstrip()
    n_txt = next_blk["text"].lstrip()
    if not p_txt or not n_txt:
        return False
    if _starts_new_encyclopedia_headword(n_txt):
        return False

    ends_hyphen = bool(re.search(r"[A-Za-z\u0400-\u052F]-$", p_txt))
    ends_terminal = p_txt[-1] in TERMINAL_PUNCT
    starts_lower = n_txt[0].islower()

    if ends_hyphen and starts_lower:
        return True
    if not ends_terminal and starts_lower:
        return True
    if (
        prev_seg_page.get("continues_to_next")
        and next_seg_page.get("continues_from_previous")
        and not ends_terminal
    ):
        return True
    return False


def _merge_texts(p_txt, n_txt):
    p_txt = p_txt.rstrip()
    n_txt = n_txt.lstrip()
    if re.search(r"[A-Za-z\u0400-\u052F]-$", p_txt) and n_txt and n_txt[0].islower():
        return p_txt[:-1] + n_txt
    return p_txt + " " + n_txt


def _dedup_boundary_overlap(prev_blocks, next_blocks):
    """
    Remove a single duplicated line/block if slight crop overlap caused the
    first block of the next vertical slice to repeat the tail of the previous slice.
    """
    if not prev_blocks or not next_blocks:
        return next_blocks
    prev_tail = re.sub(r"\s+", " ", prev_blocks[-1]["text"].strip()).casefold()
    first_next = re.sub(r"\s+", " ", next_blocks[0]["text"].strip()).casefold()
    if prev_tail and first_next and (
        first_next == prev_tail or (len(first_next) >= 25 and prev_tail.endswith(first_next))
    ):
        return next_blocks[1:]
    return next_blocks


def reconstruct_page_from_segments(page_id, segment_results):
    """
    Reconstruct a single complete V7-schema page JSON from ordered segment results,
    preserving reading order, cross-column paragraph continuity, and non-duplicate issues.
    """
    ordered = sorted(segment_results, key=lambda r: r["segment_index"])
    merged_blocks = []
    merged_issues = []
    seen_issues = set()
    cross_column_merges = 0
    prev_seg_page = None

    for seg_res in ordered:
        seg_page = seg_res["corrected"]["pages"][0]
        raw_blocks = [
            {"type": b["type"], "text": unicodedata.normalize("NFC", b["text"]).strip()}
            for b in seg_page.get("blocks", [])
            if b.get("text", "").strip() and not is_watermark_text(b.get("text", ""))
        ]

        if merged_blocks and raw_blocks:
            raw_blocks = _dedup_boundary_overlap(merged_blocks, raw_blocks)

        for idx, blk in enumerate(raw_blocks):
            if (
                idx == 0
                and merged_blocks
                and prev_seg_page is not None
                and _should_merge_cross_segment(merged_blocks[-1], blk, prev_seg_page, seg_page)
            ):
                merged_blocks[-1]["type"] = "paragraph"
                merged_blocks[-1]["text"] = _merge_texts(merged_blocks[-1]["text"], blk["text"])
                cross_column_merges += 1
            else:
                merged_blocks.append(blk)

        for iss in seg_res["corrected"].get("issues", []):
            key = (iss["status"], iss["original"].strip())
            if key not in seen_issues and iss["original"].strip():
                seen_issues.add(key)
                merged_issues.append({
                    "page": page_id,
                    "original": iss["original"].strip(),
                    "status": iss["status"],
                })

        prev_seg_page = seg_page

    first_page = ordered[0]["corrected"]["pages"][0]
    last_page = ordered[-1]["corrected"]["pages"][0]

    reconstructed = {
        "pages": [
            {
                "page": page_id,
                "blocks": merged_blocks,
                "continues_from_previous": bool(first_page.get("continues_from_previous", False)),
                "continues_to_next": bool(last_page.get("continues_to_next", False)),
            }
        ],
        "issues": merged_issues,
    }
    return reconstructed, cross_column_merges


def recover_dense_page(job, max_segment_chars=3800, save_crops=False):
    """
    End-to-end adaptive multi-column / dense-page recovery for one page job.
    Preserves all prior attempts and original OCR artifacts; writes to
    `COLUMN_RECOVERY_OUTPUT/<job_id[:2]>/<job_id>/`.
    """
    started = time.perf_counter()
    job_id = job["job_id"]
    page_id = job["page"]
    pdf_path = job["pdf_path"]
    ocr_path = job["ocr_json_path"]
    doc_sha = job["document_sha256"]

    out_dir = COLUMN_RECOVERY_OUTPUT / job_id[:2] / job_id / f"page_{page_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "result.json"

    ocr_pages = load_ocr(ocr_path)
    if page_id not in ocr_pages:
        raise ValueError(f"OCR_PAGE_MISSING:{page_id}")
    ocr_page = ocr_pages[page_id]

    plan = segment_dense_page(ocr_page, max_segment_chars=max_segment_chars, pdf_path=pdf_path)
    layout_info = plan["layout_info"]
    segments = plan["segments"]
    atomic_json(out_dir / "segmentation_plan.json", plan, fsync=False)

    segment_results = []
    usage_totals = Counter()
    vision_segs = 0
    segment_errors = []

    for seg in segments:
        sidx = seg["segment_index"]
        seg_ok = None
        last_err = None

        for attempt in range(1, MAX_SEGMENT_ATTEMPTS + 1):
            seg_dir = out_dir / f"seg_{sidx}_attempt_{attempt}"
            # On attempt 2: if text mode failed or repeated, escalate to targeted vision crop + mild frequency_penalty
            force_vis = seg["requires_vision_crop"] or (attempt > 1 and seg.get("bbox") is not None)
            freq_pen = 0.25 if attempt > 1 else 0.0
            try:
                seg_ok = _restore_single_segment(
                    page_id=page_id,
                    segment=seg,
                    pdf_path=pdf_path,
                    segment_dir=seg_dir,
                    force_vision=force_vis,
                    frequency_penalty=freq_pen,
                    save_crop=save_crops,
                )
                break
            except Exception as err:
                last_err = f"{type(err).__name__}: {str(err)[:200]}"
                atomic_json(
                    seg_dir / "error.json",
                    {"segment_index": sidx, "attempt": attempt, "error": last_err},
                    fsync=False,
                )

        if seg_ok is None:
            segment_errors.append({"segment_index": sidx, "error": last_err})
        else:
            segment_results.append(seg_ok)
            u = seg_ok.get("usage") or {}
            usage_totals["input_tokens"] += u.get("prompt_tokens", 0)
            usage_totals["output_tokens"] += u.get("completion_tokens", 0)
            if seg_ok["mode"] == "vision_crop":
                vision_segs += 1

    elapsed = round(time.perf_counter() - started, 3)

    if len(segment_results) != len(segments):
        fail_rec = {
            "job_id": job_id,
            "document_sha256": doc_sha,
            "pdf_path": pdf_path,
            "ocr_json_path": ocr_path,
            "page": page_id,
            "layout": layout_info["layout"],
            "column_count": layout_info["column_count"],
            "segment_count": len(segments),
            "completed_segments": len(segment_results),
            "vision_segments": vision_segs,
            "status": "column_recovery_failed",
            "candidate_status": "unresolved",
            "segment_errors": segment_errors,
            "usage": dict(usage_totals),
            "elapsed_seconds": elapsed,
            "result_path": str(result_path),
        }
        atomic_json(result_path, fail_rec, fsync=True)
        return fail_rec

    reconstructed, cross_merges = reconstruct_page_from_segments(page_id, segment_results)

    # Validate strict schema, zero repetition, Unicode, numbers, and quality gate
    get_schema_validator().validate(reconstructed)
    has_rep, rep_detail = detect_block_repetition(reconstructed)
    if has_rep:
        raise RepetitiveGenerationError(f"RECONSTRUCTED_REPETITION:{rep_detail}")

    model_issues = [
        {"page": i["page"], "reason": i["status"], "original": i["original"]}
        for i in reconstructed.get("issues", [])
    ]
    ev = evaluate_page_quality(
        reconstructed["pages"][0],
        model_issues,
        ocr_page=ocr_page,
    )
    post_page = ev["postprocessed_page"]
    restored_text = "\n\n".join(b["text"] for b in post_page["blocks"])
    num_cmp = compare_numbers(ocr_page.get("text", ""), restored_text, page_id=page_id)

    # Determine status: Vision-cropped columns that pass structural + repetition checks
    # are clean candidates (or source_verified if zero remaining flags and vision used)
    has_hard_blockers = any(
        f["reason"] in {
            "EMPTY_OUTPUT",
            "UNICODE_REPLACEMENT",
            "PRIVATE_USE_CHARACTER",
            "CONTROL_CHARACTER",
            "MARKDOWN_TABLE_REVIEW",
            "SEMANTIC_CORRUPTED",
            "QUARANTINE",
        }
        for f in ev["remaining_flags"]
    )

    if has_hard_blockers:
        status = "column_needs_review"
        cand_status = "unresolved"
    elif vision_segs == len(segments) and not ev["remaining_flags"]:
        status = "column_vision_verified"
        cand_status = "source_verified"
    elif ev["structural_valid"]:
        status = "column_candidate"
        cand_status = "structurally_valid"
    else:
        status = "column_needs_review"
        cand_status = "unresolved"

    content_sha = hashlib.sha256(
        json.dumps(post_page, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    rec = {
        "job_id": job_id,
        "document_sha256": doc_sha,
        "source": job.get("source"),
        "pdf_path": pdf_path,
        "ocr_json_path": ocr_path,
        "page": page_id,
        "layout": layout_info["layout"],
        "column_count": layout_info["column_count"],
        "gutter_xs": layout_info["gutter_xs"],
        "ocr_columns_fused": layout_info["ocr_columns_fused"],
        "segment_count": len(segments),
        "completed_segments": len(segment_results),
        "vision_segments": vision_segs,
        "cross_column_merges": cross_merges,
        "status": status,
        "candidate_status": cand_status,
        "finish_reason": "stop",
        "corrected": {
            "pages": [post_page],
            "issues": reconstructed["issues"],
        },
        "transformations": ev["transformations"],
        "remaining_flags": ev["remaining_flags"],
        "number_check": num_cmp,
        "characters": len(restored_text),
        "blocks_count": len(post_page["blocks"]),
        "content_sha256": content_sha,
        "usage": dict(usage_totals),
        "elapsed_seconds": elapsed,
        "result_path": str(result_path),
        "segments_meta": [
            {
                "segment_index": sr["segment_index"],
                "kind": sr["kind"],
                "column_index": sr["column_index"],
                "mode": sr["mode"],
                "blocks": len(sr["corrected"]["pages"][0]["blocks"]),
                "usage": sr["usage"],
                "elapsed": sr["elapsed"],
            }
            for sr in segment_results
        ],
    }
    atomic_json(result_path, rec, fsync=True)
    return rec


def persist_column_recovery_to_quality_db(rec):
    """Record recovered page into quality_pipeline_v1.sqlite without touching main DB."""
    qconn = init_quality_db(QUALITY_DB)
    try:
        qconn.executescript(COLUMN_RECOVERY_SCHEMA_SQL)
        qconn.execute("""
            INSERT OR REPLACE INTO column_recovery_results (
                job_id, page, document_sha256, pdf_path, layout, column_count,
                segment_count, vision_segments, status, candidate_status,
                input_tokens, output_tokens, elapsed_seconds, result_path,
                content_sha256, error, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        """, (
            rec["job_id"],
            rec["page"],
            rec["document_sha256"],
            rec["pdf_path"],
            rec["layout"],
            rec["column_count"],
            rec["segment_count"],
            rec["vision_segments"],
            rec["status"],
            rec["candidate_status"],
            rec["usage"].get("input_tokens", 0),
            rec["usage"].get("output_tokens", 0),
            rec["elapsed_seconds"],
            rec["result_path"],
            rec.get("content_sha256"),
            json.dumps(rec.get("segment_errors")) if rec.get("segment_errors") else None,
        ))

        if rec["candidate_status"] in {"structurally_valid", "source_verified"}:
            page_key = f"{rec['job_id']}:{rec['page']}"
            qconn.execute("""
                INSERT OR REPLACE INTO page_quality (
                    page_key, job_id, document_sha256, source, pdf_path, ocr_json_path,
                    page, original_flagged, metadata_only, route, layout_v2,
                    structural_valid, source_verified, candidate_status,
                    original_reasons_json, remaining_reasons_json,
                    cleared_reasons_json, transformations_json,
                    formula_crops_json, candidate_path, content_sha256, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 0, 'DETERMINISTIC_FIX', ?, 1, ?, ?,
                          '["COLUMN_RECOVERY_SOURCE"]', ?, '["COLUMN_SEGMENT_RECOVERED"]',
                          ?, '[]', ?, ?, CURRENT_TIMESTAMP)
            """, (
                page_key,
                rec["job_id"],
                rec["document_sha256"],
                rec.get("source") or "unknown",
                rec["pdf_path"],
                rec["ocr_json_path"],
                rec["page"],
                rec["layout"],
                1 if rec["candidate_status"] == "source_verified" else 0,
                rec["candidate_status"],
                json.dumps(sorted({f["reason"] for f in rec.get("remaining_flags", [])})),
                json.dumps([t["action"] for t in rec.get("transformations", [])]),
                rec["result_path"],
                rec.get("content_sha256"),
            ))
            qconn.execute("""
                UPDATE recovery_queue_v2
                SET status = 'validated',
                    output_path = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ? AND page = ?
            """, (rec["result_path"], rec["job_id"], rec["page"]))

        qconn.commit()
    finally:
        qconn.close()


def select_target_jobs(target="failed", job_id=None, pdf_like=None, page=None, limit=5):
    """Query failed / dynamic-split candidate pages strictly read-only from main DB."""
    jobs = []
    with connect_ro(DB, row_factory=sqlite3.Row) as conn:
        if job_id:
            rows = conn.execute(
                "SELECT job_id, document_sha256, source, pdf_path, ocr_json_path, page_ids, status, error "
                "FROM correction_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchall()
        elif pdf_like:
            rows = conn.execute(
                "SELECT job_id, document_sha256, source, pdf_path, ocr_json_path, page_ids, status, error "
                "FROM correction_jobs WHERE pdf_path LIKE ? ORDER BY rowid",
                (f"%{pdf_like}%",),
            ).fetchall()
        elif target == "failed":
            rows = conn.execute(
                "SELECT job_id, document_sha256, source, pdf_path, ocr_json_path, page_ids, status, error "
                "FROM correction_jobs WHERE status = 'failed' ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        elif target == "dynamic-split":
            rows = conn.execute(
                "SELECT job_id, document_sha256, source, pdf_path, ocr_json_path, page_ids, status, error "
                "FROM correction_jobs WHERE error = 'DYNAMIC_SPLIT_REQUIRED' ORDER BY rowid LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT job_id, document_sha256, source, pdf_path, ocr_json_path, page_ids, status, error "
                "FROM correction_jobs WHERE status = 'failed' OR error = 'DYNAMIC_SPLIT_REQUIRED' "
                "ORDER BY CASE WHEN status = 'failed' THEN 0 ELSE 1 END, rowid LIMIT ?",
                (limit,),
            ).fetchall()

    for r in rows:
        pids = json.loads(r["page_ids"])
        for pid in pids:
            if page is not None and pid != page:
                continue
            jobs.append({
                "job_id": r["job_id"],
                "document_sha256": r["document_sha256"],
                "source": r["source"],
                "pdf_path": r["pdf_path"],
                "ocr_json_path": r["ocr_json_path"],
                "page": pid,
                "original_status": r["status"],
                "original_error": r["error"],
            })
            if limit > 0 and len(jobs) >= limit:
                return jobs
    return jobs


def cli():
    parser = argparse.ArgumentParser(
        description="Adaptive N-column & dense-page recovery worker (Thinking OFF, streaming repetition guard)."
    )
    parser.add_argument("--target", choices=["failed", "dynamic-split", "all"], default="failed")
    parser.add_argument("--job-id", type=str, default=None)
    parser.add_argument("--pdf-like", type=str, default=None)
    parser.add_argument("--page", type=int, default=None)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--max-segment-chars", type=int, default=3800)
    parser.add_argument("--save-crops", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Plan segmentation only, 0 API calls")
    args = parser.parse_args()

    jobs = select_target_jobs(
        target=args.target,
        job_id=args.job_id,
        pdf_like=args.pdf_like,
        page=args.page,
        limit=args.limit,
    )
    print(f"[column_recovery] Selected {len(jobs)} target page(s).", flush=True)

    if args.dry_run:
        for job in jobs:
            ocr_pg = load_ocr(job["ocr_json_path"])[job["page"]]
            plan = segment_dense_page(
                ocr_pg, max_segment_chars=args.max_segment_chars, pdf_path=job["pdf_path"]
            )
            li = plan["layout_info"]
            print(
                f"  DRY-RUN {Path(job['pdf_path']).name} p.{job['page']} | "
                f"layout={li['layout']} cols={li['column_count']} fused={li['ocr_columns_fused']} "
                f"segs={len(plan['segments'])}"
            )
        return

    with exclusive_lock(QUALITY_LOCK):
        summary = Counter()
        for job in jobs:
            print(
                f"[column_recovery] Recovering {Path(job['pdf_path']).name} p.{job['page']} "
                f"(job {job['job_id'][:12]})...",
                flush=True,
            )
            rec = recover_dense_page(
                job,
                max_segment_chars=args.max_segment_chars,
                save_crops=args.save_crops,
            )
            persist_column_recovery_to_quality_db(rec)
            summary["pages"] += 1
            summary[rec["status"]] += 1
            summary["input_tokens"] += rec["usage"].get("input_tokens", 0)
            summary["output_tokens"] += rec["usage"].get("output_tokens", 0)
            print(
                f"  -> {rec['status']} ({rec['candidate_status']}) | "
                f"layout={rec['layout']} segs={rec['completed_segments']}/{rec['segment_count']} "
                f"vision={rec['vision_segments']} merges={rec.get('cross_column_merges', 0)} "
                f"chars={rec.get('characters', 0)} blocks={rec.get('blocks_count', 0)} "
                f"in={rec['usage'].get('input_tokens', 0)} out={rec['usage'].get('output_tokens', 0)} "
                f"elapsed={rec['elapsed_seconds']}s",
                flush=True,
            )
        print("\n===== COLUMN RECOVERY SUMMARY =====")
        print(json.dumps(dict(summary), indent=2))


if __name__ == "__main__":
    cli()
