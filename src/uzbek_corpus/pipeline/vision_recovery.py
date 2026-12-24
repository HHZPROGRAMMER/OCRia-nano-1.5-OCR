import argparse
import base64
import fcntl
import json
import shutil
import sqlite3
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf as fitz

from uzbek_corpus.config import (
    DB,
    LOCK,
    MODEL,
    QUALITY_DB,
    QUALITY_LOCK,
    ROOT,
    get_schema_validator,
    load_api_config,
    load_prompt,
    load_schema,
)
from uzbek_corpus.qwen_client import get_session
from uzbek_corpus.storage import atomic_json, load_ocr
from uzbek_corpus.validators.layout_analyzer import locate_region_bbox
from uzbek_corpus.validators.layout_preprocessor import preprocess_page
from uzbek_corpus.validators.quality_gate import evaluate_page_quality

_api = load_api_config()
URL, KEY = _api["chat_url"], _api["api_key"]
PROMPT = load_prompt()
SCHEMA = load_schema()
VALIDATOR = get_schema_validator()

# ==========================================
# CONFIGURATION (Section 20 Policy)
# ==========================================

OUTPUT = ROOT / "processed/qwen_vision_recovery"

CONCURRENCY = 8
MAX_TOKENS = 16384
DEFAULT_DPI = 250
FORMULA_CROP_DPI = 300
ARABIC_HIGH_DPI = 350
MAX_ATTEMPTS = 2
VISION_THINKING_DEFAULT = False
MIN_FREE_GIB = 50
DEFAULT_LIMIT = 8

VISION_PROMPT = PROMPT + """

VISION RECOVERY MODE:

Restore exactly one target page.

The original PDF image is the primary evidence.
OCR and native PDF text are supporting evidence only.

Preserve:
- Original reading order.
- Independent columns.
- Poetry lines and stanza boundaries.
- Headings, paragraphs and lists.
- Names, facts, dates, numbers and units.
- Footnotes and captions.
- Uzbek Latin and Cyrillic.
- Author's original wording and style.

Correct genuine OCR errors, but do not rewrite
readable source text.

Do not duplicate text from supporting evidence.

Use U+02BB for Oʻ/Gʻ.
Use U+02BC for the Uzbek tutuq sign.

Convert mathematical formulas to LaTeX.
Convert tables to Markdown.

Remove only verified layout artifacts.
Do not remove meaningful numerical values.

If something is unreadable, report an issue.
Never invent missing content.

Return exactly one page in the strict JSON schema.
"""

TARGETED_FORMULA_PROMPT = VISION_PROMPT + """

TARGETED FORMULA REGION MODE:
The supplied image is a high-resolution crop of the affected mathematical
formula region on the target page. Restore the exact mathematical expression(s)
into valid LaTeX without solving, simplifying, or altering numerical values,
and return the complete target page JSON preserving all unaffected blocks.
"""


def _select_formula_crop_bbox(flags, ocr_page, precomputed_crops=None):
    """
    Use targeted formula-region cropping ONLY when the page's visual flags are
    strictly formula-related and a reliable OCR bounding box can be located.
    Falls back to full-page Vision (returns None) whenever tables, multi-column
    layout, or unlocatable regions are present.
    """
    reasons = {f.get("reason", "") for f in (flags or [])}
    non_formula_visual = reasons & {
        "NEEDS_TABLE_RECOVERY",
        "MARKDOWN_TABLE_REVIEW",
        "TABLE_MERGED_CELL_REVIEW",
        "TABLE_MISSING_CELLS_REVIEW",
        "TABLE_ROW_ALIGNMENT_REVIEW",
        "TABLE_LEADING_ZERO_LOST",
        "PROBABLE_MISSED_TABLE",
        "READING_ORDER_REVIEW",
        "HORIZONTAL_COLUMN_MERGE_REVIEW",
        "NEEDS_IMAGE_REVIEW",
    }
    if non_formula_visual:
        return None

    if precomputed_crops:
        # Merge multiple formula crop boxes on the page into a single bounded crop
        boxes = [c["bbox"] for c in precomputed_crops if isinstance(c, dict) and c.get("bbox")]
        if boxes:
            x0 = max(0.0, min(b["x0"] for b in boxes))
            y0 = max(0.0, min(b["y0"] for b in boxes))
            x1 = min(1.0, max(b["x1"] for b in boxes))
            y1 = min(1.0, max(b["y1"] for b in boxes))
            if (y1 - y0) < 0.85:
                return {"x0": x0, "y0": y0, "x1": x1, "y1": y1}

    for f in (flags or []):
        if f.get("reason") == "NEEDS_FORMULA_RECOVERY" and f.get("original"):
            bbox = locate_region_bbox(ocr_page, f["original"])
            if bbox:
                return bbox
    return None


def render_pdf_region(pdf_path, page_id, dpi=DEFAULT_DPI, crop_bbox=None):
    """
    On-demand PDF rendering (full page or targeted crop).
    Returns (image_bytes, native_text, clip_rect_dict_or_None).
    """
    with fitz.open(pdf_path) as doc:
        if not 1 <= page_id <= len(doc):
            raise ValueError("INVALID_PAGE")
        pdf_page = doc[page_id - 1]
        native = pdf_page.get_text("text", sort=True)

        clip = None
        clip_meta = None
        if crop_bbox is not None:
            rect = pdf_page.rect
            clip = fitz.Rect(
                rect.x0 + crop_bbox["x0"] * rect.width,
                rect.y0 + crop_bbox["y0"] * rect.height,
                rect.x0 + crop_bbox["x1"] * rect.width,
                rect.y0 + crop_bbox["y1"] * rect.height,
            )
            clip_meta = {
                "normalized": crop_bbox,
                "pdf_rect": [round(clip.x0, 2), round(clip.y0, 2), round(clip.x1, 2), round(clip.y1, 2)],
            }

        pix = pdf_page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
        image_bytes = pix.tobytes("png")
    return image_bytes, native, clip_meta


def recover(job, save_image=False):
    started = time.perf_counter()

    recovery_id = job["recovery_id"]
    page_id = job["page"]

    directory = OUTPUT / recovery_id[:2] / recovery_id / f"attempt_{job['attempts']}"
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"

    result = {
        "recovery_id": recovery_id,
        "job_id": job["job_id"],
        "page": page_id,
        "status": "vision_failed",
        "source_verified": False,
        "vision_mode": "full_page",
        "error": None,
    }

    try:
        evidence_path = job.get("evidence_path")
        if evidence_path and Path(evidence_path).is_file():
            evidence = json.loads(Path(evidence_path).read_text(encoding="utf-8"))
            assert evidence["page"] == page_id
            assert evidence["job_id"] == job["job_id"]

        raw = load_ocr(job["ocr_json_path"])
        neighbors = [
            raw[i] for i in range(page_id - 2, page_id + 3) if i in raw and i != page_id
        ]
        cleaned = preprocess_page(raw[page_id], neighbors)
        original = {
            "page": page_id,
            "text": cleaned["text"] if cleaned["text"].strip() else raw[page_id]["text"],
        }

        flags = json.loads(job["details_json"])
        reasons = {flag.get("reason", "") for flag in flags}
        precomputed_crops = (
            json.loads(job["formula_crops_json"])
            if job.get("formula_crops_json")
            else None
        )

        # Policy: Thinking OFF on first attempt; targeted thinking only on retry attempt > 1
        thinking = VISION_THINKING_DEFAULT if job["attempts"] <= 1 else True

        crop_bbox = _select_formula_crop_bbox(flags, raw[page_id], precomputed_crops)
        if crop_bbox is not None:
            dpi = FORMULA_CROP_DPI
            vision_mode = "targeted_formula_crop"
            system_prompt = TARGETED_FORMULA_PROMPT
        else:
            has_arabic_issue = bool(
                reasons & {
                    "ARABIC_OCR_GARBLE",
                    "ARABIC_PRESENTATION_FORM_CORRUPTION",
                    "ARABIC_REPLACEMENT_CHAR",
                    "RTL_LTR_SCRIPT_COLLISION",
                    "NUMERICAL_REFERENCE_CORRUPTED",
                    "NUMERICAL_REFERENCE_GLUED",
                }
            )
            if has_arabic_issue:
                dpi = ARABIC_HIGH_DPI
                system_prompt = VISION_PROMPT + (
                    "\nARABIC-MULTILINGUAL DICTIONARY RULES:\n"
                    "- Preserve all Arabic characters and meaningful diacritics in logical Unicode order.\n"
                    "- Never manually reverse Arabic strings or transliterate Arabic into Cyrillic/Latin.\n"
                    "- Preserve every numerical reference (e.g. 40:27, 113:1, 114:1) verbatim.\n"
                    "- Preserve exact association between Arabic headwords, transliterations, definitions, and references.\n"
                )
            elif reasons & {
                "NEEDS_FORMULA_RECOVERY",
                "NEEDS_TABLE_RECOVERY",
                "MARKDOWN_TABLE_REVIEW",
                "TABLE_MERGED_CELL_REVIEW",
            }:
                dpi = 300
                system_prompt = VISION_PROMPT
            else:
                dpi = DEFAULT_DPI
                system_prompt = VISION_PROMPT
            vision_mode = "full_page"

        image_bytes, native, clip_meta = render_pdf_region(
            job["pdf_path"], page_id, dpi=dpi, crop_bbox=crop_bbox
        )

        image_path_str = None
        if save_image:
            image_path = directory / ("formula_crop.png" if crop_bbox else "source_page.png")
            image_path.write_bytes(image_bytes)
            image_path_str = str(image_path)

        image_base64 = base64.b64encode(image_bytes).decode("ascii")

        correction = json.loads(Path(job["correction_path"]).read_text(encoding="utf-8"))
        previous_page = next(
            p for p in correction["corrected"]["pages"] if p["page"] == page_id
        )

        content = {
            "target_page": original,
            "native_pdf_text": native,
            "previous_restoration": previous_page,
            "validation_flags": flags,
            "artifact_candidates": cleaned["removed_artifacts"],
            "vision_mode": vision_mode,
            "adjacent_context": [
                {"page": p["page"], "text": p["text"]}
                for p in neighbors
                if abs(p["page"] - page_id) == 1
            ],
        }

        payload = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": json.dumps(content, ensure_ascii=False)},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64," + image_base64},
                        },
                    ],
                },
            ],
            "temperature": 0.0,
            "max_tokens": MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "vision_recovery",
                    "strict": True,
                    "schema": SCHEMA,
                },
            },
        }

        result["thinking"] = thinking
        result["dpi"] = dpi
        result["vision_mode"] = vision_mode
        result["crop_provenance"] = clip_meta
        result["image_bytes"] = len(image_bytes)
        result["image_path"] = image_path_str
        result["evidence_path"] = evidence_path

        response = get_session().post(
            URL,
            headers={"Authorization": f"Bearer {KEY}"},
            json=payload,
            timeout=(15, 300),
            allow_redirects=False,
        )

        result["http_status"] = response.status_code
        response.raise_for_status()

        data = response.json()
        atomic_json(directory / "raw_response.json", data)

        result["usage"] = data.get("usage", {})
        choice = data["choices"][0]
        result["finish_reason"] = choice["finish_reason"]
        if choice["finish_reason"] != "stop":
            raise ValueError("INCOMPLETE_GENERATION")

        corrected = json.loads(choice["message"]["content"])
        VALIDATOR.validate(corrected)
        if [p["page"] for p in corrected["pages"]] != [page_id]:
            raise ValueError("PAGE_COVERAGE_MISMATCH")

        for page in corrected["pages"]:
            for block in page["blocks"]:
                block["text"] = unicodedata.normalize("NFC", block["text"])

        # Evaluate using the improved page-level quality gate (no false-positive loops!)
        model_issue_flags = [
            {"page": iss["page"], "reason": iss["status"], "original": iss["original"]}
            for iss in corrected.get("issues", [])
            if iss.get("page") == page_id
        ]
        ev = evaluate_page_quality(
            corrected["pages"][0],
            model_issue_flags,
            ocr_page=raw[page_id],
            removed_artifacts=cleaned["removed_artifacts"],
            native_pdf_text=native if len(native.strip()) >= 100 and "\ufffd" not in native else None,
        )

        result["corrected"] = corrected
        result["postprocessed_page"] = ev["postprocessed_page"]
        result["remaining_flags"] = ev["remaining_flags"]
        result["route_after_vision"] = ev["route"]
        result["source_verified"] = len(ev["remaining_flags"]) == 0
        result["status"] = (
            "vision_needs_review" if ev["remaining_flags"] else "vision_candidate"
        )

    except Exception as error:
        result["error"] = type(error).__name__
        result["error_detail"] = str(error).replace(KEY, "[REDACTED]")[:300]
        if result.get("http_status") in {400, 401, 403, 404, 413, 429}:
            result["status"] = "vision_api_review"
        elif job["attempts"] < MAX_ATTEMPTS:
            result["status"] = "vision_retry_pending"

    result["elapsed"] = round(time.perf_counter() - started, 3)
    result["output_path"] = str(result_path)
    atomic_json(result_path, result)
    return result


def main(limit=DEFAULT_LIMIT, source_db="legacy", save_image=False):
    started = time.perf_counter()
    stats = Counter()

    free_gib = shutil.disk_usage(ROOT).free / 1024**3
    if free_gib < MIN_FREE_GIB:
        print("STOP: insufficient SSD space")
        return

    if source_db == "quality":
        with sqlite3.connect(str(QUALITY_DB), timeout=60) as qconn, sqlite3.connect(
            f"file:{DB}?mode=ro", uri=True, timeout=60
        ) as pconn:
            qconn.row_factory = sqlite3.Row
            rows = qconn.execute("""
                SELECT recovery_id, job_id, page, details_json, attempts,
                       pdf_path, ocr_json_path, formula_crops_json
                FROM recovery_queue_v2
                WHERE route = 'VISION_RECOVERY'
                  AND status IN ('pending', 'vision_retry_pending')
                  AND attempts < ?
                ORDER BY priority ASC, rowid ASC
                LIMIT ?
            """, (MAX_ATTEMPTS, limit)).fetchall()

            jobs = []
            for r in rows:
                d = dict(r)
                cpath = pconn.execute(
                    "SELECT output_path FROM correction_jobs WHERE job_id = ?",
                    (d["job_id"],),
                ).fetchone()
                if not cpath or not cpath[0]:
                    continue
                d["correction_path"] = cpath[0]
                d["evidence_path"] = None
                d["attempts"] += 1
                jobs.append(d)

            print(f"===== VISION RECOVERY WORKER (quality_v2, jobs={len(jobs)}) =====")
            with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
                for result in executor.map(lambda j: recover(j, save_image=save_image), jobs):
                    qconn.execute("""
                        UPDATE recovery_queue_v2
                        SET status = ?,
                            attempts = attempts + 1,
                            output_path = ?,
                            error = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE recovery_id = ?
                    """, (
                        result["status"],
                        result["output_path"],
                        result["error"],
                        result["recovery_id"],
                    ))
                    if result["status"] == "vision_candidate":
                        qconn.execute("""
                            UPDATE page_quality
                            SET candidate_status = 'source_verified',
                                source_verified = 1,
                                updated_at = CURRENT_TIMESTAMP
                            WHERE job_id = ? AND page = ?
                        """, (result["job_id"], result["page"]))
                    qconn.commit()
                    stats["requests"] += 1
                    stats[result["status"]] += 1
                    stats[result.get("vision_mode", "full_page")] += 1
                    usage = result.get("usage", {})
                    stats["input_tokens"] += usage.get("prompt_tokens", 0)
                    stats["output_tokens"] += usage.get("completion_tokens", 0)
    else:
        with sqlite3.connect(DB, timeout=60) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT
                    r.recovery_id, r.job_id, r.page, r.details_json, r.attempts,
                    r.output_path AS evidence_path, c.pdf_path, c.ocr_json_path,
                    c.output_path AS correction_path
                FROM recovery_jobs r
                JOIN correction_jobs c ON r.job_id = c.job_id
                WHERE r.action = 'SOURCE_REVIEW'
                  AND r.status IN ('evidence_ready', 'vision_retry_pending')
                  AND r.attempts < ?
                ORDER BY
                    CASE WHEN r.status = 'vision_retry_pending' THEN 0 ELSE 1 END,
                    r.rowid
                LIMIT ?
            """, (MAX_ATTEMPTS, limit)).fetchall()

            jobs = [dict(row) for row in rows]
            for job in jobs:
                job["attempts"] += 1

            print("===== VISION RECOVERY WORKER =====")
            print("Model:", MODEL, "| Jobs:", len(jobs), "| Concurrency:", CONCURRENCY)

            with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
                for result in executor.map(lambda j: recover(j, save_image=save_image), jobs):
                    conn.execute("""
                        UPDATE recovery_jobs
                        SET status = ?, attempts = attempts + 1, error = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE recovery_id = ?
                    """, (result["status"], result["error"], result["recovery_id"]))
                    conn.commit()
                    stats["requests"] += 1
                    stats[result["status"]] += 1
                    stats[result.get("vision_mode", "full_page")] += 1
                    usage = result.get("usage", {})
                    stats["input_tokens"] += usage.get("prompt_tokens", 0)
                    stats["output_tokens"] += usage.get("completion_tokens", 0)
                    if result.get("thinking"):
                        stats["thinking_requests"] += 1

    print("\n===== VISION RECOVERY SUMMARY =====")
    print(json.dumps(dict(stats), indent=2))
    print("Elapsed:", round(time.perf_counter() - started, 2))
    print("Original PDF/OCR/Correction: PRESERVED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--source-db", choices=["legacy", "quality"], default="quality")
    parser.add_argument("--save-image", action="store_true")
    args = parser.parse_args()
    assert 1 <= args.limit <= 128
    lock_path = QUALITY_LOCK if args.source_db == "quality" else LOCK
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.limit, source_db=args.source_db, save_image=args.save_image)
