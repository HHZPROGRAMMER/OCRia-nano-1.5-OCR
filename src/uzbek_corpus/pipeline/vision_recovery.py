import argparse
import base64
import json
import sqlite3
import fcntl
import time
import shutil
import unicodedata

from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pymupdf as fitz

from uzbek_corpus.config import (
    DB, LOCK, MODEL, ROOT,
    get_schema_validator, load_api_config, load_prompt, load_schema,
)
from uzbek_corpus.qwen_client import get_session
from uzbek_corpus.storage import atomic_json, load_ocr
from uzbek_corpus.validators.quality_gate import validate_output

_api = load_api_config()
URL, KEY = _api["chat_url"], _api["api_key"]
PROMPT = load_prompt()
SCHEMA = load_schema()
VALIDATOR = get_schema_validator()

from uzbek_corpus.validators.layout_preprocessor import preprocess_page

# ==========================================
# CONFIGURATION
# ==========================================

OUTPUT = ROOT / "processed/qwen_vision_recovery"

CONCURRENCY = 8
MAX_TOKENS = 16384
DEFAULT_DPI = 250
MAX_ATTEMPTS = 2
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


def recover(job):

    started = time.perf_counter()

    recovery_id = job["recovery_id"]
    page_id = job["page"]

    directory = (
        OUTPUT / recovery_id[:2]
        / recovery_id
        / f"attempt_{job['attempts']}"
    )

    directory.mkdir(parents=True, exist_ok=True)

    result_path = directory / "result.json"

    result = {
        "recovery_id": recovery_id,
        "job_id": job["job_id"],
        "page": page_id,
        "status": "vision_failed",
        "source_verified": False,
        "error": None
    }

    try:

        evidence = json.loads(
            Path(job["evidence_path"]).read_text(
                encoding="utf-8"
            )
        )

        assert evidence["page"] == page_id
        assert evidence["job_id"] == job["job_id"]

        raw = load_ocr(job["ocr_json_path"])

        neighbors = [
            raw[i]
            for i in range(page_id - 2, page_id + 3)
            if i in raw and i != page_id
        ]

        cleaned = preprocess_page(
            raw[page_id], neighbors
        )

        original = {
            "page": page_id,
            "text": (
                cleaned["text"]
                if cleaned["text"].strip()
                else raw[page_id]["text"]
            )
        }

        flags = json.loads(job["details_json"])

        reasons = {
            flag["reason"] for flag in flags
        }

        # First attempt: Thinking OFF.
        # Later attempts may use reasoning.
        thinking = job["attempts"] > 1

        dpi = DEFAULT_DPI

        if reasons & {
            "NEEDS_FORMULA_RECOVERY",
            "NEEDS_TABLE_RECOVERY",
            "MARKDOWN_TABLE_REVIEW"
        }:
            dpi = 300

        # ==================================
        # ORIGINAL PDF IMAGE
        # ==================================

        with fitz.open(job["pdf_path"]) as doc:

            if not 1 <= page_id <= len(doc):
                raise ValueError("INVALID_PAGE")

            pdf_page = doc[page_id - 1]

            pix = pdf_page.get_pixmap(
                dpi=dpi,
                alpha=False
            )

            image_bytes = pix.tobytes("png")

            native = pdf_page.get_text(
                "text", sort=True
            )

        image_path = directory / "source_page.png"
        image_path.write_bytes(image_bytes)

        image_base64 = base64.b64encode(
            image_bytes
        ).decode("ascii")

        # ==================================
        # PREVIOUS RESTORATION
        # ==================================

        correction = json.loads(
            Path(job["correction_path"])
            .read_text(encoding="utf-8")
        )

        previous_page = next(
            p for p in correction["corrected"]["pages"]
            if p["page"] == page_id
        )

        content = {
            "target_page": original,
            "native_pdf_text": native,
            "previous_restoration": previous_page,
            "validation_flags": flags,
            "artifact_candidates":
                cleaned["removed_artifacts"],
            "adjacent_context": [
                {
                    "page": p["page"],
                    "text": p["text"]
                }
                for p in neighbors
                if abs(p["page"] - page_id) == 1
            ]
        }

        payload = {
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": VISION_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                content,
                                ensure_ascii=False
                            )
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url":
                                    "data:image/png;base64,"
                                    + image_base64
                            }
                        }
                    ]
                }
            ],
            "temperature": 0.0,
            "max_tokens": MAX_TOKENS,
            "chat_template_kwargs": {
                "enable_thinking": thinking
            },
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "vision_recovery",
                    "strict": True,
                    "schema": SCHEMA
                }
            }
        }

        result["thinking"] = thinking
        result["dpi"] = dpi
        result["image_bytes"] = len(image_bytes)
        result["image_path"] = str(image_path)
        result["evidence_path"] = job["evidence_path"]

        # ==================================
        # MULTIMODAL INFERENCE
        # ==================================

        response = get_session().post(
            URL,
            headers={
                "Authorization": f"Bearer {KEY}"
            },
            json=payload,
            timeout=(15, 300),
            allow_redirects=False
        )

        result["http_status"] = response.status_code

        response.raise_for_status()

        data = response.json()

        atomic_json(
            directory / "raw_response.json",
            data
        )

        result["usage"] = data.get("usage", {})

        choice = data["choices"][0]

        result["finish_reason"] = choice["finish_reason"]

        if choice["finish_reason"] != "stop":
            raise ValueError("INCOMPLETE_GENERATION")

        corrected = json.loads(
            choice["message"]["content"]
        )

        VALIDATOR.validate(corrected)

        if [
            p["page"] for p in corrected["pages"]
        ] != [page_id]:

            raise ValueError("PAGE_COVERAGE_MISMATCH")

        # Unicode normalization only.
        for page in corrected["pages"]:
            for block in page["blocks"]:

                block["text"] = unicodedata.normalize(
                    "NFC", block["text"]
                )

        remaining_flags = validate_output(
            [original], corrected
        )

        # Preserve uncertainty from layout processing.
        for artifact in cleaned["removed_artifacts"]:

            remaining_flags.append({
                "page": page_id,
                "reason": "LAYOUT_ARTIFACT_VERIFICATION",
                "artifact": artifact
            })

        result["corrected"] = corrected
        result["remaining_flags"] = remaining_flags

        result["status"] = (
            "vision_needs_review"
            if remaining_flags
            else "vision_candidate"
        )

    except Exception as error:

        result["error"] = type(error).__name__

        result["error_detail"] = str(error).replace(
            KEY, "[REDACTED]"
        )[:300]

        if result.get("http_status") in {
            400, 401, 403, 404, 413, 429
        }:
            result["status"] = "vision_api_review"

        elif job["attempts"] < MAX_ATTEMPTS:
            result["status"] = "vision_retry_pending"

    result["elapsed"] = round(
        time.perf_counter() - started, 3
    )

    result["output_path"] = str(result_path)

    atomic_json(result_path, result)

    return result


# ==========================================
# PERSISTENT RECOVERY EXECUTION
# ==========================================

def main(limit=DEFAULT_LIMIT):

    started = time.perf_counter()

    stats = Counter()

    free_gib = shutil.disk_usage(ROOT).free / 1024**3

    if free_gib < MIN_FREE_GIB:

        print("STOP: insufficient SSD space")
        return

    with sqlite3.connect(DB, timeout=60) as conn:

        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT
                r.recovery_id,
                r.job_id,
                r.page,
                r.details_json,
                r.attempts,
                r.output_path AS evidence_path,
                c.pdf_path,
                c.ocr_json_path,
                c.output_path AS correction_path
            FROM recovery_jobs r
            JOIN correction_jobs c
              ON r.job_id = c.job_id
            WHERE r.action = 'SOURCE_REVIEW'
              AND r.status IN (
                  'evidence_ready',
                  'vision_retry_pending'
              )
              AND r.attempts < ?
            ORDER BY
                CASE
                    WHEN r.status = 'vision_retry_pending'
                    THEN 0
                    ELSE 1
                END,
                r.rowid
            LIMIT ?
        """, (MAX_ATTEMPTS, limit)).fetchall()

        jobs = [dict(row) for row in rows]

        print("===== VISION RECOVERY WORKER =====")
        print("Model:", MODEL)
        print("Jobs:", len(jobs))
        print("Concurrency:", CONCURRENCY)
        print("Default DPI:", DEFAULT_DPI)
        print("Strict JSON Schema: ENABLED")

        for job in jobs:

            job["attempts"] += 1

        with ThreadPoolExecutor(
            max_workers=CONCURRENCY
        ) as executor:

            for result in executor.map(recover, jobs):

                conn.execute("""
                    UPDATE recovery_jobs
                    SET status = ?,
                        attempts = attempts + 1,
                        error = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE recovery_id = ?
                """, (
                    result["status"],
                    result["error"],
                    result["recovery_id"]
                ))

                conn.commit()

                stats["requests"] += 1
                stats[result["status"]] += 1

                stats["remaining_flags"] += len(
                    result.get("remaining_flags", [])
                )

                stats["images_bytes"] += result.get(
                    "image_bytes", 0
                )

                usage = result.get("usage", {})

                stats["input_tokens"] += usage.get(
                    "prompt_tokens", 0
                )

                stats["output_tokens"] += usage.get(
                    "completion_tokens", 0
                )

                if result.get("thinking"):
                    stats["thinking_requests"] += 1

                print(
                    "Page:", result["page"],
                    "| HTTP:", result.get("http_status"),
                    "| Status:", result["status"],
                    "| Flags:", len(
                        result.get("remaining_flags", [])
                    ),
                    "| Seconds:", result["elapsed"],
                    flush=True
                )

    print("\n===== VISION RECOVERY SUMMARY =====")

    print(json.dumps(dict(stats), indent=2))

    print(
        "Elapsed:",
        round(time.perf_counter() - started, 2)
    )

    print("Output:", OUTPUT)
    print("Original PDF: PRESERVED")
    print("Original OCR: PRESERVED")
    print("Previous correction: PRESERVED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    args = parser.parse_args()
    assert 1 <= args.limit <= 128
    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.limit)
