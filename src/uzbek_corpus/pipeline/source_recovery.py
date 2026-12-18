import json
import sqlite3
import fcntl
import argparse
import time

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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

from uzbek_corpus.validators.layout_analyzer import analyze_layout
from uzbek_corpus.validators.layout_preprocessor import preprocess_page

OUTPUT = ROOT / "processed/source_aware_recovery"



SOURCE_PROMPT = PROMPT + """

SOURCE-AWARE RECOVERY:

Restore exactly one target page.

Use original OCR, native PDF text, layout coordinates,
previous restoration and adjacent context as evidence.

Native PDF text can contain encoding or reading-order errors.
Do not blindly assume that it is correct.

Preserve all names, facts, dates, numbers, units,
poetry lines, tables and mathematical formulas.

Do not duplicate text from different evidence sources.
Do not rewrite the author's writing style.
Do not invent missing or unreadable content.
Do not claim to have inspected a PDF image.

Report unresolved uncertainty in issues.
Return the existing strict JSON schema.
"""


def recover(job):

    started = time.perf_counter()

    directory = OUTPUT / job["recovery_id"]

    result = {
        "recovery_id": job["recovery_id"],
        "job_id": job["job_id"],
        "page": job["page"],
        "status": "source_recovery_failed",
        "source_verified": False,
        "image_verified": False
    }

    try:
        evidence = json.loads(
            Path(job["evidence_path"]).read_text(
                encoding="utf-8"
            )
        )

        page = job["page"]

        raw = load_ocr(job["ocr_json_path"])

        neighbors = [
            raw[i]
            for i in range(page - 2, page + 3)
            if i in raw and i != page
        ]

        cleaned = preprocess_page(raw[page], neighbors)

        original = {
            "page": page,
            "text": cleaned["text"] or raw[page]["text"]
        }

        previous = json.loads(
            Path(job["correction_path"]).read_text(
                encoding="utf-8"
            )
        )

        previous_page = next(
            p for p in previous["corrected"]["pages"]
            if p["page"] == page
        )

        layout = analyze_layout(raw[page])

        flags = json.loads(job["details_json"])

        native = evidence.get("native_text", "")

        if len(native.strip()) < 100:
            result["status"] = "image_review_required"
            return result

        complex_reasons = {
            "READING_ORDER_REVIEW",
            "NUMBER_REVIEW",
            "NEEDS_ENCODING_RECOVERY",
            "NEEDS_FORMULA_RECOVERY",
            "NEEDS_TABLE_RECOVERY",
            "MARKDOWN_TABLE_REVIEW",
            "INCOMPLETE",
            "SEMANTIC_CORRUPTED"
        }

        thinking = any(
            f["reason"] in complex_reasons
            for f in flags
        )

        result["thinking"] = thinking

        content = {
            "target_page": original,
            "native_pdf_text": native,
            "previous_restoration": previous_page,
            "layout_type": layout["layout"],
            "layout_items": layout["items"]
                if layout["requires_layout_context"]
                else [],
            "adjacent_context": [
                {"page": p["page"], "text": p["text"]}
                for p in neighbors
            ],
            "validation_flags": flags,
            "artifact_candidates": cleaned["removed_artifacts"]
        }

        payload = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": SOURCE_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        content, ensure_ascii=False
                    )
                }
            ],
            "temperature": 0.0,
            "max_tokens": 16384,
            "chat_template_kwargs": {
                "enable_thinking": thinking
            },
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "source_recovery",
                    "strict": True,
                    "schema": SCHEMA
                }
            }
        }

        response = get_session().post(
            URL,
            headers={"Authorization": f"Bearer {KEY}"},
            json=payload,
            timeout=(15, 300),
            allow_redirects=False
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

        corrected = json.loads(
            choice["message"]["content"]
        )

        VALIDATOR.validate(corrected)

        remaining = validate_output([original], corrected)

        result["corrected"] = corrected
        result["remaining_flags"] = remaining
        result["evidence_path"] = job["evidence_path"]
        result["artifact_candidates"] = cleaned["removed_artifacts"]

        result["status"] = (
            "source_needs_review"
            if remaining
            else "source_candidate"
        )

    except Exception as error:

        result["error"] = type(error).__name__
        result["error_detail"] = str(error).replace(
            KEY, "[REDACTED]"
        )[:300]

    finally:

        result["elapsed"] = round(
            time.perf_counter() - started, 3
        )

        atomic_json(directory / "result.json", result)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    assert 1 <= args.limit <= 64
    with LOCK.open("a+") as lock:

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        with sqlite3.connect(DB, timeout=60) as conn:

            conn.row_factory = sqlite3.Row

            rows = conn.execute("""
                SELECT
                    r.recovery_id,
                    r.job_id,
                    r.page,
                    r.details_json,
                    r.output_path AS evidence_path,
                    c.ocr_json_path,
                    c.output_path AS correction_path
                FROM recovery_jobs r
                JOIN correction_jobs c
                  ON r.job_id = c.job_id
                WHERE r.action = 'SOURCE_REVIEW'
                  AND r.status = 'evidence_ready'
                ORDER BY r.rowid
                LIMIT ?
            """, (args.limit,)).fetchall()

            jobs = [dict(row) for row in rows]

            stats = Counter()

            with ThreadPoolExecutor(max_workers=8) as executor:

                for result in executor.map(recover, jobs):

                    stats[result["status"]] += 1

                    stats["remaining_flags"] += len(
                        result.get("remaining_flags", [])
                    )

                    usage = result.get("usage", {})

                    stats["input_tokens"] += usage.get(
                        "prompt_tokens", 0
                    )

                    stats["output_tokens"] += usage.get(
                        "completion_tokens", 0
                    )

                    conn.execute("""
                        UPDATE recovery_jobs
                        SET status = ?,
                            attempts = attempts + 1,
                            error = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE recovery_id = ?
                    """, (
                        result["status"],
                        result.get("error"),
                        result["recovery_id"]
                    ))

                    conn.commit()

                    print(
                        "Page:", result["page"],
                        "| Status:", result["status"],
                        "| Flags:", len(
                            result.get("remaining_flags", [])
                        ),
                        flush=True
                    )

    print("\n===== SOURCE-AWARE RECOVERY =====")
    print(json.dumps(dict(stats), indent=2))
    print("Output:", OUTPUT)
    print("Original evidence: PRESERVED")
    print("PDF images sent to API: 0")


if __name__ == "__main__":
    main()
