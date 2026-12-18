import json
import sqlite3
import fcntl
import time

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from uzbek_corpus.validators.layout_preprocessor import preprocess_page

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

OUTPUT = ROOT / "processed/qwen_recovery_production"

CONCURRENCY = 8
LIMIT = 8
MAX_ATTEMPTS = 3
MAX_TOKENS = 8192

RECOVERY_PROMPT = PROMPT + """

RECOVERY MODE:

Restore only the target page.
Adjacent pages are context only.

Compare the original OCR and previous restoration.
Investigate the supplied validation flags.

Preserve facts, dates, numbers, units, names,
paragraphs, formulas and table values.

Do not invent missing content.
Do not infer unreadable numbers.
Do not claim to inspect unavailable PDF images.

For uncertain content, preserve the source text
and report an appropriate unresolved issue.

Return the original V7 JSON schema.
Return exactly one target page.
"""


def recover(job):

    started = time.perf_counter()

    result = {
        "recovery_id": job["recovery_id"],
        "job_id": job["job_id"],
        "page": job["page"],
        "status": "failed",
        "error": None
    }

    directory = OUTPUT / job["recovery_id"][:2]

    directory = directory / job["recovery_id"]

    path = directory / f"attempt_{job['attempts']}.json"

    try:

        raw = load_ocr(job["ocr_json_path"])

        page = job["page"]

        neighbors = [
            raw[i]
            for i in range(page - 2, page + 3)
            if i in raw and i != page
        ]

        cleaned = preprocess_page(
            raw[page], neighbors
        )

        if not cleaned["text"].strip():
            cleaned = {
                "text": raw[page]["text"],
                "removed_artifacts": []
            }

        original = {
            "page": page,
            "text": cleaned["text"]
        }

        result["preprocessing_artifacts"] = (
            cleaned["removed_artifacts"]
        )

        result["worker_version"] = "V2"

        previous = json.loads(
            open(
                job["correction_output_path"],
                encoding="utf-8"
            ).read()
        )

        previous_page = next(
            p for p in previous["corrected"]["pages"]
            if p["page"] == page
        )

        flags = json.loads(job["details_json"])

        context = [
            {
                "page": i,
                "text": raw[i]["text"]
            }
            for i in (page - 1, page + 1)
            if i in raw
        ]

        complex_reasons = {
            "NEEDS_FORMULA_RECOVERY",
            "NEEDS_TABLE_RECOVERY",
            "MARKDOWN_TABLE_REVIEW",
            "NEEDS_ENCODING_RECOVERY",
            "SEMANTIC_CORRUPTED",
            "INCOMPLETE",
            "NUMBER_REVIEW"
        }

        thinking = any(
            f["reason"] in complex_reasons
            for f in flags
        )

        result["thinking"] = thinking

        payload = {
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": RECOVERY_PROMPT
                },
                {
                    "role": "user",
                    "content": json.dumps({
                        "target_page": original,
                        "previous_restoration": previous_page,
                        "adjacent_context": context,
                        "validation_flags": flags
                    }, ensure_ascii=False)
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
                    "name": "ocr_recovery",
                    "strict": True,
                    "schema": SCHEMA
                }
            }
        }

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
            directory / f"raw_{job['attempts']}.json",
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

        assert [
            p["page"] for p in corrected["pages"]
        ] == [page]

        remaining_flags = validate_output(
            [original], corrected
        )

        for artifact in cleaned["removed_artifacts"]:
            remaining_flags.append({
                "page": page,
                "reason": "LAYOUT_ARTIFACT_VERIFICATION",
                "artifact": artifact
            })

        result["corrected"] = corrected
        result["remaining_flags"] = remaining_flags

        result["status"] = (
            "needs_review"
            if remaining_flags
            else "candidate"
        )

    except Exception as error:

        result["error"] = type(error).__name__
        result["error_detail"] = str(error).replace(
            KEY, "[REDACTED]"
        )[:500]

        result["status"] = "retry_pending"

        if job["attempts"] >= MAX_ATTEMPTS:
            result["status"] = "failed"

    result["elapsed"] = round(
        time.perf_counter() - started, 3
    )

    result["output_path"] = str(path)

    atomic_json(path, result)

    return result


def main():

    stats = Counter()

    with sqlite3.connect(DB, timeout=60) as conn:

        conn.row_factory = sqlite3.Row

        conn.execute("""
            UPDATE recovery_jobs
            SET status = 'retry_pending'
            WHERE status = 'running'
        """)

        rows = conn.execute("""
            SELECT
                r.*,
                c.ocr_json_path,
                c.output_path AS correction_output_path
            FROM recovery_jobs r
            JOIN correction_jobs c
              ON r.job_id = c.job_id
            WHERE r.status IN ('pending', 'retry_pending')
              AND r.action = 'GROUPED_TEXT_RECOVERY'
              AND r.attempts < ?
            ORDER BY r.rowid
            LIMIT ?
        """, (MAX_ATTEMPTS, LIMIT)).fetchall()

        jobs = [dict(row) for row in rows]

        for job in jobs:

            job["attempts"] += 1

            conn.execute("""
                UPDATE recovery_jobs
                SET status = 'running',
                    attempts = ?
                WHERE recovery_id = ?
            """, (
                job["attempts"],
                job["recovery_id"]
            ))

        conn.commit()

        with ThreadPoolExecutor(
            max_workers=CONCURRENCY
        ) as executor:

            for result in tqdm(
                executor.map(recover, jobs),
                total=len(jobs),
                desc="Production Recovery"
            ):

                conn.execute("""
                    UPDATE recovery_jobs
                    SET status = ?,
                        output_path = ?,
                        error = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE recovery_id = ?
                """, (
                    result["status"],
                    result["output_path"],
                    result["error"],
                    result["recovery_id"]
                ))

                conn.commit()

                stats["requests"] += 1
                stats[result["status"]] += 1

                if result.get("thinking"):
                    stats["thinking_requests"] += 1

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

    print("\n===== TEXT RECOVERY RESULTS =====")
    print(json.dumps(dict(stats), indent=2))
    print("Output:", OUTPUT)


if __name__ == "__main__":
    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
