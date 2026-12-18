import argparse
import json
import re
import time
import shutil
import sqlite3
import fcntl
import os
import threading

from pathlib import Path
from collections import Counter
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import jsonschema
from validators.layout_preprocessor import preprocess_page
from validators.layout_analyzer import analyze_layout


from dotenv import dotenv_values

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

DB = ROOT / "checkpoints/qwen_production_v7_4pages.sqlite"
LOCK = ROOT / "checkpoints/qwen_production.lock"

OUTPUT = ROOT / "processed/qwen_production_v7_4pages"
OUTPUT.mkdir(parents=True, exist_ok=True)

MODEL = "qwen4-35b"

CONCURRENCY = 48
MAX_TOKENS = 16384
MAX_ATTEMPTS = 3

PROMPT = Path(
    "prompts/ocr_correction_v7.txt"
).read_text(encoding="utf-8")

SCHEMA = json.loads(
    Path("schemas/ocr_response_v1.json")
    .read_text(encoding="utf-8")
)

VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)

config = dotenv_values(".env")

KEY = config.get("API_KEY")
URL = config.get("BASE_URL") or config.get("API_URL")

assert KEY and URL

URL = URL.rstrip("/")

if not URL.endswith("/chat/completions"):
    URL += "/chat/completions"

LOCAL = threading.local()

LAYOUT_INSTRUCTIONS = """

OPTIONAL LAYOUT EVIDENCE:

Some pages include layout_type and layout_items.

Coordinates are normalized page coordinates.
The origin is the upper-left corner.

Use these items only as supporting source evidence.

For multi-column or mixed-layout pages:
- Preserve the actual reading order.
- Preserve poetry lines and stanza boundaries.
- Do not combine independent columns.
- Preserve full-width headings and paragraphs.
- Preserve tables, captions and footnotes.
- Do not duplicate text from layout_items.
- Do not reintroduce removed page numbers or watermarks.
- Do not invent content.

If reading order cannot be determined reliably,
preserve the available text and report NEEDS_IMAGE_REVIEW.

Keep the existing response schema unchanged.
"""


# ==========================================
# STORAGE
# ==========================================

def atomic_json(path, data):

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as f:

        json.dump(data, f, ensure_ascii=False)

        f.flush()
        os.fsync(f.fileno())

    os.replace(temporary, path)


@lru_cache(maxsize=8)
def load_ocr(path):

    data = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    return {
        p["page"]: p
        for p in data["pages"]
    }


def get_session():

    if not hasattr(LOCAL, "session"):

        LOCAL.session = requests.Session()

    return LOCAL.session


# ==========================================
# QUALITY GATE
# ==========================================

def validate_output(original, corrected):

    VALIDATOR.validate(corrected)

    expected = [p["page"] for p in original]
    actual = [p["page"] for p in corrected["pages"]]

    if expected != actual:
        raise ValueError("PAGE_COVERAGE_MISMATCH")

    raw_pages = {
        p["page"]: p["text"]
        for p in original
    }

    flags = []

    for page in corrected["pages"]:

        page_id = page["page"]

        raw = raw_pages[page_id]

        restored = "\n\n".join(
            b["text"] for b in page["blocks"]
        )

        ratio = len(restored) / max(len(raw), 1)

        if not restored.strip():

            flags.append({
                "page": page_id,
                "reason": "EMPTY_OUTPUT"
            })

        if ratio < 0.70 or ratio > 1.40:

            flags.append({
                "page": page_id,
                "reason": "LENGTH_RATIO_REVIEW",
                "ratio": round(ratio, 3)
            })

        if "\ufffd" in restored:

            flags.append({
                "page": page_id,
                "reason": "UNICODE_REPLACEMENT"
            })

        if re.search(r"[\ue000-\uf8ff]", restored):

            flags.append({
                "page": page_id,
                "reason": "PRIVATE_USE_CHARACTER"
            })

        if re.search(
            r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
            restored
        ):

            flags.append({
                "page": page_id,
                "reason": "CONTROL_CHARACTER"
            })

        if re.findall(r"\d+", raw) != re.findall(
            r"\d+", restored
        ):

            flags.append({
                "page": page_id,
                "reason": "NUMBER_REVIEW"
            })

        for block in page["blocks"]:

            if block["type"] == "table":

                rows = [
                    line.strip()
                    for line in block["text"].splitlines()
                    if line.strip()
                ]

                def cells(row):

                    return re.split(
                        r"(?<!\\)\|",
                        row.strip("|")
                    )

                valid = (
                    len(rows) >= 2
                    and "|" in rows[0]
                    and all(
                        re.fullmatch(
                            r":?-{3,}:?", c.strip()
                        )
                        for c in cells(rows[1])
                    )
                    and len({
                        len(cells(row))
                        for row in rows
                    }) == 1
                )

                if not valid:

                    flags.append({
                        "page": page_id,
                        "reason": "MARKDOWN_TABLE_REVIEW"
                    })

    for left, right in zip(
        corrected["pages"],
        corrected["pages"][1:]
    ):

        if (
            right["page"] == left["page"] + 1
            and left["continues_to_next"]
            != right["continues_from_previous"]
        ):

            flags.append({
                "page": left["page"],
                "next_page": right["page"],
                "reason": "CONTINUITY_MISMATCH"
            })

    for issue in corrected["issues"]:

        flags.append({
            "page": issue["page"],
            "reason": issue["status"],
            "original": issue["original"]
        })

    return flags


# ==========================================
# QWEN REQUEST
# ==========================================

class RequestFailure(Exception):

    def __init__(self, reason, split=False, fatal=False):

        super().__init__(reason)

        self.split = split
        self.fatal = fatal


def request_qwen(pages, directory, label, usage):

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": PROMPT + LAYOUT_INSTRUCTIONS
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"pages": pages},
                    ensure_ascii=False
                )
            }
        ],
        "temperature": 0.0,
        "repetition_penalty": 1.05,
        "max_tokens": MAX_TOKENS,
        "chat_template_kwargs": {
            "enable_thinking": False
        },
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ocr_restoration",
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

    if response.status_code != 200:

        raise RequestFailure(
            f"HTTP_{response.status_code}",
            fatal=(
                response.status_code
                in {400, 401, 403, 404, 429}
            )
        )

    data = response.json()

    atomic_json(
        directory / f"raw_{label}.json",
        data
    )

    tokens = data.get("usage") or {}

    usage["input_tokens"] += tokens.get(
        "prompt_tokens", 0
    )

    usage["output_tokens"] += tokens.get(
        "completion_tokens", 0
    )

    try:

        choice = data["choices"][0]

        if choice["finish_reason"] != "stop":

            raise ValueError(
                "INCOMPLETE_GENERATION"
            )

        corrected = json.loads(
            choice["message"]["content"]
        )

        validate_output(pages, corrected)

        return corrected

    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        jsonschema.ValidationError
    ) as error:

        raise RequestFailure(
            type(error).__name__,
            split=True
        ) from error


# ==========================================
# BOUNDED ADAPTIVE SPLITTING
# ==========================================

def correct_pages(pages, directory, usage):

    try:

        return request_qwen(
            pages, directory, "full", usage
        )

    except RequestFailure as error:

        if not error.split or len(pages) < 2:
            raise

    # Maximum three API calls per execution:
    # original request + two smaller requests.

    midpoint = len(pages) // 2

    left = request_qwen(
        pages[:midpoint],
        directory,
        "left",
        usage
    )

    right = request_qwen(
        pages[midpoint:],
        directory,
        "right",
        usage
    )

    return {
        "pages": left["pages"] + right["pages"],
        "issues": left["issues"] + right["issues"]
    }


# ==========================================
# SINGLE JOB PROCESSING
# ==========================================

def process_job(job):

    started = time.perf_counter()

    job_id = job["job_id"]

    directory = OUTPUT / job_id[:2] / job_id

    final_path = directory / "result.json"

    attempt_dir = directory / (
        f"attempt_{job['attempts']}"
    )

    usage = Counter()

    result = {
        "job_id": job_id,
        "sha256": job["document_sha256"],
        "source": job["source"],
        "pdf_path": job["pdf_path"],
        "ocr_json_path": job["ocr_json_path"],
        "status": "pending",
        "fatal": False,
        "error": None
    }

    try:

        # Resume without repeating completed inference.
        if final_path.exists():

            previous = json.loads(
                final_path.read_text(encoding="utf-8")
            )

            if (
                previous["job_id"] == job_id
                and previous["status"]
                in {"processed", "needs_recovery"}
            ):

                return previous

        raw = load_ocr(job["ocr_json_path"])

        pages = []
        artifacts = []
        layout_metadata = []

        for page_id in json.loads(job["page_ids"]):

            page = raw[page_id]

            neighbors = [
                raw[i]
                for i in range(page_id - 2, page_id + 3)
                if i in raw and i != page_id
            ]

            cleaned = preprocess_page(page, neighbors)

            # Never send an accidentally emptied page.
            if not cleaned["text"].strip():
                cleaned = {
                    "text": page["text"],
                    "removed_artifacts": []
                }

            analysis = analyze_layout(page)

            entry = {
                "page": page_id,
                "text": cleaned["text"]
            }

            layout_metadata.append({
                "page": page_id,
                "layout": analysis["layout"],
                "metrics": analysis.get("metrics", {})
            })

            if analysis["requires_layout_context"]:

                entry["layout_type"] = analysis["layout"]

                entry["layout_items"] = [
                    {
                        "id": item["id"],
                        "text": item["text"],
                        "x": item["x"],
                        "y": item["y"],
                        "w": item["w"],
                        "h": item["h"]
                    }
                    for item in analysis["items"]
                ]

            pages.append(entry)

            for artifact in cleaned["removed_artifacts"]:
                artifacts.append({
                    "page": page_id,
                    **artifact
                })

        result["worker_version"] = "V3"
        result["layout_metadata"] = layout_metadata
        result["preprocessing_artifacts"] = artifacts

        atomic_json(
            attempt_dir / "preprocessing.json",
            {
                "job_id": job_id,
                "artifacts": artifacts,
                "input_pages": pages
            }
        )

        corrected = correct_pages(
            pages, attempt_dir, usage
        )

        flags = validate_output(
            pages, corrected
        )

        result["corrected"] = corrected

        # Preserve preprocessing decisions for later review.
        for artifact in artifacts:
            flags.append({
                "page": artifact["page"],
                "reason": "LAYOUT_ARTIFACT_VERIFICATION",
                "artifact": artifact
            })

        for layout in layout_metadata:

            if layout["layout"] != "SINGLE_COLUMN":

                flags.append({
                    "page": layout["page"],
                    "reason": "READING_ORDER_REVIEW",
                    "layout": layout["layout"]
                })

        result["flags"] = flags
        result["page_count"] = len(pages)

        # No automatic final-quality approval.
        result["status"] = (
            "needs_recovery"
            if flags
            else "processed"
        )

    except RequestFailure as error:

        result["error"] = str(error)
        result["fatal"] = error.fatal

        result["status"] = (
            "failed"
            if job["attempts"] >= MAX_ATTEMPTS
            else "pending"
        )

    except requests.RequestException as error:

        result["error"] = type(error).__name__

        result["status"] = (
            "failed"
            if job["attempts"] >= MAX_ATTEMPTS
            else "pending"
        )

    except Exception as error:

        result["error"] = type(error).__name__
        result["status"] = "failed"

    result["input_tokens"] = usage["input_tokens"]
    result["output_tokens"] = usage["output_tokens"]

    result["elapsed_seconds"] = round(
        time.perf_counter() - started, 3
    )

    result["output_path"] = str(final_path)

    if result["status"] in {
        "processed", "needs_recovery"
    }:

        atomic_json(final_path, result)

    else:

        atomic_json(
            attempt_dir / "failure.json",
            result
        )

        result["output_path"] = str(
            attempt_dir / "failure.json"
        )

    return result


# ==========================================
# PERSISTENT PRODUCTION LOOP
# ==========================================

def main(limit):

    started = time.perf_counter()

    totals = Counter()

    with sqlite3.connect(DB, timeout=60) as conn:

        conn.row_factory = sqlite3.Row

        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")

        ready = conn.execute("""
            SELECT value FROM run_config
            WHERE key = 'job_inventory_ready'
        """).fetchone()

        assert ready and ready[0] == "true"

        # Recover jobs interrupted during execution.
        conn.execute("""
            UPDATE correction_jobs
            SET status = 'pending'
            WHERE status = 'running'
        """)

        conn.commit()

        with ThreadPoolExecutor(
            max_workers=CONCURRENCY
        ) as executor:

            while True:

                if limit and totals["jobs"] >= limit:
                    break

                free = shutil.disk_usage(ROOT).free

                if free < 10 * 1024**3:

                    print("STOP: SSD free space below 10 GiB")
                    break

                batch_size = CONCURRENCY

                if limit:

                    batch_size = min(
                        batch_size,
                        limit - totals["jobs"]
                    )

                rows = conn.execute("""
                    SELECT *
                    FROM correction_jobs
                    WHERE status = 'pending'
                    AND attempts < ?
                    ORDER BY rowid
                    LIMIT ?
                """, (
                    MAX_ATTEMPTS,
                    batch_size
                )).fetchall()

                if not rows:
                    break

                jobs = [dict(row) for row in rows]

                for job in jobs:

                    job["attempts"] += 1

                    conn.execute("""
                        UPDATE correction_jobs
                        SET status = 'running',
                            attempts = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE job_id = ?
                    """, (
                        job["attempts"],
                        job["job_id"]
                    ))

                conn.commit()

                futures = [
                    executor.submit(process_job, job)
                    for job in jobs
                ]

                fatal = False
                batch_failures = 0

                for future in as_completed(futures):

                    result = future.result()

                    conn.execute("""
                        UPDATE correction_jobs
                        SET status = ?,
                            output_path = ?,
                            input_tokens = ?,
                            output_tokens = ?,
                            elapsed_seconds = ?,
                            error = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE job_id = ?
                    """, (
                        result["status"],
                        result["output_path"],
                        result["input_tokens"],
                        result["output_tokens"],
                        result["elapsed_seconds"],
                        result["error"],
                        result["job_id"]
                    ))

                    conn.commit()

                    totals["jobs"] += 1
                    totals[result["status"]] += 1

                    totals["pages"] += result.get(
                        "page_count", 0
                    )

                    totals["input_tokens"] += result[
                        "input_tokens"
                    ]

                    totals["output_tokens"] += result[
                        "output_tokens"
                    ]

                    if result["error"]:
                        batch_failures += 1

                    fatal |= result["fatal"]

                elapsed = time.perf_counter() - started

                print(
                    f"Jobs: {totals['jobs']:,} | "
                    f"Pages: {totals['pages']:,} | "
                    f"Processed: {totals['processed']:,} | "
                    f"Recovery: {totals['needs_recovery']:,} | "
                    f"Failed: {totals['failed']:,} | "
                    f"Retry: {totals['pending']:,} | "
                    f"Pages/s: {totals['pages']/elapsed:.3f}",
                    flush=True
                )

                if fatal:

                    print("STOP: API configuration/rate limit")
                    break

                if batch_failures / len(jobs) > 0.10:

                    print("STOP: batch failure rate above 10%")
                    break

                if batch_failures:
                    time.sleep(5)

    print("\n===== PRODUCTION SUMMARY =====")
    print(json.dumps(dict(totals), indent=2))

    print(
        "Elapsed:",
        round(time.perf_counter() - started, 2)
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=96
    )

    args = parser.parse_args()

    assert args.limit >= 0

    with LOCK.open("a+") as lock:

        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        main(args.limit)
