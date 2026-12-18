from uzbek_corpus.config import PROMPT_PATH, SCHEMA_PATH
import json
import time
import sqlite3
import hashlib
import fcntl

from pathlib import Path
from collections import Counter
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

MANIFEST = ROOT / "processed/qwen_input/ocr_manifest.jsonl"
DB = ROOT / "checkpoints/qwen_production_v7_4pages.sqlite"
LOCK = ROOT / "checkpoints/qwen_production.lock"

REPORT = ROOT / "reports/qwen_job_inventory_4pages.json"

MAX_PAGES = 4
MAX_CHARS = 10000

EXPECTED_PAGES = 2_111_344
BATCH_SIZE = 5000

assert MANIFEST.is_file()
assert DB.is_file()

REPORT.parent.mkdir(parents=True, exist_ok=True)

stats = Counter()

INSERT_SQL = """
INSERT OR IGNORE INTO correction_jobs (
    job_id,
    document_sha256,
    source,
    pdf_path,
    ocr_json_path,
    page_ids,
    page_count,
    status,
    error
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

def file_hash(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def make_job(record, pages, status="pending", error=None):

    page_ids = [p["page"] for p in pages]

    identity = json.dumps([
        record["sha256"],
        page_ids,
        "V7",
        MAX_PAGES,
        MAX_CHARS
    ])

    job_id = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()

    stats["jobs"] += 1
    stats["pages"] += len(page_ids)
    stats[status + "_pages"] += len(page_ids)
    stats[status + "_jobs"] += 1

    return (
        job_id,
        record["sha256"],
        record["source"],
        record["pdf_path"],
        record["ocr_json_path"],
        json.dumps(page_ids),
        len(page_ids),
        status,
        error
    )


def build_jobs(record):

    data = json.loads(
        Path(record["ocr_json_path"])
        .read_text(encoding="utf-8")
    )

    expected = set(record["page_ids"])

    pages = sorted(
        data["pages"],
        key=lambda p: p["page"]
    )

    actual = [p["page"] for p in pages]

    assert len(actual) == len(expected)
    assert set(actual) == expected

    buffer = []
    size = 0

    for page in pages:

        text = page["text"]
        length = len(text)

        # Preserve empty pages for verification.
        if not text.strip():

            if buffer:
                yield make_job(record, buffer)
                buffer = []
                size = 0

            yield make_job(
                record,
                [page],
                "needs_recovery",
                "EMPTY_PAGE_VERIFICATION"
            )

            continue

        # Preserve oversized pages for safe splitting.
        if length > MAX_CHARS:

            if buffer:
                yield make_job(record, buffer)
                buffer = []
                size = 0

            yield make_job(
                record,
                [page],
                "needs_recovery",
                "DYNAMIC_SPLIT_REQUIRED"
            )

            continue

        gap = (
            bool(buffer)
            and page["page"] != buffer[-1]["page"] + 1
        )

        if buffer and (
            gap
            or len(buffer) >= MAX_PAGES
            or size + length > MAX_CHARS
        ):

            yield make_job(record, buffer)

            buffer = []
            size = 0

        buffer.append(page)
        size += length

    if buffer:
        yield make_job(record, buffer)


def main():

    started = time.perf_counter()

    fingerprint = hashlib.sha256(
        json.dumps({
            "manifest": file_hash(MANIFEST),
            "prompt": file_hash(
                PROMPT_PATH
            ),
            "schema": file_hash(
                SCHEMA_PATH
            ),
            "max_pages": MAX_PAGES,
            "max_chars": MAX_CHARS
        }, sort_keys=True).encode()
    ).hexdigest()

    with sqlite3.connect(DB, timeout=60) as conn:

        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")

        existing = conn.execute("""
            SELECT value FROM run_config
            WHERE key = 'job_builder_fingerprint'
        """).fetchone()

        existing_jobs = conn.execute("""
            SELECT COUNT(*) FROM correction_jobs
        """).fetchone()[0]

        if existing:
            assert existing[0] == fingerprint, (
                "Configuration changed. "
                "Do not mix incompatible job inventories."
            )

        else:

            assert existing_jobs == 0, (
                "Existing jobs without inventory fingerprint"
            )

            conn.execute("""
                INSERT INTO run_config(key, value)
                VALUES ('job_builder_fingerprint', ?)
            """, (fingerprint,))

            conn.commit()

        batch = []

        print("===== QWEN PRODUCTION JOB BUILDER =====")
        print("Existing jobs:", existing_jobs)
        print("Max pages/job:", MAX_PAGES)
        print("Max characters/job:", MAX_CHARS)

        with MANIFEST.open(encoding="utf-8") as f:

            for line in tqdm(
                f,
                total=27958,
                desc="Building production jobs",
                unit="OCR job"
            ):

                record = json.loads(line)

                for job in build_jobs(record):

                    batch.append(job)

                    if len(batch) >= BATCH_SIZE:

                        conn.executemany(
                            INSERT_SQL, batch
                        )

                        conn.commit()
                        batch.clear()

        if batch:

            conn.executemany(INSERT_SQL, batch)
            conn.commit()

        print("\n===== INVENTORY VALIDATION =====")

        total_jobs, total_pages = conn.execute("""
            SELECT COUNT(*), SUM(page_count)
            FROM correction_jobs
        """).fetchone()

        distribution = {}

        for status, jobs, pages in conn.execute("""
            SELECT status, COUNT(*), SUM(page_count)
            FROM correction_jobs
            GROUP BY status
        """):

            distribution[status] = {
                "jobs": jobs,
                "pages": pages
            }

            print(
                status,
                "| Jobs:", f"{jobs:,}",
                "| Pages:", f"{pages:,}"
            )

        assert stats["pages"] == EXPECTED_PAGES
        assert total_pages == EXPECTED_PAGES
        assert total_jobs == stats["jobs"]

        integrity = conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        assert integrity == "ok"

        conn.execute("""
            INSERT OR REPLACE INTO run_config(key, value)
            VALUES ('job_inventory_ready', 'true')
        """)

        conn.commit()

        report = {
            "model": "qwen4-35b",
            "prompt_version": "V7",
            "total_jobs": total_jobs,
            "total_pages": total_pages,
            "expected_pages": EXPECTED_PAGES,
            "distribution": distribution,
            "integrity": integrity,
            "elapsed_seconds": round(
                time.perf_counter() - started, 2
            )
        }

        REPORT.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        print("\n===== FINAL JOB INVENTORY =====")
        print(json.dumps(report, indent=2))
        print("Page coverage: PASS")
        print("Checkpoint integrity: PASS")
        print("Inventory readiness: PASS")


if __name__ == "__main__":
    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
