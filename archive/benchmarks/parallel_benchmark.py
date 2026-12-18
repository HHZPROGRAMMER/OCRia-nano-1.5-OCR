import json
import time
import shutil
import sqlite3
import subprocess

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path("/mnt/external_ssd/OCR_llama_index")
DB_PATH = ROOT / "checkpoints/ocria_nano_v1.sqlite"
BENCH_DIR = ROOT / "benchmark/parallel_chunks"

BENCH_DIR.mkdir(parents=True, exist_ok=True)

LIT = shutil.which("lit")
assert LIT, "LiteParse CLI not found"

WORKERS = 4
DPI = 250

CONFIGURATIONS = [1, 2, 3, 4]
SAMPLE_JOBS = 8

# Read completed jobs without modifying checkpoint

with sqlite3.connect(
    f"file:{DB_PATH}?mode=ro",
    uri=True
) as conn:

    conn.row_factory = sqlite3.Row

    jobs = conn.execute("""
        SELECT *
        FROM ocr_jobs
        WHERE status = 'completed'
        AND expected_pages = 100
        ORDER BY updated_at DESC
        LIMIT ?
    """, (SAMPLE_JOBS,)).fetchall()

    jobs = [dict(job) for job in jobs]

assert len(jobs) == SAMPLE_JOBS, "Not enough completed jobs"

def process(job, concurrency):

    output = (
        BENCH_DIR /
        f"c{concurrency}_{job['job_id']}.json"
    )

    command = [
        LIT,
        "parse",
        job["pdf_path"],
        "--ocr-backend", "ocria-nano",
        "--format", "json",
        "--dpi", str(DPI),
        "--num-workers", str(WORKERS),
        "--target-pages",
        f"{job['start_page']}-{job['end_page']}",
        "--output", str(output)
    ]

    try:
        output.unlink(missing_ok=True)

        subprocess.run(
            command,
            capture_output=True,
            check=True,
            timeout=600
        )

        data = json.loads(output.read_text(encoding="utf-8"))

        actual = sorted(p["page"] for p in data["pages"])

        expected = list(range(
            job["start_page"],
            job["end_page"] + 1
        ))

        if actual != expected:
            raise ValueError("Page mismatch")

        return len(actual), None

    except Exception as e:
        return 0, str(e)


results = []

for concurrency in CONFIGURATIONS:

    print(
        f"\n===== CONCURRENCY {concurrency} =====",
        flush=True
    )

    start = time.perf_counter()

    with ThreadPoolExecutor(
        max_workers=concurrency
    ) as executor:

        outputs = list(executor.map(
            lambda job: process(job, concurrency),
            jobs
        ))

    elapsed = time.perf_counter() - start

    pages = sum(count for count, _ in outputs)
    errors = [err for _, err in outputs if err]

    result = {
        "concurrency": concurrency,
        "workers_per_chunk": WORKERS,
        "pages": pages,
        "seconds": round(elapsed, 2),
        "pages_per_sec": round(pages / elapsed, 3),
        "failed": len(errors),
        "errors": errors
    }

    results.append(result)

    print(json.dumps(result, indent=2), flush=True)

print("\n===== FINAL COMPARISON =====")

for result in results:
    print(
        f"Concurrency: {result['concurrency']} | "
        f"Pages/sec: {result['pages_per_sec']} | "
        f"Failed: {result['failed']}"
    )

(BENCH_DIR / "results.json").write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)
