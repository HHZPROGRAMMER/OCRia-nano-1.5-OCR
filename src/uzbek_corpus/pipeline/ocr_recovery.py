import json
import time
import shutil
import sqlite3
import subprocess
import fcntl

import sys
from pathlib import Path

ROOT = Path("/mnt/external_ssd/OCR_llama_index")
DB = ROOT / "checkpoints/ocria_nano_v1.sqlite"
LOCK = ROOT / "checkpoints/ocria_engine.lock"

RECOVERY = ROOT / "recovery/ocria_nano"

LIT = shutil.which("lit") or str(Path(sys.executable).parent / "lit")

CHUNK_SIZE = 10
DPI = 250
WORKERS = 1

def recover_chunk(pdf, start, end, output):

    output.unlink(missing_ok=True)

    command = [
        LIT, "parse", pdf,
        "--ocr-backend", "ocria-nano",
        "--format", "json",
        "--dpi", str(DPI),
        "--num-workers", str(WORKERS),
        "--target-pages", f"{start}-{end}",
        "--output", str(output)
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300
        )

        if result.returncode != 0:
            print(result.stderr[-1500:])
            return None

        data = json.loads(
            output.read_text(encoding="utf-8")
        )

        pages = data["pages"]

        expected = list(range(start, end + 1))
        actual = sorted(p["page"] for p in pages)

        if actual != expected:
            return None

        if not all(
            isinstance(p.get("text"), str)
            for p in pages
        ):
            return None

        return pages

    except Exception as e:
        print("Error:", str(e))
        return None


def main():
    assert Path(LIT).is_file(), "LiteParse CLI not found"
    RECOVERY.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(
        f"file:{DB}?mode=ro", uri=True
    ) as conn:

        conn.row_factory = sqlite3.Row

        jobs = conn.execute("""
            SELECT *
            FROM ocr_jobs
            WHERE status = 'failed'
        """).fetchall()

    recovered_total = 0
    failed_total = 0
    started = time.perf_counter()

    print("===== FAILED OCR RECOVERY =====")
    print("Failed jobs:", len(jobs))

    for job in jobs:

        pdf = job["pdf_path"]
        job_id = job["job_id"]

        folder = RECOVERY / job_id
        folder.mkdir(exist_ok=True)

        recovered = []
        unresolved = []

        print("\nPDF:", Path(pdf).name)

        for start in range(
            job["start_page"],
            job["end_page"] + 1,
            CHUNK_SIZE
        ):

            end = min(
                start + CHUNK_SIZE - 1,
                job["end_page"]
            )

            output = folder / f"{start}_{end}.json"

            pages = recover_chunk(
                pdf, start, end, output
            )

            if pages is not None:

                recovered.extend(pages)

                print(
                    f"Pages {start}-{end}: PASS",
                    flush=True
                )

            else:

                print(f"Pages {start}-{end}: FALLBACK")

                for page_id in range(start, end + 1):

                    single = folder / f"page_{page_id}.json"

                    pages = recover_chunk(
                        pdf, page_id, page_id, single
                    )

                    if pages is not None:
                        recovered.extend(pages)
                    else:
                        unresolved.append(page_id)

        recovered.sort(key=lambda p: p["page"])

        expected = list(range(
            job["start_page"],
            job["end_page"] + 1
        ))

        actual = [p["page"] for p in recovered]

        complete = actual == expected

        report = {
            "job_id": job_id,
            "pdf": pdf,
            "expected_pages": len(expected),
            "recovered_pages": len(recovered),
            "unresolved_pages": unresolved,
            "complete": complete,
            "pages": recovered
        }

        output = folder / "recovery_result.json"
        temporary = folder / "recovery_result.tmp"

        temporary.write_text(
            json.dumps(report, ensure_ascii=False),
            encoding="utf-8"
        )

        temporary.replace(output)

        recovered_total += len(recovered)
        failed_total += len(unresolved)

        print("Recovered:", len(recovered))
        print("Unresolved:", len(unresolved))
        print("Complete:", complete)

    print("\n===== FINAL RECOVERY RESULTS =====")
    print("Recovered pages:", recovered_total)
    print("Unresolved pages:", failed_total)
    print("Elapsed:", round(time.perf_counter() - started, 2))
    print("Output directory:", RECOVERY)


if __name__ == "__main__":
    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
