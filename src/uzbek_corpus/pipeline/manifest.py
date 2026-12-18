import json
import time
import sqlite3
import fcntl

from pathlib import Path
from collections import Counter
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

DB = ROOT / "checkpoints/ocria_nano_v1.sqlite"
LOCK = ROOT / "checkpoints/ocria_engine.lock"

RECOVERY = ROOT / "recovery/ocria_nano"

MANIFEST_DIR = ROOT / "processed/qwen_input"
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST = MANIFEST_DIR / "ocr_manifest.jsonl"
EXCLUDED = MANIFEST_DIR / "excluded_pages.jsonl"
ERRORS = MANIFEST_DIR / "integrity_errors.jsonl"
REPORT = MANIFEST_DIR / "manifest_report.json"

EXPECTED_TOTAL = 2_111_415

assert DB.is_file(), "Checkpoint missing"

# ==========================================
# HELPERS
# ==========================================

def write_record(file, record):
    file.write(
        json.dumps(record, ensure_ascii=False) + "\n"
    )


def validate_pages(pages):

    ids = []

    for page in pages:

        page_id = page["page"]

        if type(page_id) is not int:
            raise ValueError("Invalid page ID")

        if not isinstance(page.get("text"), str):
            raise ValueError("Invalid text type")

        page["text"].encode("utf-8", errors="strict")

        ids.append(page_id)

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate page IDs")

    return sorted(ids)


# ==========================================
# MAIN ENGINE
# ==========================================

def main():

    started = time.perf_counter()

    with sqlite3.connect(
        f"file:{DB}?mode=ro", uri=True
    ) as conn:

        conn.row_factory = sqlite3.Row

        jobs = conn.execute("""
            SELECT *
            FROM ocr_jobs
            ORDER BY sha256, start_page
        """).fetchall()

    total_expected = sum(
        job["expected_pages"] for job in jobs
    )

    assert total_expected == EXPECTED_TOTAL, (
        "Inventory mismatch"
    )

    stats = Counter()
    source_stats = Counter()
    previous_end = {}

    manifest_tmp = MANIFEST.with_suffix(".tmp")
    excluded_tmp = EXCLUDED.with_suffix(".tmp")

    print("===== OCR MANIFEST BUILD =====")
    print(f"Total jobs: {len(jobs):,}")
    print(f"Expected pages: {total_expected:,}")

    with (
        manifest_tmp.open("w", encoding="utf-8") as manifest,
        excluded_tmp.open("w", encoding="utf-8") as excluded,
        ERRORS.open("w", encoding="utf-8") as errors
    ):

        for job in tqdm(
            jobs,
            desc="Validating OCR outputs",
            unit="job"
        ):

            sha = job["sha256"]

            start = job["start_page"]
            end = job["end_page"]

            expected = set(range(start, end + 1))

            try:

                if len(expected) != job["expected_pages"]:
                    raise ValueError("Invalid job page count")

                if start != previous_end.get(sha, 0) + 1:
                    raise ValueError("Job range gap or overlap")

                previous_end[sha] = end

                if job["status"] == "completed":

                    path = Path(job["output_path"])
                    origin = "production"

                elif job["status"] == "failed":

                    path = (
                        RECOVERY
                        / job["job_id"]
                        / "recovery_result.json"
                    )

                    origin = "recovery"

                else:
                    raise ValueError(
                        f"Unexpected status: {job['status']}"
                    )

                data = json.loads(
                    path.read_text(encoding="utf-8")
                )

                pages = data["pages"]

                actual_ids = validate_pages(pages)
                actual = set(actual_ids)

                if not actual.issubset(expected):
                    raise ValueError("Unexpected page IDs")

                missing = sorted(expected - actual)

                if origin == "production":

                    if missing:
                        raise ValueError("Missing production pages")

                    if len(actual) != job["processed_pages"]:
                        raise ValueError("Checkpoint mismatch")

                else:

                    if data.get("job_id") != job["job_id"]:
                        raise ValueError("Recovery job mismatch")

                    if data.get("pdf") != job["pdf_path"]:
                        raise ValueError("Recovery PDF mismatch")

                    if missing != sorted(
                        data.get("unresolved_pages", [])
                    ):
                        raise ValueError("Recovery page mismatch")

                # Count quality signals
                empty_count = 0
                unicode_count = 0

                for page in pages:

                    text = page["text"]

                    empty_count += int(not text.strip())
                    unicode_count += text.count("\ufffd")

                # Save accepted OCR input reference
                if actual_ids:

                    write_record(manifest, {
                        "job_id": job["job_id"],
                        "sha256": sha,
                        "source": job["source"],
                        "pdf_path": job["pdf_path"],
                        "ocr_json_path": str(path),
                        "origin": origin,
                        "page_ids": actual_ids,
                        "page_count": len(actual_ids),
                        "missing_page_ids": missing,
                        "empty_pages": empty_count,
                        "unicode_replacements": unicode_count
                    })

                # Explicitly record excluded pages
                for page_id in missing:

                    write_record(excluded, {
                        "sha256": sha,
                        "pdf_path": job["pdf_path"],
                        "source": job["source"],
                        "page": page_id,
                        "reason": "unresolved_ocr_error"
                    })

                stats["valid_jobs"] += 1
                stats[f"{origin}_pages"] += len(actual_ids)
                stats["available_pages"] += len(actual_ids)
                stats["excluded_pages"] += len(missing)
                stats["empty_pages"] += empty_count
                stats["unicode_replacements"] += unicode_count

                source_stats[job["source"]] += len(actual_ids)

            except Exception as error:

                stats["integrity_errors"] += 1

                write_record(errors, {
                    "job_id": job["job_id"],
                    "pdf_path": job["pdf_path"],
                    "error": str(error)
                })

    accounted = (
        stats["available_pages"]
        + stats["excluded_pages"]
    )

    integrity_pass = (
        stats["integrity_errors"] == 0
        and accounted == total_expected
        and stats["valid_jobs"] == len(jobs)
    )

    report = {
        "expected_pages": total_expected,
        "total_jobs": len(jobs),
        "statistics": dict(stats),
        "sources": dict(source_stats),
        "integrity_pass": integrity_pass,
        "elapsed_seconds": round(
            time.perf_counter() - started, 2
        )
    }

    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n===== GLOBAL OCR STATISTICS =====")

    for key, value in stats.items():
        print(f"{key:<28} {value:>15,}")

    print("\n===== SOURCE DISTRIBUTION =====")

    for source, count in sorted(source_stats.items()):
        print(f"{source:<28} {count:>15,}")

    print("\n===== INTEGRITY CHECK =====")
    print("Expected:", f"{total_expected:,}")
    print("Accounted:", f"{accounted:,}")

    if not integrity_pass:
        raise RuntimeError(
            f"Integrity FAIL. Review {ERRORS}"
        )

    manifest_tmp.replace(MANIFEST)
    excluded_tmp.replace(EXCLUDED)

    print("Integrity: PASS")
    print("Manifest:", MANIFEST)
    print("Excluded:", EXCLUDED)
    print("Report:", REPORT)


if __name__ == "__main__":
    with LOCK.open("a+") as lock:

        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        main()
