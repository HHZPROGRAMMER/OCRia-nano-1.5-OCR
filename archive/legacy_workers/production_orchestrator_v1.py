import argparse
import json
import sqlite3
import subprocess
import sys
import time
import shutil
import fcntl

from pathlib import Path
from datetime import datetime

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

DB = ROOT / "checkpoints/qwen_production_v7_4pages.sqlite"

LOCK = ROOT / "checkpoints/qwen_orchestrator.lock"

PROJECT = Path(__file__).resolve().parent

LOGS = ROOT / "logs/qwen_production"

LOGS.mkdir(parents=True, exist_ok=True)

MIN_FREE_GIB = 50
MAX_SOURCE_BACKLOG = 2000
MAX_RECOVERY_BACKLOG = 3000

parser = argparse.ArgumentParser()

parser.add_argument("--cycles", type=int, default=1)
parser.add_argument("--correction-limit", type=int, default=96)
parser.add_argument("--source-limit", type=int, default=64)

args = parser.parse_args()

assert args.cycles >= 0
assert args.correction_limit > 0
assert args.source_limit > 0


def timestamp():

    return datetime.now().isoformat(timespec="seconds")


def snapshot():

    with sqlite3.connect(
        f"file:{DB}?mode=ro", uri=True
    ) as conn:

        correction = {
            status: {
                "jobs": jobs,
                "pages": pages
            }
            for status, jobs, pages in conn.execute("""
                SELECT status, COUNT(*), SUM(page_count)
                FROM correction_jobs
                GROUP BY status
            """)
        }

        recovery = {
            f"{action}:{status}": count
            for action, status, count in conn.execute("""
                SELECT action, status, COUNT(*)
                FROM recovery_jobs
                GROUP BY action, status
            """)
        }

        corrected_pages = conn.execute("""
            SELECT COALESCE(SUM(page_count), 0)
            FROM correction_jobs
            WHERE status IN (
                'processed',
                'needs_recovery',
                'validated'
            )
            AND output_path IS NOT NULL
        """).fetchone()[0]

        pending = conn.execute("""
            SELECT COUNT(*)
            FROM correction_jobs
            WHERE status = 'pending'
              AND attempts < 3
        """).fetchone()[0]

    free_gib = shutil.disk_usage(ROOT).free / 1024**3

    return {
        "timestamp": timestamp(),
        "correction": correction,
        "recovery": recovery,
        "corrected_pages": corrected_pages,
        "correction_progress_percent": round(
            corrected_pages / 2111344 * 100, 4
        ),
        "pending_correction_jobs": pending,
        "free_ssd_gib": round(free_gib, 2)
    }


def run_worker(name, arguments=None):

    arguments = arguments or []

    path = PROJECT / name

    if not path.is_file():
        raise RuntimeError(f"Missing worker: {name}")

    print(
        f"\n[{timestamp()}] START: {name}",
        flush=True
    )

    started = time.perf_counter()

    log_path = LOGS / (
        datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        + "_" + path.stem + ".log"
    )

    with log_path.open("w", encoding="utf-8") as log:

        process = subprocess.Popen(
            [sys.executable, "-u", str(path), *arguments],
            cwd=PROJECT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        stop_signal = False

        try:

            for line in process.stdout:

                print(line, end="", flush=True)
                log.write(line)
                log.flush()

                if line.startswith("STOP:"):
                    stop_signal = True

            return_code = process.wait()

        except KeyboardInterrupt:

            process.terminate()

            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

            raise

    if return_code != 0:

        raise RuntimeError(
            f"{name} failed: exit code {return_code}"
        )

    if stop_signal:
        raise RuntimeError(
            f"{name} requested safety stop"
        )

    print(
        f"FINISHED: {name} | "
        f"Elapsed: {time.perf_counter()-started:.2f}s"
    )


def save_snapshot(data):

    path = LOGS / "production_progress.jsonl"

    with path.open("a", encoding="utf-8") as f:

        f.write(
            json.dumps(data, ensure_ascii=False)
            + "\n"
        )


def main():

    cycle = 0

    print("===== INTEGRATED PRODUCTION ENGINE =====")
    print("Model: qwen4-35b")
    print("Worker: V4")
    print("Correction concurrency: 48")
    print("Checkpoint:", DB)
    print("Cycles:", args.cycles or "Unlimited")

    # Sync any completed correction results.
    run_worker("sync_recovery_queue.py")

    while args.cycles == 0 or cycle < args.cycles:

        cycle += 1

        before = snapshot()

        print(f"\n===== CYCLE {cycle} =====")

        print(json.dumps(before, indent=2))

        if before["free_ssd_gib"] < MIN_FREE_GIB:

            print("STOP: insufficient SSD space")
            break

        recovery = before["recovery"]

        source_backlog = sum(
            count
            for key, count in recovery.items()
            if key.startswith("SOURCE_REVIEW:")
            and not key.endswith(":validated")
        )

        total_backlog = sum(
            count
            for key, count in recovery.items()
            if not key.endswith(":validated")
        )

        if (
            source_backlog >= MAX_SOURCE_BACKLOG
            or total_backlog >= MAX_RECOVERY_BACKLOG
        ):

            print("STOP: recovery backlog threshold")
            print("Source backlog:", source_backlog)
            print("Total backlog:", total_backlog)

            save_snapshot(before)
            break

        # 1. Main correction.
        if before["pending_correction_jobs"] > 0:

            run_worker(
                "qwen_production_worker_v4.py",
                [
                    "--limit",
                    str(args.correction_limit)
                ]
            )

        # 2. Synchronize recovery tasks.
        run_worker("sync_recovery_queue.py")

        current = snapshot()

        # 3. Adaptive text recovery.
        text_pending = (
            current["recovery"].get(
                "GROUPED_TEXT_RECOVERY:pending", 0
            )
            + current["recovery"].get(
                "GROUPED_TEXT_RECOVERY:retry_pending", 0
            )
        )

        if text_pending:

            run_worker(
                "qwen_text_recovery_worker_v2.py"
            )

        current = snapshot()

        # 4. Source evidence preparation.
        if current["recovery"].get(
            "SOURCE_REVIEW:pending", 0
        ):

            run_worker(
                "source_evidence_worker.py",
                [
                    "--limit",
                    str(args.source_limit)
                ]
            )

        # 5. Persist progress.
        after = snapshot()

        save_snapshot(after)

        print("\n===== CYCLE SUMMARY =====")
        print(json.dumps(after, indent=2))

        if (
            after["pending_correction_jobs"] == 0
            and after == before
        ):
            break

    print("\n===== ORCHESTRATOR STOPPED =====")
    print("Checkpoint preserved")
    print("Logs:", LOGS)


if __name__ == "__main__":

    with LOCK.open("a+") as lock:

        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        main()
