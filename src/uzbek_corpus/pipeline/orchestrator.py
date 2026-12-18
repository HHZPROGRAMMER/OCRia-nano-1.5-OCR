import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime

from uzbek_corpus.config import DB, LOGS_DIR, ORCHESTRATOR_LOCK, PROJECT_ROOT, ROOT, TOTAL_OCR_PAGES
from uzbek_corpus.db import connect_ro, exclusive_lock

MIN_FREE_GIB = 50
MAX_SOURCE_BACKLOG = 2000
MAX_RECOVERY_BACKLOG = 3000


def timestamp():
    return datetime.now().isoformat(timespec="seconds")


def snapshot():
    with connect_ro(DB, row_factory=None) as conn:
        correction = {
            status: {"jobs": jobs, "pages": pages}
            for status, jobs, pages in conn.execute("""
                SELECT status, COUNT(*), SUM(page_count)
                FROM correction_jobs GROUP BY status
            """)
        }
        recovery = {
            f"{action}:{status}": count
            for action, status, count in conn.execute("""
                SELECT action, status, COUNT(*)
                FROM recovery_jobs GROUP BY action, status
            """)
        }
        corrected_pages = conn.execute("""
            SELECT COALESCE(SUM(page_count), 0)
            FROM correction_jobs
            WHERE status IN ('processed', 'needs_recovery', 'validated')
              AND output_path IS NOT NULL
        """).fetchone()[0]
        pending = conn.execute("""
            SELECT COUNT(*) FROM correction_jobs
            WHERE status = 'pending' AND attempts < 3
        """).fetchone()[0]

    free_gib = shutil.disk_usage(ROOT).free / 1024**3
    return {
        "timestamp": timestamp(),
        "correction": correction,
        "recovery": recovery,
        "corrected_pages": corrected_pages,
        "correction_progress_percent": round(corrected_pages / TOTAL_OCR_PAGES * 100, 4),
        "pending_correction_jobs": pending,
        "free_ssd_gib": round(free_gib, 2),
    }


def run_module(module_name, arguments=None):
    arguments = arguments or []
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    short = module_name.rsplit(".", 1)[-1]
    print(f"\n[{timestamp()}] START: {module_name}", flush=True)
    started = time.perf_counter()

    log_path = LOGS_DIR / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + short + ".log")
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", module_name, *arguments],
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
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
        raise RuntimeError(f"{module_name} failed: exit code {return_code}")
    if stop_signal:
        raise RuntimeError(f"{module_name} requested safety stop")

    print(f"FINISHED: {module_name} | Elapsed: {time.perf_counter() - started:.2f}s")


def save_snapshot(data):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    path = LOGS_DIR / "production_progress.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def main(cycles, correction_limit, source_limit, vision_limit):
    cycle = 0
    print("===== INTEGRATED PRODUCTION ENGINE =====")
    print("Checkpoint:", DB)
    print("Cycles:", cycles or "Unlimited")

    run_module("uzbek_corpus.pipeline.recovery_sync")

    while cycles == 0 or cycle < cycles:
        cycle += 1
        before = snapshot()
        print(f"\n===== CYCLE {cycle} =====")
        print(json.dumps(before, indent=2))

        if before["free_ssd_gib"] < MIN_FREE_GIB:
            print("STOP: insufficient SSD space")
            break

        recovery = before["recovery"]
        source_backlog = sum(
            c for k, c in recovery.items()
            if k.startswith("SOURCE_REVIEW:") and not k.endswith(":validated")
        )
        total_backlog = sum(
            c for k, c in recovery.items() if not k.endswith(":validated")
        )
        if source_backlog >= MAX_SOURCE_BACKLOG or total_backlog >= MAX_RECOVERY_BACKLOG:
            print("STOP: recovery backlog threshold")
            save_snapshot(before)
            break

        if before["pending_correction_jobs"] > 0:
            run_module(
                "uzbek_corpus.pipeline.correction_worker",
                ["--limit", str(correction_limit)],
            )

        run_module("uzbek_corpus.pipeline.recovery_sync")

        current = snapshot()
        text_pending = (
            current["recovery"].get("GROUPED_TEXT_RECOVERY:pending", 0)
            + current["recovery"].get("GROUPED_TEXT_RECOVERY:retry_pending", 0)
        )
        if text_pending:
            run_module("uzbek_corpus.pipeline.text_recovery")

        current = snapshot()
        if current["recovery"].get("SOURCE_REVIEW:pending", 0):
            run_module("uzbek_corpus.pipeline.source_evidence", ["--limit", str(source_limit)])

        current = snapshot()
        vision_pending = (
            current["recovery"].get("SOURCE_REVIEW:evidence_ready", 0)
            + current["recovery"].get("SOURCE_REVIEW:vision_retry_pending", 0)
        )
        if vision_pending:
            run_module("uzbek_corpus.pipeline.vision_recovery", ["--limit", str(vision_limit)])

        current = snapshot()
        if current["recovery"].get("SOURCE_REVIEW:vision_api_review", 0):
            raise RuntimeError("Vision API requires review")

        run_module("uzbek_corpus.pipeline.candidate_selector")

        after = snapshot()
        save_snapshot(after)
        print("\n===== CYCLE SUMMARY =====")
        print(json.dumps(after, indent=2))

        if after["pending_correction_jobs"] == 0 and after == before:
            break

    print("\n===== ORCHESTRATOR STOPPED =====")


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--correction-limit", type=int, default=96)
    parser.add_argument("--source-limit", type=int, default=64)
    parser.add_argument("--vision-limit", type=int, default=16)
    args = parser.parse_args()

    assert args.cycles >= 0
    assert args.correction_limit > 0
    assert args.source_limit > 0
    assert args.vision_limit > 0

    with exclusive_lock(ORCHESTRATOR_LOCK):
        main(args.cycles, args.correction_limit, args.source_limit, args.vision_limit)


if __name__ == "__main__":
    cli()
