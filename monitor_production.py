import sqlite3
import time
import shutil
import os

from collections import deque
from datetime import datetime, timedelta

ROOT = "/mnt/external_ssd/OCR_llama_index"
DB = ROOT + "/checkpoints/qwen_production_v7_4pages.sqlite"

TOTAL = 2111344
INTERVAL = 5

history = deque(maxlen=60)
started = time.monotonic()

while True:

    with sqlite3.connect(
        f"file:{DB}?mode=ro", uri=True
    ) as conn:

        rows = conn.execute("""
            SELECT status, COUNT(*), SUM(page_count)
            FROM correction_jobs
            GROUP BY status
        """).fetchall()

        done = conn.execute("""
            SELECT COALESCE(SUM(page_count), 0)
            FROM correction_jobs
            WHERE status IN (
                'processed',
                'needs_recovery',
                'validated'
            )
            AND output_path IS NOT NULL
        """).fetchone()[0]

    now = time.monotonic()
    history.append((now, done))

    elapsed = now - history[0][0]
    completed = done - history[0][1]

    speed = completed / elapsed if elapsed > 0 else 0

    remaining = TOTAL - done
    progress = done / TOTAL * 100

    os.system("clear")

    print("=" * 65)
    print("          QWEN4-35B PRODUCTION LIVE MONITOR")
    print("=" * 65)

    for status, jobs, pages in rows:
        print(
            f"{status:18} "
            f"Jobs: {jobs:>10,} "
            f"Pages: {pages:>12,}"
        )

    filled = min(50, int(progress / 2))
    bar = "█" * filled + "░" * (50 - filled)

    print(f"\n[{bar}] {progress:.4f}%")

    print(f"\nTotal pages:       {TOTAL:,}")
    print(f"Corrected pages:   {done:,}")
    print(f"Remaining pages:   {remaining:,}")
    print(f"Pages/second:      {speed:.3f}")
    print(f"Pages/minute:      {speed * 60:,.1f}")
    print(f"Pages/hour:        {speed * 3600:,.0f}")
    print(f"Pages/day:         {speed * 86400:,.0f}")

    if speed > 0 and elapsed >= 60:

        seconds = remaining / speed
        eta = datetime.now() + timedelta(seconds=seconds)

        days = int(seconds // 86400)
        hours = int(seconds % 86400 // 3600)
        minutes = int(seconds % 3600 // 60)

        print(f"\nRemaining time:    {days}d {hours}h {minutes}m")
        print(f"Estimated finish:  {eta:%Y-%m-%d %H:%M:%S}")

    else:
        print("\nETA: Collecting throughput statistics")

    print(
        f"\nMonitor uptime:    "
        f"{timedelta(seconds=int(now-started))}"
    )

    print(
        f"SSD free:          "
        f"{shutil.disk_usage(ROOT).free / 1024**3:.2f} GiB"
    )

    print(f"Updated:           {datetime.now():%H:%M:%S}")
    print("=" * 65)

    time.sleep(INTERVAL)
