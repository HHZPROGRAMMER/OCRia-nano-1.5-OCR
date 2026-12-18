import json
import sqlite3
import hashlib
import fcntl

from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

DB = ROOT / "checkpoints/qwen_production_v7_4pages.sqlite"
LOCK = ROOT / "checkpoints/qwen_production.lock"

REPORT = ROOT / "reports/production_revalidation_v2.jsonl"

stats = Counter()

with LOCK.open("a+") as lock:

    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    with sqlite3.connect(DB, timeout=60) as conn:

        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=FULL")

        for line in REPORT.open(encoding="utf-8"):

            record = json.loads(line)
            job_id = record["job_id"]

            row = conn.execute("""
                SELECT page_ids, output_path
                FROM correction_jobs
                WHERE job_id = ?
            """, (job_id,)).fetchone()

            assert row is not None

            page_ids = set(json.loads(row[0]))
            assert Path(row[1]).is_file()

            grouped = defaultdict(list)

            for flag in record["new_flags"]:

                page = flag.get("page")

                # Do not silently discard invalid references.
                if page not in page_ids:
                    grouped[None].append(flag)
                else:
                    grouped[page].append(flag)

            for artifact in record["artifact_candidates"]:

                grouped[artifact["page"]].append({
                    "reason": "LAYOUT_ARTIFACT_VERIFICATION",
                    "artifact": artifact
                })

            for page, flags in grouped.items():

                reasons = {
                    flag["reason"] for flag in flags
                }

                if page is None:
                    action = "INVALID_REFERENCE_REVIEW"

                elif "NEEDS_IMAGE_REVIEW" in reasons:
                    action = "SOURCE_REVIEW"

                elif reasons <= {
                    "LAYOUT_ARTIFACT_VERIFICATION"
                }:
                    action = "LAYOUT_REVIEW"

                else:
                    action = "GROUPED_TEXT_RECOVERY"

                identity = json.dumps([
                    job_id, page, "recovery_v1"
                ])

                recovery_id = hashlib.sha256(
                    identity.encode()
                ).hexdigest()

                cursor = conn.execute("""
                    INSERT OR IGNORE INTO recovery_jobs (
                        recovery_id,
                        job_id,
                        page,
                        action,
                        details_json,
                        status
                    )
                    VALUES (?, ?, ?, ?, ?, 'pending')
                """, (
                    recovery_id,
                    job_id,
                    page,
                    action,
                    json.dumps(flags, ensure_ascii=False)
                ))

                stats["page_groups"] += 1
                stats["new_jobs"] += cursor.rowcount
                stats[action] += 1

        print("===== PRODUCTION RECOVERY QUEUE =====")
        print(json.dumps(dict(stats), indent=2))

        print("\n===== CHECKPOINT DISTRIBUTION =====")

        for row in conn.execute("""
            SELECT action, status, COUNT(*)
            FROM recovery_jobs
            GROUP BY action, status
        """):
            print(row)

print("API requests: 0")
print("Original OCR: PRESERVED")
print("Qwen outputs: PRESERVED")
