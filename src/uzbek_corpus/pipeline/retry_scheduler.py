import json
import sqlite3
import fcntl

from collections import Counter
from pathlib import Path

from uzbek_corpus.config import DB, LOCK

MAX_ATTEMPTS = 2
MAX_BATCH = 32

VISUAL_REASONS = {
    "NEEDS_IMAGE_REVIEW",
    "READING_ORDER_REVIEW",
    "NEEDS_FORMULA_RECOVERY",
    "NEEDS_TABLE_RECOVERY",
    "MARKDOWN_TABLE_REVIEW",
    "SEMANTIC_CORRUPTED",
    "NUMBER_REVIEW",
    "LENGTH_RATIO_REVIEW",
    "INCOMPLETE"
}

CONTEXT_REASONS = {
    "NEEDS_CONTEXT",
    "CONTINUITY_MISMATCH"
}

METADATA_REASONS = {
    "LAYOUT_ARTIFACT_VERIFICATION",
    "ARTIFACT_REMOVED"
}

stats = Counter()

def main():
    with LOCK.open("a+") as lock:

        fcntl.flock(
            lock, fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        with sqlite3.connect(DB, timeout=60) as conn:

            conn.row_factory = sqlite3.Row

            # Preserve the first acceptance decisions.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS candidate_decision_history AS
                SELECT * FROM candidate_decisions
                WHERE 0
            """)

            rows = conn.execute("""
                SELECT
                    r.recovery_id,
                    r.attempts,
                    r.output_path AS evidence_path,
                    d.details_json
                FROM recovery_jobs r
                JOIN candidate_decisions d
                  ON r.recovery_id = d.recovery_id
                WHERE d.engine_version = 'acceptance_v1'
                  AND d.decision = 'RECOVERY_REQUIRED'
                  AND r.status = 'vision_needs_review'
                ORDER BY r.rowid
            """).fetchall()

            for row in rows:

                details = json.loads(row["details_json"])

                reasons = {
                    flag["reason"]
                    for flag in details["vision_evaluation"]["flags"]
                }

                stats["evaluated"] += 1

                if reasons and reasons <= CONTEXT_REASONS:

                    stats["cross_page_review"] += 1
                    continue

                if reasons and reasons <= METADATA_REASONS:

                    stats["layout_verification"] += 1
                    continue

                known = (
                    VISUAL_REASONS
                    | CONTEXT_REASONS
                    | METADATA_REASONS
                )

                if reasons - known:

                    stats["unknown_error_review"] += 1
                    continue

                if not reasons & VISUAL_REASONS:

                    stats["manual_review"] += 1
                    continue

                if row["attempts"] >= MAX_ATTEMPTS:

                    stats["retry_budget_exhausted"] += 1
                    continue

                if stats["scheduled"] >= MAX_BATCH:

                    stats["deferred"] += 1
                    continue

                evidence_path = row["evidence_path"]

                if not evidence_path or not Path(evidence_path).is_file():

                    stats["missing_evidence"] += 1
                    continue

                conn.execute("""
                    INSERT INTO candidate_decision_history
                    SELECT *
                    FROM candidate_decisions
                    WHERE recovery_id = ?
                      AND engine_version = 'acceptance_v1'
                """, (row["recovery_id"],))

                conn.execute("""
                    UPDATE recovery_jobs
                    SET status = 'vision_retry_pending',
                        updated_at = CURRENT_TIMESTAMP
                    WHERE recovery_id = ?
                      AND status = 'vision_needs_review'
                """, (row["recovery_id"],))

                stats["scheduled"] += 1

            conn.commit()

    print("===== ADAPTIVE RETRY SCHEDULER =====")
    print(json.dumps(dict(stats), indent=2))

    print("Maximum total attempts:", MAX_ATTEMPTS)
    print("Previous decisions: PRESERVED")
    print("API requests: 0")


if __name__ == "__main__":
    main()
