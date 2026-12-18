import json
import sqlite3

from pathlib import Path
from collections import Counter

from validators.layout_preprocessor import preprocess_page

from qwen_production_worker_v2 import (
    ROOT, DB, load_ocr, validate_output
)

REPORT = ROOT / "reports/recovery_reconciliation_v1.jsonl"

stats = Counter()

with sqlite3.connect(
    f"file:{DB}?mode=ro", uri=True
) as conn, REPORT.open(
    "w", encoding="utf-8"
) as out:

    rows = conn.execute("""
        SELECT
            r.recovery_id,
            r.job_id,
            r.page,
            r.output_path,
            c.ocr_json_path,
            c.output_path
        FROM recovery_jobs r
        JOIN correction_jobs c
          ON r.job_id = c.job_id
        WHERE r.status IN ('needs_review', 'candidate')
    """)

    for recovery_id, job_id, page, recovery_path, \
            ocr_path, correction_path in rows:

        raw = load_ocr(ocr_path)

        neighbors = [
            raw[i]
            for i in range(page - 2, page + 3)
            if i in raw and i != page
        ]

        cleaned = preprocess_page(raw[page], neighbors)

        if not cleaned["text"].strip():
            cleaned = {
                "text": raw[page]["text"],
                "removed_artifacts": []
            }

        original = [{
            "page": page,
            "text": cleaned["text"]
        }]

        correction = json.loads(
            Path(correction_path).read_text(
                encoding="utf-8"
            )
        )["corrected"]

        recovery = json.loads(
            Path(recovery_path).read_text(
                encoding="utf-8"
            )
        )["corrected"]

        previous = {
            "pages": [
                p for p in correction["pages"]
                if p["page"] == page
            ],
            "issues": [
                i for i in correction["issues"]
                if i["page"] == page
            ]
        }

        previous_flags = validate_output(
            original, previous
        )

        recovery_flags = validate_output(
            original, recovery
        )

        old_count = len(previous_flags)
        new_count = len(recovery_flags)

        if new_count < old_count:
            decision = "FEWER_FLAGS"

        elif new_count == old_count:
            decision = "SAME_FLAG_COUNT"

        else:
            decision = "MORE_FLAGS"

        stats["pages"] += 1
        stats["previous_flags"] += old_count
        stats["recovery_flags"] += new_count
        stats[decision] += 1

        if new_count == 0:
            stats["unflagged_candidates"] += 1

        record = {
            "recovery_id": recovery_id,
            "job_id": job_id,
            "page": page,
            "decision": decision,
            "previous_flags": previous_flags,
            "recovery_flags": recovery_flags,
            "artifact_candidates":
                cleaned["removed_artifacts"],
            "source_verification_required": True
        }

        out.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

        print(
            f"Page: {page:4} | "
            f"Before: {old_count:3} | "
            f"After: {new_count:3} | "
            f"{decision}"
        )

print("\n===== RECOVERY RECONCILIATION =====")
print(json.dumps(dict(stats), indent=2))

print("API requests: 0")
print("Checkpoint: UNCHANGED")
print("Original outputs: PRESERVED")
print("Report:", REPORT)
