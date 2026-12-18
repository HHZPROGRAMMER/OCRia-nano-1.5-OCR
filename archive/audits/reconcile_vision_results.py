import json
import sqlite3

from pathlib import Path
from collections import Counter

from qwen_production_worker_v4 import (
    ROOT, DB, load_ocr, validate_output
)

from validators.layout_preprocessor import preprocess_page

VISION = ROOT / "processed/qwen_vision_recovery"
REPORT = ROOT / "reports/vision_reconciliation.jsonl"

before = Counter()
after = Counter()
metadata = Counter()
stats = Counter()

with sqlite3.connect(
    f"file:{DB}?mode=ro", uri=True
) as conn, REPORT.open(
    "w", encoding="utf-8"
) as out:

    rows = conn.execute("""
        SELECT
            r.recovery_id,
            r.page,
            r.attempts,
            c.ocr_json_path,
            c.output_path
        FROM recovery_jobs r
        JOIN correction_jobs c
          ON r.job_id = c.job_id
        WHERE r.status IN (
            'vision_candidate',
            'vision_needs_review'
        )
    """)

    for recovery_id, page, attempts, ocr_path, correction_path in rows:

        path = (
            VISION / recovery_id[:2]
            / recovery_id
            / f"attempt_{attempts}"
            / "result.json"
        )

        if not path.is_file():
            stats["missing_results"] += 1
            continue

        vision = json.loads(
            path.read_text(encoding="utf-8")
        )

        raw = load_ocr(ocr_path)

        neighbors = [
            raw[i]
            for i in range(page - 2, page + 3)
            if i in raw and i != page
        ]

        cleaned = preprocess_page(
            raw[page], neighbors
        )

        original = [{
            "page": page,
            "text": (
                cleaned["text"]
                if cleaned["text"].strip()
                else raw[page]["text"]
            )
        }]

        previous = json.loads(
            Path(correction_path).read_text(
                encoding="utf-8"
            )
        )["corrected"]

        previous_page = {
            "pages": [
                p for p in previous["pages"]
                if p["page"] == page
            ],
            "issues": [
                i for i in previous["issues"]
                if i["page"] == page
            ]
        }

        old_flags = validate_output(
            original, previous_page
        )

        new_flags = validate_output(
            original, vision["corrected"]
        )

        artifacts = cleaned["removed_artifacts"]

        before.update(
            f["reason"] for f in old_flags
        )

        after.update(
            f["reason"] for f in new_flags
        )

        metadata.update(
            a["type"] for a in artifacts
        )

        stats["pages"] += 1

        if len(new_flags) < len(old_flags):
            decision = "FEWER_FLAGS"

        elif len(new_flags) > len(old_flags):
            decision = "MORE_FLAGS"

        else:
            decision = "SAME_FLAG_COUNT"

        stats[decision] += 1

        if not new_flags:
            stats["unflagged_candidates"] += 1

        out.write(json.dumps({
            "recovery_id": recovery_id,
            "page": page,
            "decision": decision,
            "previous_flags": old_flags,
            "vision_flags": new_flags,
            "artifact_candidates": artifacts,
            "vision_result_path": str(path),
            "source_verified": False
        }, ensure_ascii=False) + "\n")

        print(
            f"Page: {page:4} | "
            f"Text flags: {len(old_flags):3} | "
            f"Vision flags: {len(new_flags):3} | "
            f"Artifacts: {len(artifacts):2} | "
            f"{decision}"
        )

print("\n===== FLAG COMPARISON =====")
print(f"{'FLAG':35} {'TEXT':>8} {'VISION':>8}")

for reason in sorted(set(before) | set(after)):

    print(
        f"{reason:35} "
        f"{before[reason]:8} "
        f"{after[reason]:8}"
    )

print("\n===== RECONCILIATION SUMMARY =====")

print(json.dumps(dict(stats), indent=2))

print("Text flags:", sum(before.values()))
print("Vision flags:", sum(after.values()))
print("Artifact metadata:", dict(metadata))

print("API requests: 0")
print("Checkpoint: UNCHANGED")
print("Report:", REPORT)
