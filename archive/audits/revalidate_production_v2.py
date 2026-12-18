import json
import sqlite3

from pathlib import Path
from collections import Counter

from qwen_production_worker_v2 import (
    load_ocr,
    validate_output
)

from validators.layout_preprocessor import preprocess_page

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

DB = ROOT / "checkpoints/qwen_production_v7_4pages.sqlite"

REPORT = ROOT / "reports/production_revalidation_v2.jsonl"

before = Counter()
after = Counter()
stats = Counter()

with sqlite3.connect(
    f"file:{DB}?mode=ro", uri=True
) as conn, REPORT.open(
    "w", encoding="utf-8"
) as out:

    rows = conn.execute("""
        SELECT job_id, ocr_json_path, page_ids, output_path
        FROM correction_jobs
        WHERE status IN ('processed', 'needs_recovery')
        AND output_path IS NOT NULL
    """)

    for job_id, ocr_path, page_ids, output_path in rows:

        result = json.loads(
            Path(output_path).read_text(encoding="utf-8")
        )

        raw = load_ocr(ocr_path)

        cleaned_pages = []
        artifacts = []

        for page_id in json.loads(page_ids):

            neighbors = [
                raw[i]
                for i in range(page_id - 2, page_id + 3)
                if i in raw and i != page_id
            ]

            cleaned = preprocess_page(
                raw[page_id], neighbors
            )

            if not cleaned["text"].strip():
                cleaned = {
                    "text": raw[page_id]["text"],
                    "removed_artifacts": []
                }

            cleaned_pages.append({
                "page": page_id,
                "text": cleaned["text"]
            })

            for artifact in cleaned["removed_artifacts"]:
                artifacts.append({
                    "page": page_id,
                    **artifact
                })

        old_flags = result.get("flags", [])

        new_flags = validate_output(
            cleaned_pages,
            result["corrected"]
        )

        before.update(
            f["reason"] for f in old_flags
        )

        after.update(
            f["reason"] for f in new_flags
        )

        stats["jobs"] += 1
        stats["pages"] += len(cleaned_pages)
        stats["artifact_candidates"] += len(artifacts)

        if new_flags:
            stats["jobs_with_quality_flags"] += 1
        else:
            stats["jobs_without_quality_flags"] += 1

        out.write(json.dumps({
            "job_id": job_id,
            "old_flags": old_flags,
            "new_flags": new_flags,
            "artifact_candidates": artifacts
        }, ensure_ascii=False) + "\n")

print("===== QUALITY GATE V2 =====")

print(f"{'FLAG':32} {'BEFORE':>8} {'AFTER':>8}")

for reason in sorted(set(before) | set(after)):

    print(
        f"{reason:32} "
        f"{before[reason]:8} "
        f"{after[reason]:8}"
    )

print("\n===== SUMMARY =====")
print(json.dumps(dict(stats), indent=2))

print("Flags before:", sum(before.values()))
print("Flags after:", sum(after.values()))
print("API requests: 0")
print("Checkpoint: UNCHANGED")
print("Report:", REPORT)
