import json

from pathlib import Path
from collections import Counter

ROOT = Path(
    "/mnt/external_ssd/OCR_llama_index"
)

BENCHMARK = (
    ROOT / "benchmark/qwen_scaling_v7"
)

RESULTS = BENCHMARK / "concurrency_48"

OUTPUT = ROOT / "processed/qwen_recovery"

OUTPUT.mkdir(parents=True, exist_ok=True)

samples = {
    s["sample_id"]: s
    for s in json.loads(
        (BENCHMARK / "benchmark_samples.json")
        .read_text(encoding="utf-8")
    )
}

stats = Counter()
queue = []

for path in sorted(RESULTS.glob("sample_*.json")):

    result = json.loads(
        path.read_text(encoding="utf-8")
    )

    sample_id = result["sample_id"]

    tasks = []

    if result["status"] != "PASS":

        tasks.append({
            "action": "RETRY_REQUEST",
            "reason": result.get("error_type"),
            "finish_reason": result.get("finish_reason")
        })

        if result.get("finish_reason") == "length":

            tasks[-1]["action"] = "SPLIT_AND_RETRY"

    else:

        parsed = json.loads(
            result["raw_qwen_output"]
        )

        if result.get("content_loss_risk"):

            tasks.append({
                "action": "CONTENT_RECOVERY",
                "length_ratio": result["length_ratio"]
            })

        for error in result.get("continuity_errors", []):

            tasks.append({
                "action": "CONTEXT_RECOVERY",
                "detail": error
            })

        for error in result.get("table_errors", []):

            tasks.append({
                "action": "TABLE_RECOVERY",
                "detail": error
            })

        if result.get("remaining_unicode_errors", 0):

            tasks.append({
                "action": "UNICODE_RECOVERY"
            })

        for issue in parsed.get("issues", []):

            routing = {
                "NEEDS_IMAGE_REVIEW": "SOURCE_REVIEW",
                "NEEDS_CONTEXT": "CONTEXT_RECOVERY",
                "NEEDS_ENCODING_RECOVERY": "ENCODING_RECOVERY",
                "NEEDS_FORMULA_RECOVERY": "FORMULA_RECOVERY",
                "NEEDS_TABLE_RECOVERY": "TABLE_RECOVERY",
                "SEMANTIC_CORRUPTED": "TARGETED_THINKING",
                "INCOMPLETE": "CONTENT_RECOVERY",
                "ARTIFACT_REMOVED": "VERIFY_REMOVAL",
                "QUARANTINE": "SOURCE_REVIEW"
            }

            action = routing.get(
                issue["status"],
                "MANUAL_REVIEW"
            )

            tasks.append({
                "action": action,
                "detail": issue
            })

    if tasks:

        for task in tasks:
            stats[task["action"]] += 1

        queue.append({
            "sample_id": sample_id,
            "sha256": result["sha256"],
            "source": result["source"],
            "pages": result["pages"],
            "benchmark_output": str(path),
            "original_input": samples[sample_id],
            "tasks": tasks
        })

with (OUTPUT / "recovery_queue.jsonl").open(
    "w", encoding="utf-8"
) as f:

    for item in queue:

        f.write(
            json.dumps(item, ensure_ascii=False)
            + "\n"
        )

report = {
    "total_samples": len(samples),
    "samples_requiring_recovery": len(queue),
    "samples_without_detected_flags":
        len(samples) - len(queue),
    "recovery_tasks": sum(stats.values()),
    "task_distribution": dict(stats)
}

(OUTPUT / "recovery_queue_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("===== RECOVERY QUEUE =====")

print(json.dumps(report, indent=2))

print("\nOutput:", OUTPUT)
