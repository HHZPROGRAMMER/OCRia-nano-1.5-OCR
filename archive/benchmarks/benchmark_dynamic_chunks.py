import json
import random
import time
from pathlib import Path

# ==========================================
# REUSE EXISTING STRICT SCHEMA ENGINE
# ==========================================

source = Path("benchmark_qwen_strict_schema.py")
code = source.read_text(encoding="utf-8")

marker = 'print("===== QWEN CONCURRENCY BENCHMARK =====")'
assert marker in code, "Benchmark entry point not found"

code = code.split(marker, 1)[0]

code = code.replace(
    "benchmark/qwen_strict_schema_v7",
    "benchmark/qwen_dynamic_chunks_v7"
)

engine = {}
exec(compile(code, str(source), "exec"), engine)

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

OUTPUT = ROOT / "benchmark/qwen_dynamic_chunks_v7"
OUTPUT.mkdir(parents=True, exist_ok=True)

MANIFEST = ROOT / "processed/qwen_input/ocr_manifest.jsonl"

CONCURRENCY = 48
DOCUMENTS = 48
PAGES_PER_DOCUMENT = 16

CONFIGURATIONS = [
    (2, 5000, 8192),
    (4, 10000, 16384),
    (8, 20000, 32768),
    (16, 40000, 65536)
]

# ==========================================
# SELECT IDENTICAL SOURCE PAGES
# ==========================================

records = [
    json.loads(line)
    for line in MANIFEST.open(encoding="utf-8")
]

random.Random(42).shuffle(records)

documents = []
seen = set()

for record in records:

    sha = record["sha256"]

    if sha in seen:
        continue

    if record["page_count"] < PAGES_PER_DOCUMENT:
        continue

    data = json.loads(
        Path(record["ocr_json_path"])
        .read_text(encoding="utf-8")
    )

    pages = sorted(
        data["pages"],
        key=lambda p: p["page"]
    )

    for i in range(len(pages) - PAGES_PER_DOCUMENT + 1):

        group = pages[i:i + PAGES_PER_DOCUMENT]

        ids = [p["page"] for p in group]

        if ids != list(range(ids[0], ids[0] + 16)):
            continue

        if not all(p["text"].strip() for p in group):
            continue

        # Ensure identical pages fit every configuration.
        compatible = all(
            sum(len(p["text"]) for p in group[j:j+2]) <= 5000
            for j in range(0, 16, 2)
        )

        if not compatible:
            continue

        documents.append({
            "sha256": sha,
            "source": record["source"],
            "pages": [
                {
                    "page": p["page"],
                    "text": p["text"]
                }
                for p in group
            ]
        })

        seen.add(sha)
        break

    if len(documents) == DOCUMENTS:
        break

assert len(documents) == DOCUMENTS, "Insufficient samples"

(OUTPUT / "benchmark_documents.json").write_text(
    json.dumps(documents, ensure_ascii=False),
    encoding="utf-8"
)

print("===== DYNAMIC CHUNK BENCHMARK =====")
print("Documents:", len(documents))
print("Identical pages:", DOCUMENTS * PAGES_PER_DOCUMENT)

# ==========================================
# BENCHMARK
# ==========================================

summaries = []

for pages_per_job, max_chars, max_tokens in CONFIGURATIONS:

    samples = []

    for document in documents:

        pages = document["pages"]

        for i in range(0, len(pages), pages_per_job):

            group = pages[i:i + pages_per_job]

            assert sum(
                len(p["text"]) for p in group
            ) <= max_chars

            samples.append({
                "sample_id": len(samples) + 1,
                "sha256": document["sha256"],
                "source": document["source"],
                "pages": group
            })

    folder = OUTPUT / f"pages_per_job_{pages_per_job}"
    folder.mkdir(exist_ok=True)

    engine["OUTPUT"] = folder
    engine["MAX_TOKENS"] = max_tokens
    engine["PAGES_PER_REQUEST"] = pages_per_job
    engine["TOTAL_REQUESTS"] = len(samples)

    print("\n" + "=" * 65)
    print("Pages/request:", pages_per_job)
    print("Requests:", len(samples))
    print("Max output tokens:", max_tokens)

    # Test server compatibility before parallel load.
    probe = engine["process_sample"](samples[0])

    (folder / "probe.json").write_text(
        json.dumps(probe, ensure_ascii=False),
        encoding="utf-8"
    )

    print("Probe HTTP:", probe.get("http_status"))
    print("Probe status:", probe["status"])
    print("Probe finish reason:", probe.get("finish_reason"))

    if probe["status"] != "PASS":

        print("Probe failed:", probe.get("error"))
        print("Stopping chunk escalation.")
        break

    summary = engine["benchmark"](
        samples, CONCURRENCY
    )

    summary["pages_per_job"] = pages_per_job
    summary["max_input_chars"] = max_chars
    summary["max_output_tokens"] = max_tokens

    summaries.append(summary)

    (OUTPUT / "dynamic_summary.json").write_text(
        json.dumps(summaries, indent=2),
        encoding="utf-8"
    )

    if summary["failed"] / len(samples) > 0.05:

        print("Failure threshold exceeded.")
        break

    if summary["http_statuses"].get("429", 0):

        print("Rate limit detected.")
        break

    time.sleep(5)

print("\n===== FINAL CHUNK COMPARISON =====")

for s in summaries:

    print(
        "Pages/job:", s["pages_per_job"],
        "| Requests:", s["requests"],
        "| Pages/sec:", s["pages_per_second"],
        "| Output tok/s:", s["output_tokens_per_second"],
        "| Failed:", s["failed"],
        "| Truncated:", s["truncated"],
        "| Content risks:", s["content_loss_risks"],
        "| Invalid tables:", s["invalid_tables"],
        "| Unresolved:", s["unresolved_errors"]
    )

print("\nResults:", OUTPUT)
