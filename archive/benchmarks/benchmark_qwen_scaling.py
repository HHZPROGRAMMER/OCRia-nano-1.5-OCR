import json
import time
import random
import threading
import jsonschema
from validators.continuity_validator import validate_continuity
from validators.markdown_table_validator import validate_markdown_table
import requests

from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import dotenv_values
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

MANIFEST = (
    ROOT / "processed/qwen_input/ocr_manifest.jsonl"
)

OUTPUT = (
    ROOT / "benchmark/qwen_scaling_v7"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

MODEL = "qwen4-35b"

CONCURRENCIES = [16, 32, 48]

TOTAL_REQUESTS = 96
PAGES_PER_REQUEST = 2

MAX_INPUT_CHARS = 5000
MAX_TOKENS = 8192
TIMEOUT = 300

config = dotenv_values(".env")

API_KEY = config.get("API_KEY")
BASE_URL = config.get("BASE_URL") or config.get("API_URL")

assert API_KEY and BASE_URL

BASE_URL = BASE_URL.rstrip("/")

if not BASE_URL.endswith("/chat/completions"):
    BASE_URL += "/chat/completions"

PROMPT = Path(
    "prompts/ocr_correction_v7.txt"
).read_text(encoding="utf-8")

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

LOCAL = threading.local()

RESPONSE_SCHEMA = json.loads(
    Path("schemas/ocr_response_v1.json")
    .read_text(encoding="utf-8")
)

SCHEMA_VALIDATOR = jsonschema.Draft202012Validator(
    RESPONSE_SCHEMA
)


# ==========================================
# HTTP CONNECTION REUSE
# ==========================================

def get_session():

    if not hasattr(LOCAL, "session"):

        LOCAL.session = requests.Session()

        LOCAL.session.headers.update(HEADERS)

    return LOCAL.session


# ==========================================
# DETERMINISTIC SAMPLE SELECTION
# ==========================================

def select_samples():

    with MANIFEST.open(encoding="utf-8") as f:

        records = [
            json.loads(line)
            for line in f
        ]

    random.Random(42).shuffle(records)

    samples = []
    used_documents = set()

    for record in records:

        sha = record["sha256"]

        if sha in used_documents:
            continue

        data = json.loads(
            Path(record["ocr_json_path"]).read_text(
                encoding="utf-8"
            )
        )

        pages = sorted(
            data["pages"],
            key=lambda p: p["page"]
        )

        for i in range(len(pages) - 1):

            pair = pages[i:i+2]

            if pair[1]["page"] != pair[0]["page"] + 1:
                continue

            if not all(p["text"].strip() for p in pair):
                continue

            size = sum(
                len(p["text"])
                for p in pair
            )

            if not 500 <= size <= MAX_INPUT_CHARS:
                continue

            samples.append({
                "sample_id": len(samples) + 1,
                "sha256": sha,
                "source": record["source"],
                "pages": [
                    {
                        "page": p["page"],
                        "text": p["text"]
                    }
                    for p in pair
                ]
            })

            used_documents.add(sha)

            break

        if len(samples) >= TOTAL_REQUESTS:
            break

    assert len(samples) == TOTAL_REQUESTS

    return samples


# ==========================================
# RESPONSE VALIDATION
# ==========================================


def validate_response(content, sample):

    parsed = json.loads(content)

    SCHEMA_VALIDATOR.validate(parsed)
    continuity_errors = validate_continuity(parsed['pages'])


    assert isinstance(parsed["pages"], list), "Invalid pages"
    assert isinstance(parsed["issues"], list), "Invalid issues"

    expected = [
        p["page"] for p in sample["pages"]
    ]

    actual = [
        p["page"] for p in parsed["pages"]
    ]

    assert actual == expected, (
        f"Page mismatch: expected={expected}, actual={actual}"
    )

    allowed_types = {
        "heading", "paragraph", "table",
        "list", "formula", "caption", "footnote"
    }

    allowed_statuses = {
        "NEEDS_CONTEXT",
        "NEEDS_ENCODING_RECOVERY",
        "NEEDS_IMAGE_REVIEW",
        "NEEDS_FORMULA_RECOVERY",
        "NEEDS_TABLE_RECOVERY",
        "SEMANTIC_CORRUPTED",
        "ARTIFACT_REMOVED",
        "INCOMPLETE",
        "QUARANTINE"
    }

    texts = []
    headings = 0
    tables = 0
    table_errors = []

    for page in parsed["pages"]:

        assert isinstance(page["blocks"], list)

        for key in [
            "continues_from_previous",
            "continues_to_next"
        ]:
            assert type(page[key]) is bool

        if not page["blocks"]:

            assert any(
                issue.get("page") == page["page"]
                for issue in parsed["issues"]
            ), "Unaccounted empty page"

        for block in page["blocks"]:

            assert block["type"] in allowed_types
            assert isinstance(block["text"], str)
            assert block["text"].strip()

            texts.append(block["text"])

            if block["type"] == "table":
                tables += 1
                errors = validate_markdown_table(
                    block["text"]
                )
                if errors:
                    table_errors.append({
                        "page": page["page"],
                        "errors": errors
                    })

            headings += int(
                block["type"] == "heading"
            )

    for issue in parsed["issues"]:

        assert issue["page"] in expected
        assert isinstance(issue["original"], str)
        assert issue["original"].strip()
        assert issue["status"] in allowed_statuses

    assert texts or parsed["issues"]

    raw = "\n\n".join(
        page["text"] for page in sample["pages"]
    )

    corrected = "\n\n".join(texts)

    ratio = len(corrected) / max(len(raw), 1)

    return {
        "length_ratio": ratio,
        "content_loss_risk": ratio < 0.70,
        "raw_unicode_errors": raw.count("\ufffd"),
        "remaining_unicode_errors":
            corrected.count("\ufffd"),
        "unresolved_count": sum(
            issue["status"] != "ARTIFACT_REMOVED"
            for issue in parsed["issues"]
        ),
        "section_fragments": headings,
        "blocks": len(texts),
        "continuity_errors": continuity_errors,
        "continuity_error_count": len(continuity_errors),
        "tables_detected": tables,
        "invalid_tables": len(table_errors),
        "table_errors": table_errors,
        "issue_count": len(parsed["issues"])
    }


def process_sample(sample):

    started = time.perf_counter()

    result = {
        "sample_id": sample["sample_id"],
        "sha256": sample["sha256"],
        "source": sample["source"],
        "pages": [
            p["page"] for p in sample["pages"]
        ],
        "status": "FAIL"
    }

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": PROMPT
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"pages": sample["pages"]},
                    ensure_ascii=False
                )
            }
        ],
        "temperature": 0.0,
        "repetition_penalty": 1.05,
        "max_tokens": MAX_TOKENS,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ocr_restoration",
                "strict": True,
                "schema": RESPONSE_SCHEMA
            }
        },
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    }

    try:

        response = get_session().post(
            BASE_URL,
            json=payload,
            timeout=TIMEOUT,
            allow_redirects=False
        )

        result["http_status"] = response.status_code

        response.raise_for_status()

        data = response.json()

        choice = data["choices"][0]

        result["finish_reason"] = choice.get(
            "finish_reason"
        )

        result["usage"] = data.get("usage") or {}

        content = choice["message"].get(
            "content"
        ) or ""

        result["raw_qwen_output"] = content

        if result["finish_reason"] != "stop":
            raise ValueError("INCOMPLETE_GENERATION")

        metrics = validate_response(content, sample)

        result.update(metrics)

        result["status"] = "PASS"

    except Exception as error:

        result["error_type"] = type(error).__name__
        result["error"] = str(error)[:300]

    result["elapsed_seconds"] = round(
        time.perf_counter() - started, 4
    )

    return result


# ==========================================
# PERCENTILE
# ==========================================

def percentile(values, q):

    if not values:
        return None

    values = sorted(values)

    position = (len(values) - 1) * q

    left = int(position)
    right = min(left + 1, len(values) - 1)

    fraction = position - left

    return round(
        values[left] * (1 - fraction)
        + values[right] * fraction,
        3
    )


# ==========================================
# CONCURRENCY BENCHMARK
# ==========================================

def benchmark(samples, concurrency):

    folder = OUTPUT / f"concurrency_{concurrency}"

    folder.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("CONCURRENCY:", concurrency)
    print("REQUESTS:", len(samples))
    print("PAGES:", len(samples) * PAGES_PER_REQUEST)

    started = time.perf_counter()

    results = []

    with ThreadPoolExecutor(
        max_workers=concurrency
    ) as executor:

        futures = [
            executor.submit(process_sample, sample)
            for sample in samples
        ]

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"Concurrency {concurrency}",
            unit="request"
        ):

            result = future.result()

            results.append(result)

            path = folder / (
                f"sample_{result['sample_id']:04d}.json"
            )

            path.write_text(
                json.dumps(
                    result,
                    ensure_ascii=False
                ),
                encoding="utf-8"
            )

    elapsed = time.perf_counter() - started

    successful = [
        r for r in results
        if r["status"] == "PASS"
    ]

    prompt_tokens = sum(
        r.get("usage", {}).get("prompt_tokens", 0)
        for r in results
    )

    completion_tokens = sum(
        r.get("usage", {}).get("completion_tokens", 0)
        for r in results
    )

    latencies = [
        r["elapsed_seconds"]
        for r in successful
    ]

    pages = len(successful) * PAGES_PER_REQUEST

    summary = {
        "concurrency": concurrency,
        "requests": len(results),
        "passed": len(successful),
        "failed": len(results) - len(successful),
        "elapsed_seconds": round(elapsed, 3),
        "successful_pages": pages,
        "pages_per_second": round(pages / elapsed, 3),
        "requests_per_second": round(
            len(successful) / elapsed, 3
        ),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "input_tokens_per_second": round(
            prompt_tokens / elapsed, 2
        ),
        "output_tokens_per_second": round(
            completion_tokens / elapsed, 2
        ),
        "latency_p50": percentile(latencies, 0.50),
        "latency_p95": percentile(latencies, 0.95),
        "latency_p99": percentile(latencies, 0.99),
        "http_statuses": dict(Counter(
            str(r.get("http_status", "UNKNOWN"))
            for r in results
        )),
        "truncated": sum(
            r.get("finish_reason") == "length"
            for r in results
        ),
        "content_loss_risks": sum(
            r.get("content_loss_risk", False)
            for r in successful
        ),
        "continuity_errors": sum(
            r.get("continuity_error_count", 0)
            for r in successful
        ),
        "tables_detected": sum(
            r.get("tables_detected", 0)
            for r in successful
        ),
        "invalid_tables": sum(
            r.get("invalid_tables", 0)
            for r in successful
        ),
        "unresolved_errors": sum(
            r.get("unresolved_count", 0)
            for r in successful
        ),
        "remaining_unicode_errors": sum(
            r.get("remaining_unicode_errors", 0)
            for r in successful
        )
    }

    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))

    return summary


# ==========================================
# MAIN
# ==========================================

print("===== QWEN CONCURRENCY BENCHMARK =====")

samples = select_samples()

(OUTPUT / "benchmark_samples.json").write_text(
    json.dumps(samples, ensure_ascii=False),
    encoding="utf-8"
)

print("Samples:", len(samples))

print("Documents:", len({
    s["sha256"] for s in samples
}))

print("Source distribution:", dict(Counter(
    s["source"] for s in samples
)))

summaries = []

for concurrency in CONCURRENCIES:

    summary = benchmark(samples, concurrency)

    summaries.append(summary)

    (OUTPUT / "benchmark_summary.json").write_text(
        json.dumps(summaries, indent=2),
        encoding="utf-8"
    )

    # Stop increasing load when API or validation
    # failures become significant.
    if summary["failed"] > TOTAL_REQUESTS * 0.05:

        print("FAILURE THRESHOLD EXCEEDED")
        print("Stopping concurrency escalation")

        break

    if int(summary["http_statuses"].get("429", 0)):

        print("RATE LIMIT DETECTED")
        print("Stopping concurrency escalation")

        break

    time.sleep(5)

print("\n===== FINAL BENCHMARK =====")

print(
    f"{'Concurrency':<14}"
    f"{'Pages/sec':<14}"
    f"{'Output tok/s':<16}"
    f"{'Passed':<10}"
    f"{'P95 latency':<14}"
)

for s in summaries:

    print(
        f"{s['concurrency']:<14}"
        f"{s['pages_per_second']:<14}"
        f"{s['output_tokens_per_second']:<16}"
        f"{s['passed']:<10}"
        f"{str(s['latency_p95']):<14}"
    )

print("\nResults:", OUTPUT)
