import json
import re
import time
import random
import requests
import unicodedata

from pathlib import Path
from dotenv import dotenv_values

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

MANIFEST = ROOT / "processed/qwen_input/ocr_manifest.jsonl"
OUTPUT = ROOT / "benchmark/qwen_quality_v4_thinking_off"

OUTPUT.mkdir(parents=True, exist_ok=True)

MODEL = "qwen4-35b"
MAX_TOKENS = 8192
TEMPERATURE = 0.0
MAX_INPUT_CHARS = 5000
SCAN_JOBS = 500

config = dotenv_values(".env")

API_KEY = config.get("API_KEY")
BASE_URL = config.get("BASE_URL") or config.get("API_URL")

assert API_KEY and BASE_URL

BASE_URL = BASE_URL.rstrip("/")

if not BASE_URL.endswith("/chat/completions"):
    BASE_URL += "/chat/completions"

SYSTEM_PROMPT = Path(
    "prompts/ocr_correction_v4.txt"
).read_text(encoding="utf-8")

SYSTEM_PROMPT += """

For this pilot, output the corrected fragments of the
provided pages only. Do not generate missing sections.

processed_pages must contain the provided page numbers
that were actually processed.

Every unresolved error must identify its source page,
original corrupted segment, corruption category,
quality status and requested recovery action.
"""

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

# ==========================================
# SAMPLE DETECTION
# ==========================================

def classify(text):

    latin = len(re.findall(r"[A-Za-z]", text))
    cyrillic = len(re.findall(r"[\u0400-\u052F]", text))

    categories = []

    if latin > 100 and cyrillic < latin * 0.1:
        categories.append("latin")

    if cyrillic > 100 and latin < cyrillic * 0.1:
        categories.append("cyrillic")

    if "\ufffd" in text:
        categories.append("unicode_corruption")

    if re.search(
        r"[A-Za-z][\u0400-\u052F]|"
        r"[\u0400-\u052F][A-Za-z]",
        text
    ):
        categories.append("mixed_script")

    if re.search(r"[∫∑√²³±≤≥∞≈]|[a-zA-Z]\s*=", text):
        categories.append("mathematical")

    if (
        text.count("\ufffd") >= 5
        or any(
            unicodedata.category(c) == "Co"
            for c in text
        )
    ):
        categories.append("severe_corruption_candidate")

    return categories


TARGETS = {
    "latin",
    "cyrillic",
    "unicode_corruption",
    "mixed_script",
    "mathematical",
    "severe_corruption_candidate"
}

with MANIFEST.open(encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

random.Random(42).shuffle(records)

samples = {}
used_pages = set()

print("===== SELECTING OCR SAMPLES =====")

for record in records[:SCAN_JOBS]:

    data = json.loads(
        Path(record["ocr_json_path"]).read_text(
            encoding="utf-8"
        )
    )

    pages = sorted(data["pages"], key=lambda p: p["page"])

    for i in range(len(pages) - 1):

        pair = pages[i:i+2]

        if pair[1]["page"] != pair[0]["page"] + 1:
            continue

        text = "\n\n".join(p["text"] for p in pair)

        if not 300 <= len(text) <= MAX_INPUT_CHARS:
            continue

        keys = {
            (record["sha256"], p["page"])
            for p in pair
        }

        if keys & used_pages:
            continue

        categories = classify(text)

        for category in categories:

            if category in samples:
                continue

            samples[category] = {
                "sha256": record["sha256"],
                "source": record["source"],
                "pdf_path": record["pdf_path"],
                "pages": [
                    {
                        "page": p["page"],
                        "text": p["text"]
                    }
                    for p in pair
                ]
            }

            used_pages.update(keys)

            print(
                category,
                Path(record["pdf_path"]).name,
                [p["page"] for p in pair]
            )

            break

        if TARGETS.issubset(samples):
            break

    if TARGETS.issubset(samples):
        break

print("Selected:", len(samples))
print("Missing categories:", sorted(TARGETS - samples.keys()))

# ==========================================
# QWEN CORRECTION
# ==========================================

def process_sample(category, sample):

    started = time.perf_counter()

    # Send page content only; local paths stay local.
    model_input = {
        "pages": sample["pages"]
    }

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": json.dumps(
                    model_input,
                    ensure_ascii=False
                )
            }
        ],
        "temperature": TEMPERATURE,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object"},
        "max_tokens": MAX_TOKENS
    }

    response = requests.post(
        BASE_URL,
        headers=HEADERS,
        json=payload,
        timeout=300,
        allow_redirects=False
    )

    response.raise_for_status()

    result = response.json()
    choice = result["choices"][0]

    content = choice["message"].get("content") or ""

    report = {
        "category": category,
        "model": MODEL,
        "input": sample,
        "raw_qwen_output": content,
        "finish_reason": choice.get("finish_reason"),
        "usage": result.get("usage"),
        "thinking_requested": False,
        "reasoning_characters": len(
            choice["message"].get("reasoning_content")
            or choice["message"].get("reasoning")
            or ""
        ),
        "elapsed_seconds": round(
            time.perf_counter() - started, 2
        )
    }

    try:

        if choice.get("finish_reason") != "stop":
            raise ValueError("Incomplete generation")

        corrected = json.loads(content)

        fragments = corrected["section_fragments"]
        unresolved = corrected["unresolved_errors"]
        processed = corrected["processed_pages"]

        expected = sorted(
            p["page"] for p in sample["pages"]
        )

        assert isinstance(fragments, list)
        assert isinstance(unresolved, list)
        assert sorted(processed) == expected

        texts = []

        for fragment in fragments:

            assert isinstance(fragment["section_path"], list)

            for paragraph in fragment["paragraphs"]:

                assert isinstance(paragraph["text"], str)
                assert paragraph["text"].strip()

                assert isinstance(
                    paragraph["quality_status"], list
                )

                assert paragraph["source_pages"]

                assert set(
                    paragraph["source_pages"]
                ).issubset(expected)

                texts.append(paragraph["text"])

        assert texts or unresolved

        raw_text = "\n\n".join(
            p["text"] for p in sample["pages"]
        )

        corrected_text = "\n\n".join(texts)

        report.update({
            "structural_validation": "PASS",
            "corrected": corrected,
            "raw_characters": len(raw_text),
            "corrected_characters": len(corrected_text),
            "raw_unicode_errors": raw_text.count("\ufffd"),
            "corrected_unicode_errors":
                corrected_text.count("\ufffd"),
            "section_fragments": len(fragments),
            "unresolved_count": len(unresolved)
        })

    except Exception as error:

        report["structural_validation"] = "FAIL"
        report["validation_error"] = str(error)

    output = OUTPUT / f"{category}.json"

    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 55)
    print("CATEGORY:", category)
    print("HTTP:", response.status_code)
    print("Finish reason:", report["finish_reason"])
    print("Validation:", report["structural_validation"])
    print("Elapsed:", report["elapsed_seconds"])
    print("Token usage:", report["usage"])

    if report["structural_validation"] == "PASS":

        print("Raw Unicode errors:",
              report["raw_unicode_errors"])

        print("Corrected Unicode errors:",
              report["corrected_unicode_errors"])

        print("Section fragments:",
              report["section_fragments"])

        print("Unresolved:",
              report["unresolved_count"])

    else:
        print("Error:", report["validation_error"])

    return report


# ==========================================
# PILOT EXECUTION
# ==========================================

reports = []

for category, sample in samples.items():

    try:
        reports.append(
            process_sample(category, sample)
        )

    except Exception as error:

        print(category, "REQUEST FAILED:", type(error).__name__)

        reports.append({
            "category": category,
            "structural_validation": "FAIL",
            "error_type": type(error).__name__
        })


summary = {
    "model": MODEL,
    "selected_samples": len(samples),
    "missing_categories": sorted(TARGETS - samples.keys()),
    "passed": sum(
        r["structural_validation"] == "PASS"
        for r in reports
    ),
    "failed": sum(
        r["structural_validation"] == "FAIL"
        for r in reports
    ),
    "results": [
        {
            k: v for k, v in report.items()
            if k not in {
                "input", "raw_qwen_output", "corrected"
            }
        }
        for report in reports
    ]
}

(OUTPUT / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n===== FINAL PILOT SUMMARY =====")
print("Model:", MODEL)
print("Samples:", summary["selected_samples"])
print("Passed:", summary["passed"])
print("Failed:", summary["failed"])
print("Output:", OUTPUT)

