import json
import time
import requests
import re

from pathlib import Path
from collections import Counter, defaultdict
from dotenv import dotenv_values
from concurrent.futures import ThreadPoolExecutor
from jsonschema import validate
from tqdm import tqdm

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

QUEUE = (
    ROOT / "processed/qwen_recovery/recovery_queue.jsonl"
)

OUTPUT = ROOT / "benchmark/grouped_recovery_v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

MODEL = "qwen4-35b"
CONCURRENCY = 8
PILOT_PAGES = 12
MAX_TOKENS = 4096

config = dotenv_values(".env")

KEY = config.get("API_KEY")
URL = config.get("BASE_URL") or config.get("API_URL")

assert KEY and URL

URL = URL.rstrip("/")

if not URL.endswith("/chat/completions"):
    URL += "/chat/completions"

PROMPT = """
You are a conservative Uzbek document restoration expert.

Analyze all supplied corrupted segments together with
their original page context.

Use careful contextual, linguistic, mathematical
and semantic reasoning.

Correct reliably recoverable OCR errors automatically.

Preserve:
- Original meaning and writing style.
- Uzbek Latin and Cyrillic.
- Қ қ, Ҳ ҳ, Ғ ғ, Ў ў.
- U+02BB for Oʻ/Gʻ.
- U+02BC for tutuq.
- Names, dates, numbers and scientific facts.
- Mathematical formulas in LaTeX.
- Tables in Markdown when reliably reconstructable.

Detect previously unknown corruption patterns.

Never summarize or invent source content.
Do not claim to have inspected unavailable images.

Return only the corrected target segments, not the
entire surrounding page.

If reliable restoration requires additional evidence,
preserve the original segment and return the appropriate
recovery status.

Return one correction for every supplied target ID.
Do not output explanations or internal reasoning.
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "corrections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "replacement": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": [
                            "CORRECTED",
                            "CLEAN",
                            "NEEDS_IMAGE_REVIEW",
                            "NEEDS_CONTEXT",
                            "NEEDS_ENCODING_RECOVERY",
                            "NEEDS_FORMULA_RECOVERY",
                            "NEEDS_TABLE_RECOVERY",
                            "QUARANTINE"
                        ]
                    }
                },
                "required": [
                    "id", "replacement", "status"
                ],
                "additionalProperties": False
            }
        }
    },
    "required": ["corrections"],
    "additionalProperties": False
}

# ==========================================
# GROUP RECOVERY TASKS BY PAGE
# ==========================================

groups = []
stats = Counter()

with QUEUE.open(encoding="utf-8") as f:

    for line in f:

        item = json.loads(line)

        pages = {
            p["page"]: p["text"]
            for p in item["original_input"]["pages"]
        }

        grouped = defaultdict(list)
        seen = set()

        for task in item["tasks"]:

            detail = task.get("detail") or {}

            page = detail.get("page")
            original = detail.get("original")

            if not isinstance(original, str) or not original.strip():
                stats["non_segment_tasks"] += 1
                continue

            if page not in pages:
                stats["missing_page_reference"] += 1
                continue

            key = (page, original)

            if key in seen:
                stats["duplicate_tasks"] += 1
                continue

            seen.add(key)

            # Never invent a source location.
            occurrences = pages[page].count(original)

            if occurrences != 1:
                stats["ambiguous_source_anchor"] += 1
                continue

            grouped[page].append({
                "original": original,
                "category": detail.get("status"),
                "action": task["action"]
            })

            stats["anchored_segments"] += 1

        for page, segments in grouped.items():

            groups.append({
                "sample_id": item["sample_id"],
                "sha256": item["sha256"],
                "page": page,
                "context": pages[page],
                "adjacent_pages": [
                    {"page": p, "text": text}
                    for p, text in pages.items()
                    if abs(p - page) == 1
                ],
                "segments": [
                    {"id": i + 1, **segment}
                    for i, segment in enumerate(segments)
                ]
            })

print("===== RECOVERY INVENTORY =====")
print(json.dumps(dict(stats), indent=2))
print("Page groups:", len(groups))

# Save all groups for subsequent processing.
(OUTPUT / "grouped_tasks.jsonl").write_text(
    "".join(
        json.dumps(g, ensure_ascii=False) + "\n"
        for g in groups
    ),
    encoding="utf-8"
)

# ==========================================
# THINKING RECOVERY
# ==========================================

def recover(group):

    started = time.perf_counter()

    report = {
        "input": group,
        "status": "FAIL"
    }

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    group, ensure_ascii=False
                )
            }
        ],
        "temperature": 0.0,
        "max_tokens": MAX_TOKENS,
        "chat_template_kwargs": {
            "enable_thinking": True
        },
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "targeted_recovery",
                "strict": True,
                "schema": SCHEMA
            }
        }
    }

    try:

        response = requests.post(
            URL,
            headers={
                "Authorization": f"Bearer {KEY}"
            },
            json=payload,
            timeout=180,
            allow_redirects=False
        )

        report["http_status"] = response.status_code

        response.raise_for_status()

        data = response.json()
        choice = data["choices"][0]

        report["usage"] = data.get("usage", {})
        report["finish_reason"] = choice["finish_reason"]

        content = choice["message"].get("content") or ""

        report["raw_output"] = content

        if choice["finish_reason"] != "stop":
            raise ValueError("INCOMPLETE_GENERATION")

        parsed = json.loads(content)

        validate(parsed, SCHEMA)

        expected = {
            s["id"]: s
            for s in group["segments"]
        }

        actual = [
            c["id"] for c in parsed["corrections"]
        ]

        assert sorted(actual) == sorted(expected)

        candidates = []

        for correction in parsed["corrections"]:

            original = expected[
                correction["id"]
            ]["original"]

            replacement = correction["replacement"]
            flags = []

            if not replacement.strip():
                flags.append("EMPTY_REPLACEMENT")

            if "\ufffd" in replacement:
                flags.append("UNICODE_CORRUPTION")

            if re.findall(r"\d+", original) != re.findall(
                r"\d+", replacement
            ):
                flags.append("NUMBER_REVIEW")

            if correction["status"] not in {
                "CLEAN", "CORRECTED"
            }:
                flags.append("UNRESOLVED")

            candidates.append({
                "original": original,
                **correction,
                "review_flags": flags
            })

        report["candidates"] = candidates
        report["status"] = "PASS"

    except Exception as error:

        report["error_type"] = type(error).__name__
        report["error"] = str(error)[:250]

    report["elapsed"] = round(
        time.perf_counter() - started, 3
    )

    path = OUTPUT / (
        f"sample_{group['sample_id']:04d}"
        f"_page_{group['page']:06d}.json"
    )

    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return report

# ==========================================
# BOUNDED PILOT
# ==========================================

pilot = groups[:PILOT_PAGES]

started = time.perf_counter()

with ThreadPoolExecutor(
    max_workers=CONCURRENCY
) as executor:

    reports = list(tqdm(
        executor.map(recover, pilot),
        total=len(pilot),
        desc="Targeted Thinking Recovery"
    ))

summary = Counter()

for report in reports:

    summary["requests"] += 1
    summary[report["status"]] += 1

    for candidate in report.get("candidates", []):

        summary["candidate_segments"] += 1
        summary[candidate["status"]] += 1

        if candidate["review_flags"]:
            summary["flagged_candidates"] += 1

        else:
            summary["unflagged_candidates"] += 1

print("\n===== RECOVERY PILOT RESULTS =====")
print(json.dumps(dict(summary), indent=2))
print("Elapsed:", round(time.perf_counter() - started, 2))
print("Output:", OUTPUT)

