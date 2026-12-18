import json
import re
import sqlite3
import difflib

from pathlib import Path
from collections import Counter
from functools import lru_cache

ROOT = Path("/mnt/external_ssd/OCR_llama_index")
DB = ROOT / "checkpoints/qwen_production_v7_4pages.sqlite"
OUTPUT = ROOT / "reports/numerical_audit_v1.jsonl"

stats = Counter()
examples = []

SUPERSCRIPTS = str.maketrans(
    "⁰¹²³⁴⁵⁶⁷⁸⁹",
    "0123456789"
)

SUBSCRIPTS = str.maketrans(
    "₀₁₂₃₄₅₆₇₈₉",
    "0123456789"
)


@lru_cache(maxsize=8)
def load_ocr(path):

    data = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    return {
        p["page"]: p["text"]
        for p in data["pages"]
    }


def normalize_math_digits(text):

    return text.translate(
        SUPERSCRIPTS
    ).translate(
        SUBSCRIPTS
    )


def extract_numbers(text):

    return re.findall(
        r"\d+",
        normalize_math_digits(text)
    )


def classify(raw, corrected):

    before = extract_numbers(raw)
    after = extract_numbers(corrected)

    if before == after:

        return "MATH_FORMAT_EQUIVALENT"

    if "".join(before) == "".join(after):

        return "DIGIT_GROUPING_REVIEW"

    if Counter(before) == Counter(after):

        return "NUMBER_ORDER_CHANGED"

    if len(before) > len(after):

        return "NUMBER_REMOVAL_REVIEW"

    if len(before) < len(after):

        return "NUMBER_ADDITION_REVIEW"

    return "NUMBER_VALUE_CHANGED"


def number_diff(before, after):

    matcher = difflib.SequenceMatcher(
        None,
        before,
        after,
        autojunk=False
    )

    return [
        {
            "operation": tag,
            "original": before[i:j],
            "corrected": after[k:l]
        }
        for tag, i, j, k, l in matcher.get_opcodes()
        if tag != "equal"
    ]


with sqlite3.connect(
    f"file:{DB}?mode=ro",
    uri=True
) as conn, OUTPUT.open(
    "w", encoding="utf-8"
) as out:

    rows = conn.execute("""
        SELECT job_id, output_path, ocr_json_path
        FROM correction_jobs
        WHERE status = 'needs_recovery'
        AND output_path IS NOT NULL
    """)

    for job_id, output_path, ocr_path in rows:

        result = json.loads(
            Path(output_path).read_text(
                encoding="utf-8"
            )
        )

        original = load_ocr(ocr_path)

        corrected = {
            p["page"]: "\n\n".join(
                b["text"] for b in p["blocks"]
            )
            for p in result["corrected"]["pages"]
        }

        flagged_pages = {
            flag["page"]
            for flag in result.get("flags", [])
            if flag["reason"] == "NUMBER_REVIEW"
        }

        for page in sorted(flagged_pages):

            raw = original[page]
            restored = corrected[page]

            category = classify(raw, restored)

            stats[category] += 1

            record = {
                "job_id": job_id,
                "page": page,
                "category": category,
                "differences": number_diff(
                    extract_numbers(raw),
                    extract_numbers(restored)
                )
            }

            out.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

            if len(examples) < 15:

                examples.append(record)


print("===== NUMERICAL AUDIT =====")

for category, count in stats.most_common():

    print(f"{category:<30} {count:>8,}")

print("Total audited pages:", sum(stats.values()))

print("\n===== SAMPLE DIFFERENCES =====")

for record in examples:

    print(
        "Page:", record["page"],
        "| Category:", record["category"],
        "| Differences:",
        json.dumps(
            record["differences"][:5],
            ensure_ascii=False
        )
    )

print("\nReport:", OUTPUT)
