import json
import re
import unicodedata

from pathlib import Path
from collections import Counter

ROOT = Path(
    "/mnt/external_ssd/OCR_llama_index/benchmark"
)

V2 = ROOT / "qwen_quality_pilot_v2"
V3 = ROOT / "qwen_quality_pilot_v3"

OUTPUT = V3 / "quality_comparison.json"

def extract_json(content):

    start = content.find("{")

    if start == -1:
        return None

    try:
        data, _ = json.JSONDecoder().raw_decode(
            content[start:]
        )
        return data

    except json.JSONDecodeError:
        return None


def extract_text(data):

    paragraphs = []
    headings = []

    for fragment in data["section_fragments"]:

        heading = fragment.get("heading")

        if isinstance(heading, str) and heading.strip():
            headings.append(heading)

        for paragraph in fragment["paragraphs"]:
            paragraphs.append(paragraph["text"])

    return "\n\n".join(paragraphs + headings)


def normalize(text):

    return unicodedata.normalize("NFC", text)


def count_numbers(text):

    return Counter(re.findall(r"\d+", text))


def count_cyrillic(text):

    return {
        char: text.count(char)
        for char in "ҚқҲҳҒғЎў"
    }


def control_characters(text):

    return [
        f"U+{ord(char):04X}"
        for char in text
        if unicodedata.category(char) == "Cc"
        and char not in "\n\r\t"
    ]


def suspicious_characters(text):

    return Counter(
        f"U+{ord(char):04X}"
        for char in text
        if unicodedata.category(char) == "Co"
        or char == "\ufffd"
    )


def load_report(path):

    if not path.exists():
        return None

    report = json.loads(
        path.read_text(encoding="utf-8")
    )

    parsed = extract_json(
        report.get("raw_qwen_output", "")
    )

    if parsed is None:
        return None

    return report, parsed


results = []

print("===== QWEN V2 vs V3 QUALITY COMPARISON =====")

for path in sorted(V3.glob("*.json")):

    if path.name in {
        "summary.json",
        "quality_comparison.json"
    }:
        continue

    loaded = load_report(path)

    if loaded is None:
        continue

    report, parsed = loaded

    raw = normalize("\n\n".join(
        page["text"]
        for page in report["input"]["pages"]
    ))

    corrected = normalize(extract_text(parsed))

    old_loaded = load_report(V2 / path.name)

    old_ratio = None

    if old_loaded:
        _, old_parsed = old_loaded

        old_ratio = (
            len(extract_text(old_parsed))
            / max(len(raw), 1)
        )

    ratio = len(corrected) / max(len(raw), 1)

    raw_numbers = count_numbers(raw)
    output_numbers = count_numbers(corrected)

    missing_numbers = raw_numbers - output_numbers
    added_numbers = output_numbers - raw_numbers

    controls = control_characters(corrected)
    suspicious = suspicious_characters(corrected)

    unresolved = parsed.get("unresolved_errors", [])
    notes = parsed.get("restoration_notes", [])

    flags = []

    if ratio < 0.70:
        flags.append("HIGH_CONTENT_LOSS_RISK")

    elif ratio < 0.85:
        flags.append("CONTENT_REVIEW")

    if ratio > 1.30:
        flags.append("CONTENT_EXPANSION_REVIEW")

    if missing_numbers:
        flags.append("MISSING_NUMBER_REVIEW")

    if added_numbers:
        flags.append("ADDED_NUMBER_REVIEW")

    if controls:
        flags.append("INVALID_CONTROL_CHARACTERS")

    if suspicious:
        flags.append("UNICODE_REVIEW")

    if unresolved:
        flags.append("UNRESOLVED_CONTENT")

    result = {
        "category": report["category"],
        "raw_characters": len(raw),
        "corrected_characters": len(corrected),
        "v2_length_ratio": old_ratio,
        "v3_length_ratio": ratio,
        "raw_unicode_errors": raw.count("\ufffd"),
        "corrected_unicode_errors":
            corrected.count("\ufffd"),
        "missing_numbers": dict(missing_numbers),
        "added_numbers": dict(added_numbers),
        "raw_uzbek_cyrillic": count_cyrillic(raw),
        "corrected_uzbek_cyrillic":
            count_cyrillic(corrected),
        "invalid_control_characters": controls,
        "suspicious_unicode": dict(suspicious),
        "unresolved_count": len(unresolved),
        "restoration_notes_count": len(notes),
        "review_flags": flags
    }

    results.append(result)

    print("\n" + "=" * 60)
    print("CATEGORY:", report["category"])
    print("Raw characters:", len(raw))
    print("Corrected characters:", len(corrected))

    if old_ratio is not None:
        print("V2 retention:", f"{old_ratio:.2%}")

    print("V3 retention:", f"{ratio:.2%}")

    print("Missing numbers:", dict(missing_numbers))
    print("Added numbers:", dict(added_numbers))

    print("Raw Cyrillic:", count_cyrillic(raw))
    print("Corrected Cyrillic:", count_cyrillic(corrected))

    print("Invalid controls:", controls)
    print("Suspicious Unicode:", dict(suspicious))

    print("Unresolved:", len(unresolved))
    print("Restoration notes:", len(notes))
    print("Review flags:", flags or ["NONE"])

OUTPUT.write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n===== FINAL QUALITY SUMMARY =====")
print("Compared samples:", len(results))

print("No detected risk flags:", sum(
    not r["review_flags"] for r in results
))

print("Requires review:", sum(
    bool(r["review_flags"]) for r in results
))

print("Report:", OUTPUT)
