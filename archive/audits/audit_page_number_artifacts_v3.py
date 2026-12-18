import json
import re
import sqlite3

from pathlib import Path
from collections import Counter
from functools import lru_cache

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

DB = ROOT / "checkpoints/qwen_production_v7_4pages.sqlite"

AUDIT = ROOT / "reports/numerical_audit_v1.jsonl"
OUTPUT = ROOT / "reports/layout_numerical_audit_v3.jsonl"

EDGE_RATIO = 0.12

stats = Counter()


@lru_cache(maxsize=8)
def load_ocr(path):

    data = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    return {
        p["page"]: p
        for p in data["pages"]
    }


def page_number_position(page):

    number = str(page["page"])

    width = page.get("width", 0)
    height = page.get("height", 0)

    if not width or not height:
        return None

    candidates = []

    for item in page.get("text_items", []):

        if str(item.get("text", "")).strip() != number:
            continue

        try:

            x = float(item["x"]) / width
            y = float(item["y"]) / height

            h = float(item.get("height", 0)) / height

        except (TypeError, ValueError, KeyError):
            continue

        if not (0 <= x <= 1 and 0 <= y <= 1):
            continue

        if y + h <= EDGE_RATIO:
            edge = "top"

        elif y >= 1 - EDGE_RATIO:
            edge = "bottom"

        else:
            continue

        candidates.append({
            "x": x,
            "y": y,
            "edge": edge,
            "font_name": item.get("font_name"),
            "font_size": float(item.get("font_size") or 0)
        })

    if len(candidates) != 1:
        return None

    return candidates[0]


def classify(record, pages):

    page_id = record["page"]

    if record["category"] != "NUMBER_REMOVAL_REVIEW":
        return record["category"]

    differences = record["differences"]

    expected = [{
        "operation": "delete",
        "original": [str(page_id)],
        "corrected": []
    }]

    if differences != expected:
        return "COMPLEX_NUMBER_REMOVAL_REVIEW"

    current = pages.get(page_id)

    if current is None:
        return "SOURCE_PAGE_MISSING"

    position = page_number_position(current)

    if position is None:
        return "PAGE_NUMBER_LAYOUT_UNCONFIRMED"

    # Require a unique standalone line at a text boundary.
    lines = [
        line.strip()
        for line in current["text"].splitlines()
        if line.strip()
    ]

    number = str(page_id)

    if (
        not lines
        or lines.count(number) != 1
        or number not in (lines[:3] + lines[-3:])
    ):
        return "PAGE_NUMBER_TEXT_UNCONFIRMED"

    neighbors = 0

    for other_id in [
        page_id - 2,
        page_id - 1,
        page_id + 1,
        page_id + 2
    ]:

        other = pages.get(other_id)

        if other is None:
            continue

        other_position = page_number_position(other)

        if other_position is None:
            continue

        same_layout = (
            position["edge"] == other_position["edge"]
            and abs(position["x"] - other_position["x"]) < 0.05
            and abs(position["y"] - other_position["y"]) < 0.02
            and position["font_name"] == other_position["font_name"]
            and position["font_size"] > 0
            and other_position["font_size"] > 0
            and abs(
                position["font_size"]
                - other_position["font_size"]
            ) <= 1.5
        )

        if same_layout:
            neighbors += 1

    if neighbors >= 2:
        return "PAGE_NUMBER_ARTIFACT_CANDIDATE"

    return "PAGE_NUMBER_PATTERN_UNCONFIRMED"


with sqlite3.connect(
    f"file:{DB}?mode=ro", uri=True
) as conn, AUDIT.open(
    encoding="utf-8"
) as source, OUTPUT.open(
    "w", encoding="utf-8"
) as out:

    for line in source:

        record = json.loads(line)

        row = conn.execute("""
            SELECT ocr_json_path
            FROM correction_jobs
            WHERE job_id = ?
        """, (record["job_id"],)).fetchone()

        if row is None:

            category = "JOB_NOT_FOUND"

        else:

            pages = load_ocr(row[0])
            category = classify(record, pages)

        stats[category] += 1

        record["layout_category"] = category

        out.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

print("===== LAYOUT NUMERICAL AUDIT =====")

for category, count in stats.most_common():

    print(f"{category:<42} {count:>8,}")

print("\nTotal:", sum(stats.values()))
print("API requests: 0")
print("Checkpoint: UNCHANGED")
print("Raw OCR: UNCHANGED")
print("Report:", OUTPUT)
