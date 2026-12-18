import json
import sqlite3

from pathlib import Path
from collections import Counter
from functools import lru_cache

from validators.layout_preprocessor import preprocess_page

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

DB = ROOT / "checkpoints/qwen_production_v7_4pages.sqlite"

OUTPUT = ROOT / "reports/layout_preprocessing_pilot.jsonl"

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


with sqlite3.connect(
    f"file:{DB}?mode=ro",
    uri=True
) as conn, OUTPUT.open(
    "w", encoding="utf-8"
) as out:

    rows = conn.execute("""
        SELECT job_id, ocr_json_path, page_ids
        FROM correction_jobs
        WHERE status IN ('processed', 'needs_recovery')
        AND output_path IS NOT NULL
    """)

    for job_id, ocr_path, page_ids in rows:

        pages = load_ocr(ocr_path)

        for page_id in json.loads(page_ids):

            page = pages[page_id]

            neighbors = [
                pages[i]
                for i in range(page_id - 2, page_id + 3)
                if i in pages and i != page_id
            ]

            result = preprocess_page(page, neighbors)

            stats["total_pages"] += 1

            if result["removed_artifacts"]:

                stats["pages_with_artifacts"] += 1

                for item in result["removed_artifacts"]:

                    stats[item["type"]] += 1

                stats["removed_characters"] += (
                    len(page["text"]) - len(result["text"])
                )

                out.write(json.dumps({
                    "job_id": job_id,
                    "page": page_id,
                    "removed_artifacts":
                        result["removed_artifacts"]
                }, ensure_ascii=False) + "\n")


print("===== DETERMINISTIC PREPROCESSING =====")
print(json.dumps(dict(stats), indent=2))

print("API requests: 0")
print("Original OCR: UNCHANGED")
print("Checkpoint: UNCHANGED")
print("Report:", OUTPUT)
