import json
import re
import sqlite3
import fitz

from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

DB = ROOT / "checkpoints/qwen_production_v7_4pages.sqlite"

OUTPUT = ROOT / "processed/source_verification_v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

LIMIT = 8
DPI = 250

stats = Counter()


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def compare(left, right):

    return round(
        SequenceMatcher(
            None,
            normalize(left),
            normalize(right),
            autojunk=False
        ).ratio(),
        4
    )


with sqlite3.connect(
    f"file:{DB}?mode=ro", uri=True
) as conn:

    conn.row_factory = sqlite3.Row

    rows = conn.execute("""
        SELECT
            r.recovery_id,
            r.job_id,
            r.page,
            r.details_json,
            c.document_sha256,
            c.pdf_path,
            c.ocr_json_path,
            c.output_path AS correction_output_path
        FROM recovery_jobs r
        JOIN correction_jobs c
          ON r.job_id = c.job_id
        WHERE r.action = 'SOURCE_REVIEW'
          AND r.status = 'pending'
        ORDER BY r.rowid
        LIMIT ?
    """, (LIMIT,)).fetchall()

    for row in rows:

        page_id = row["page"]

        directory = OUTPUT / row["recovery_id"]
        directory.mkdir(parents=True, exist_ok=True)

        result = {
            "recovery_id": row["recovery_id"],
            "job_id": row["job_id"],
            "sha256": row["document_sha256"],
            "pdf_path": row["pdf_path"],
            "page": page_id,
            "flags": json.loads(row["details_json"]),
            "status": "UNVERIFIED"
        }

        stats["pages"] += 1

        try:

            ocr = json.loads(
                Path(row["ocr_json_path"])
                .read_text(encoding="utf-8")
            )

            raw = next(
                p["text"] for p in ocr["pages"]
                if p["page"] == page_id
            )

            correction = json.loads(
                Path(row["correction_output_path"])
                .read_text(encoding="utf-8")
            )

            corrected_page = next(
                p for p in correction["corrected"]["pages"]
                if p["page"] == page_id
            )

            corrected = "\n\n".join(
                b["text"]
                for b in corrected_page["blocks"]
            )

            with fitz.open(row["pdf_path"]) as doc:

                assert 1 <= page_id <= len(doc)

                page = doc[page_id - 1]

                native = page.get_text(
                    "text", sort=True
                )

                pix = page.get_pixmap(
                    dpi=DPI,
                    alpha=False
                )

                image_path = directory / "source_page.png"
                pix.save(str(image_path))

            texts = {
                "native": native,
                "ocr": raw,
                "corrected": corrected
            }

            for name, text in texts.items():

                (directory / f"{name}.txt").write_text(
                    text,
                    encoding="utf-8"
                )

            result["native_chars"] = len(native)
            result["ocr_chars"] = len(raw)
            result["corrected_chars"] = len(corrected)

            result["native_ocr_similarity"] = compare(
                native, raw
            )

            result["native_corrected_similarity"] = compare(
                native, corrected
            )

            result["image_path"] = str(image_path)

            if len(native.strip()) >= 100:
                result["status"] = "NATIVE_TEXT_AVAILABLE"
            else:
                result["status"] = "IMAGE_REVIEW_REQUIRED"

        except Exception as error:

            result["status"] = "SOURCE_READ_FAILED"
            result["error"] = str(error)[:300]

        stats[result["status"]] += 1

        (directory / "verification.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        print(
            "Page:", page_id,
            "| Status:", result["status"],
            "| Native chars:", result.get("native_chars"),
            "| Native/OCR:", result.get("native_ocr_similarity"),
            "| Native/Qwen:",
            result.get("native_corrected_similarity")
        )


print("\n===== SOURCE VERIFICATION =====")
print(json.dumps(dict(stats), indent=2))

print("External API requests: 0")
print("Checkpoint: UNCHANGED")
print("Original PDF: UNCHANGED")
print("Output:", OUTPUT)
