import json
import sqlite3
import fcntl
import argparse
import fitz
import shutil

from pathlib import Path
from collections import Counter
from tqdm import tqdm

from uzbek_corpus.config import DB, LOCK, ROOT
from uzbek_corpus.storage import atomic_json

OUTPUT = ROOT / "processed/source_evidence"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=64)
    args = parser.parse_args()

    assert args.limit > 0

    stats = Counter()

    with LOCK.open("a+") as lock:

        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        with sqlite3.connect(DB, timeout=60) as conn:

            conn.row_factory = sqlite3.Row

            rows = conn.execute("""
                SELECT
                    r.recovery_id,
                    r.job_id,
                    r.page,
                    r.details_json,
                    c.pdf_path,
                    c.document_sha256,
                    c.ocr_json_path,
                    c.output_path AS correction_output_path
                FROM recovery_jobs r
                JOIN correction_jobs c
                  ON r.job_id = c.job_id
                WHERE r.action = 'SOURCE_REVIEW'
                  AND r.status = 'pending'
                ORDER BY r.rowid
                LIMIT ?
            """, (args.limit,)).fetchall()

            for row in tqdm(rows, desc="Source evidence"):

                if shutil.disk_usage(ROOT).free < 20 * 1024**3:
                    print("STOP: insufficient SSD space")
                    break

                recovery_id = row["recovery_id"]
                page_id = row["page"]

                directory = OUTPUT / recovery_id[:2] / recovery_id
                path = directory / "evidence.json"

                try:

                    flags = json.loads(row["details_json"])

                    reasons = {
                        f["reason"] for f in flags
                    }

                    with fitz.open(row["pdf_path"]) as doc:

                        if not 1 <= page_id <= len(doc):
                            raise ValueError("INVALID_PAGE")

                        page = doc[page_id - 1]

                        native = page.get_text(
                            "text", sort=True
                        )

                        image_required = (
                            len(native.strip()) < 100
                            or "\ufffd" in native
                            or "READING_ORDER_REVIEW" in reasons
                            or "NEEDS_IMAGE_REVIEW" in reasons
                        )

                        result = {
                            "recovery_id": recovery_id,
                            "job_id": row["job_id"],
                            "sha256": row["document_sha256"],
                            "page": page_id,
                            "pdf_path": row["pdf_path"],
                            "ocr_json_path": row["ocr_json_path"],
                            "correction_output_path":
                                row["correction_output_path"],
                            "native_text": native,
                            "native_chars": len(native),
                            "flags": flags,
                            "image_required": image_required,
                            "verified": False
                        }

                        if image_required:

                            directory.mkdir(
                                parents=True,
                                exist_ok=True
                            )

                            image_path = directory / "page.png"

                            pix = page.get_pixmap(
                                dpi=200,
                                alpha=False
                            )

                            pix.save(str(image_path))

                            result["image_path"] = str(image_path)

                    atomic_json(path, result)

                    conn.execute("""
                        UPDATE recovery_jobs
                        SET status = 'evidence_ready',
                            output_path = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE recovery_id = ?
                    """, (str(path), recovery_id))

                    conn.commit()

                    stats["evidence_ready"] += 1

                    if image_required:
                        stats["images_rendered"] += 1
                    else:
                        stats["native_text_only"] += 1

                except Exception as error:

                    conn.execute("""
                        UPDATE recovery_jobs
                        SET status = 'source_read_failed',
                            error = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE recovery_id = ?
                    """, (
                        type(error).__name__,
                        recovery_id
                    ))

                    conn.commit()

                    stats["source_read_failed"] += 1

    print("\n===== SOURCE EVIDENCE SUMMARY =====")
    print(json.dumps(dict(stats), indent=2))
    print("External API requests: 0")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
