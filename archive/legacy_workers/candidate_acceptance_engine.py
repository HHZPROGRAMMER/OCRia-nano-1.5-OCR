import json
import sqlite3
import hashlib
import fcntl
import unicodedata

from pathlib import Path
from collections import Counter

from qwen_production_worker_v4 import (
    ROOT, DB, LOCK, VALIDATOR,
    load_ocr, validate_output
)

from validators.layout_preprocessor import preprocess_page
from validators.recovery_router import route_recovery

VISION = ROOT / "processed/qwen_vision_recovery"

VERSION = "acceptance_v1"

stats = Counter()


def fingerprint(data):

    content = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":")
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def evaluate(original, candidate, page_id):

    VALIDATOR.validate(candidate)

    if [p["page"] for p in candidate["pages"]] != [page_id]:
        raise ValueError("PAGE_COVERAGE_MISMATCH")

    if any(
        issue["page"] != page_id
        for issue in candidate["issues"]
    ):
        raise ValueError("INVALID_ISSUE_REFERENCE")

    flags = validate_output(
        [original], candidate
    )

    blocks = candidate["pages"][0]["blocks"]

    text = "\n\n".join(
        block["text"] for block in blocks
    )

    if not text.strip():

        flags.append({
            "page": page_id,
            "reason": "EMPTY_OUTPUT"
        })

    if not unicodedata.is_normalized("NFC", text):

        flags.append({
            "page": page_id,
            "reason": "UNICODE_NORMALIZATION_REQUIRED"
        })

    if any(
        unicodedata.category(char) == "Co"
        for char in text
    ):

        flags.append({
            "page": page_id,
            "reason": "PRIVATE_USE_CHARACTER"
        })

    return {
        "sha256": fingerprint(candidate),
        "characters": len(text),
        "flags": flags,
        "route": route_recovery(flags)
    }


with LOCK.open("a+") as lock:

    fcntl.flock(
        lock,
        fcntl.LOCK_EX | fcntl.LOCK_NB
    )

    with sqlite3.connect(DB, timeout=60) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS candidate_decisions (
                recovery_id TEXT NOT NULL,
                engine_version TEXT NOT NULL,
                job_id TEXT NOT NULL,
                page INTEGER NOT NULL,
                decision TEXT NOT NULL,
                selected_candidate TEXT,
                selected_sha256 TEXT,
                details_json TEXT NOT NULL,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (
                    recovery_id,
                    engine_version
                )
            )
        """)

        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT
                r.recovery_id,
                r.job_id,
                r.page,
                r.attempts,
                r.details_json,
                c.ocr_json_path,
                c.output_path AS correction_path
            FROM recovery_jobs r
            JOIN correction_jobs c
              ON r.job_id = c.job_id
            WHERE r.status IN (
                'vision_candidate',
                'vision_needs_review'
            )
        """).fetchall()

        for row in rows:

            try:

                recovery_id = row["recovery_id"]
                page_id = row["page"]

                vision_path = (
                    VISION / recovery_id[:2]
                    / recovery_id
                    / f"attempt_{row['attempts']}"
                    / "result.json"
                )

                vision_result = json.loads(
                    vision_path.read_text(
                        encoding="utf-8"
                    )
                )

                if (
                    vision_result["recovery_id"] != recovery_id
                    or vision_result["job_id"] != row["job_id"]
                    or vision_result["page"] != page_id
                ):
                    raise ValueError("IDENTITY_MISMATCH")

                previous = json.loads(
                    Path(row["correction_path"])
                    .read_text(encoding="utf-8")
                )["corrected"]

                text_candidate = {
                    "pages": [
                        p for p in previous["pages"]
                        if p["page"] == page_id
                    ],
                    "issues": [
                        i for i in previous["issues"]
                        if i["page"] == page_id
                    ]
                }

                vision_candidate = vision_result["corrected"]

                raw = load_ocr(row["ocr_json_path"])

                neighbors = [
                    raw[i]
                    for i in range(page_id - 2, page_id + 3)
                    if i in raw and i != page_id
                ]

                cleaned = preprocess_page(
                    raw[page_id], neighbors
                )

                original = {
                    "page": page_id,
                    "text": (
                        cleaned["text"]
                        if cleaned["text"].strip()
                        else raw[page_id]["text"]
                    )
                }

                text_eval = evaluate(
                    original, text_candidate, page_id
                )

                vision_eval = evaluate(
                    original, vision_candidate, page_id
                )

                original_flags = json.loads(
                    row["details_json"]
                )

                original_route = route_recovery(
                    original_flags
                )

                text_clean = not text_eval["flags"]
                vision_clean = not vision_eval["flags"]

                selected = None
                selected_sha256 = None

                # Structural preference only.
                # Never equate fewer flags with source accuracy.

                if text_clean and vision_clean:

                    if (
                        text_eval["sha256"]
                        == vision_eval["sha256"]
                    ):
                        decision = "AGREEMENT_CANDIDATE"
                        selected = "TEXT"
                    else:
                        decision = "CANDIDATE_CONFLICT"

                elif vision_clean:

                    decision = "VISION_CANDIDATE"
                    selected = "VISION"

                elif text_clean:

                    decision = "TEXT_CANDIDATE"
                    selected = "TEXT"

                else:

                    decision = "RECOVERY_REQUIRED"

                if selected == "TEXT":
                    selected_sha256 = text_eval["sha256"]

                elif selected == "VISION":
                    selected_sha256 = vision_eval["sha256"]

                details = {
                    "text_evaluation": text_eval,
                    "vision_evaluation": vision_eval,
                    "original_flags": original_flags,
                    "original_route": original_route,
                    "artifact_candidates":
                        cleaned["removed_artifacts"],
                    "text_result_path":
                        row["correction_path"],
                    "vision_result_path": str(vision_path),

                    # These gates remain unresolved.
                    "source_verified": False,
                    "cross_page_verified": False,
                    "final_approved": False
                }

                conn.execute("""
                    INSERT INTO candidate_decisions (
                        recovery_id,
                        engine_version,
                        job_id,
                        page,
                        decision,
                        selected_candidate,
                        selected_sha256,
                        details_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)

                    ON CONFLICT (
                        recovery_id,
                        engine_version
                    )
                    DO UPDATE SET
                        decision = excluded.decision,
                        selected_candidate =
                            excluded.selected_candidate,
                        selected_sha256 =
                            excluded.selected_sha256,
                        details_json = excluded.details_json,
                        updated_at = CURRENT_TIMESTAMP
                """, (
                    recovery_id,
                    VERSION,
                    row["job_id"],
                    page_id,
                    decision,
                    selected,
                    selected_sha256,
                    json.dumps(
                        details, ensure_ascii=False
                    )
                ))

                conn.commit()

                stats[decision] += 1
                stats["evaluated_pages"] += 1

                print(
                    f"Page: {page_id:4} | "
                    f"Text flags: {len(text_eval['flags']):2} | "
                    f"Vision flags: {len(vision_eval['flags']):2} | "
                    f"{decision}"
                )

            except Exception as error:

                stats["evaluation_failed"] += 1

                print(
                    "ERROR:",
                    row["recovery_id"],
                    type(error).__name__
                )

print("\n===== CANDIDATE ACCEPTANCE SUMMARY =====")

print(json.dumps(dict(stats), indent=2))

print("API requests: 0")
print("Original PDF: PRESERVED")
print("Original OCR: PRESERVED")
print("Recovery statuses: UNCHANGED")
print("Candidate decisions: SAVED")
print("Final approval: NOT ASSIGNED")
