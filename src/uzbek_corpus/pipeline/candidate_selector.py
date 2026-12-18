import json
import sqlite3
import hashlib
import fcntl
import unicodedata

from pathlib import Path
from collections import Counter

from uzbek_corpus.config import DB, LOCK, ROOT, get_schema_validator
from uzbek_corpus.storage import load_ocr
from uzbek_corpus.validators.quality_gate import validate_output
VALIDATOR = get_schema_validator()

from uzbek_corpus.validators.layout_preprocessor import preprocess_page

VISION = ROOT / "processed/qwen_vision_recovery"
VERSION = "acceptance_v2"

stats = Counter()


def fingerprint(data):
    encoded = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def evaluate(original, candidate, page_id, path, kind):

    VALIDATOR.validate(candidate)

    if [p["page"] for p in candidate["pages"]] != [page_id]:
        raise ValueError("PAGE_COVERAGE_MISMATCH")

    if any(i["page"] != page_id for i in candidate["issues"]):
        raise ValueError("INVALID_ISSUE_REFERENCE")

    flags = validate_output([original], candidate)

    text = "\n\n".join(
        b["text"]
        for b in candidate["pages"][0]["blocks"]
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

    if any(unicodedata.category(c) == "Co" for c in text):
        flags.append({
            "page": page_id,
            "reason": "PRIVATE_USE_CHARACTER"
        })

    return {
        "kind": kind,
        "path": str(path),
        "sha256": fingerprint(candidate),
        "flags": flags,
        "characters": len(text),
        "source_verified": False
    }


def main():

    with sqlite3.connect(DB, timeout=60) as conn:

        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT
                r.recovery_id,
                r.job_id,
                r.page,
                r.status,
                r.attempts,
                r.details_json,
                c.ocr_json_path,
                c.output_path AS correction_path
            FROM recovery_jobs r
            JOIN correction_jobs c
                ON r.job_id = c.job_id
            WHERE r.action = 'SOURCE_REVIEW'
              AND r.status LIKE 'vision_%'
        """).fetchall()

        for row in rows:

            try:

                rid = row["recovery_id"]
                page = row["page"]

                directory = VISION / rid[:2] / rid

                raw = load_ocr(row["ocr_json_path"])

                neighbors = [
                    raw[i]
                    for i in range(page - 2, page + 3)
                    if i in raw and i != page
                ]

                cleaned = preprocess_page(
                    raw[page], neighbors
                )

                original = {
                    "page": page,
                    "text": (
                        cleaned["text"]
                        if cleaned["text"].strip()
                        else raw[page]["text"]
                    )
                }

                candidates = []

                # Original text correction.
                correction_path = Path(
                    row["correction_path"]
                )

                previous = json.loads(
                    correction_path.read_text(
                        encoding="utf-8"
                    )
                )

                if previous["job_id"] != row["job_id"]:
                    raise ValueError("TEXT_IDENTITY_MISMATCH")

                corrected = previous["corrected"]

                text_candidate = {
                    "pages": [
                        p for p in corrected["pages"]
                        if p["page"] == page
                    ],
                    "issues": [
                        i for i in corrected["issues"]
                        if i["page"] == page
                    ]
                }

                try:
                    candidates.append(
                        evaluate(
                            original,
                            text_candidate,
                            page,
                            correction_path,
                            "TEXT"
                        )
                    )
                except Exception:
                    stats["invalid_text_candidates"] += 1

                # Every saved Vision attempt.
                for path in sorted(
                    directory.glob("attempt_*/result.json")
                ):

                    stats["vision_attempts_seen"] += 1

                    try:

                        result = json.loads(
                            path.read_text(
                                encoding="utf-8"
                            )
                        )

                        if (
                            result.get("recovery_id") != rid
                            or result.get("job_id") != row["job_id"]
                            or result.get("page") != page
                        ):
                            stats["identity_mismatch"] += 1
                            continue

                        if result.get("finish_reason") != "stop":
                            stats["incomplete_attempts_excluded"] += 1
                            continue

                        if not result.get("corrected"):
                            stats["missing_corrected_output"] += 1
                            continue

                        candidate = evaluate(
                            original,
                            result["corrected"],
                            page,
                            path,
                            "VISION"
                        )

                        candidates.append(candidate)

                        stats["valid_vision_attempts"] += 1

                    except Exception:
                        stats["invalid_vision_candidates"] += 1

                # Selection without flag-count ranking.
                clean = [
                    c for c in candidates
                    if not c["flags"]
                ]

                unique_clean = {
                    c["sha256"]: c
                    for c in clean
                }

                selected = None

                if len(unique_clean) == 1:

                    selected = next(
                        iter(unique_clean.values())
                    )

                    decision = (
                        selected["kind"] + "_CANDIDATE"
                    )

                elif len(unique_clean) > 1:

                    decision = "CANDIDATE_CONFLICT"

                elif candidates:

                    decision = "RECOVERY_REQUIRED"

                else:

                    decision = "NO_VALID_CANDIDATE"

                details = {
                    "candidates": candidates,
                    "selected": selected,
                    "original_flags": json.loads(
                        row["details_json"]
                    ),
                    "artifact_candidates":
                        cleaned["removed_artifacts"],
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
                    rid,
                    VERSION,
                    row["job_id"],
                    page,
                    decision,
                    selected["kind"] if selected else None,
                    selected["sha256"] if selected else None,
                    json.dumps(
                        details,
                        ensure_ascii=False
                    )
                ))

                conn.commit()

                stats["evaluated_pages"] += 1
                stats["total_candidates"] += len(candidates)
                stats[decision] += 1

                if selected:
                    stats["selected_candidates"] += 1

                print(
                    "ID:", rid[:12],
                    "| Page:", page,
                    "| Candidates:", len(candidates),
                    "| Decision:", decision
                )

            except Exception as error:

                stats["evaluation_failed"] += 1

                print(
                    "ERROR:",
                    row["recovery_id"][:12],
                    type(error).__name__
                )

    print("\n===== BEST CANDIDATE SELECTION V2 =====")

    print(json.dumps(dict(stats), indent=2))

    print("API requests: 0")
    print("Previous decisions: PRESERVED")
    print("Previous attempts: PRESERVED")
    print("Recovery statuses: UNCHANGED")
    print("Final approval: NOT ASSIGNED")


if __name__ == "__main__":

    with LOCK.open("a+") as lock:

        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        main()
