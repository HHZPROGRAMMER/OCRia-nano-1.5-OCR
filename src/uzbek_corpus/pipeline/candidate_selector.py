"""
Best Candidate Selection Engine V3 (Section 21).

Integrates all recovery and normalization sources without ever ranking purely by
lowest flag count:
  1. Original Qwen text correction (`TEXT`)
  2. Deterministically normalized candidate (`DETERMINISTIC`)
  3. Text recovery attempts (`TEXT_RECOVERY`)
  4. Source-aware recovery attempts (`SOURCE_AWARE`)
  5. All successful Vision recovery attempts (`VISION`)

Preserves all previous successful candidates when later attempts fail.
Maintains explicit Section 21 statuses:
  - structurally_valid
  - source_verified
  - unresolved
  - final_approved (reserved for final section-level validation)
  - quarantined
"""

import fcntl
import hashlib
import json
import sqlite3
import unicodedata
from collections import Counter
from pathlib import Path

from uzbek_corpus.config import (
    COLUMN_RECOVERY_OUTPUT,
    DB,
    LOCK,
    QUALITY_CANDIDATES_DIR,
    ROOT,
    SOURCE_AWARE_OUTPUT,
    TEXT_RECOVERY_OUTPUT,
    VISION_RECOVERY_OUTPUT,
    get_schema_validator,
)
from uzbek_corpus.storage import load_ocr
from uzbek_corpus.validators.layout_preprocessor import preprocess_page
from uzbek_corpus.validators.quality_gate import evaluate_page_quality

VALIDATOR = get_schema_validator()
VERSION = "acceptance_v3"


def fingerprint(data):
    encoded = json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def evaluate_candidate(
    ocr_page,
    removed_artifacts,
    candidate,
    page_id,
    path,
    kind,
    source_verified_evidence=False,
):
    """
    Validate a single candidate page JSON strictly against schema, identity,
    coverage, Unicode NFC, and the improved page-level quality gate.
    """
    VALIDATOR.validate(candidate)

    if [p["page"] for p in candidate["pages"]] != [page_id]:
        raise ValueError("PAGE_COVERAGE_MISMATCH")

    if any(i["page"] != page_id for i in candidate.get("issues", [])):
        raise ValueError("INVALID_ISSUE_REFERENCE")

    page_obj = candidate["pages"][0]
    model_issues = [
        {"page": i["page"], "reason": i["status"], "original": i["original"]}
        for i in candidate.get("issues", [])
        if i.get("page") == page_id
    ]

    ev = evaluate_page_quality(
        page_obj,
        model_issues,
        ocr_page=ocr_page,
        removed_artifacts=removed_artifacts,
    )

    text = "\n\n".join(b["text"] for b in ev["postprocessed_page"]["blocks"])
    flags = list(ev["remaining_flags"])

    if not text.strip():
        flags.append({"page": page_id, "reason": "EMPTY_OUTPUT"})

    if not unicodedata.is_normalized("NFC", text):
        flags.append({"page": page_id, "reason": "UNICODE_NORMALIZATION_REQUIRED"})

    is_clean = len(flags) == 0
    is_source_verified = is_clean and (source_verified_evidence or ev["source_verified"])

    if ev["route"] == "QUARANTINE":
        cand_status = "quarantined"
    elif is_source_verified:
        cand_status = "source_verified"
    elif is_clean and ev["structural_valid"]:
        cand_status = "structurally_valid"
    else:
        cand_status = "unresolved"

    return {
        "kind": kind,
        "path": str(path),
        "sha256": fingerprint(ev["postprocessed_page"]),
        "flags": flags,
        "route": ev["route"],
        "characters": len(text),
        "structural_valid": ev["structural_valid"],
        "source_verified": is_source_verified,
        "candidate_status": cand_status,
    }


def select_best_candidate(candidates):
    """
    Source-fidelity-first candidate selection (NEVER selects solely by flag count).
    Priority:
      1. Clean `source_verified` candidates (e.g. Vision / Native-PDF verified).
         If two distinct verified candidates disagree -> CANDIDATE_CONFLICT.
      2. Clean `structurally_valid` candidates (all actionable flags resolved).
         If two distinct clean candidates disagree -> CANDIDATE_CONFLICT.
      3. Otherwise -> RECOVERY_REQUIRED or QUARANTINED (if all quarantined).
    """
    if not candidates:
        return None, "NO_VALID_CANDIDATE", "unresolved"

    verified = [c for c in candidates if c["candidate_status"] == "source_verified"]
    if verified:
        unique_v = {c["sha256"]: c for c in verified}
        if len(unique_v) == 1:
            sel = next(iter(unique_v.values()))
            return sel, f"{sel['kind']}_CANDIDATE", "source_verified"
        # Prefer VISION over non-vision only if all vision attempts agree with each other
        vis_v = {c["sha256"]: c for c in verified if c["kind"] == "VISION"}
        if len(vis_v) == 1:
            sel = next(iter(vis_v.values()))
            return sel, "VISION_CANDIDATE", "source_verified"
        return None, "CANDIDATE_CONFLICT", "unresolved"

    clean = [c for c in candidates if c["candidate_status"] == "structurally_valid"]
    if clean:
        unique_c = {c["sha256"]: c for c in clean}
        if len(unique_c) == 1:
            sel = next(iter(unique_c.values()))
            return sel, f"{sel['kind']}_CANDIDATE", "structurally_valid"
        # If deterministic normalization matches text recovery or source-aware, check agreement
        return None, "CANDIDATE_CONFLICT", "unresolved"

    if all(c["candidate_status"] == "quarantined" for c in candidates):
        return None, "QUARANTINED", "quarantined"

    return None, "RECOVERY_REQUIRED", "unresolved"


def _gather_candidates_for_row(row, ocr_page, removed_artifacts, stats):
    rid = row["recovery_id"]
    job_id = row["job_id"]
    page = row["page"]
    candidates = []

    # 1. Original text correction
    correction_path = Path(row["correction_path"])
    if correction_path.is_file():
        previous = json.loads(correction_path.read_text(encoding="utf-8"))
        if previous.get("job_id") != job_id:
            raise ValueError("TEXT_IDENTITY_MISMATCH")
        corrected = previous["corrected"]
        text_cand = {
            "pages": [p for p in corrected["pages"] if p["page"] == page],
            "issues": [i for i in corrected["issues"] if i["page"] == page],
        }
        try:
            candidates.append(
                evaluate_candidate(ocr_page, removed_artifacts, text_cand, page, correction_path, "TEXT")
            )
        except Exception:
            stats["invalid_text_candidates"] += 1

    # 2. Deterministically normalized candidate (if generated by quality_processor)
    det_path = QUALITY_CANDIDATES_DIR / job_id[:2] / f"{job_id}.json"
    if det_path.is_file():
        try:
            det_data = json.loads(det_path.read_text(encoding="utf-8"))
            pg_entry = (det_data.get("pages") or {}).get(str(page))
            if pg_entry and pg_entry.get("page"):
                det_cand = {"pages": [pg_entry["page"]], "issues": []}
                candidates.append(
                    evaluate_candidate(ocr_page, removed_artifacts, det_cand, page, det_path, "DETERMINISTIC")
                )
        except Exception:
            stats["invalid_deterministic_candidates"] += 1

    # 3. Text recovery attempts
    text_rec_dir = TEXT_RECOVERY_OUTPUT / rid[:2] / rid
    if text_rec_dir.is_dir():
        for path in sorted(text_rec_dir.glob("attempt_*.json")):
            try:
                res = json.loads(path.read_text(encoding="utf-8"))
                if res.get("recovery_id") != rid or res.get("finish_reason") != "stop" or not res.get("corrected"):
                    stats["incomplete_attempts_excluded"] += 1
                    continue
                candidates.append(
                    evaluate_candidate(ocr_page, removed_artifacts, res["corrected"], page, path, "TEXT_RECOVERY")
                )
            except Exception:
                stats["invalid_text_recovery_candidates"] += 1

    # 4. Source-aware recovery attempt
    src_path = SOURCE_AWARE_OUTPUT / rid / "result.json"
    if src_path.is_file():
        try:
            res = json.loads(src_path.read_text(encoding="utf-8"))
            if res.get("recovery_id") == rid and res.get("finish_reason") == "stop" and res.get("corrected"):
                candidates.append(
                    evaluate_candidate(
                        ocr_page, removed_artifacts, res["corrected"], page, src_path, "SOURCE_AWARE",
                        source_verified_evidence=bool(res.get("source_verified")),
                    )
                )
            else:
                stats["incomplete_attempts_excluded"] += 1
        except Exception:
            stats["invalid_source_candidates"] += 1

    # 5. All saved Vision recovery attempts (preserve older successful attempts when later ones fail)
    vis_dir = VISION_RECOVERY_OUTPUT / rid[:2] / rid
    if vis_dir.is_dir():
        for path in sorted(vis_dir.glob("attempt_*/result.json")):
            stats["vision_attempts_seen"] += 1
            try:
                res = json.loads(path.read_text(encoding="utf-8"))
                if (
                    res.get("recovery_id") != rid
                    or res.get("job_id") != job_id
                    or res.get("page") != page
                ):
                    stats["identity_mismatch"] += 1
                    continue
                if res.get("finish_reason") != "stop":
                    stats["incomplete_attempts_excluded"] += 1
                    continue
                if not res.get("corrected"):
                    stats["missing_corrected_output"] += 1
                    continue
                cand = evaluate_candidate(
                    ocr_page, removed_artifacts, res["corrected"], page, path, "VISION",
                    source_verified_evidence=True,
                )
                candidates.append(cand)
                stats["valid_vision_attempts"] += 1
            except Exception:
                stats["invalid_vision_candidates"] += 1

    # 6. Adaptive column/dense-page recovery result (if present)
    col_path = COLUMN_RECOVERY_OUTPUT / job_id[:2] / job_id / f"page_{page}" / "result.json"
    if col_path.is_file():
        try:
            res = json.loads(col_path.read_text(encoding="utf-8"))
            if (
                res.get("job_id") == job_id
                and res.get("page") == page
                and res.get("finish_reason") == "stop"
                and res.get("corrected")
            ):
                candidates.append(
                    evaluate_candidate(
                        ocr_page,
                        removed_artifacts,
                        res["corrected"],
                        page,
                        col_path,
                        "COLUMN_RECOVERY",
                        source_verified_evidence=(res.get("candidate_status") == "source_verified"),
                    )
                )
        except Exception:
            stats["invalid_column_recovery_candidates"] += 1

    return candidates


def main():
    stats = Counter()
    with sqlite3.connect(DB, timeout=60) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT
                r.recovery_id, r.job_id, r.page, r.status, r.attempts, r.details_json,
                c.ocr_json_path, c.output_path AS correction_path
            FROM recovery_jobs r
            JOIN correction_jobs c ON r.job_id = c.job_id
            WHERE r.status IN (
                'vision_candidate', 'vision_needs_review', 'vision_retry_pending', 'vision_failed',
                'source_candidate', 'source_needs_review', 'candidate', 'needs_review'
            )
        """).fetchall()

        for row in rows:
            try:
                rid = row["recovery_id"]
                page = row["page"]
                raw = load_ocr(row["ocr_json_path"])
                neighbors = [
                    raw[i] for i in range(page - 2, page + 3) if i in raw and i != page
                ]
                cleaned = preprocess_page(raw[page], neighbors)

                candidates = _gather_candidates_for_row(
                    row, raw[page], cleaned["removed_artifacts"], stats
                )
                selected, decision, cand_status = select_best_candidate(candidates)

                details = {
                    "candidates": candidates,
                    "selected": selected,
                    "candidate_status": cand_status,
                    "original_flags": json.loads(row["details_json"]),
                    "artifact_candidates": cleaned["removed_artifacts"],
                    "source_verified": cand_status == "source_verified",
                    "cross_page_verified": False,
                    "final_approved": False,
                }

                conn.execute("""
                    INSERT INTO candidate_decisions (
                        recovery_id, engine_version, job_id, page, decision,
                        selected_candidate, selected_sha256, details_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (recovery_id, engine_version)
                    DO UPDATE SET
                        decision = excluded.decision,
                        selected_candidate = excluded.selected_candidate,
                        selected_sha256 = excluded.selected_sha256,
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
                    json.dumps(details, ensure_ascii=False),
                ))
                conn.commit()

                stats["evaluated_pages"] += 1
                stats["total_candidates"] += len(candidates)
                stats[decision] += 1
                stats[f"status:{cand_status}"] += 1
                if selected:
                    stats["selected_candidates"] += 1
            except Exception:
                stats["evaluation_failed"] += 1

    print("\n===== BEST CANDIDATE SELECTION V3 =====")
    print(json.dumps(dict(stats), indent=2))
    print("API requests: 0 | Previous decisions/attempts: PRESERVED | Final approval: NOT ASSIGNED")


if __name__ == "__main__":
    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
