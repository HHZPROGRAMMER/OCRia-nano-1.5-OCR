import argparse
import fcntl
import hashlib
import json
import sqlite3

from collections import Counter, defaultdict
from pathlib import Path

from uzbek_corpus.config import DB, LOCK
from uzbek_corpus.validators.text_normalizer import numbers_equivalent


# Structured flag taxonomy (Section 28)
CRITICAL_CONTENT_FLAGS = {
    "EMPTY_OUTPUT",
    "UNICODE_REPLACEMENT",
    "PRIVATE_USE_CHARACTER",
    "CONTROL_CHARACTER",
    "INCOMPLETE",
    "QUARANTINE",
    "SEMANTIC_CORRUPTED",
    "LENGTH_RATIO_REVIEW",
}

STRUCTURAL_FLAGS = {
    "MARKDOWN_TABLE_REVIEW",
    "CONTINUITY_MISMATCH",
    "DYNAMIC_SPLIT_REQUIRED",
    "EMPTY_PAGE_VERIFICATION",
}

VISUAL_FLAGS = {
    "NEEDS_IMAGE_REVIEW",
    "READING_ORDER_REVIEW",
    "NEEDS_TABLE_RECOVERY",
    "NEEDS_FORMULA_RECOVERY",
}

CONTEXT_FLAGS = {
    "NEEDS_CONTEXT",
    "NEEDS_ENCODING_RECOVERY",
}

VERIFIED_ARTIFACT_FLAGS = {
    "LAYOUT_ARTIFACT_VERIFICATION",
    "ARTIFACT_REMOVED",
}

ALL_KNOWN_FLAGS = (
    CRITICAL_CONTENT_FLAGS
    | STRUCTURAL_FLAGS
    | VISUAL_FLAGS
    | CONTEXT_FLAGS
    | VERIFIED_ARTIFACT_FLAGS
    | {"NUMBER_REVIEW"}
)


def classify_flag_tier(reason):
    if reason in CRITICAL_CONTENT_FLAGS:
        return "critical_content_corruption"
    if reason in STRUCTURAL_FLAGS:
        return "structural_errors"
    if reason == "NUMBER_REVIEW":
        return "numerical_uncertainty"
    if reason in VISUAL_FLAGS:
        return "visual_uncertainty"
    if reason in CONTEXT_FLAGS:
        return "cross_page_context"
    if reason in VERIFIED_ARTIFACT_FLAGS:
        return "verified_layout_artifacts"
    return "unknown_errors"


def _is_math_equivalent_number_flag(flag, page_id, result, ocr_cache):
    """
    Check if a NUMBER_REVIEW flag is purely superscript/subscript math
    normalization (e.g. b² -> $b^{2}$) rather than a real numerical change.
    """
    if flag.get("reason") != "NUMBER_REVIEW":
        return False
    ocr_path = result.get("ocr_json_path")
    if not ocr_path:
        return False
    if ocr_path not in ocr_cache:
        p = Path(ocr_path)
        if not p.is_file():
            return False
        data = json.loads(p.read_text(encoding="utf-8"))
        ocr_cache[ocr_path] = {pg["page"]: pg["text"] for pg in data["pages"]}
    raw_text = ocr_cache[ocr_path].get(page_id)
    if raw_text is None:
        return False
    corrected_pages = result.get("corrected", {}).get("pages", [])
    match_page = next((pg for pg in corrected_pages if pg["page"] == page_id), None)
    if not match_page:
        return False
    restored = "\n\n".join(b["text"] for b in match_page.get("blocks", []))
    return numbers_equivalent(raw_text, restored)


def route_page_flags(page, flags):
    """
    Route a page's flags to the appropriate recovery action without
    sending deterministic layout metadata to Vision.
    """
    if page is None:
        return "INVALID_REFERENCE_REVIEW"

    reasons = {f["reason"] for f in flags}

    if reasons - ALL_KNOWN_FLAGS:
        return "UNKNOWN_ERROR_REVIEW"

    if "DYNAMIC_SPLIT_REQUIRED" in reasons:
        return "DYNAMIC_SPLIT_RECOVERY"

    if "EMPTY_PAGE_VERIFICATION" in reasons:
        return "EMPTY_PAGE_SOURCE_CHECK"

    if reasons & VISUAL_FLAGS:
        return "SOURCE_REVIEW"

    if reasons & (CRITICAL_CONTENT_FLAGS | STRUCTURAL_FLAGS | {"NUMBER_REVIEW"} | CONTEXT_FLAGS):
        return "GROUPED_TEXT_RECOVERY"

    if reasons <= VERIFIED_ARTIFACT_FLAGS:
        return "LAYOUT_REVIEW"

    return "GROUPED_TEXT_RECOVERY"


def run_sync(dry_run=False, limit=0):
    stats = Counter()
    tier_stats = Counter()
    ocr_cache = {}

    uri_mode = f"file:{DB}?mode=ro" if dry_run else str(DB)
    conn = sqlite3.connect(uri_mode, uri=dry_run, timeout=60)
    try:
        if not dry_run:
            conn.execute("PRAGMA foreign_keys=ON")

        query = """
            SELECT job_id, page_ids, output_path, error
            FROM correction_jobs
            WHERE status = 'needs_recovery'
              AND NOT EXISTS (
                  SELECT 1
                  FROM recovery_jobs r
                  WHERE r.job_id = correction_jobs.job_id
              )
            ORDER BY rowid
        """
        if limit > 0:
            query += f" LIMIT {int(limit)}"

        rows = conn.execute(query).fetchall()

        for job_id, page_ids_json, output_path, job_error in rows:
            valid_pages = json.loads(page_ids_json)
            valid_set = set(valid_pages)
            grouped = defaultdict(list)

            # Handle pre-inference jobs (EMPTY_PAGE_VERIFICATION / DYNAMIC_SPLIT_REQUIRED)
            if not output_path:
                if job_error in {"EMPTY_PAGE_VERIFICATION", "DYNAMIC_SPLIT_REQUIRED"}:
                    for pg in valid_pages:
                        flag = {"page": pg, "reason": job_error}
                        grouped[pg].append(flag)
                        tier_stats[classify_flag_tier(job_error)] += 1
                else:
                    stats["missing_output"] += 1
                    continue
            else:
                path = Path(output_path)
                if not path.is_file():
                    stats["missing_output"] += 1
                    continue

                result = json.loads(path.read_text(encoding="utf-8"))

                for flag in result.get("flags", []):
                    page = flag.get("page")
                    reason = flag.get("reason", "UNKNOWN")

                    if page in valid_set and _is_math_equivalent_number_flag(
                        flag, page, result, ocr_cache
                    ):
                        stats["math_equivalent_number_flags_cleared"] += 1
                        tier_stats["verified_math_format"] += 1
                        continue

                    tier_stats[classify_flag_tier(reason)] += 1

                    if page not in valid_set:
                        grouped[None].append(flag)
                    else:
                        grouped[page].append(flag)

            if not grouped:
                stats["no_actionable_flags"] += 1
                continue

            for page, flags in grouped.items():
                action = route_page_flags(page, flags)
                identity = json.dumps([job_id, page, "recovery_v1"])
                recovery_id = hashlib.sha256(identity.encode()).hexdigest()

                if not dry_run:
                    cursor = conn.execute("""
                        INSERT OR IGNORE INTO recovery_jobs (
                            recovery_id,
                            job_id,
                            page,
                            action,
                            details_json,
                            status
                        )
                        VALUES (?, ?, ?, ?, ?, 'pending')
                    """, (
                        recovery_id,
                        job_id,
                        page,
                        action,
                        json.dumps(flags, ensure_ascii=False)
                    ))
                    stats["new_recovery_jobs"] += cursor.rowcount
                    stats[action] += cursor.rowcount
                else:
                    stats["would_create_recovery_jobs"] += 1
                    stats[action] += 1

            stats["synced_correction_jobs"] += 1

        if not dry_run:
            conn.commit()

        print("===== RECOVERY QUEUE SYNC =====")
        print("Mode:", "DRY-RUN (read-only)" if dry_run else "LIVE")
        print(json.dumps(dict(stats), indent=2))
        print("\n===== FLAG TIER BREAKDOWN =====")
        print(json.dumps(dict(tier_stats), indent=2))

        print("\n===== EXISTING RECOVERY DISTRIBUTION =====")
        for row in conn.execute("""
            SELECT action, status, COUNT(*)
            FROM recovery_jobs
            GROUP BY action, status
            ORDER BY action, status
        """):
            print(row)
    finally:
        conn.close()

    print("API requests: 0")
    print("Existing recovery results: PRESERVED")


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.dry_run:
        run_sync(dry_run=True, limit=args.limit)
    else:
        with LOCK.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_sync(dry_run=False, limit=args.limit)


if __name__ == "__main__":
    cli()
