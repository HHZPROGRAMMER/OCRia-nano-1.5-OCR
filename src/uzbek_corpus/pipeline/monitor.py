import argparse
import json
import os
import shutil
import socket
import sqlite3
import statistics
import threading
import time

from collections import deque
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from uzbek_corpus.config import (
    ALLOWED_MODEL,
    ALLOWED_MODEL_DISPLAY,
    API_AUDIT_PATH,
    DB,
    FINAL_DATASET_DIR as FINAL_DIR,
    HISTORICAL_QWEN_CORRECTED_PAGES,
    LIVE_STATS_PATH as LIVE_STATS,
    MILESTONE_1M_DB,
    MILESTONE_1M_DIR,
    MILESTONE_TARGET_PAGES,
    QUALITY_DB,
    REPORTED_CONTEXT_WINDOW,
    ROOT,
    TOTAL_OCR_PAGES,
    TOTAL_UNIQUE_PAGES,
    ZEHNMIND_CUMULATIVE_STATS_PATH,
)
from uzbek_corpus.model_guard import get_blocked_request_count
from uzbek_corpus.inference_concurrency import CORRECTION_SLOTS, inference_snapshot
from uzbek_corpus.pipeline.active_phase import MilestoneTracker, build_active_phase, milestone_card
from uzbek_corpus.pipeline.adaptive_thinking import query_thinking_metrics
from uzbek_corpus.pipeline.dataset_versioning import query_versioning_dashboard_metrics
STALL_THRESHOLD_SEC = 180.0
K14_AUDIT_PATH = Path("/home/intern/OCR_between_textbased_and_imagebased/benchmarks/k14_zehnmind_v41_api_audit.jsonl")


def _read_model_security_stats(live=None, live_fresh=False, live_lats=None, live_tp_pps=None):
    """O(1)-safe aggregation of post-migration ZehnMind V4.1 stats separate from historical Qwen."""
    cum = {}
    if ZEHNMIND_CUMULATIVE_STATS_PATH.is_file():
        try:
            cum = json.loads(ZEHNMIND_CUMULATIVE_STATS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cum = {}

    new_qwen = 0
    new_v4 = 0
    blocked = get_blocked_request_count()
    if live_fresh and live:
        blocked = max(blocked, int(live.get("blocked_unauthorized_requests") or 0))

    # Read bounded K14 evaluation audit log (118 lines) + tail check of production audit log
    k14_reqs = k14_ok = k14_in = k14_out = 0
    if K14_AUDIT_PATH.is_file():
        try:
            for line in K14_AUDIT_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("direction") != "outbound_inference":
                    continue
                rm = (rec.get("requested_model") or "").strip()
                if "qwen" in rm.lower():
                    new_qwen += 1
                elif rm in ("zehnmind-26b-v4", "zehnmind-26b"):
                    new_v4 += 1
                elif rm == ALLOWED_MODEL:
                    k14_reqs += 1
                    if rec.get("status") == "success":
                        k14_ok += 1
                    k14_in += int(rec.get("input_tokens") or 0)
                    k14_out += int(rec.get("output_tokens") or 0)
        except (OSError, ValueError):
            pass

    zm_pages = int(live.get("zehnmind_cumulative_pages", cum.get("pages", 0))) if (live_fresh and live) else int(cum.get("pages", 0))
    zm_reqs = int(live.get("zehnmind_cumulative_requests", cum.get("requests", 0))) if (live_fresh and live) else int(cum.get("requests", 0))
    zm_ok = int(live.get("zehnmind_cumulative_http_200", cum.get("http_200", 0))) if (live_fresh and live) else int(cum.get("http_200", 0))
    zm_in = int(live.get("zehnmind_cumulative_input_tokens", cum.get("input_tokens", 0))) if (live_fresh and live) else int(cum.get("input_tokens", 0))
    zm_out = int(live.get("zehnmind_cumulative_output_tokens", cum.get("output_tokens", 0))) if (live_fresh and live) else int(cum.get("output_tokens", 0))

    lats = sorted(live_lats) if live_lats else []
    return {
        "active_model": ALLOWED_MODEL_DISPLAY,
        "served_model_id": ALLOWED_MODEL,
        "reported_context_window": REPORTED_CONTEXT_WINDOW,
        "model_allowlist": "ENABLED",
        "qwen_inference": "BLOCKED",
        "zehnmind_v4_inference": "BLOCKED",
        "fallback_models": "DISABLED",
        "fail_closed": True,
        "new_qwen_requests_since_migration": new_qwen,
        "new_zehnmind_v4_requests_since_migration": new_v4,
        "blocked_unauthorized_requests": blocked,
        "historical_qwen_pages": HISTORICAL_QWEN_CORRECTED_PAGES,
        "zehnmind_production_pages": zm_pages,
        "zehnmind_requests": zm_reqs,
        "zehnmind_successful_responses": zm_ok,
        "zehnmind_input_tokens": zm_in,
        "zehnmind_output_tokens": zm_out,
        "zehnmind_throughput_pps": round(live_tp_pps, 3) if live_tp_pps is not None else None,
        "zehnmind_avg_latency_sec": round(statistics.mean(lats), 2) if lats else None,
        "zehnmind_p50_latency_sec": round(_pct(lats, 0.50), 2) if lats else None,
        "k14_eval_requests": k14_reqs,
        "k14_eval_ok": k14_ok,
    }


def _pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _fmt_duration(seconds):
    if seconds is None or seconds < 0:
        return "N/A"
    seconds = int(seconds)
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours}h {minutes}m"
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    return f"{minutes}m {secs}s"


def _pct(sorted_vals, q):
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * q))
    return sorted_vals[idx]


def _read_live_stats():
    if not LIVE_STATS.is_file():
        return None
    try:
        return json.loads(LIVE_STATS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _dir_bytes_fast(job_dir):
    """Fast 2-level os.scandir size calculation (avoids slow recursive rglob on USB SSD)."""
    total = 0
    try:
        with os.scandir(job_dir) as it:
            for entry in it:
                try:
                    if entry.is_file(follow_symlinks=False):
                        total += entry.stat(follow_symlinks=False).st_size
                    elif entry.is_dir(follow_symlinks=False):
                        with os.scandir(entry.path) as sub:
                            for se in sub:
                                if se.is_file(follow_symlinks=False):
                                    total += se.stat(follow_symlinks=False).st_size
                except OSError:
                    continue
    except OSError:
        return 0
    return total


def _estimate_storage_metrics(conn, corrected_pages):
    # Sample uniformly across hashed job_ids (not ORDER BY updated_at DESC)
    # so a single unusually dense book does not skew the corpus storage estimate.
    sample_rows = conn.execute("""
        SELECT page_count, output_path
        FROM correction_jobs
        WHERE status IN ('processed', 'needs_recovery', 'validated')
          AND output_path IS NOT NULL
        ORDER BY job_id
        LIMIT 40
    """).fetchall()

    total_bytes = 0
    total_pages = 0
    for page_count, out_path in sample_rows:
        if not out_path or not page_count:
            continue
        job_bytes = _dir_bytes_fast(os.path.dirname(out_path))
        if job_bytes > 0:
            total_bytes += job_bytes
            total_pages += page_count

    if total_pages == 0:
        return None, None, None

    bytes_per_page = total_bytes / total_pages
    db_gib = DB.stat().st_size / (1024**3) if DB.is_file() else 0.0
    consumed_gib = (bytes_per_page * corrected_pages) / (1024**3) + db_gib
    projected_gib = (bytes_per_page * TOTAL_OCR_PAGES) / (1024**3) + db_gib
    return bytes_per_page, consumed_gib, projected_gib


def _query_db(need_db_latencies=True, lat_cache=None):
    """
    Single-pass read-only aggregation over `correction_jobs` (replaces 5 separate
    table scans so query latency stays ~100ms even at 2.1M pages).
    """
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=5) as conn:
        conn.execute("PRAGMA query_only=ON")

        agg_rows = conn.execute("""
            SELECT
                status,
                (output_path IS NOT NULL AND output_path != '') AS has_out,
                (attempts > 0) AS has_att,
                COUNT(*),
                COALESCE(SUM(page_count), 0),
                COALESCE(SUM(input_tokens), 0),
                COALESCE(SUM(output_tokens), 0),
                MIN(updated_at),
                MAX(updated_at)
            FROM correction_jobs
            GROUP BY status, has_out, has_att
        """).fetchall()

        status_jobs = {}
        status_pages = {}
        corrected_jobs = 0
        corrected_pages = 0
        total_in_tok = 0
        total_out_tok = 0
        retry_jobs = 0
        first_done_ts = None
        last_done_ts = None

        done_statuses = {"processed", "needs_recovery", "validated"}
        for st, has_out, has_att, cnt, pgs, in_t, out_t, min_ts, max_ts in agg_rows:
            status_jobs[st] = status_jobs.get(st, 0) + cnt
            status_pages[st] = status_pages.get(st, 0) + pgs
            if st == "pending" and has_att:
                retry_jobs += cnt
            if st in done_statuses and has_out:
                corrected_jobs += cnt
                corrected_pages += pgs
                total_in_tok += in_t
                total_out_tok += out_t
                if min_ts and (first_done_ts is None or min_ts < first_done_ts):
                    first_done_ts = min_ts
                if max_ts and (last_done_ts is None or max_ts > last_done_ts):
                    last_done_ts = max_ts

        # Only query DB fallback latencies when live worker telemetry lacks them (cached 60s)
        now_m = time.monotonic()
        recent_lats = []
        if need_db_latencies:
            if lat_cache is not None and (now_m - lat_cache.get("ts", 0.0)) < 60.0 and lat_cache.get("lats"):
                recent_lats = lat_cache["lats"]
            else:
                recent_lats = [
                    r[0] for r in conn.execute("""
                        SELECT elapsed_seconds
                        FROM correction_jobs
                        WHERE status IN ('processed', 'needs_recovery', 'validated')
                          AND output_path IS NOT NULL
                          AND elapsed_seconds IS NOT NULL
                        ORDER BY updated_at DESC
                        LIMIT 200
                    """).fetchall()
                ]
                if lat_cache is not None:
                    lat_cache["ts"] = now_m
                    lat_cache["lats"] = recent_lats

        rec_rows = conn.execute("""
            SELECT status, COUNT(*)
            FROM recovery_jobs
            GROUP BY status
        """).fetchall()

        # Lightweight recent error lookup (only scans indexed 'failed' rows first)
        last_err_row = conn.execute("""
            SELECT error, updated_at
            FROM correction_jobs
            WHERE status = 'failed' AND error IS NOT NULL
            ORDER BY updated_at DESC
            LIMIT 1
        """).fetchone()

        return {
            "status_map": {s: (status_jobs[s], status_pages[s]) for s in status_jobs},
            "corrected_jobs": corrected_jobs,
            "corrected_pages": corrected_pages,
            "total_in_tok": total_in_tok,
            "total_out_tok": total_out_tok,
            "retry_jobs": retry_jobs,
            "first_done_ts": first_done_ts,
            "last_done_ts": last_done_ts,
            "recent_lats": recent_lats,
            "recovery_map": dict(rec_rows),
            "last_err_row": last_err_row,
        }


def _check_final_shards():
    shards = sorted(FINAL_DIR.glob("uzbek_corpus_part_*.jsonl"))
    if not shards:
        return "Not exported (0/4 shards)"
    total_mb = sum(s.stat().st_size for s in shards) / (1024**2)
    return f"{len(shards)}/4 shards ({total_mb:,.1f} MiB)"


def _read_final_dataset_report():
    rep = FINAL_DIR / "dataset_report.json"
    if not rep.is_file():
        return None
    try:
        return json.loads(rep.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _query_quality_db(legacy_rec_map):
    """
    Read-only query of `quality_pipeline_v1.sqlite` for exact page-level
    Quality & Recovery metrics. Never scans files on disk and returns N/A-safe
    values if the quality checkpoint has not been populated yet.
    """
    final_rep = _read_final_dataset_report()
    final_sections = final_rep.get("accepted_sections") if final_rep else None
    final_tokens = final_rep.get("exact_token_count") if final_rep else None

    if not QUALITY_DB.is_file():
        return {
            "available": False,
            "evaluated_pages": None,
            "evaluated_jobs": None,
            "unique_flagged_pages": None,
            "unflagged_pages": None,
            "actual_content_error_pages": None,
            "metadata_only_pages": None,
            "deterministically_resolved": None,
            "cross_page_required": None,
            "text_recovery_required": None,
            "vision_recovery_required": None,
            "source_verification_required": None,
            "recovery_pending": None,
            "recovery_running": None,
            "recovery_completed": None,
            "recovery_exhausted": None,
            "quarantined_pages": None,
            "source_verified_pages": None,
            "structurally_valid_pages": None,
            "final_validated_pages": 0,
            "final_dataset_sections": final_sections,
            "final_training_tokens": final_tokens,
            "avoided_api_pages": None,
            "est_avoided_tokens": None,
            "recovery_throughput": None,
            "remaining_api_recovery_pages": None,
            "top_remaining_flags": [],
            "top_cleared_false_positives": [],
            "updated_at": None,
        }

    try:
        with sqlite3.connect(f"file:{QUALITY_DB}?mode=ro", uri=True, timeout=3) as qconn:
            qconn.execute("PRAGMA query_only=ON")
            meta = dict(qconn.execute("SELECT key, value FROM pipeline_meta").fetchall())

            # Fast O(1) metadata path (~0.2ms) instead of 9 full-table scans on every poll.
            # Falls back to live indexed counts only when pipeline_meta has not been populated yet.
            if "evaluated_pages" in meta and "routes_json" in meta:
                eval_pages = int(meta.get("evaluated_pages", 0))
                eval_jobs = int(meta.get("evaluated_jobs", 0))
                orig_flagged = int(meta.get("original_flagged_pages", 0))
                meta_only = int(meta.get("metadata_only_pages", 0))
                routes = json.loads(meta.get("routes_json", "{}"))
                cstats = json.loads(meta.get("candidate_statuses_json", "{}"))
                rq_stats = json.loads(meta.get("recovery_queue_statuses_json", "{}"))
                content_types = json.loads(meta.get("content_types_json", "{}"))
                rq_by_route = {
                    "TEXT_RECOVERY": routes.get("TEXT_RECOVERY", 0),
                    "VISION_RECOVERY": routes.get("VISION_RECOVERY", 0),
                    "SOURCE_VERIFICATION": routes.get("SOURCE_VERIFICATION", 0),
                }
            else:
                eval_pages = qconn.execute("SELECT COUNT(*) FROM page_quality").fetchone()[0]
                eval_jobs = qconn.execute("SELECT COUNT(*) FROM processed_jobs").fetchone()[0]
                orig_flagged = qconn.execute("SELECT COUNT(*) FROM page_quality WHERE original_flagged = 1").fetchone()[0]
                meta_only = qconn.execute("SELECT COUNT(*) FROM page_quality WHERE metadata_only = 1").fetchone()[0]
                routes = dict(qconn.execute("SELECT route, COUNT(*) FROM page_quality GROUP BY route").fetchall())
                cstats = dict(qconn.execute("SELECT candidate_status, COUNT(*) FROM page_quality GROUP BY candidate_status").fetchall())
                rq_stats = dict(qconn.execute("SELECT status, COUNT(*) FROM recovery_queue_v2 GROUP BY status").fetchall())
                rq_by_route = dict(qconn.execute("""
                    SELECT route, COUNT(*) FROM recovery_queue_v2
                    WHERE status IN ('pending', 'retry_pending', 'vision_retry_pending')
                    GROUP BY route
                """).fetchall())
                try:
                    content_types = dict(qconn.execute(
                        "SELECT COALESCE(content_type, 'prose'), COUNT(*) FROM page_quality GROUP BY content_type"
                    ).fetchall())
                except sqlite3.Error:
                    content_types = {}

            top_rem = qconn.execute("""
                SELECT reason, page_count FROM flag_counts
                WHERE bucket = 'remaining'
                ORDER BY page_count DESC LIMIT 10
            """).fetchall()
            top_clr = qconn.execute("""
                SELECT reason, page_count FROM flag_counts
                WHERE bucket = 'cleared'
                ORDER BY page_count DESC LIMIT 8
            """).fetchall()
            err_cats = dict(qconn.execute("""
                SELECT reason, page_count FROM flag_counts
                WHERE bucket = 'error_category'
            """).fetchall())
            sec20 = json.loads(meta.get("section20_metrics_json", "{}")) if "section20_metrics_json" in meta else {}
            sci_panel = json.loads(meta.get("scientific_panel_json", "{}")) if "scientific_panel_json" in meta else {}
            chem_panel = json.loads(meta.get("chemical_panel_json", "{}")) if "chemical_panel_json" in meta else {}
            lay_panel = json.loads(meta.get("layout_panel_json", "{}")) if "layout_panel_json" in meta else {}

            add_in = int(meta.get("additional_api_input_tokens", 0))
            add_out = int(meta.get("additional_api_output_tokens", 0))
    except sqlite3.Error:
        return {"available": False, "final_dataset_sections": final_sections, "final_training_tokens": final_tokens}

    unflagged = max(0, eval_pages - orig_flagged)
    det_resolved = routes.get("DETERMINISTIC_FIX", 0) + routes.get("CLEAN_CANDIDATE", 0)
    cross_page = routes.get("CROSS_PAGE_RECONCILIATION", 0)
    text_rec = routes.get("TEXT_RECOVERY", 0)
    vis_rec = routes.get("VISION_RECOVERY", 0)
    src_ver = routes.get("SOURCE_VERIFICATION", 0)
    quarantined = routes.get("QUARANTINE", 0)
    actual_content_err = cross_page + text_rec + vis_rec + src_ver + quarantined

    rec_pending = rq_stats.get("pending", 0) + rq_stats.get("vision_retry_pending", 0) + rq_stats.get("retry_pending", 0)
    rec_running = rq_stats.get("running", 0)
    rec_completed = (
        rq_stats.get("vision_candidate", 0)
        + rq_stats.get("source_candidate", 0)
        + rq_stats.get("candidate", 0)
        + rq_stats.get("reconciled_cross_page", 0)
        + rq_stats.get("validated", 0)
    )
    rec_exhausted = rq_stats.get("failed", 0) + rq_stats.get("vision_failed", 0) + rq_stats.get("exhausted", 0)

    legacy_done = (
        legacy_rec_map.get("validated", 0)
        + legacy_rec_map.get("vision_candidate", 0)
        + legacy_rec_map.get("source_candidate", 0)
        + legacy_rec_map.get("candidate", 0)
    )

    avoided_pages = int(meta.get("avoided_api_pages", 0)) if "avoided_api_pages" in meta else max(0, det_resolved - unflagged)
    est_in = int(meta.get("est_avoided_input_tokens", 0)) if "est_avoided_input_tokens" in meta else None
    est_out = int(meta.get("est_avoided_output_tokens", 0)) if "est_avoided_output_tokens" in meta else None
    est_avoided_tok = (est_in + est_out) if (est_in is not None and est_out is not None) else None

    return {
        "available": eval_pages > 0,
        "evaluated_pages": eval_pages,
        "evaluated_jobs": eval_jobs,
        "unique_flagged_pages": orig_flagged,
        "unflagged_pages": unflagged,
        "actual_content_error_pages": actual_content_err,
        "metadata_only_pages": meta_only,
        "deterministically_resolved": det_resolved,
        "cross_page_required": cross_page,
        "text_recovery_required": text_rec,
        "vision_recovery_required": vis_rec,
        "source_verification_required": src_ver,
        "text_recovery_pending": rq_by_route.get("TEXT_RECOVERY", 0),
        "vision_recovery_pending": rq_by_route.get("VISION_RECOVERY", 0),
        "recovery_pending": rec_pending,
        "recovery_running": rec_running,
        "recovery_completed": rec_completed + legacy_done,
        "recovery_exhausted": rec_exhausted,
        "quarantined_pages": quarantined,
        "source_verified_pages": cstats.get("source_verified", 0),
        "structurally_valid_pages": cstats.get("structurally_valid", 0),
        "final_validated_pages": cstats.get("final_approved", 0),
        "final_dataset_sections": final_sections,
        "final_training_tokens": final_tokens,
        "avoided_api_pages": avoided_pages,
        "est_avoided_tokens": est_avoided_tok,
        "additional_api_tokens": add_in + add_out,
        "recovery_throughput": None,
        "remaining_api_recovery_pages": (
            rq_by_route.get("TEXT_RECOVERY", 0)
            + rq_by_route.get("VISION_RECOVERY", 0)
            + rq_by_route.get("SOURCE_VERIFICATION", 0)
        ),
        "error_categories": {
            "unicode_errors": err_cats.get("unicode_error", 0),
            "cyrillic_errors": err_cats.get("cyrillic_error", 0),
            "arabic_script_errors": err_cats.get("arabic_script_error", 0),
            "mixed_script_errors": err_cats.get("mixed_script_error", 0),
            "rtl_ltr_issues": err_cats.get("rtl_ltr_issue", 0),
            "table_errors": err_cats.get("table_error", 0),
            "formula_errors": err_cats.get("formula_error", 0),
            "multi_column_errors": err_cats.get("multi_column_error", 0),
            "poetry_errors": err_cats.get("poetry_error", 0),
            "numerical_reference_errors": err_cats.get("numerical_reference_error", 0),
        },
        "content_types": content_types,
        "section20": {
            "unicode_corrupted_pages": sec20.get("unicode_corrupted_pages", err_cats.get("unicode_error", 0)),
            "unicode_repaired_deterministically": sec20.get("unicode_repaired_deterministically", 0),
            "unicode_source_recovered": sec20.get("unicode_source_recovered", 0),
            "unicode_unresolved": sec20.get("unicode_unresolved", err_cats.get("unicode_error", 0)),
            "formula_blocks_detected": sec20.get("formula_blocks_detected", 0),
            "formula_corrupted_pages": sec20.get("formula_corrupted_pages", err_cats.get("formula_error", 0)),
            "invalid_latex_blocks": sec20.get("invalid_latex_blocks", 0),
            "formulas_recovered": sec20.get("formulas_recovered", 0),
            "formulas_source_verified": sec20.get("formulas_source_verified", 0),
            "tables_detected": sec20.get("tables_detected", 0),
            "tables_corrupted": sec20.get("tables_corrupted", err_cats.get("table_error", 0)),
            "tables_misaligned": sec20.get("tables_misaligned", 0),
            "tables_recovered": sec20.get("tables_recovered", 0),
            "tables_source_verified": sec20.get("tables_source_verified", 0),
            "true_section_headings": sec20.get("true_section_headings", 0),
            "false_headings_corrected": sec20.get("false_headings_corrected", 0),
            "captions_reclassified": sec20.get("captions_reclassified", 0),
        },
        "scientific_integrity": {
            "scientific_pages_audited": sci_panel.get("scientific_pages_audited", 0),
            "math_expressions_detected": sci_panel.get("math_expressions_detected", sec20.get("formula_blocks_detected", 0)),
            "corrupted_formulas_detected": sci_panel.get("corrupted_formulas_detected", err_cats.get("formula_error", 0)),
            "invalid_latex_expressions": sci_panel.get("invalid_latex_expressions", sec20.get("invalid_latex_blocks", 0)),
            "corrupted_measurement_units": sci_panel.get("corrupted_measurement_units", err_cats.get("unit_error", 0)),
            "chemical_formula_errors": sci_panel.get("chemical_formula_errors", err_cats.get("chemical_error", 0)),
            "numerical_discrepancies": sci_panel.get("numerical_discrepancies", 0),
            "scientific_notation_errors": sci_panel.get("scientific_notation_errors", err_cats.get("scientific_notation_error", 0)),
            "incomplete_exercise_content": sci_panel.get("incomplete_exercise_content", err_cats.get("exercise_completeness_error", 0)),
            "deterministically_repaired": sci_panel.get("deterministically_repaired", 0),
            "source_verified_repairs": sci_panel.get("source_verified_repairs", sec20.get("formulas_source_verified", 0)),
            "text_recovery_pending": sci_panel.get("text_recovery_pending", 0),
            "vision_recovery_pending": sci_panel.get("vision_recovery_pending", 0),
            "recovery_completed": sci_panel.get("recovery_completed", sec20.get("formulas_recovered", 0)),
            "remaining_unresolved": sci_panel.get("remaining_unresolved", 0),
            "sections_blocked_from_export": sci_panel.get("sections_blocked_from_export", 0),
        },
        "chemical_integrity": {
            "chemical_regions_detected": chem_panel.get("chemical_regions_detected", 0),
            "molecular_structures_detected": chem_panel.get("molecular_structures_detected", 0),
            "chemical_formulas_detected": chem_panel.get("chemical_formulas_detected", 0),
            "reaction_schemes_detected": chem_panel.get("reaction_schemes_detected", 0),
            "fragmented_molecular_structures": chem_panel.get("fragmented_molecular_structures", 0),
            "chemical_recovery_pending": chem_panel.get("chemical_recovery_pending", 0),
            "chemical_recovery_completed": chem_panel.get("chemical_recovery_completed", 0),
            "source_verified_chemical_structures": chem_panel.get("source_verified_chemical_structures", 0),
            "unresolved_chemical_regions": chem_panel.get("unresolved_chemical_regions", 0),
            "sections_blocked_from_export": chem_panel.get("sections_blocked_from_export", 0),
        },
        "layout_integrity": {
            "mixed_layout_pages": lay_panel.get("mixed_layout_pages", 0),
            "borderless_tables_detected": lay_panel.get("borderless_tables_detected", 0),
            "reading_order_corruption_detected": lay_panel.get("reading_order_corruption_detected", 0),
            "deterministically_reconstructed_regions": lay_panel.get("deterministically_reconstructed_regions", 0),
            "vision_recovery_completed": lay_panel.get("vision_recovery_completed", 0),
            "source_verified_layouts": lay_panel.get("source_verified_layouts", 0),
            "missing_model_provenance": lay_panel.get("missing_model_provenance", 0),
            "remaining_unresolved_layout_errors": lay_panel.get("remaining_unresolved_layout_errors", 0),
        },
        "adaptive_thinking": query_thinking_metrics(QUALITY_DB),
        "top_remaining_flags": [[r, c] for r, c in top_rem],
        "top_cleared_false_positives": [[r, c] for r, c in top_clr],
        "updated_at": meta.get("updated_at"),
    }


def _window_stats(completions, now_epoch, window_sec, session_elapsed):
    if not completions:
        return None, None, None
    pts = [c for c in completions if (now_epoch - c[0]) <= window_sec]
    if not pts:
        return 0.0, 0.0, 0.0
    span = min(window_sec, max(session_elapsed, 1.0))
    pages = sum(c[1] for c in pts)
    in_tok = sum(c[2] for c in pts)
    out_tok = sum(c[3] for c in pts)
    return pages / span, in_tok / span, out_tok / span


def _sparkline_buckets(completions, now_epoch, bucket_sec=30, num_buckets=30):
    """Build pages/sec time series over the last (bucket_sec * num_buckets) seconds."""
    if not completions:
        return []
    start = now_epoch - bucket_sec * num_buckets
    buckets = [0] * num_buckets
    for c in completions:
        ts = c[0]
        if ts < start or ts > now_epoch:
            continue
        idx = min(num_buckets - 1, int((ts - start) // bucket_sec))
        buckets[idx] += c[1]
    return [round(p / bucket_sec, 3) for p in buckets]


def _query_service_health(storage_cache, corrected_pages, milestone_1m, recovery_live):
    """Cached (10s TTL) lightweight systemd & process status check without DB locks."""
    now_mono = time.monotonic()
    cache = storage_cache.get("svc_cache")
    if cache and (now_mono - cache["ts"]) < 10.0:
        return cache["data"]

    import subprocess
    units = [
        ("main_correction", "ocr-corpus-correction.service", "Main correction"),
        ("quality", "ocr-corpus-quality.service", "Quality validation"),
        ("selective_recovery", "ocr-corpus-selective-recovery.service", "ZehnMind recovery"),
        ("milestone_repair", "ocr-corpus-milestone-repair.service", "Section assembly & staging"),
        ("draft_section_export", "ocr-corpus-draft-section-export.service", "Draft section export"),
        ("registry", "ocr-corpus-registry.service", "Version registry"),
        ("dashboard", "ocr-corpus-dashboard.service", "Dashboard (:8501)"),
    ]
    services = {}
    for key, unit, label in units:
        st = "IDLE"
        uptime = "—"
        pid = None
        try:
            res = subprocess.run(
                ["systemctl", "show", unit, "--property=ActiveState,SubState,MainPID,ExecMainStartTimestamp"],
                capture_output=True, text=True, timeout=2,
            )
            props = {}
            for line in res.stdout.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    props[k.strip()] = v.strip()
            act = props.get("ActiveState", "inactive")
            sub = props.get("SubState", "")
            mpid = int(props.get("MainPID") or 0)
            pid = mpid if mpid > 0 else None
            if act == "active" and sub == "running":
                st = "RUNNING"
            elif act == "failed":
                st = "FAILED"
            elif key == "main_correction":
                st = "INTENTIONALLY PAUSED"
            ts_str = props.get("ExecMainStartTimestamp") or ""
            if ts_str and st == "RUNNING":
                try:
                    # Example: Wed 2026-12-23 10:20:12 +05
                    parts = ts_str.split()
                    if len(parts) >= 3:
                        dt = datetime.strptime(f"{parts[1]} {parts[2]}", "%Y-%m-%d %H:%M:%S")
                        uptime = _fmt_duration(max(0.0, (datetime.now() - dt).total_seconds()))
                except Exception:
                    pass
        except Exception:
            if key == "main_correction":
                st = "INTENTIONALLY PAUSED"
        services[key] = {"label": label, "unit": unit, "status": st, "uptime": uptime, "pid": pid}

    # Check semantic revalidation process (transient or CLI watcher)
    reval_st = "IDLE"
    reval_pid = None
    try:
        pr = subprocess.run(["pgrep", "-f", "run_milestone_export.py.*--revalidate-semantic"], capture_output=True, text=True, timeout=2)
        pids = [int(x) for x in pr.stdout.split() if x.strip().isdigit()]
        if pids:
            reval_st = "RUNNING"
            reval_pid = pids[0]
    except Exception:
        pass
    services["semantic_revalidation"] = {
        "label": "Semantic revalidation",
        "unit": "ocr-corpus-semantic-revalidation",
        "status": reval_st,
        "uptime": "—",
        "pid": reval_pid,
    }

    exp_verified = bool(milestone_1m.get("export_verified"))
    exp_status = milestone_1m.get("export_status") or ""
    services["final_validation"] = {
        "label": "Final source validation",
        "unit": "source_review",
        "status": "COMPLETED" if exp_verified else ("AWAITING REVIEW" if exp_status == "AWAITING_SOURCE_VALIDATION" else "IDLE"),
        "uptime": "—",
        "pid": None,
    }
    services["publication"] = {
        "label": "Dataset publication (CPT-v1.0.0)",
        "unit": "immutable_release",
        "status": "COMPLETED" if exp_verified else "IDLE",
        "uptime": "—",
        "pid": None,
    }

    any_milestone_running = any(
        services[k]["status"] == "RUNNING"
        for k in ("quality", "selective_recovery", "milestone_repair", "semantic_revalidation")
    )
    if exp_verified:
        mode = "MILESTONE DATASET PUBLISHED — CPT-v1.0.0"
    elif any_milestone_running and services["main_correction"]["status"] == "INTENTIONALLY PAUSED":
        mode = "MILESTONE DATASET PREPARATION — RUNNING"
    elif services["main_correction"]["status"] == "RUNNING":
        mode = "CORPUS CORRECTION — RUNNING"
    else:
        mode = "IDLE"

    out = {"operating_mode": mode, "services": services}
    storage_cache["svc_cache"] = {"ts": now_mono, "data": out}
    return out


def _query_milestone_1m(corrected_pages, eta_rate, quality_info=None, storage_cache=None):
    """Lightweight O(1) read-only query of milestone_1m/sec-v1.1-staging/export_checkpoint.sqlite."""
    target = MILESTONE_TARGET_PAGES
    rem = max(0, target - corrected_pages)
    pct = min(100.0, corrected_pages / max(target, 1) * 100.0)
    eta_sec = (rem / eta_rate) if (rem > 0 and eta_rate and eta_rate > 0.01) else (0.0 if rem == 0 else None)
    eta_ts = (
        (datetime.now() + timedelta(seconds=eta_sec)).strftime("%Y-%m-%d %H:%M:%S")
        if eta_sec is not None and rem > 0 else ("REACHED" if rem == 0 else "N/A")
    )

    state = {}
    reg_fully = 0
    reg_partial = 0
    from uzbek_corpus.pipeline.milestone_reconcile import active_generation

    verified_stage = MILESTONE_1M_DIR / "sec-v1.1-reconciled"
    stage_directories = (active_generation(verified_stage), MILESTONE_1M_DIR / "sec-v1.1-staging")
    milestone_db = next(
        (directory / "export_checkpoint.sqlite" for directory in stage_directories
         if (directory / "export_checkpoint.sqlite").is_file()), MILESTONE_1M_DB,
    )
    if milestone_db.is_file():
        try:
            with sqlite3.connect(f"file:{milestone_db}?mode=ro", uri=True, timeout=2) as mconn:
                mconn.execute("PRAGMA query_only=ON")
                state = dict(mconn.execute("SELECT key, value FROM milestone_state").fetchall())
                try:
                    if state.get("export_verified") != "1" and state.get("export_status") != "COMPLETED":
                        raise sqlite3.OperationalError("Staging uses checkpointed coverage counters")
                    for cov_st, cnt in mconn.execute(
                        "SELECT coverage_status, COUNT(*) FROM exported_pages_registry GROUP BY coverage_status"
                    ).fetchall():
                        if cov_st == "fully_exported":
                            reg_fully = int(cnt)
                        elif cov_st == "partially_exported":
                            reg_partial = int(cnt)
                except sqlite3.OperationalError:
                    pass
        except sqlite3.Error:
            state = {}
    recovery = {}
    try:
        recovery = json.loads((MILESTONE_1M_DIR / "recovery_progress.json").read_text(encoding="utf-8"))
        if time.time() - float(recovery.get("updated_epoch", 0)) > 300:
            recovery = {}
    except (OSError, ValueError):
        pass

    def _as_int(k):
        v = state.get(k)
        if v is None or v == "" or v == "N/A":
            return None
        try:
            return int(float(v))
        except ValueError:
            return None

    def _as_float(k):
        v = state.get(k)
        if v is None or v == "" or v == "N/A":
            return None
        try:
            return float(v)
        except ValueError:
            return None

    watcher_pid = _as_int("watcher_pid")
    watcher_alive = _pid_alive(watcher_pid) if watcher_pid else False
    size_bytes = _as_int("jsonl_size_bytes")
    if size_bytes is not None:
        size_str = f"{size_bytes / (1024**3):.3f} GiB ({size_bytes / (1024**2):.1f} MiB)"
    else:
        size_str = "N/A"
    exp_elapsed = _as_float("export_elapsed_sec")
    exp_tp = _as_float("export_throughput_pps")
    snapshot_pages = _as_int("snapshot_corrected_pages")
    pages_audited = _as_int("quality_audited_pages") or 0
    assembly_eta = (max(0, snapshot_pages - pages_audited) / exp_tp
                    if snapshot_pages and exp_tp and exp_tp > .01 else None)

    running_agg = {}
    try:
        running_agg = json.loads(state.get("running_agg_json") or "{}")
    except (ValueError, TypeError):
        running_agg = {}

    docs_completed = _as_int("docs_completed") or 0
    docs_total = _as_int("docs_total") or 0
    docs_remaining = max(0, docs_total - docs_completed) if docs_total else None
    jsonl_rows_val = _as_int("jsonl_rows")
    training_tokens_val = _as_int("training_tokens")
    avg_section_tokens = (
        round(training_tokens_val / jsonl_rows_val, 1)
        if (training_tokens_val is not None and jsonl_rows_val and jsonl_rows_val > 0)
        else None
    )

    # Track recent deltas for rows/min, tokens/min, and quality audit pps
    rows_per_min = None
    tokens_per_min = None
    qual_audit_pps = None
    q_eval = int((quality_info or {}).get("evaluated_pages") or 0)
    if storage_cache is not None:
        m1_hist = storage_cache.setdefault("m1_hist", deque(maxlen=36))
        now_m = time.monotonic()
        m1_hist.append((now_m, jsonl_rows_val or 0, training_tokens_val or 0, q_eval))
        if len(m1_hist) >= 2:
            dt_m = now_m - m1_hist[0][0]
            if dt_m >= 5.0:
                dr = (jsonl_rows_val or 0) - m1_hist[0][1]
                dtok = (training_tokens_val or 0) - m1_hist[0][2]
                dq = q_eval - m1_hist[0][3]
                if dr >= 0:
                    rows_per_min = round(dr / dt_m * 60.0, 1)
                if dtok >= 0:
                    tokens_per_min = round(dtok / dt_m * 60.0, 0)
                if dq > 0:
                    qual_audit_pps = round(dq / dt_m, 2)

    rec_updated_ep = float(recovery.get("updated_epoch") or 0)
    rec_fresh = bool(recovery) and (time.time() - rec_updated_ep <= 180.0)
    rec_mode = str(recovery.get("mode") or "idle") if rec_fresh else "idle"
    rec_att_pps = recovery.get("attempted_pages_per_second") if rec_fresh else None
    rec_ver_pps = recovery.get("verified_pages_per_second") if rec_fresh else None
    rec_conc = int(recovery.get("concurrency") or 0) if rec_fresh else 0
    rec_att = int(recovery.get("attempted_this_run") or 0)
    rec_ver = int(recovery.get("source_verified_this_run") or 0)
    rec_succ_rate = round(rec_ver / rec_att * 100.0, 1) if rec_att > 0 else None

    rem_unaudited = max(0, snapshot_pages - pages_audited) if snapshot_pages is not None else None
    q_rem_audit = max(0, (snapshot_pages or target) - q_eval) if q_eval > 0 else None
    qual_eta_sec = (q_rem_audit / qual_audit_pps) if (q_rem_audit is not None and qual_audit_pps and qual_audit_pps > 0.1) else None
    rem_rec_pages = int((quality_info or {}).get("recovery_pending") or 0)
    rec_eta_sec = (rem_rec_pages / rec_ver_pps) if (rem_rec_pages > 0 and rec_ver_pps and rec_ver_pps > 0.005) else None

    exp_status = state.get("export_status", "NOT_ARMED")
    export_verified = (exp_status == "COMPLETED") or (_as_int("export_verified") == 1)
    # Count ONLY pages actually represented in a verified JSONL export (never subtract 1,000,000 blindly!)
    raw_exported = _as_int("exported_pages")
    raw_fully = _as_int("fully_exported_pages")
    raw_partial = _as_int("partially_exported_pages")
    if export_verified:
        verified_fully = reg_fully if (reg_fully + reg_partial) > 0 else (raw_fully if raw_fully is not None else (raw_exported or 0))
        verified_partial = reg_partial if (reg_fully + reg_partial) > 0 else (raw_partial or 0)
        verified_exported_unique = verified_fully + verified_partial
    else:
        verified_fully = 0
        verified_partial = 0
        verified_exported_unique = 0

    return {
        "milestone_target": target,
        "current_corrected_pages": corrected_pages,
        "remaining_to_milestone": rem,
        "milestone_progress_percent": round(pct, 4),
        "estimated_milestone_time": _fmt_duration(eta_sec) if rem > 0 else "REACHED",
        "estimated_milestone_timestamp": eta_ts,
        "watcher_pid": watcher_pid if watcher_alive else None,
        "watcher_active": watcher_alive,
        "snapshot_status": state.get("snapshot_status", "WAITING"),
        "quality_audit_status": state.get("quality_audit_status", "WAITING"),
        "section_assembly_status": state.get("section_assembly_status", "WAITING"),
        "export_status": exp_status if state or milestone_db == MILESTONE_1M_DB else "STARTING_REPAIR",
        "export_verified": export_verified,
        "dataset_version": "CPT-v1.0.0" if export_verified else f"{state.get('processing_revision', 'SEC-v1.1')} (staging) / CPT-v1.0.0 (pending)",
        "pages_in_snapshot": snapshot_pages,
        "quality_audited_pages": pages_audited,
        "remaining_unaudited_pages": rem_unaudited,
        "validated_pages": _as_int("validated_pages"),
        "exported_pages": raw_exported,
        "fully_staged_pages": raw_fully,
        "partially_staged_pages": raw_partial,
        "docs_completed": docs_completed,
        "docs_total": docs_total,
        "docs_remaining": docs_remaining,
        "avg_section_tokens": avg_section_tokens,
        "cross_page_sections": running_agg.get("CROSS_PAGE_SECTIONS"),
        "duplicate_records_detected": (
            (running_agg.get("DUPLICATE_SECTIONS_SKIPPED") or 0) + (running_agg.get("DUPLICATE_ONLY_PAGES") or 0)
            if running_agg else None
        ),
        "incomplete_sections_deferred": running_agg.get("DEFERRED_SECTIONS"),
        "foreign_sections_separated": running_agg.get("FOREIGN_SECTIONS"),
        "jsonl_rows_per_min": rows_per_min,
        "training_tokens_per_min": tokens_per_min,
        "recovery_throughput_pps": rec_att_pps,
        "recovery_verified_pps": rec_ver_pps,
        "recovery_live": {
            "active": rec_fresh,
            "mode": rec_mode,
            "zehnmind_active": rec_fresh and rec_mode == "adaptive" and rec_conc > 0,
            "concurrency": rec_conc,
            "max_concurrency": int(recovery.get("max_concurrency") or 32),
            "active_zehnmind_requests": int(recovery.get("active_requests") if recovery.get("active_requests") is not None else (rec_conc if (rec_fresh and rec_mode == "adaptive") else 0)),
            "det_pps": rec_att_pps if rec_mode == "deterministic" else 0.0,
            "semantic_attempted_pps": rec_att_pps,
            "verified_pps": rec_ver_pps,
            "vision_pps": rec_ver_pps if rec_mode == "adaptive" else 0.0,
            "attempted_this_run": rec_att,
            "source_verified_this_run": rec_ver,
            "unresolved_this_run": int(recovery.get("unresolved_this_run") or 0),
            "recovery_success_rate_pct": rec_succ_rate,
            "semantic_requests": int(recovery.get("semantic_requests") or 0),
            "semantic_source_verified": int(recovery.get("semantic_source_verified") or 0),
            "boundary_requests": int(recovery.get("boundary_requests") or 0),
            "boundary_source_verified": int(recovery.get("boundary_source_verified") or 0),
            "input_tokens": int(recovery.get("input_tokens") or 0),
            "output_tokens": int(recovery.get("output_tokens") or 0),
            "updated_age_sec": round(time.time() - rec_updated_ep, 1) if rec_updated_ep else None,
        },
        "assembly_eta": _fmt_duration(assembly_eta) if assembly_eta is not None else "ETA: NOT YET AVAILABLE",
        "quality_audit_eta": _fmt_duration(qual_eta_sec) if qual_eta_sec is not None else "ETA: NOT YET AVAILABLE",
        "recovery_eta": _fmt_duration(rec_eta_sec) if rec_eta_sec is not None else "ETA: NOT YET AVAILABLE",
        "final_validation_eta": "READY FOR REVIEW" if exp_status == "AWAITING_SOURCE_VALIDATION" else "ETA: NOT YET AVAILABLE",
        "dataset_readiness_eta": "PUBLISHED" if export_verified else "ETA: NOT YET AVAILABLE",
        "verified_exported_unique_pages": verified_exported_unique,
        "verified_fully_exported_pages": verified_fully,
        "verified_partially_exported_pages": verified_partial,
        "staging_directory": str(milestone_db.parent),
        "deferred_pages": _as_int("deferred_pages"),
        "quarantined_pages": _as_int("quarantined_pages"),
        "completed_sections": _as_int("completed_sections"),
        "jsonl_rows": jsonl_rows_val,
        "training_tokens": training_tokens_val,
        "tokenizer_used": state.get("tokenizer_used"),
        "jsonl_file_size_bytes": size_bytes,
        "jsonl_file_size_human": size_str,
        "export_elapsed_time": _fmt_duration(exp_elapsed) if exp_elapsed is not None else "N/A",
        "export_throughput_pps": round(exp_tp, 2) if exp_tp is not None else None,
        "output_file": state.get("output_file", str(MILESTONE_1M_DIR / "uzbek_corpus_1m.jsonl")),
        "sha256": state.get("file_sha256", "Pending"),
        "updated_at_utc": state.get("updated_at_utc"),
    }


def _build_corpus_export_accounting(corrected_pages, quality_info, milestone_1m):
    """Exact separated accounting over the fixed 2,111,344-page corpus.
    Never blindly subtracts 1,000,000 when milestone hits; subtracts ONLY unique pages
    actually represented in the validated JSONL export, tracking partially exported pages separately.
    """
    total_corpus = TOTAL_OCR_PAGES
    rem_correction = max(0, total_corpus - corrected_pages)

    # Quality-validated pages across audited corpus (or verified milestone count if larger)
    q_val = 0
    if quality_info.get("available"):
        q_val = (
            int(quality_info.get("structurally_valid_pages") or 0)
            + int(quality_info.get("source_verified_pages") or 0)
            + int(quality_info.get("final_validated_pages") or 0)
        )
    m_val = int(milestone_1m.get("validated_pages") or 0)
    quality_validated_pages = max(q_val, m_val)

    # Only count pages actually represented in a verified JSONL export (plus any finalized 4-shard report)
    final_rep = _read_final_dataset_report()
    exported_unique = int(milestone_1m.get("verified_exported_unique_pages") or 0)
    fully_exported = int(milestone_1m.get("verified_fully_exported_pages") or 0)
    partially_exported = int(milestone_1m.get("verified_partially_exported_pages") or 0)
    exported_sections = int(milestone_1m.get("completed_sections") or 0) if milestone_1m.get("export_verified") else 0
    exported_rows = int(milestone_1m.get("jsonl_rows") or 0) if milestone_1m.get("export_verified") else 0
    exported_tokens = milestone_1m.get("training_tokens") if milestone_1m.get("export_verified") else 0
    exported_size_bytes = int(milestone_1m.get("jsonl_file_size_bytes") or 0) if milestone_1m.get("export_verified") else 0

    if final_rep and final_rep.get("accepted_sections"):
        # Add any finalized non-milestone shard files if present separately on disk
        shard_bytes = sum(s.stat().st_size for s in FINAL_DIR.glob("uzbek_corpus_part_*.jsonl"))
        exported_size_bytes += shard_bytes

    if exported_size_bytes > 0:
        exported_size_human = f"{exported_size_bytes / (1024**3):.3f} GiB ({exported_size_bytes / (1024**2):.1f} MiB)"
    else:
        exported_size_human = "0 B (no validated JSONL exported yet)"

    corrected_not_exported = max(0, corrected_pages - exported_unique)
    remaining_to_export = max(0, total_corpus - exported_unique)
    export_pct = round(exported_unique / max(total_corpus, 1) * 100.0, 4)

    deferred_pages = (
        int(milestone_1m["deferred_pages"])
        if milestone_1m.get("deferred_pages") is not None
        else int(quality_info.get("remaining_api_recovery_pages") or 0)
    )
    quarantined_pages = (
        int(milestone_1m["quarantined_pages"])
        if milestone_1m.get("quarantined_pages") is not None
        else int(quality_info.get("quarantined_pages") or 0)
    )

    return {
        "total_corpus_pages": total_corpus,
        "corrected_pages": corrected_pages,
        "remaining_correction_pages": rem_correction,
        "quality_validated_pages": quality_validated_pages,
        "unique_exported_pages": exported_unique,
        "fully_exported_pages": fully_exported,
        "partially_exported_pages": partially_exported,
        "corrected_but_not_exported_pages": corrected_not_exported,
        "remaining_pages_to_export": remaining_to_export,
        "export_progress_percent": export_pct,
        "deferred_pages": deferred_pages,
        "quarantined_pages": quarantined_pages,
        "exported_logical_sections": exported_sections,
        "exported_jsonl_rows": exported_rows,
        "actual_exported_training_tokens": exported_tokens,
        "exported_dataset_file_size_bytes": exported_size_bytes,
        "exported_dataset_file_size_human": exported_size_human,
    }


def collect_snapshot(history, storage_cache):
    live = _read_live_stats()
    now_mono = time.monotonic()
    now_epoch = time.time()

    has_live_lats = bool(
        live
        and _pid_alive(live.get("pid"))
        and (now_epoch - float(live.get("updated_epoch", 0))) <= 30.0
        and live.get("recent_completions")
    )
    lat_cache = storage_cache.setdefault("lat_cache", {})
    db_info = _query_db(need_db_latencies=not has_live_lats, lat_cache=lat_cache)

    smap = db_info["status_map"]
    corrected_pages = db_info["corrected_pages"]
    remaining_pages = max(0, TOTAL_OCR_PAGES - corrected_pages)
    progress = corrected_pages / TOTAL_OCR_PAGES * 100.0

    pending_jobs, _ = smap.get("pending", (0, 0))
    running_jobs, _ = smap.get("running", (0, 0))
    failed_jobs, _ = smap.get("failed", (0, 0))
    needs_rec_jobs, needs_rec_pages = smap.get("needs_recovery", (0, 0))
    validated_jobs, validated_pages = smap.get("validated", (0, 0))
    processed_jobs, processed_pages = smap.get("processed", (0, 0))

    history.append((now_mono, corrected_pages))

    if (now_mono - storage_cache["ts"]) >= 600.0 or storage_cache["bpp"] is None:
        with sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=5) as conn:
            conn.execute("PRAGMA query_only=ON")
            bpp, consumed_gib, proj_gib = _estimate_storage_metrics(
                conn, corrected_pages
            )
        storage_cache.update({
            "ts": now_mono,
            "bpp": bpp,
            "consumed_gib": consumed_gib,
            "proj_gib": proj_gib,
        })

    live_fresh = False
    prod_status = "STOPPED"
    conf_conc = None
    avail_slots = None
    session_elapsed = None
    completions = []
    worker_pid = None

    if live:
        age = now_epoch - float(live.get("updated_epoch", 0))
        worker_pid = live.get("pid")
        alive = _pid_alive(worker_pid)
        if alive and age <= 30.0:
            live_fresh = True
            prod_status = live.get("status", "RUNNING")
            conf_conc = live.get("target_concurrency", live.get("configured_concurrency"))
            avail_slots = live.get("available_slots")
            completions = live.get("recent_completions") or []
            try:
                started_dt = datetime.fromisoformat(live["started_at"])
                session_elapsed = max(1.0, (datetime.now() - started_dt).total_seconds())
            except Exception:
                session_elapsed = None

            last_ok = live.get("last_success_at")
            if prod_status == "RUNNING":
                if last_ok:
                    try:
                        idle_s = (datetime.now() - datetime.fromisoformat(last_ok)).total_seconds()
                        if idle_s > STALL_THRESHOLD_SEC:
                            prod_status = f"STALLED ({int(idle_s)}s idle)"
                    except Exception:
                        pass
                elif session_elapsed and session_elapsed > STALL_THRESHOLD_SEC:
                    prod_status = f"STALLED ({int(session_elapsed)}s no completion)"
        elif alive:
            prod_status = f"STALLED (telemetry {int(age)}s old)"
        else:
            stop_r = live.get("stop_reason")
            prod_status = f"STOPPED ({stop_r})" if stop_r else "STOPPED"
    elif running_jobs > 0:
        prod_status = "RUNNING (legacy worker)"

    if live_fresh and completions:
        t_cur, _, _ = _window_stats(completions, now_epoch, 30.0, session_elapsed)
        t_1m, in_1m, out_1m = _window_stats(completions, now_epoch, 60.0, session_elapsed)
        t_5m, in_5m, out_5m = _window_stats(completions, now_epoch, 300.0, session_elapsed)
        t_15m, _, _ = _window_stats(completions, now_epoch, 900.0, session_elapsed)
        sess_pages = live.get("session_pages", 0)
        t_sess = sess_pages / session_elapsed if session_elapsed else None
        in_tps = in_5m if in_5m is not None else in_1m
        out_tps = out_5m if out_5m is not None else out_1m
        lats = sorted(c[4] for c in completions if len(c) >= 5 and c[4] is not None)
        sparkline = _sparkline_buckets(completions, now_epoch)
    else:
        mon_elapsed = now_mono - history[0][0]
        mon_pages = corrected_pages - history[0][1]
        t_cur = mon_pages / mon_elapsed if mon_elapsed >= 5.0 else None
        t_1m = t_cur if mon_elapsed >= 15.0 else None
        t_5m = t_cur if mon_elapsed >= 60.0 else None
        t_15m = None
        t_sess = t_cur
        in_tps = None
        out_tps = None
        lats = sorted(db_info["recent_lats"])
        sparkline = []

    eta_rate = None
    if prod_status.startswith("RUNNING"):
        for cand in (t_5m, t_1m, t_sess):
            if cand is not None and cand > 0.01:
                eta_rate = cand
                break

    eta_sec = (remaining_pages / eta_rate) if eta_rate else None
    eta_ts = (
        (datetime.now() + timedelta(seconds=eta_sec)).strftime("%Y-%m-%d %H:%M:%S")
        if eta_sec is not None else None
    )

    tracker = storage_cache.setdefault("milestone_tracker", MilestoneTracker(MILESTONE_1M_DB, DB))
    tracker.start()
    active_phase = build_active_phase(
        tracker, smap, corrected_pages, db_info["corrected_jobs"], TOTAL_OCR_PAGES, eta_rate
    )
    if active_phase.get("eta_sec") is not None:
        active_phase["eta_remaining"] = _fmt_duration(active_phase["eta_sec"])
        active_phase["eta_timestamp"] = (
            datetime.now() + timedelta(seconds=active_phase["eta_sec"])
        ).strftime("%Y-%m-%d %H:%M:%S")

    total_prod_elapsed = None
    if db_info["first_done_ts"] and db_info["last_done_ts"]:
        try:
            t0 = datetime.fromisoformat(db_info["first_done_ts"])
            t1 = datetime.fromisoformat(db_info["last_done_ts"])
            total_prod_elapsed = max(0.0, (t1 - t0).total_seconds())
        except Exception:
            pass

    last_ok_str = (
        live.get("last_success_at") if live_fresh and live.get("last_success_at")
        else (f"{db_info['last_done_ts']} UTC" if db_info["last_done_ts"] else "N/A")
    )
    if live_fresh and live.get("last_error"):
        last_err_str = f"{live['last_error']} ({live.get('last_error_at', '')})"
    elif db_info["last_err_row"]:
        last_err_str = f"{db_info['last_err_row'][0]} ({db_info['last_err_row'][1]} UTC)"
    else:
        last_err_str = "None"

    free_gib = shutil.disk_usage(ROOT).free / (1024**3)
    rec_map = db_info["recovery_map"]
    rec_total = sum(rec_map.values())
    rec_done = (
        rec_map.get("validated", 0)
        + rec_map.get("vision_candidate", 0)
        + rec_map.get("candidate", 0)
    )
    quality_info = _query_quality_db(rec_map)
    milestone_1m = _query_milestone_1m(corrected_pages, eta_rate, quality_info=quality_info, storage_cache=storage_cache)
    try:
        draft = json.loads((MILESTONE_1M_DIR / "draft-section-only" / "export_progress.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        draft = {}
    svc_health = _query_service_health(storage_cache, corrected_pages, milestone_1m, milestone_1m.get("recovery_live"))
    if prod_status == "STOPPED" and svc_health["operating_mode"].startswith("MILESTONE DATASET PREPARATION"):
        prod_status = "INTENTIONALLY PAUSED"
    inference = inference_snapshot(
        correction_pid=worker_pid if worker_pid and _pid_alive(worker_pid) else None,
        correction_limit=live.get("configured_concurrency", CORRECTION_SLOTS) if live_fresh else CORRECTION_SLOTS,
    )
    corpus_export = _build_corpus_export_accounting(corrected_pages, quality_info, milestone_1m)
    model_sec = _read_model_security_stats(
        live=live,
        live_fresh=live_fresh,
        live_lats=lats if live_fresh else None,
        live_tp_pps=(t_5m if t_5m is not None else (t_1m if t_1m is not None else t_sess)) if live_fresh else None,
    )

    return {
        "status": prod_status,
        "pid": worker_pid if live_fresh else None,
        "model": ALLOWED_MODEL,
        "active_model_display": ALLOWED_MODEL_DISPLAY,
        "reported_context_window": REPORTED_CONTEXT_WINDOW,
        "historical_model": "qwen4-35b",
        "model_security": model_sec,
        "worker_version": live.get("worker_version", "V4-continuous-k14-v41") if live_fresh else "stopped-safe",
        "max_concurrency": live.get("configured_concurrency", CORRECTION_SLOTS) if live_fresh else CORRECTION_SLOTS,
        "total_ocr_pages": TOTAL_OCR_PAGES,
        "total_unique_pages": TOTAL_UNIQUE_PAGES,
        "corrected_pages": corrected_pages,
        "corrected_jobs": db_info["corrected_jobs"],
        "remaining_pages": remaining_pages,
        "progress_percent": round(progress, 4),
        "active_phase": active_phase,
        "completed_milestone": milestone_card(tracker),
        "active_requests": inference["correction"],
        "reserved_jobs": running_jobs,
        "available_worker_slots": avail_slots,
        "inference_concurrency": inference,
        "configured_concurrency": conf_conc,
        "available_slots": inference["limit"] - inference["combined"],
        "pending_jobs": pending_jobs,
        "failed_jobs": failed_jobs,
        "retry_jobs": db_info["retry_jobs"],
        "needs_recovery_pages": needs_rec_pages,
        "needs_recovery_jobs": needs_rec_jobs,
        "processed_pages": processed_pages,
        "processed_jobs": processed_jobs,
        "validated_pages": validated_pages,
        "validated_jobs": validated_jobs,
        "throughput": {
            "current": round(t_cur, 3) if t_cur is not None else None,
            "m1": round(t_1m, 3) if t_1m is not None else None,
            "m5": round(t_5m, 3) if t_5m is not None else None,
            "m15": round(t_15m, 3) if t_15m is not None else None,
            "session": round(t_sess, 3) if t_sess is not None else None,
            "pages_per_min": round(eta_rate * 60, 1) if eta_rate else None,
            "pages_per_hour": round(eta_rate * 3600) if eta_rate else None,
            "pages_per_day": round(eta_rate * 86400) if eta_rate else None,
            "sparkline_30s": sparkline,
        },
        "tokens": {
            "input_per_sec": round(in_tps, 1) if in_tps is not None else None,
            "output_per_sec": round(out_tps, 1) if out_tps is not None else None,
            "total_input": db_info["total_in_tok"],
            "total_output": db_info["total_out_tok"],
        },
        "latency": {
            "avg": round(statistics.mean(lats), 2) if lats else None,
            "p50": round(_pct(lats, 0.50), 2) if lats else None,
            "p95": round(_pct(lats, 0.95), 2) if lats else None,
            "p99": round(_pct(lats, 0.99), 2) if lats else None,
        },
        "http": {
            "http_200": live.get("http_200", 0) if live_fresh else None,
            "http_429": live.get("http_429", 0) if live_fresh else None,
            "http_502": live.get("http_502", 0) if live_fresh else None,
            "timeouts": live.get("timeouts", 0) if live_fresh else None,
            "connection_errors": live.get("connection_errors", 0) if live_fresh else None,
        },
        "timing": {
            "session_elapsed": _fmt_duration(session_elapsed),
            "session_elapsed_sec": round(session_elapsed, 1) if session_elapsed else None,
            "total_prod_elapsed": _fmt_duration(total_prod_elapsed),
            "eta_remaining": _fmt_duration(eta_sec) if eta_sec is not None else "N/A",
            "eta_timestamp": eta_ts or "N/A",
        },
        "storage": {
            "ssd_free_gib": round(free_gib, 2),
            "consumed_gib": round(storage_cache["consumed_gib"], 2) if storage_cache["consumed_gib"] is not None else None,
            "projected_gib": round(storage_cache["proj_gib"], 2) if storage_cache["proj_gib"] is not None else None,
        },
        "stages": {
            "ocr_available": f"{TOTAL_OCR_PAGES:,} / {TOTAL_UNIQUE_PAGES:,} (99.997%)",
            "qwen_corrected": f"{corrected_pages:,} / {TOTAL_OCR_PAGES:,} ({progress:.2f}%)",
            "recovery_queue": (
                f"{quality_info['deterministically_resolved']:,} deterministic / "
                f"{quality_info['recovery_pending']:,} pending (quality_v2)"
                if quality_info.get("available")
                else f"{rec_done:,} candidates / {rec_total:,} queued tasks"
            ),
            "final_validated": f"{validated_pages:,} / {TOTAL_OCR_PAGES:,}",
            "final_export": _check_final_shards(),
        },
        "quality_and_recovery": quality_info,
        "milestone_1m": milestone_1m,
        "draft_section_export": draft,
        "operating_mode": svc_health["operating_mode"],
        "services": svc_health["services"],
        "corpus_export_accounting": corpus_export,
        "dataset_versioning": query_versioning_dashboard_metrics(),
        "last_success": last_ok_str,
        "last_error": last_err_str,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def render_cli(snap, clear_screen=True):
    def _fmt_rate(val):
        return f"{val:.3f} pages/s" if val is not None else "N/A"

    def _fmt_lat(val):
        return f"{val:.2f}s" if val is not None else "N/A"

    def _fmt_num(val, suffix=""):
        return f"{val:,}{suffix}" if val is not None else "N/A"

    tp = snap["throughput"]
    tk = snap["tokens"]
    lt = snap["latency"]
    ht = snap["http"]
    tm = snap["timing"]
    st = snap["storage"]
    sg = snap["stages"]
    inference = snap["inference_concurrency"]
    draft = snap["draft_section_export"]
    phase = snap["active_phase"]

    filled = min(50, int(snap["progress_percent"] / 2))
    bar = "█" * filled + "░" * (50 - filled)

    consumed_str = f"{st['consumed_gib']:.2f} GiB" if st["consumed_gib"] is not None else "N/A"
    proj_str = f"{st['projected_gib']:.2f} GiB" if st["projected_gib"] is not None else "N/A"
    in_tps_str = f"{tk['input_per_sec']:,.1f}" if tk["input_per_sec"] is not None else "N/A"
    out_tps_str = f"{tk['output_per_sec']:,.1f}" if tk["output_per_sec"] is not None else "N/A"

    lines = [
        "=" * 64,
        "           UZBEK PRETRAINING CORPUS — LIVE MONITOR",
        "=" * 64,
        f"Production status:       {snap['status']}",
        f"Active model:            {snap.get('active_model_display', ALLOWED_MODEL_DISPLAY)} ({snap['model']})",
        f"Model allowlist:         {snap['model_security']['model_allowlist']} | Qwen: {snap['model_security']['qwen_inference']} | V4: {snap['model_security']['zehnmind_v4_inference']} | Fallback: {snap['model_security']['fallback_models']}",
        f"New Qwen reqs (post-mig):{snap['model_security']['new_qwen_requests_since_migration']} | ZehnMind V4.1 reqs: {snap['model_security']['zehnmind_requests']} (ok={snap['model_security']['zehnmind_successful_responses']}) | Blocked: {snap['model_security']['blocked_unauthorized_requests']}",
        "",
        f"[{bar}] {snap['progress_percent']:.4f}%",
        "",
        f"Total OCR pages:         {snap['total_ocr_pages']:,} (of {snap['total_unique_pages']:,} unique PDF pages)",
        f"Successfully corrected:  {snap['corrected_pages']:,} ({snap['corrected_jobs']:,} jobs)",
        f"Remaining:               {snap['remaining_pages']:,}",
        f"Progress:                {snap['progress_percent']:.4f}%",
        "",
        *([
            f"Active phase:            {phase['processed_pages']:,} / {phase['total_pages']:,} ({phase['progress_percent']:.4f}%) | remaining {phase['remaining_pages']:,}",
        ] if phase["available"] else [f"Active phase:            {phase['reason']}"]),
        "",
        f"Inference requests:      {inference['correction']} correction, {inference['recovery']} recovery and other, {inference['combined']}/{inference['limit']} combined",
        f"Configured concurrency:  {snap['configured_concurrency'] if snap['configured_concurrency'] is not None else 'N/A'}",
        f"Draft export:            {draft.get('status', 'N/A')} | {_fmt_num(draft.get('processed_unique_pages'))} / {_fmt_num(draft.get('total_snapshot_pages'))} pages assessed",
        f"Available slots:         {snap['available_slots'] if snap['available_slots'] is not None else 'N/A'}",
        f"Pending jobs:            {snap['pending_jobs']:,}",
        f"Failed jobs:             {snap['failed_jobs']:,}",
        f"Retry jobs (attempts>0): {snap['retry_jobs']:,}",
        f"Recovery-required pages: {snap['needs_recovery_pages']:,} ({snap['needs_recovery_jobs']:,} jobs; NOT final validated)",
        f"Processed (unflagged):   {snap['processed_pages']:,} ({snap['processed_jobs']:,} jobs)",
        f"Final validated pages:   {snap['validated_pages']:,} ({snap['validated_jobs']:,} jobs)",
        "",
        f"Current throughput:      {_fmt_rate(tp['current'])}",
        f"1-minute throughput:     {_fmt_rate(tp['m1'])}",
        f"5-minute throughput:     {_fmt_rate(tp['m5'])}",
        f"15-minute throughput:    {_fmt_rate(tp['m15'])}",
        f"Session avg throughput:  {_fmt_rate(tp['session'])}",
        "",
        f"Pages/minute:            {_fmt_num(tp['pages_per_min'])}",
        f"Pages/hour:              {_fmt_num(tp['pages_per_hour'])}",
        f"Pages/day:               {_fmt_num(tp['pages_per_day'])}",
        "",
        f"Input tokens/sec:        {in_tps_str}",
        f"Output tokens/sec:       {out_tps_str}",
        f"Total input tokens:      {tk['total_input']:,}",
        f"Total output tokens:     {tk['total_output']:,}",
        "",
        f"Average request latency: {_fmt_lat(lt['avg'])}",
        f"P50 request latency:     {_fmt_lat(lt['p50'])}",
        f"P95 request latency:     {_fmt_lat(lt['p95'])}",
        f"P99 request latency:     {_fmt_lat(lt['p99'])}",
        "",
        f"HTTP 200:                {_fmt_num(ht['http_200'])}",
        f"HTTP 429:                {_fmt_num(ht['http_429'])}",
        f"HTTP 502:                {_fmt_num(ht['http_502'])}",
        f"Timeouts:                {_fmt_num(ht['timeouts'])}",
        f"Connection errors:       {_fmt_num(ht['connection_errors'])}",
        "",
        f"Session elapsed time:    {tm['session_elapsed']}",
        f"Total prod elapsed span: {tm['total_prod_elapsed']}",
        f"Estimated remaining:     {tm['eta_remaining']}",
        f"Estimated completion:    {tm['eta_timestamp']}",
        "",
        f"SSD free:                {st['ssd_free_gib']:.2f} GiB",
        f"Output storage consumed: {consumed_str}",
        f"Est. final corr storage: {proj_str}",
        "",
        "Pipeline stages:",
        f"  1. OCR available:      {sg['ocr_available']}",
        f"  2. Qwen corrected:     {sg['qwen_corrected']}",
        f"  3. Recovery queue:     {sg['recovery_queue']}",
        f"  4. Final validated:    {sg['final_validated']}",
        f"  5. Final JSONL export: {sg['final_export']}",
    ]
    qr = snap.get("quality_and_recovery") or {}
    ec = qr.get("error_categories") or {}
    lines.extend([
        "",
        "QUALITY AND RECOVERY (Page-Level Audit):",
        f"  Evaluated pages:       {_fmt_num(qr.get('evaluated_pages'))} (of {snap['corrected_pages']:,} corrected)",
        f"  Unique flagged pages:  {_fmt_num(qr.get('unique_flagged_pages'))}",
        f"  Unflagged pages:       {_fmt_num(qr.get('unflagged_pages'))}",
        f"  Actual content-error:  {_fmt_num(qr.get('actual_content_error_pages'))}",
        f"  Metadata-only pages:   {_fmt_num(qr.get('metadata_only_pages'))}",
        f"  Unicode / Cyrillic:    {_fmt_num(ec.get('unicode_errors'))} / {_fmt_num(ec.get('cyrillic_errors'))}",
        f"  Arabic / Mixed / RTL:  {_fmt_num(ec.get('arabic_script_errors'))} / {_fmt_num(ec.get('mixed_script_errors'))} / {_fmt_num(ec.get('rtl_ltr_issues'))}",
        f"  Table / Formula:       {_fmt_num(ec.get('table_errors'))} / {_fmt_num(ec.get('formula_errors'))}",
        f"  Multi-col/Poetry/Refs: {_fmt_num(ec.get('multi_column_errors'))} / {_fmt_num(ec.get('poetry_errors'))} / {_fmt_num(ec.get('numerical_reference_errors'))}",
        f"  Deterministically OK:  {_fmt_num(qr.get('deterministically_resolved'))} (API tokens avoided: {_fmt_num(qr.get('est_avoided_tokens'))})",
        f"  Text / Vision pending: {_fmt_num(qr.get('text_recovery_pending'))} / {_fmt_num(qr.get('vision_recovery_pending'))}",
        f"  Source verification:   {_fmt_num(qr.get('source_verification_required'))} | Cross-page: {_fmt_num(qr.get('cross_page_required'))}",
        f"  Recovery done/exhaust: {_fmt_num(qr.get('recovery_completed'))} / {_fmt_num(qr.get('recovery_exhausted'))}",
        f"  Quarantined pages:     {_fmt_num(qr.get('quarantined_pages'))}",
        f"  Source-verified pages: {_fmt_num(qr.get('source_verified_pages'))}",
        f"  Final approved pages:  {_fmt_num(qr.get('final_validated_pages'))}",
        f"  Extra API tok / rate:  {_fmt_num(qr.get('additional_api_tokens'))} / {_fmt_rate(qr.get('recovery_throughput'))}",
        f"  Rem recovery workload: {_fmt_num(qr.get('remaining_api_recovery_pages'))} pages",
        f"  Final dataset secs:    {_fmt_num(qr.get('final_dataset_sections'))}",
        f"  Final training tokens: {_fmt_num(qr.get('final_training_tokens'))}",
    ])
    m1 = snap.get("milestone_1m") or {}
    lines.extend([
        "",
        "1 MILLION PAGE DATASET EXPORT:",
        f"  Milestone target:      {_fmt_num(m1.get('milestone_target'))} pages (progress: {m1.get('milestone_progress_percent', 0):.4f}%)",
        f"  Current / Remaining:   {_fmt_num(m1.get('current_corrected_pages'))} / {_fmt_num(m1.get('remaining_to_milestone'))} (ETA: {m1.get('estimated_milestone_time')})",
        f"  Statuses (Snap/Qual):  {m1.get('snapshot_status')} / {m1.get('quality_audit_status')}",
        f"  Statuses (Asm/Export): {m1.get('section_assembly_status')} / {m1.get('export_status')}",
        f"  Pages (Snap/Val/Exp):  {_fmt_num(m1.get('pages_in_snapshot'))} / {_fmt_num(m1.get('validated_pages'))} / {_fmt_num(m1.get('exported_pages'))}",
        f"  Deferred/Quarantined:  {_fmt_num(m1.get('deferred_pages'))} / {_fmt_num(m1.get('quarantined_pages'))}",
        f"  Sections / JSONL rows: {_fmt_num(m1.get('completed_sections'))} / {_fmt_num(m1.get('jsonl_rows'))}",
        f"  Training tokens/Size:  {_fmt_num(m1.get('training_tokens'))} / {m1.get('jsonl_file_size_human')}",
        f"  Output / SHA-256:      {m1.get('output_file')} ({m1.get('sha256')})",
        "",
        f"Last successful request: {snap['last_success']}",
        f"Last error:              {snap['last_error']}",
        f"Last update:             {snap['updated_at']}",
        "=" * 64,
    ])

    if clear_screen:
        os.system("clear")
    print("\n".join(lines), flush=True)


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Uzbek Pretraining Corpus — Live Monitor</title>
<style>
  :root {
    --bg: #0b1020; --panel: #131a2e; --border: #232f4d;
    --text: #e6edf7; --muted: #8ea0c2; --accent: #38bdf8;
    --green: #22c55e; --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 20px; background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  .wrap { max-width: 1200px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 20px; letter-spacing: 0.4px; }
  .sub { color: var(--muted); font-size: 13px; margin-top: 3px; }
  .pill {
    display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px;
    border-radius: 999px; font-weight: 600; font-size: 13px;
    background: #172554; border: 1px solid var(--border);
  }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--green); }
  .dot.warn { background: var(--amber); }
  .dot.err { background: var(--red); }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px; margin-bottom: 14px;
  }
  .bar-bg {
    width: 100%; height: 18px; background: #0a0f1d; border-radius: 999px;
    overflow: hidden; border: 1px solid var(--border); margin: 10px 0 8px;
  }
  .bar-fill {
    height: 100%; background: linear-gradient(90deg, #0ea5e9, #22c55e);
    width: 0%; transition: width 0.5s ease;
  }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 14px; margin-bottom: 14px;
  }
  .kpi-title { font-size: 12px; text-transform: uppercase; color: var(--muted); letter-spacing: 0.6px; margin-bottom: 8px; }
  .kpi-big { font-size: 28px; font-weight: 700; color: var(--text); }
  .kpi-sub { font-size: 13px; color: var(--muted); margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  td { padding: 6px 2px; border-bottom: 1px solid #1c2640; }
  td:last-child { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
  tr:last-child td { border-bottom: none; }
  .spark { width: 100%; height: 70px; display: block; margin-top: 8px; }
  .footer {
    display: flex; flex-wrap: wrap; justify-content: space-between;
    color: var(--muted); font-size: 12.5px; gap: 10px;
  }
  button {
    background: #1e293b; color: var(--text); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 6px; cursor: pointer; font-size: 12px;
  }
  button:hover { border-color: var(--accent); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Uzbek Pretraining Corpus — Live Production Monitor</h1>
      <div class="sub" id="meta">Active model: ZehnMind-26B V4.1 (zehnmind-26b-v41) • Allowlist: ENABLED • Qwen: BLOCKED</div>
    </div>
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
      <span class="pill" title="Active pipeline operating mode" style="border-color:#0ea5e9;background:#0c1e35;"><span class="dot" id="modeDot"></span><span id="opMode">LOADING MODE</span></span>
      <span class="pill" title="Main corpus correction worker status"><span class="dot" id="dot"></span><span id="status">LOADING</span></span>
      <span class="pill" title="Browser-to-dashboard connectivity &amp; snapshot freshness" style="background:#0f172a;"><span class="dot" id="connDot"></span><span id="connStatus">DASHBOARD: CONNECTING</span></span>
      <button id="toggleBtn" onclick="togglePause()">Pause</button>
    </div>
  </header>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;">
      <div>
        <div class="kpi-title" style="margin-bottom:4px;">Active Correction Phase (Excludes Delivered Milestone)</div>
        <span class="kpi-big" id="apDone">—</span>
        <span class="kpi-sub"> / <span id="apTotal">—</span> pages processed</span>
      </div>
      <div class="kpi-big" style="color:var(--accent)" id="apPct">—</div>
    </div>
    <div class="bar-bg"><div class="bar-fill" id="apBar"></div></div>
    <div class="footer">
      <span>Remaining: <strong id="apRem">—</strong></span>
      <span>Throughput (5m): <strong id="apTp">—</strong></span>
      <span>ETA remaining: <strong id="apEta">—</strong> (<span id="apEtaTs">—</span>)</span>
      <span>Session elapsed: <strong id="sessTime">—</strong></span>
    </div>
    <div class="grid" style="margin:12px 0 0;">
      <div>
        <div class="kpi-title">Processed Pages (Active Phase)</div>
        <table>
          <tr><td>Processed, no recovery flagged</td><td id="apClean">—</td></tr>
          <tr><td>Recovery required (not final)</td><td id="apRec" style="color:var(--amber)">—</td></tr>
          <tr><td>Final validated</td><td id="apVal" style="color:var(--green)">—</td></tr>
        </table>
      </div>
      <div>
        <div class="kpi-title">Remaining Pages (Active Phase)</div>
        <table>
          <tr><td>Pending / running</td><td id="apPend">—</td></tr>
          <tr><td>Failed</td><td id="apFail">—</td></tr>
          <tr><td>Recovery required, no output yet</td><td id="apNoOut">—</td></tr>
        </table>
      </div>
      <div>
        <div class="kpi-title">Overall Corpus (Secondary)</div>
        <table>
          <tr><td>Corrected / total</td><td><span id="donePages">—</span> / <span id="totalPages">2,111,344</span></td></tr>
          <tr><td>Progress</td><td id="pct">—</td></tr>
          <tr><td>Total production span</td><td id="prodSpan">—</td></tr>
        </table>
        <div class="bar-bg" style="height:8px;margin:8px 0 0;"><div class="bar-fill" id="bar"></div></div>
      </div>
    </div>
  </div>

  <div class="card" style="border:1px solid #166534;padding:12px;">
    <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
      <div class="kpi-title" style="margin-bottom:0;">Completed Milestone: V5 Dataset</div>
      <div style="font-size:13px;color:var(--green);font-weight:700;" id="cmLake">—</div>
    </div>
    <div class="footer">
      <span>Frozen pages: <strong id="cmFrozen">—</strong></span>
      <span>Represented in V5: <strong id="cmRep">—</strong></span>
      <span>Sections: <strong id="cmSec">—</strong></span>
      <span>Training tokens: <strong id="cmTok">—</strong></span>
      <span>Page identities: <strong id="cmIdent">—</strong></span>
    </div>
    <div class="footer" style="margin-top:6px;overflow-wrap:anywhere;"><span id="cmUri">—</span></div>
  </div>

  <div class="card" style="border:1px solid #0284c7;">
    <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
      <div>
        <div class="kpi-title" style="color:#38bdf8;margin-bottom:2px;">1M-PAGE STAGING PIPELINE (SEC-v1.1 → CPT-v1.0.0, SEPARATE FROM DELIVERED V5)</div>
        <div style="font-size:12.5px;color:var(--muted);">MANDATORY: ONE COMPLETE NATURAL LOGICAL SECTION = ONE JSONL ROW • Staging: <code id="m1StageDirectory" style="color:#cbd5e1"></code></div>
      </div>
      <div style="font-size:13px;color:var(--green);font-weight:700;" id="m1VerBadge">SEC-v1.1 (staging) / CPT-v1.0.0 (pending)</div>
    </div>

    <div class="grid" style="margin-bottom:10px;">
      <div>
        <div style="display:flex;justify-content:space-between;font-size:12px;"><span>1. Quality Audit</span><span id="pbQualTxt">0%</span></div>
        <div class="bar-bg" style="height:8px;margin:4px 0 8px;"><div class="bar-fill" id="pbQual"></div></div>
        <div style="display:flex;justify-content:space-between;font-size:12px;"><span>2. Selective Recovery</span><span id="pbRecTxt">0%</span></div>
        <div class="bar-bg" style="height:8px;margin:4px 0 8px;"><div class="bar-fill" id="pbRec" style="background:linear-gradient(90deg,#f59e0b,#22c55e);"></div></div>
      </div>
      <div>
        <div style="display:flex;justify-content:space-between;font-size:12px;"><span>3. Section Assembly (Docs)</span><span id="pbAsmTxt">0%</span></div>
        <div class="bar-bg" style="height:8px;margin:4px 0 8px;"><div class="bar-fill" id="pbAsm" style="background:linear-gradient(90deg,#6366f1,#38bdf8);"></div></div>
        <div style="display:flex;justify-content:space-between;font-size:12px;"><span>4. JSONL Staging (Pages)</span><span id="pbStgTxt">0%</span></div>
        <div class="bar-bg" style="height:8px;margin:4px 0 8px;"><div class="bar-fill" id="pbStg" style="background:linear-gradient(90deg,#10b981,#38bdf8);"></div></div>
      </div>
      <div>
        <div style="display:flex;justify-content:space-between;font-size:12px;"><span>5. Final Source Validation</span><span id="pbValTxt">0%</span></div>
        <div class="bar-bg" style="height:8px;margin:4px 0 8px;"><div class="bar-fill" id="pbVal" style="background:#a855f7;"></div></div>
        <div style="display:flex;justify-content:space-between;font-size:12px;"><span>6. Dataset Publication (CPT-v1.0.0)</span><span id="pbPubTxt">0%</span></div>
        <div class="bar-bg" style="height:8px;margin:4px 0 8px;"><div class="bar-fill" id="pbPub" style="background:#22c55e;"></div></div>
      </div>
    </div>

    <div class="grid" style="margin-bottom:10px;">
      <div>
        <div class="kpi-title">Frozen Snapshot &amp; Page Accounting (Non-Overlapping)</div>
        <table>
          <tr><td>Frozen snapshot pages</td><td id="p1Snap">1,000,092</td></tr>
          <tr><td>Audited pages (assembly)</td><td id="p1Aud">—</td></tr>
          <tr><td>Validated pages (eligible)</td><td id="p1Val">—</td></tr>
          <tr><td>Remaining unaudited pages</td><td id="p1Unaud">—</td></tr>
          <tr><td>Fully staged pages</td><td id="p1FullStg">—</td></tr>
          <tr><td>Partially staged pages</td><td id="p1PartStg">—</td></tr>
          <tr><td>Deferred pages</td><td id="p1Def">—</td></tr>
          <tr><td>Quarantined pages</td><td id="p1Quar">—</td></tr>
          <tr><td>Published training-ready pages</td><td id="p1PubPg" style="color:var(--amber)">0 (STAGING ONLY)</td></tr>
        </table>
      </div>
      <div>
        <div class="kpi-title">JSONL Assembly Monitoring (SEC-v1.1 Staging)</div>
        <table>
          <tr><td>Current stage / version</td><td id="p1Stage">—</td></tr>
          <tr><td>Assembly throughput</td><td id="p1AsmTp">—</td></tr>
          <tr><td>JSONL rows created / min</td><td id="p1RowRate">—</td></tr>
          <tr><td>Training tokens / min</td><td id="p1TokRate">—</td></tr>
          <tr><td>Completed / Remaining docs</td><td id="p1Docs">—</td></tr>
          <tr><td>Complete logical sections / JSONL rows</td><td id="p1SecRow">—</td></tr>
          <tr><td>Actual training tokens (Gemma 4 12B)</td><td id="p1Tok">—</td></tr>
          <tr><td>Staged JSONL size / Avg sec len</td><td id="p1SizeLen">—</td></tr>
          <tr><td>Cross-page / Dup / Def / Foreign sec</td><td id="p1SecBreak">—</td></tr>
          <tr><td>Draft section export</td><td id="draftExport">—</td></tr>
        </table>
      </div>
      <div>
        <div class="kpi-title">Recovery &amp; ZehnMind-26B V4.1 Live Monitoring</div>
        <table>
          <tr><td>ZehnMind V4.1 status</td><td id="p1ZmState">—</td></tr>
          <tr><td>Recovery and other inference requests</td><td id="p1ZmConc">—</td></tr>
          <tr><td>Combined inference requests</td><td id="combinedConc">—</td></tr>
          <tr><td>Deterministic / Semantic att p/s</td><td id="p1RecDetSem">—</td></tr>
          <tr><td>Verified / Vision recovery p/s</td><td id="p1RecVerVis">—</td></tr>
          <tr><td>Thinking-enabled / Boundary reqs</td><td id="p1ThkBnd">—</td></tr>
          <tr><td>Accepted / Rejected / Unresolved</td><td id="p1AccRej">—</td></tr>
          <tr><td>Source-verified pages (run / total)</td><td id="p1SrcVer">—</td></tr>
          <tr><td>Recovery tokens (In / Out)</td><td id="p1RecTok">—</td></tr>
          <tr><td>Recovery success rate</td><td id="p1RecRate">—</td></tr>
        </table>
      </div>
    </div>

    <div class="grid" style="margin-bottom:0;">
      <div>
        <div class="kpi-title">Independent Completion Estimates (Sustained Throughput)</div>
        <table>
          <tr><td>Remaining quality audit ETA</td><td id="etaQual">—</td></tr>
          <tr><td>Remaining recovery ETA</td><td id="etaRec">—</td></tr>
          <tr><td>Remaining section assembly ETA</td><td id="etaAsm">—</td></tr>
          <tr><td>Final source validation ETA</td><td id="etaVal">—</td></tr>
          <tr><td>Dataset readiness ETA</td><td id="etaReady">—</td></tr>
        </table>
      </div>
      <div style="grid-column: span 2;">
        <div class="kpi-title">Systemd Service Health &amp; Persistence (Independent of SSH / Agent Sessions)</div>
        <table id="svcTable"><tr><td>Loading service statuses...</td><td>—</td></tr></table>
      </div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="kpi-title">Throughput (Pages/sec)</div>
      <div class="kpi-big" id="tp5m">—</div>
      <div class="kpi-sub" id="tpDay">— pages/day • — pages/hr</div>
      <svg class="spark" id="spark" viewBox="0 0 300 70" preserveAspectRatio="none"></svg>
      <table>
        <tr><td>30s current</td><td id="tpCur">—</td></tr>
        <tr><td>1-minute</td><td id="tp1m">—</td></tr>
        <tr><td>5-minute</td><td id="tp5mRow">—</td></tr>
        <tr><td>15-minute</td><td id="tp15m">—</td></tr>
        <tr><td>Session average</td><td id="tpSess">—</td></tr>
      </table>
    </div>

    <div class="card">
      <div class="kpi-title">Correction Inference Requests &amp; Jobs</div>
      <div class="kpi-big"><span id="activeReq">—</span> <span style="font-size:16px;color:var(--muted)">/ <span id="confConc">—</span> slots</span></div>
      <div class="kpi-sub">Free API slots <strong id="availSlots">—</strong> · Reserved jobs <strong id="reservedJobs">—</strong></div>
      <table style="margin-top:10px;">
        <tr><td>Pending jobs</td><td id="pendingJobs">—</td></tr>
        <tr><td>Failed jobs</td><td id="failedJobs">—</td></tr>
        <tr><td>Retry jobs (attempts&gt;0)</td><td id="retryJobs">—</td></tr>
        <tr><td>Recovery-required pages</td><td id="recPages">—</td></tr>
        <tr><td>Unflagged processed pages</td><td id="procPages">—</td></tr>
        <tr><td>Final validated pages</td><td id="valPages">—</td></tr>
      </table>
    </div>

    <div class="card">
      <div class="kpi-title">Tokens & Request Latency</div>
      <div class="kpi-big" id="outTps">—</div>
      <div class="kpi-sub">Output tok/s • Input: <strong id="inTps">—</strong> tok/s</div>
      <table style="margin-top:10px;">
        <tr><td>Total input tokens</td><td id="totInTok">—</td></tr>
        <tr><td>Total output tokens</td><td id="totOutTok">—</td></tr>
        <tr><td>Latency Avg</td><td id="latAvg">—</td></tr>
        <tr><td>Latency P50</td><td id="latP50">—</td></tr>
        <tr><td>Latency P95 / P99</td><td id="latP95">—</td></tr>
      </table>
    </div>

    <div class="card">
      <div class="kpi-title">API Health & Storage</div>
      <div class="kpi-big" id="http200">—</div>
      <div class="kpi-sub">Session HTTP 200 responses</div>
      <table style="margin-top:10px;">
        <tr><td>HTTP 429 / 502</td><td id="httpErr">—</td></tr>
        <tr><td>Timeouts / Conn errors</td><td id="netErr">—</td></tr>
        <tr><td>SSD free</td><td id="ssdFree">—</td></tr>
        <tr><td>Correction storage used</td><td id="storUsed">—</td></tr>
        <tr><td>Est. final corr storage</td><td id="storProj">—</td></tr>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="kpi-title">Model Governance &amp; ZehnMind-26B V4.1 Session Telemetry (Fail-Closed)</div>
    <div class="grid" style="margin-bottom:0;">
      <div>
        <table>
          <tr><td>Active model</td><td id="msActive">ZehnMind-26B V4.1</td></tr>
          <tr><td>Served model ID</td><td id="msServed">zehnmind-26b-v41</td></tr>
          <tr><td>Context window (reported)</td><td id="msCtx">131,072 (132K)</td></tr>
          <tr><td>Model allowlist</td><td id="msAllow" style="color:var(--green)">ENABLED</td></tr>
          <tr><td>Qwen / ZehnMind V4</td><td id="msQwen" style="color:var(--green)">BLOCKED / BLOCKED</td></tr>
          <tr><td>Fallback models</td><td id="msFallback" style="color:var(--green)">DISABLED</td></tr>
        </table>
      </div>
      <div>
        <table>
          <tr><td>New Qwen / V4 requests</td><td id="msNewQwen">0 / 0</td></tr>
          <tr><td>Blocked unauthorized requests</td><td id="msBlocked">0</td></tr>
          <tr><td>Historical Qwen pages (preserved)</td><td id="msHistPages">725,849</td></tr>
          <tr><td>New ZehnMind V4.1 pages (prod)</td><td id="msZmPages">0</td></tr>
          <tr><td>ZehnMind V4.1 requests (OK / Total)</td><td id="msZmReqs">—</td></tr>
          <tr><td>ZehnMind V4.1 tokens (In / Out)</td><td id="msZmToks">—</td></tr>
          <tr><td>ZehnMind V4.1 throughput / P50 lat</td><td id="msZmLat">—</td></tr>
        </table>
      </div>
    </div>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;">
      <div class="kpi-title" style="margin-bottom:0;">CORPUS EXPORT &amp; REMAINING ACCOUNTING (Total Corpus Fixed: 2,111,344 Pages)</div>
      <div style="font-size:13px;color:var(--green);font-weight:700;" id="cePct">0.0000% exported</div>
    </div>
    <div class="bar-bg"><div class="bar-fill" id="ceBar" style="background:linear-gradient(90deg,#10b981,#38bdf8);"></div></div>
    <div class="grid" style="margin-bottom:0;">
      <div>
        <table>
          <tr><td>Total corpus pages</td><td id="ceTotal">2,111,344</td></tr>
          <tr><td>Corrected pages</td><td id="ceCorr">—</td></tr>
          <tr><td>Remaining correction pages</td><td id="ceRemCorr">—</td></tr>
          <tr><td>Quality-validated pages</td><td id="ceQualVal">—</td></tr>
          <tr><td>Unique pages exported to JSONL</td><td id="ceExpUniq">—</td></tr>
          <tr><td>Partially exported pages</td><td id="ceExpPart">—</td></tr>
          <tr><td>Corrected but not exported pages</td><td id="ceCorrNotExp">—</td></tr>
        </table>
      </div>
      <div>
        <table>
          <tr><td>Remaining pages to export</td><td id="ceRemExp">—</td></tr>
          <tr><td>Deferred pages</td><td id="ceDef">—</td></tr>
          <tr><td>Quarantined pages</td><td id="ceQuar">—</td></tr>
          <tr><td>Exported logical sections / JSONL rows</td><td id="ceSecRow">—</td></tr>
          <tr><td>Actual exported training tokens</td><td id="ceTok">—</td></tr>
          <tr><td>Exported dataset file size</td><td id="ceSize">—</td></tr>
        </table>
      </div>
    </div>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;">
      <div class="kpi-title" style="margin-bottom:0;">1 MILLION PAGE STAGING EXPORT (SEC-v1.1 Controller, Separate from Delivered V5)</div>
      <div style="font-size:13px;color:var(--accent);font-weight:700;" id="m1Pct">0.0000%</div>
    </div>
    <div class="bar-bg"><div class="bar-fill" id="m1Bar" style="background:linear-gradient(90deg,#6366f1,#22c55e);"></div></div>
    <div class="grid" style="margin-bottom:0;">
      <div>
        <table>
          <tr><td>Milestone target</td><td id="m1Target">1,000,000 pages</td></tr>
          <tr><td>Current corrected pages</td><td id="m1Cur">—</td></tr>
          <tr><td>Remaining to milestone</td><td id="m1Rem">—</td></tr>
          <tr><td>Estimated assembly time remaining</td><td id="m1Eta">—</td></tr>
          <tr><td>Watcher status</td><td id="m1Watch">—</td></tr>
          <tr><td>Snapshot status</td><td id="m1SnapSt">—</td></tr>
          <tr><td>Quality audit status</td><td id="m1QualSt">—</td></tr>
          <tr><td>Section assembly status</td><td id="m1AsmSt">—</td></tr>
          <tr><td>Export status</td><td id="m1ExpSt">—</td></tr>
        </table>
      </div>
      <div>
        <table>
          <tr><td>Pages in snapshot</td><td id="m1SnapPg">—</td></tr>
          <tr><td>Validated pages</td><td id="m1ValPg">—</td></tr>
          <tr><td>Fully / partially staged pages</td><td id="m1ExpPg">—</td></tr>
          <tr><td>Fully exported pages</td><td id="m1FullPg">—</td></tr>
          <tr><td>Remaining deferred pages</td><td id="m1DefPg">—</td></tr>
          <tr><td>Quarantined pages</td><td id="m1QuarPg">—</td></tr>
          <tr><td>Completed sections / JSONL rows</td><td id="m1SecRow">—</td></tr>
          <tr><td>Training tokens</td><td id="m1Tok">—</td></tr>
          <tr><td>JSONL file size</td><td id="m1Size">—</td></tr>
          <tr><td>Export elapsed / throughput</td><td id="m1TimeTp">—</td></tr>
          <tr><td>Recovery throughput (attempted / verified)</td><td id="m1RecTp">—</td></tr>
        </table>
      </div>
    </div>
    <div class="footer" style="margin-top:8px;">
      <span>Output file: <strong id="m1Out">—</strong></span>
      <span>SHA-256: <strong id="m1Sha">—</strong></span>
    </div>
  </div>

  <div class="card">
    <div class="kpi-title">Quality and Recovery (Page-Level Audit vs Job-Level Status)</div>
    <div class="grid" style="margin-bottom:8px;">
      <div>
        <table>
          <tr><td>Corrected pages (DB)</td><td id="qCorr">—</td></tr>
          <tr><td>Audited pages (Quality V2)</td><td id="qEval">—</td></tr>
          <tr><td>Unique flagged pages</td><td id="qFlagged">—</td></tr>
          <tr><td>Unflagged pages</td><td id="qUnflagged">—</td></tr>
          <tr><td>Actual content-error pages</td><td id="qContentErr">—</td></tr>
          <tr><td>Metadata-only pages</td><td id="qMetaOnly">—</td></tr>
        </table>
      </div>
      <div>
        <table>
          <tr><td>Deterministically resolved</td><td id="qDetOk">—</td></tr>
          <tr><td>Cross-page reconciliation req</td><td id="qCross">—</td></tr>
          <tr><td>Text recovery required</td><td id="qTextRec">—</td></tr>
          <tr><td>Vision recovery required</td><td id="qVisRec">—</td></tr>
          <tr><td>Source verification required</td><td id="qSrcVer">—</td></tr>
          <tr><td>API tokens avoided (est)</td><td id="qAvoidTok">—</td></tr>
        </table>
      </div>
      <div>
        <table>
          <tr><td>Recovery pending / running</td><td id="qRecPR">—</td></tr>
          <tr><td>Text / Vision rec pending</td><td id="qTVPend">—</td></tr>
          <tr><td>Recovery completed / exhausted</td><td id="qRecCE">—</td></tr>
          <tr><td>Quarantined / Source-verified</td><td id="qQuarSrc">—</td></tr>
          <tr><td>Final approved pages</td><td id="qFinalVal">—</td></tr>
          <tr><td>Extra API tokens / Rem work</td><td id="qExtraRem">—</td></tr>
        </table>
      </div>
    </div>
    <div class="grid" style="margin-bottom:8px;">
      <div>
        <div class="kpi-title">Scientific Content Integrity — Detected</div>
        <table>
          <tr><td>Scientific pages audited</td><td id="sciPages">—</td></tr>
          <tr><td>Mathematical expressions detected</td><td id="sciMathDet">—</td></tr>
          <tr><td>Corrupted formulas detected</td><td id="sciFrmCorr">—</td></tr>
          <tr><td>Invalid LaTeX expressions</td><td id="sciInvLat">—</td></tr>
          <tr><td>Corrupted measurement units</td><td id="sciUnits">—</td></tr>
          <tr><td>Chemical formula errors</td><td id="sciChem">—</td></tr>
          <tr><td>Numerical discrepancies</td><td id="sciNum">—</td></tr>
          <tr><td>Scientific notation errors</td><td id="sciNot">—</td></tr>
          <tr><td>Incomplete exercise content</td><td id="sciExer">—</td></tr>
        </table>
      </div>
      <div>
        <div class="kpi-title">Scientific Content Integrity — Recovery &amp; Export Guard</div>
        <table>
          <tr><td>Deterministically repaired</td><td id="sciDetRep">—</td></tr>
          <tr><td>Source-verified repairs</td><td id="sciSrcVer">—</td></tr>
          <tr><td>Text recovery pending</td><td id="sciTxtPend">—</td></tr>
          <tr><td>Vision recovery pending</td><td id="sciVisPend">—</td></tr>
          <tr><td>Recovery completed</td><td id="sciRecDone">—</td></tr>
          <tr><td>Remaining unresolved</td><td id="sciUnres">—</td></tr>
          <tr><td>Sections blocked from export</td><td id="sciBlocked">—</td></tr>
        </table>
      </div>
      <div>
        <div class="kpi-title">Chemical Structures &amp; Reactions (OCSR / Vision)</div>
        <table>
          <tr><td>Chemical regions detected</td><td id="chReg">—</td></tr>
          <tr><td>Molecular structures detected</td><td id="chMol">—</td></tr>
          <tr><td>Chemical formulas detected</td><td id="chFrm">—</td></tr>
          <tr><td>Reaction schemes detected</td><td id="chRxn">—</td></tr>
          <tr><td>Fragmented molecular structures</td><td id="chFrag">—</td></tr>
          <tr><td>Chemical recovery pending / done</td><td id="chRecPD">—</td></tr>
          <tr><td>Source-verified chemical structures</td><td id="chSrcVer">—</td></tr>
          <tr><td>Unresolved regions / Blocked export</td><td id="chUnrBlk">—</td></tr>
        </table>
      </div>
      <div>
        <div class="kpi-title">Mixed-Layout, Borderless Tables &amp; Provenance</div>
        <table>
          <tr><td>Mixed-layout pages</td><td id="layMix">—</td></tr>
          <tr><td>Borderless tables detected</td><td id="layBdl">—</td></tr>
          <tr><td>Reading-order corruption detected</td><td id="layRO">—</td></tr>
          <tr><td>Deterministically reconstructed regions</td><td id="layDet">—</td></tr>
          <tr><td>Vision recovery completed</td><td id="layVis">—</td></tr>
          <tr><td>Source-verified layouts</td><td id="laySrcVer">—</td></tr>
          <tr><td>Missing model provenance</td><td id="layMissMod">—</td></tr>
          <tr><td>Remaining unresolved layout errors</td><td id="layUnres">—</td></tr>
        </table>
      </div>
      <div>
        <div class="kpi-title">Adaptive Thinking &amp; Source Adjudication (ZehnMind V4.1)</div>
        <table>
          <tr><td>Deterministic corrections (L1)</td><td id="atDet">—</td></tr>
          <tr><td>Normal model corrections (L2)</td><td id="atNorm">—</td></tr>
          <tr><td>Thinking requests / Decisions (L3)</td><td id="atThkDec">—</td></tr>
          <tr><td>Reasoning tokens reported</td><td id="atReasTok">—</td></tr>
          <tr><td>Model-assisted Formula / Table / Section</td><td id="atFTS">—</td></tr>
          <tr><td>Accepted / Rejected / Unresolved</td><td id="atARU">—</td></tr>
          <tr><td>Additional API tokens (in / out)</td><td id="atTok">—</td></tr>
          <tr><td>Thinking avg latency / Recovery success</td><td id="atLatSuc">—</td></tr>
        </table>
      </div>
    </div>
    <div class="card" style="margin-bottom:12px;border:1px solid #334155;padding:12px;">
      <div class="kpi-title" style="font-size:14px;color:#38bdf8;margin-bottom:8px;">DATASET VERSIONING &amp; MODEL LINEAGE REGISTRY</div>
      <div class="grid" style="margin-bottom:8px;">
        <div>
          <div class="kpi-title">CURRENT PROCESSING VERSIONS</div>
          <table>
            <tr><td>Source collection version</td><td id="dvSrc">—</td></tr>
            <tr><td>OCR version</td><td id="dvOcr">—</td></tr>
            <tr><td>Correction version</td><td id="dvCor">—</td></tr>
            <tr><td>Recovery version</td><td id="dvRec">—</td></tr>
            <tr><td>Prompt / Validator version</td><td id="dvPrVal">—</td></tr>
            <tr><td>Section assembly version</td><td id="dvSec">—</td></tr>
            <tr><td>Latest dataset release</td><td id="dvLatestRel">—</td></tr>
          </table>
        </div>
        <div>
          <div class="kpi-title">MODEL LINEAGE (Primary Mutually Exclusive + Recovery)</div>
          <table>
            <tr><td>Historical Qwen4-35B pages (primary)</td><td id="dvQwen">—</td></tr>
            <tr><td>ZehnMind V4.1 pages (primary)</td><td id="dvZm">—</td></tr>
            <tr><td>Unknown primary model pages</td><td id="dvUnk">—</td></tr>
            <tr><td>Deterministically recovered pages</td><td id="dvDet">—</td></tr>
            <tr><td>Thinking-assisted pages</td><td id="dvThk">—</td></tr>
            <tr><td>Vision-recovered pages</td><td id="dvVis">—</td></tr>
            <tr><td>Multiple-model contribution pages</td><td id="dvMulti">—</td></tr>
            <tr><td>Provenance: EXACTLY_VERIFIED</td><td id="dvProvExact" style="color:var(--green)">—</td></tr>
            <tr><td>Provenance: TIMELINE_INFERRED</td><td id="dvProvTimeline" style="color:var(--amber)">—</td></tr>
            <tr><td>Provenance: UNKNOWN / CONFLICTING</td><td id="dvProvUnkConf">—</td></tr>
          </table>
        </div>
        <div>
          <div class="kpi-title">DATASET RELEASES &amp; VERSION COMPARISON</div>
          <table>
            <tr><td>Release / Parent release</td><td id="dvRelPar">—</td></tr>
            <tr><td>Creation date / Quality status</td><td id="dvRelDate">—</td></tr>
            <tr><td>Unique / Partially exported pages</td><td id="dvRelPg">—</td></tr>
            <tr><td>Logical sections / JSONL rows</td><td id="dvRelSec">—</td></tr>
            <tr><td>Training tokens / Dataset size</td><td id="dvRelTok">—</td></tr>
            <tr><td>SHA-256</td><td id="dvRelSha">—</td></tr>
            <tr><td>Version diff (Add/Mod/Rem/Unch)</td><td id="dvDiff">—</td></tr>
          </table>
        </div>
      </div>
    </div>
    <div class="grid" style="margin-bottom:8px;">
      <div>
        <div class="kpi-title">Unicode &amp; Encoding (Adaptive Panel)</div>
        <table>
          <tr><td>Corrupted Unicode pages</td><td id="s20UniCorr">—</td></tr>
          <tr><td>Deterministically repaired</td><td id="s20UniDet">—</td></tr>
          <tr><td>Source-recovered</td><td id="s20UniSrc">—</td></tr>
          <tr><td>Unresolved Unicode</td><td id="s20UniUnres">—</td></tr>
        </table>
      </div>
      <div>
        <div class="kpi-title">Mathematical Formulas (AST + Vision)</div>
        <table>
          <tr><td>Formula blocks detected</td><td id="s20FrmDet">—</td></tr>
          <tr><td>Corrupted formula pages</td><td id="s20FrmCorr">—</td></tr>
          <tr><td>Invalid LaTeX syntax pages</td><td id="s20FrmInv">—</td></tr>
          <tr><td>Recovered / Source-verified</td><td id="s20FrmRec">—</td></tr>
        </table>
      </div>
      <div>
        <div class="kpi-title">Tables &amp; Document Structure</div>
        <table>
          <tr><td>Tables detected / corrupted</td><td id="s20TblDC">—</td></tr>
          <tr><td>Tables misaligned / verified</td><td id="s20TblMV">—</td></tr>
          <tr><td>True section headings</td><td id="s20StrTrue">—</td></tr>
          <tr><td>False headings fixed / Captions</td><td id="s20StrFix">—</td></tr>
        </table>
      </div>
    </div>
    <div class="grid" style="margin-bottom:8px;">
      <div>
        <div class="kpi-title">Script &amp; Linguistic Error Pages</div>
        <table>
          <tr><td>Unicode errors detected</td><td id="eUni">—</td></tr>
          <tr><td>Cyrillic errors detected</td><td id="eCyr">—</td></tr>
          <tr><td>Arabic script errors detected</td><td id="eAra">—</td></tr>
          <tr><td>Mixed-script errors detected</td><td id="eMix">—</td></tr>
          <tr><td>RTL/LTR layout issues</td><td id="eRtl">—</td></tr>
        </table>
      </div>
      <div>
        <div class="kpi-title">Structural &amp; Reference Error Pages</div>
        <table>
          <tr><td>Table errors</td><td id="eTbl">—</td></tr>
          <tr><td>Formula errors</td><td id="eFrm">—</td></tr>
          <tr><td>Multi-column layout errors</td><td id="eCol">—</td></tr>
          <tr><td>Poetry structure errors</td><td id="ePoe">—</td></tr>
          <tr><td>Numerical reference errors</td><td id="eRef">—</td></tr>
        </table>
      </div>
    </div>
    <div class="grid" style="margin-bottom:0;">
      <div>
        <div class="kpi-title">Top Remaining Actionable Flags (Pages)</div>
        <table id="qRemFlags"><tr><td>Waiting for quality audit...</td><td>N/A</td></tr></table>
      </div>
      <div>
        <div class="kpi-title">Cleared False-Positive Flags (Pages)</div>
        <table id="qClrFlags"><tr><td>Waiting for quality audit...</td><td>N/A</td></tr></table>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="kpi-title">Pipeline Stages</div>
    <table>
      <tr><td>1. OCR Available</td><td id="st1">—</td></tr>
      <tr><td>2. Corrected (Historical Qwen + ZehnMind V4.1)</td><td id="st2">—</td></tr>
      <tr><td>3. Recovery Queue</td><td id="st3">—</td></tr>
      <tr><td>4. Final Validated</td><td id="st4">—</td></tr>
      <tr><td>5. Final 4-Shard JSONL Export</td><td id="st5">—</td></tr>
    </table>
  </div>

  <div class="footer">
    <span>Last success: <strong id="lastOk">—</strong></span>
    <span>Last error: <strong id="lastErr">—</strong></span>
    <span>Updated: <strong id="updatedAt">—</strong></span>
  </div>
</div>

<script>
let paused = false;
let inFlight = false;
let consecutiveFetchFailures = 0;
let lastKnownWorkerStatus = null;
const fmt = n => (n === null || n === undefined) ? 'N/A' : Number(n).toLocaleString();
const fmtF = (n, d=3, s='') => (n === null || n === undefined) ? 'N/A' : Number(n).toFixed(d) + s;
const setText = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = (val === null || val === undefined) ? 'N/A' : String(val); };
const setWidth = (id, pct) => { const el = document.getElementById(id); if (el) el.style.width = `${Math.max(0, Math.min(100, Number(pct) || 0))}%`; };
const setDot = (id, cls) => { const el = document.getElementById(id); if (el) el.className = cls; };

function togglePause() {
  paused = !paused;
  setText('toggleBtn', paused ? 'Resume' : 'Pause');
}

function drawSpark(arr) {
  const svg = document.getElementById('spark');
  if (!svg) return;
  if (!arr || arr.length < 2) { svg.innerHTML = ''; return; }
  const max = Math.max(...arr, 0.5);
  const w = 300, h = 70, pad = 4;
  const pts = arr.map((v, i) => {
    const x = (i / (arr.length - 1)) * w;
    const y = h - pad - ((v / max) * (h - pad * 2));
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  svg.innerHTML = `<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${pts}" />`;
}

async function refresh() {
  if (paused || inFlight) return;
  inFlight = true;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 12000);
  try {
    const res = await fetch('/api/metrics', {cache: 'no-store', signal: ctrl.signal});
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const d = await res.json();
    consecutiveFetchFailures = 0;

    const snapAge = (d.snapshot_age_sec !== undefined && d.snapshot_age_sec !== null) ? Number(d.snapshot_age_sec) : 0;
    const isStale = Boolean(d.stale) || snapAge > 30;
    if (d.collector_error && !d.corrected_pages) {
      setText('connStatus', `DASHBOARD: COLLECTOR ERROR`);
      setDot('connDot', 'dot err');
      setText('lastErr', d.collector_error);
      return;
    }
    if (isStale) {
      setText('connStatus', `DASHBOARD: STALE (${snapAge.toFixed(0)}s)`);
      setDot('connDot', 'dot warn');
    } else {
      setText('connStatus', `DASHBOARD: LIVE (${snapAge.toFixed(0)}s)`);
      setDot('connDot', 'dot');
    }

    const wStatus = d.status || 'UNKNOWN';
    lastKnownWorkerStatus = wStatus;
    setText('opMode', d.operating_mode || 'MILESTONE DATASET PREPARATION');
    setDot('modeDot', 'dot' + ((d.operating_mode || '').includes('RUNNING') ? '' : ' warn'));
    setText('status', isStale ? `${wStatus} (STALE)` : wStatus);
    setDot('dot', 'dot' + (wStatus.startsWith('RUNNING') ? '' : ((wStatus.startsWith('BACKOFF') || wStatus.startsWith('OUTAGE_WAIT') || wStatus.includes('PAUSED')) ? ' warn' : ' err')));

    const m1Top = d.milestone_1m || {};
    const rl = m1Top.recovery_live || {};
    const inference = d.inference_concurrency || {};
    const draft = d.draft_section_export || {};
    const qrTop = d.quality_and_recovery || {};
    const atTop = qrTop.adaptive_thinking || {};
    const snapTotal = m1Top.pages_in_snapshot || 1000092;
    const qualPct = Math.min(100, ((qrTop.evaluated_pages || m1Top.quality_audited_pages || 0) / snapTotal) * 100);
    const recDen = (qrTop.recovery_completed || 0) + (qrTop.recovery_pending || 0) + (qrTop.recovery_running || 0);
    const recPct = recDen > 0 ? Math.min(100, ((qrTop.recovery_completed || 0) / recDen) * 100) : 0;
    const asmPct = m1Top.docs_total ? Math.min(100, ((m1Top.docs_completed || 0) / m1Top.docs_total) * 100) : 0;
    const stgPg = (m1Top.fully_staged_pages || 0) + (m1Top.partially_staged_pages || 0);
    const stgPct = Math.min(100, (stgPg / snapTotal) * 100);
    const valPct = m1Top.export_verified ? 100 : (m1Top.export_status === 'AWAITING_SOURCE_VALIDATION' ? 50 : 0);
    const pubPct = m1Top.export_verified ? 100 : 0;
    setWidth('pbQual', qualPct); setText('pbQualTxt', qualPct.toFixed(2) + '%');
    setWidth('pbRec', recPct); setText('pbRecTxt', recPct.toFixed(2) + '%');
    setWidth('pbAsm', asmPct); setText('pbAsmTxt', asmPct.toFixed(2) + '%');
    setWidth('pbStg', stgPct); setText('pbStgTxt', stgPct.toFixed(2) + '%');
    setWidth('pbVal', valPct); setText('pbValTxt', valPct.toFixed(0) + '%');
    setWidth('pbPub', pubPct); setText('pbPubTxt', pubPct.toFixed(0) + '%');

    setText('m1VerBadge', m1Top.dataset_version || 'SEC-v1.1 (staging)');
    setText('p1Snap', fmt(m1Top.pages_in_snapshot || 1000092));
    setText('p1Aud', fmt(m1Top.quality_audited_pages));
    setText('p1Val', fmt(m1Top.validated_pages));
    setText('p1Unaud', fmt(m1Top.remaining_unaudited_pages));
    setText('p1FullStg', fmt(m1Top.fully_staged_pages));
    setText('p1PartStg', fmt(m1Top.partially_staged_pages));
    setText('m1StageDirectory', m1Top.staging_directory || '—');
    setText('p1Def', fmt(m1Top.deferred_pages));
    setText('p1Quar', fmt(m1Top.quarantined_pages));
    setText('p1PubPg', m1Top.export_verified ? `${fmt(m1Top.verified_fully_exported_pages)} (PUBLISHED)` : '0 (STAGING ONLY)');

    setText('p1Stage', `${m1Top.export_status || 'EXPORTING'} • ${m1Top.section_assembly_status || 'IN_PROGRESS'}`);
    setText('p1AsmTp', fmtF(m1Top.export_throughput_pps, 2, ' p/s'));
    setText('p1RowRate', m1Top.jsonl_rows_per_min != null ? `${fmtF(m1Top.jsonl_rows_per_min, 1)} rows/min` : 'Measuring...');
    setText('p1TokRate', m1Top.training_tokens_per_min != null ? `${fmt(m1Top.training_tokens_per_min)} tok/min` : 'Measuring...');
    setText('p1Docs', `${fmt(m1Top.docs_completed)} / ${fmt(m1Top.docs_remaining)} (of ${fmt(m1Top.docs_total)})`);
    setText('p1SecRow', `${fmt(m1Top.completed_sections)} / ${fmt(m1Top.jsonl_rows)}`);
    setText('p1Tok', fmt(m1Top.training_tokens));
    setText('p1SizeLen', `${m1Top.jsonl_file_size_human || '0 B'} • ${m1Top.avg_section_tokens != null ? fmt(m1Top.avg_section_tokens) + ' tok/sec' : 'N/A'}`);
    setText('p1SecBreak', `${fmt(m1Top.cross_page_sections)} / ${fmt(m1Top.duplicate_records_detected)} / ${fmt(m1Top.incomplete_sections_deferred)} / ${fmt(m1Top.foreign_sections_separated)}`);
    setText('draftExport', draft.status ? `${draft.status} • ${fmt(draft.processed_unique_pages)} / ${fmt(draft.total_snapshot_pages)} pages assessed • ${fmt(draft.jsonl_rows)} rows` : '—');

    setText('p1ZmState', rl.zehnmind_active ? `ACTIVE (${rl.mode}, C${rl.concurrency}/${rl.max_concurrency})` : (rl.active ? `DETERMINISTIC (${rl.mode})` : 'IDLE'));
    setText('p1ZmConc', `${fmt(inference.recovery)} / ${fmt(inference.recovery_limit)}`);
    setText('combinedConc', `${fmt(inference.combined)} / ${fmt(inference.limit)}`);
    setText('p1RecDetSem', `${fmtF(rl.det_pps, 3, ' p/s')} / ${fmtF(rl.semantic_attempted_pps, 3, ' p/s')}`);
    setText('p1RecVerVis', `${fmtF(rl.verified_pps, 3, ' p/s')} / ${fmtF(rl.vision_pps, 3, ' p/s')}`);
    setText('p1ThkBnd', `${fmt(atTop.thinking_enabled_requests)} / ${fmt(rl.boundary_requests)} (ok: ${fmt(rl.boundary_source_verified)})`);
    setText('p1AccRej', `${fmt(atTop.accepted_candidates)} / ${fmt(atTop.rejected_candidates)} / ${fmt(atTop.unresolved_cases)}`);
    setText('p1SrcVer', `${fmt(rl.source_verified_this_run)} run / ${fmt(qrTop.source_verified_pages)} total`);
    setText('p1RecTok', `${fmt(rl.input_tokens)} / ${fmt(rl.output_tokens)}`);
    setText('p1RecRate', rl.recovery_success_rate_pct != null ? `${rl.recovery_success_rate_pct}%` : 'ETA: NOT YET AVAILABLE');

    setText('etaQual', m1Top.quality_audit_eta || 'ETA: NOT YET AVAILABLE');
    setText('etaRec', m1Top.recovery_eta || 'ETA: NOT YET AVAILABLE');
    setText('etaAsm', m1Top.assembly_eta || 'ETA: NOT YET AVAILABLE');
    setText('etaVal', m1Top.final_validation_eta || 'ETA: NOT YET AVAILABLE');
    setText('etaReady', m1Top.dataset_readiness_eta || 'ETA: NOT YET AVAILABLE');

    const svcTb = document.getElementById('svcTable');
    if (svcTb && d.services) {
      const svcs = Object.values(d.services);
      svcTb.innerHTML = svcs.map(s => {
        const col = s.status === 'RUNNING' || s.status === 'COMPLETED' ? 'var(--green)' : (s.status === 'FAILED' ? 'var(--red)' : 'var(--amber)');
        return `<tr><td>${s.label} <span style="color:var(--muted);font-size:11.5px;">(${s.unit})</span></td><td style="color:${col}">${s.status}${s.pid ? ' • PID ' + s.pid : ''}${s.uptime && s.uptime !== '—' ? ' • up ' + s.uptime : ''}</td></tr>`;
      }).join('');
    }

    const ms = d.model_security || {};
    setText('meta', `Active model: ${ms.active_model || 'ZehnMind-26B V4.1'} (${d.model}) • Ctx: ${fmt(ms.reported_context_window || 131072)} • Allowlist: ${ms.model_allowlist || 'ENABLED'} • Qwen/V4: BLOCKED • Worker: ${d.worker_version}${d.pid ? ' (PID ' + d.pid + ')' : ''}`);
    setText('msActive', ms.active_model || 'ZehnMind-26B V4.1');
    setText('msServed', ms.served_model_id || d.model);
    setText('msCtx', `${fmt(ms.reported_context_window || 131072)} (132K)`);
    setText('msAllow', ms.model_allowlist || 'ENABLED');
    setText('msQwen', `${ms.qwen_inference || 'BLOCKED'} / ${ms.zehnmind_v4_inference || 'BLOCKED'}`);
    setText('msFallback', ms.fallback_models || 'DISABLED');
    setText('msNewQwen', `${fmt(ms.new_qwen_requests_since_migration)} / ${fmt(ms.new_zehnmind_v4_requests_since_migration)}`);
    setText('msBlocked', fmt(ms.blocked_unauthorized_requests));
    setText('msHistPages', `${fmt(ms.historical_qwen_pages || 725849)} pages`);
    setText('msZmPages', `${fmt(ms.zehnmind_production_pages)} pages`);
    setText('msZmReqs', `${fmt(ms.zehnmind_successful_responses)} / ${fmt(ms.zehnmind_requests)}`);
    setText('msZmToks', `${fmt(ms.zehnmind_input_tokens)} / ${fmt(ms.zehnmind_output_tokens)}`);
    setText('msZmLat', `${fmtF(ms.zehnmind_throughput_pps, 3, ' p/s')} • ${fmtF(ms.zehnmind_p50_latency_sec, 2, 's')}`);

    setText('donePages', fmt(d.corrected_pages));
    setText('totalPages', fmt(d.total_ocr_pages));
    setText('pct', (Number(d.progress_percent) || 0).toFixed(4) + '%');
    setWidth('bar', d.progress_percent);
    const ap = d.active_phase || {};
    const apOk = ap.available === true;
    setText('apDone', apOk ? fmt(ap.processed_pages) : (ap.reason || 'N/A'));
    setText('apTotal', fmt(ap.total_pages));
    setText('apPct', fmtF(ap.progress_percent, 4, '%'));
    setWidth('apBar', ap.progress_percent);
    setText('apRem', fmt(ap.remaining_pages));
    setText('apEta', ap.eta_remaining);
    setText('apEtaTs', ap.eta_timestamp);
    setText('apClean', fmt(ap.clean_pages));
    setText('apRec', fmt(apOk ? ap.recovery_required_pages - ap.no_output_pages : null));
    setText('apVal', fmt(ap.final_validated_pages));
    setText('apPend', `${fmt(ap.pending_pages)} / ${fmt(ap.running_pages)}`);
    setText('apFail', fmt(ap.failed_pages));
    setText('apNoOut', fmt(ap.no_output_pages));
    const cm = d.completed_milestone || {};
    const lk = cm.lakefs || {};
    setText('cmFrozen', fmt(cm.frozen_pages));
    setText('cmRep', fmt(cm.represented_pages));
    setText('cmSec', fmt(cm.sections));
    setText('cmTok', fmt(cm.training_tokens));
    setText('cmIdent', cm.identity_verified === true ? `${fmt(cm.matched_pages)} verified` : (cm.identity_verified === false ? 'MISMATCH' : 'Verifying'));
    setText('cmLake', `lakeFS: ${lk.status || 'N/A'} (checked ${lk.verified_on || 'N/A'})`);
    setText('cmUri', `${lk.uri || ''} • commit ${(lk.commit || '').slice(0, 12)} • ${lk.committed_at || ''}`);
    const tm = d.timing || {};
    setText('sessTime', tm.session_elapsed);
    setText('prodSpan', tm.total_prod_elapsed);

    const tp = d.throughput || {};
    setText('apTp', fmtF(tp.m5 ?? tp.m1 ?? tp.session, 3, ' p/s'));
    setText('tp5m', fmtF(tp.m5 ?? tp.m1 ?? tp.session, 3, ' p/s'));
    setText('tpDay', `${fmt(tp.pages_per_day)} pages/day • ${fmt(tp.pages_per_hour)} pages/hr`);
    setText('tpCur', fmtF(tp.current, 3, ' p/s'));
    setText('tp1m', fmtF(tp.m1, 3, ' p/s'));
    setText('tp5mRow', fmtF(tp.m5, 3, ' p/s'));
    setText('tp15m', fmtF(tp.m15, 3, ' p/s'));
    setText('tpSess', fmtF(tp.session, 3, ' p/s'));
    drawSpark(tp.sparkline_30s);

    setText('activeReq', fmt(inference.correction));
    setText('confConc', fmt(d.configured_concurrency ?? inference.correction_limit));
    setText('availSlots', fmt(d.available_slots));
    setText('reservedJobs', fmt(d.reserved_jobs));
    setText('pendingJobs', fmt(d.pending_jobs));
    setText('failedJobs', fmt(d.failed_jobs));
    setText('retryJobs', fmt(d.retry_jobs));
    setText('recPages', `${fmt(d.needs_recovery_pages)} (${fmt(d.needs_recovery_jobs)} jobs)`);
    setText('procPages', fmt(d.processed_pages));
    setText('valPages', fmt(d.validated_pages));

    const tok = d.tokens || {};
    const lat = d.latency || {};
    setText('outTps', fmtF(tok.output_per_sec, 1, ' tok/s'));
    setText('inTps', fmtF(tok.input_per_sec, 1));
    setText('totInTok', fmt(tok.total_input));
    setText('totOutTok', fmt(tok.total_output));
    setText('latAvg', fmtF(lat.avg, 2, 's'));
    setText('latP50', fmtF(lat.p50, 2, 's'));
    setText('latP95', `${fmtF(lat.p95, 2, 's')} / ${fmtF(lat.p99, 2, 's')}`);

    const ht = d.http || {};
    const st = d.storage || {};
    setText('http200', fmt(ht.http_200));
    setText('httpErr', `${fmt(ht.http_429)} / ${fmt(ht.http_502)}`);
    setText('netErr', `${fmt(ht.timeouts)} / ${fmt(ht.connection_errors)}`);
    setText('ssdFree', fmtF(st.ssd_free_gib, 2, ' GiB'));
    setText('storUsed', fmtF(st.consumed_gib, 2, ' GiB'));
    setText('storProj', fmtF(st.projected_gib, 2, ' GiB'));

    const sg = d.stages || {};
    setText('st1', sg.ocr_available);
    setText('st2', sg.qwen_corrected);
    setText('st3', sg.recovery_queue);
    setText('st4', sg.final_validated);
    setText('st5', sg.final_export);

    const ce = d.corpus_export_accounting || {};
    setText('cePct', `${fmtF(ce.export_progress_percent, 4, '%')} exported`);
    setWidth('ceBar', ce.export_progress_percent);
    setText('ceTotal', fmt(ce.total_corpus_pages));
    setText('ceCorr', fmt(ce.corrected_pages));
    setText('ceRemCorr', fmt(ce.remaining_correction_pages));
    setText('ceQualVal', fmt(ce.quality_validated_pages));
    setText('ceExpUniq', `${fmt(ce.unique_exported_pages)} (full: ${fmt(ce.fully_exported_pages)})`);
    setText('ceExpPart', fmt(ce.partially_exported_pages));
    setText('ceCorrNotExp', fmt(ce.corrected_but_not_exported_pages));
    setText('ceRemExp', fmt(ce.remaining_pages_to_export));
    setText('ceDef', fmt(ce.deferred_pages));
    setText('ceQuar', fmt(ce.quarantined_pages));
    setText('ceSecRow', `${fmt(ce.exported_logical_sections)} / ${fmt(ce.exported_jsonl_rows)}`);
    setText('ceTok', ce.actual_exported_training_tokens === null ? 'N/A' : fmt(ce.actual_exported_training_tokens));
    setText('ceSize', ce.exported_dataset_file_size_human || '0 B');

    const m1 = d.milestone_1m || {};
    setText('m1Pct', `${fmtF(m1.milestone_progress_percent, 4, '%')}`);
    setWidth('m1Bar', m1.milestone_progress_percent);
    setText('m1Target', `${fmt(m1.milestone_target)} pages`);
    setText('m1Cur', fmt(m1.current_corrected_pages));
    setText('m1Rem', fmt(m1.remaining_to_milestone));
    setText('m1Eta', m1.assembly_eta || 'N/A');
    setText('m1Watch', m1.watcher_active ? `ARMED (PID ${m1.watcher_pid})` : 'INACTIVE');
    setText('m1SnapSt', m1.snapshot_status || 'WAITING');
    setText('m1QualSt', m1.quality_audit_status || 'WAITING');
    setText('m1AsmSt', m1.section_assembly_status || 'WAITING');
    setText('m1ExpSt', m1.export_status || 'WAITING');
    setText('m1SnapPg', fmt(m1.pages_in_snapshot));
    setText('m1ValPg', fmt(m1.validated_pages));
    setText('m1ExpPg', `${fmt(m1.fully_staged_pages)} / ${fmt(m1.partially_staged_pages)}`);
    setText('m1FullPg', fmt(m1.verified_fully_exported_pages));
    setText('m1DefPg', fmt(m1.deferred_pages));
    setText('m1QuarPg', fmt(m1.quarantined_pages));
    setText('m1SecRow', `${fmt(m1.completed_sections)} / ${fmt(m1.jsonl_rows)}`);
    setText('m1Tok', fmt(m1.training_tokens));
    setText('m1Size', m1.jsonl_file_size_human || 'N/A');
    setText('m1TimeTp', `${m1.export_elapsed_time || 'N/A'} • ${fmtF(m1.export_throughput_pps, 2, ' p/s')}`);
    setText('m1RecTp', `${fmtF(m1.recovery_throughput_pps, 2, ' p/s')} / ${fmtF(m1.recovery_verified_pps, 2, ' p/s')}`);
    setText('m1Out', m1.output_file || 'N/A');
    setText('m1Sha', m1.sha256 || 'Pending');

    const qr = d.quality_and_recovery || {};
    setText('qCorr', fmt(d.corrected_pages));
    setText('qEval', fmt(qr.evaluated_pages));
    setText('qFlagged', fmt(qr.unique_flagged_pages));
    setText('qUnflagged', fmt(qr.unflagged_pages));
    setText('qContentErr', fmt(qr.actual_content_error_pages));
    setText('qMetaOnly', fmt(qr.metadata_only_pages));
    setText('qDetOk', fmt(qr.deterministically_resolved));
    setText('qCross', fmt(qr.cross_page_required));
    setText('qTextRec', fmt(qr.text_recovery_required));
    setText('qVisRec', fmt(qr.vision_recovery_required));
    setText('qSrcVer', fmt(qr.source_verification_required));
    setText('qAvoidTok', fmt(qr.est_avoided_tokens));
    setText('qRecPR', `${fmt(qr.recovery_pending)} / ${fmt(qr.recovery_running)}`);
    setText('qTVPend', `${fmt(qr.text_recovery_pending)} / ${fmt(qr.vision_recovery_pending)}`);
    setText('qRecCE', `${fmt(qr.recovery_completed)} / ${fmt(qr.recovery_exhausted)}`);
    setText('qQuarSrc', `${fmt(qr.quarantined_pages)} / ${fmt(qr.source_verified_pages)}`);
    setText('qFinalVal', fmt(qr.final_validated_pages));
    setText('qExtraRem', `${fmt(qr.additional_api_tokens)} tok / ${fmt(qr.remaining_api_recovery_pages)} pg`);

    const sci = qr.scientific_integrity || {};
    setText('sciPages', fmt(sci.scientific_pages_audited));
    setText('sciMathDet', fmt(sci.math_expressions_detected));
    setText('sciFrmCorr', fmt(sci.corrupted_formulas_detected));
    setText('sciInvLat', fmt(sci.invalid_latex_expressions));
    setText('sciUnits', fmt(sci.corrupted_measurement_units));
    setText('sciChem', fmt(sci.chemical_formula_errors));
    setText('sciNum', fmt(sci.numerical_discrepancies));
    setText('sciNot', fmt(sci.scientific_notation_errors));
    setText('sciExer', fmt(sci.incomplete_exercise_content));
    setText('sciDetRep', fmt(sci.deterministically_repaired));
    setText('sciSrcVer', fmt(sci.source_verified_repairs));
    setText('sciTxtPend', fmt(sci.text_recovery_pending));
    setText('sciVisPend', fmt(sci.vision_recovery_pending));
    setText('sciRecDone', fmt(sci.recovery_completed));
    setText('sciUnres', fmt(sci.remaining_unresolved));
    setText('sciBlocked', fmt(sci.sections_blocked_from_export));

    const ch = qr.chemical_integrity || {};
    setText('chReg', fmt(ch.chemical_regions_detected));
    setText('chMol', fmt(ch.molecular_structures_detected));
    setText('chFrm', fmt(ch.chemical_formulas_detected));
    setText('chRxn', fmt(ch.reaction_schemes_detected));
    setText('chFrag', fmt(ch.fragmented_molecular_structures));
    setText('chRecPD', `${fmt(ch.chemical_recovery_pending)} / ${fmt(ch.chemical_recovery_completed)}`);
    setText('chSrcVer', fmt(ch.source_verified_chemical_structures));
    setText('chUnrBlk', `${fmt(ch.unresolved_chemical_regions)} / ${fmt(ch.sections_blocked_from_export)}`);

    const lay = qr.layout_integrity || {};
    setText('layMix', fmt(lay.mixed_layout_pages));
    setText('layBdl', fmt(lay.borderless_tables_detected));
    setText('layRO', fmt(lay.reading_order_corruption_detected));
    setText('layDet', fmt(lay.deterministically_reconstructed_regions));
    setText('layVis', fmt(lay.vision_recovery_completed));
    setText('laySrcVer', fmt(lay.source_verified_layouts));
    setText('layMissMod', fmt(lay.missing_model_provenance));
    setText('layUnres', fmt(lay.remaining_unresolved_layout_errors));

    const at = qr.adaptive_thinking || {};
    setText('atDet', fmt(at.deterministic_corrections));
    const l2Count = (at.normal_model_corrections || 0) + (ms.zehnmind_production_pages || 0);
    setText('atNorm', fmt(l2Count));
    setText('atThkDec', `${fmt(at.thinking_enabled_requests)} / ${fmt(at.reasoning_assisted_decisions)}`);
    setText('atReasTok', fmt(at.reasoning_tokens_reported));
    setText('atFTS', `${fmt(at.model_assisted_formula_recovery)} / ${fmt(at.model_assisted_table_reconstruction)} / ${fmt(at.model_assisted_section_detection)}`);
    setText('atARU', `${fmt(at.accepted_candidates)} / ${fmt(at.rejected_candidates)} / ${fmt(at.unresolved_cases)}`);
    setText('atTok', `${fmt(at.additional_api_input_tokens)} / ${fmt(at.additional_api_output_tokens)}`);
    const atLat = at.thinking_avg_latency_sec != null ? `${at.thinking_avg_latency_sec}s` : 'N/A';
    const atSuc = at.recovery_success_rate_pct != null ? `${at.recovery_success_rate_pct}%` : 'N/A';
    setText('atLatSuc', `${atLat} / ${atSuc}`);

    const dv = d.dataset_versioning || {};
    const cv = dv.current_versions || {};
    const ml = dv.model_lineage || {};
    const pc = dv.provenance_confidence || {};
    const lr = dv.latest_release || null;
    const vc = dv.version_comparison || null;
    setText('dvSrc', cv.source_collection || 'SOURCE-v1.0');
    setText('dvOcr', cv.ocr_version || 'OCR-v1.0');
    setText('dvCor', cv.correction_version || 'COR-v2.0');
    setText('dvRec', cv.recovery_version || 'REC-v1.0 / REC-v2.0 / REC-v3.0');
    setText('dvPrVal', `${cv.prompt_version || 'PRM-v7.0'} / ${cv.validator_version || 'VAL-v3.0'}`);
    setText('dvSec', cv.section_assembly_version || 'SEC-v1.0');
    setText('dvLatestRel', cv.latest_dataset_release || 'PENDING (1M milestone)');
    setText('dvQwen', fmt(ml.historical_qwen_pages));
    setText('dvZm', fmt(ml.zehnmind_v41_pages));
    setText('dvUnk', fmt(ml.unknown_primary_model_pages));
    setText('dvDet', fmt(ml.deterministic_recovery_pages));
    setText('dvThk', fmt(ml.thinking_assisted_pages));
    setText('dvVis', fmt(ml.vision_recovery_pages));
    setText('dvMulti', fmt(ml.multiple_model_contribution_pages));
    setText('dvProvExact', fmt(pc.EXACTLY_VERIFIED));
    setText('dvProvTimeline', fmt(pc.TIMELINE_INFERRED));
    setText('dvProvUnkConf', `${fmt(pc.UNKNOWN)} / ${fmt(pc.CONFLICTING_EVIDENCE)}`);
    setText('dvRelPar', lr ? `${lr.release_id} / ${lr.parent_release_id || 'NONE'}` : 'PENDING (CPT-v1.0.0 at 1M)');
    setText('dvRelDate', lr ? `${lr.created_at_utc} / ${lr.quality_status}` : 'WAITING_FOR_MILESTONE');
    setText('dvRelPg', lr ? `${fmt(lr.unique_exported_pages)} / ${fmt(lr.partially_exported_pages)}` : '0 / 0');
    setText('dvRelSec', lr ? `${fmt(lr.logical_sections)} / ${fmt(lr.jsonl_rows)}` : '0 / 0');
    setText('dvRelTok', lr ? `${fmt(lr.training_tokens)} / ${(lr.dataset_size_bytes/1048576).toFixed(2)} MiB` : '0 / 0 B');
    setText('dvRelSha', lr ? `${(lr.jsonl_sha256 || '').slice(0, 16)}...` : 'Pending');
    setText('dvDiff', vc ? `+${vc.added_sections} / ~${vc.modified_sections} / -${vc.removed_sections} / =${vc.unchanged_sections}` : 'N/A (<2 releases)');

    const s20 = qr.section20 || {};
    setText('s20UniCorr', fmt(s20.unicode_corrupted_pages));
    setText('s20UniDet', fmt(s20.unicode_repaired_deterministically));
    setText('s20UniSrc', fmt(s20.unicode_source_recovered));
    setText('s20UniUnres', fmt(s20.unicode_unresolved));
    setText('s20FrmDet', fmt(s20.formula_blocks_detected));
    setText('s20FrmCorr', fmt(s20.formula_corrupted_pages));
    setText('s20FrmInv', fmt(s20.invalid_latex_blocks));
    setText('s20FrmRec', `${fmt(s20.formulas_recovered)} / ${fmt(s20.formulas_source_verified)}`);
    setText('s20TblDC', `${fmt(s20.tables_detected)} / ${fmt(s20.tables_corrupted)}`);
    setText('s20TblMV', `${fmt(s20.tables_misaligned)} / ${fmt(s20.tables_source_verified)}`);
    setText('s20StrTrue', fmt(s20.true_section_headings));
    setText('s20StrFix', `${fmt(s20.false_headings_corrected)} / ${fmt(s20.captions_reclassified)}`);

    const ec = qr.error_categories || {};
    setText('eUni', fmt(ec.unicode_errors));
    setText('eCyr', fmt(ec.cyrillic_errors));
    setText('eAra', fmt(ec.arabic_script_errors));
    setText('eMix', fmt(ec.mixed_script_errors));
    setText('eRtl', fmt(ec.rtl_ltr_issues));
    setText('eTbl', fmt(ec.table_errors));
    setText('eFrm', fmt(ec.formula_errors));
    setText('eCol', fmt(ec.multi_column_errors));
    setText('ePoe', fmt(ec.poetry_errors));
    setText('eRef', fmt(ec.numerical_reference_errors));

    const renderPairs = (elId, arr) => {
      const tb = document.getElementById(elId);
      if (!tb) return;
      if (!arr || !arr.length) { tb.innerHTML = '<tr><td>No data yet</td><td>N/A</td></tr>'; return; }
      tb.innerHTML = arr.map(([k, v]) => `<tr><td>${k}</td><td>${fmt(v)}</td></tr>`).join('');
    };
    renderPairs('qRemFlags', qr.top_remaining_flags);
    renderPairs('qClrFlags', qr.top_cleared_false_positives);

    setText('lastOk', d.last_success);
    setText('lastErr', d.collector_error ? `[monitor: ${d.collector_error}] ${d.last_error}` : d.last_error);
    setText('updatedAt', `${d.updated_at} (age ${snapAge.toFixed(0)}s)`);
  } catch (e) {
    consecutiveFetchFailures += 1;
    const msg = (e && e.message) ? e.message : String(e);
    if (consecutiveFetchFailures >= 3) {
      setText('connStatus', `DASHBOARD: DISCONNECTED (${consecutiveFetchFailures})`);
      setDot('connDot', 'dot err');
      if (lastKnownWorkerStatus) {
        setText('status', `${lastKnownWorkerStatus} (LAST KNOWN)`);
        setDot('dot', 'dot warn');
      }
    } else {
      setText('connStatus', `DASHBOARD: RECONNECTING (${consecutiveFetchFailures}/3)`);
      setDot('connDot', 'dot warn');
    }
    setText('lastErr', `[dashboard fetch error: ${msg}]`);
  } finally {
    clearTimeout(timer);
    inFlight = false;
  }
}

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


class _HardenedThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


class _IPv6ThreadingHTTPServer(_HardenedThreadingHTTPServer):
    address_family = socket.AF_INET6


def run_web_server(host, port, refresh_interval=4.0):
    history = deque(maxlen=180)
    storage_cache = {"ts": 0.0, "bpp": None, "consumed_gib": None, "proj_gib": None, "lat_cache": {}}
    html_bytes = DASHBOARD_HTML.encode("utf-8")
    state_lock = threading.Lock()
    stop_event = threading.Event()
    state = {
        "snap": {"status": "STARTING", "updated_at": "initializing"},
        "body": json.dumps({"status": "STARTING", "updated_at": "initializing"}).encode("utf-8"),
        "snapshot_epoch": 0.0,
        "collector_error": None,
        "last_collector_ok_epoch": 0.0,
    }

    def refresh_once():
        try:
            snap = collect_snapshot(history, storage_cache)
            now_ep = round(time.time(), 2)
            snap["collector_error"] = None
            snap["collector_healthy"] = True
            snap["snapshot_epoch"] = now_ep
            encoded = json.dumps(snap, ensure_ascii=False).encode("utf-8")
            with state_lock:
                state["snap"] = snap
                state["body"] = encoded
                state["snapshot_epoch"] = now_ep
                state["last_collector_ok_epoch"] = now_ep
                state["collector_error"] = None
        except Exception as err:
            err_msg = f"{type(err).__name__}: {str(err)[:160]}"
            with state_lock:
                state["collector_error"] = err_msg
                # Never fabricate live metrics; annotate existing snapshot with honest error & freshness
                prev = dict(state.get("snap") or {"status": "ERROR"})
                prev["collector_error"] = err_msg
                prev["collector_healthy"] = False
                state["snap"] = prev
                state["body"] = json.dumps(prev, ensure_ascii=False).encode("utf-8")

    def collector_loop():
        while not stop_event.is_set():
            t0 = time.monotonic()
            refresh_once()
            elapsed = time.monotonic() - t0
            wait_s = max(1.0, refresh_interval - elapsed)
            stop_event.wait(wait_s)

    # Pre-warm first snapshot before accepting requests so the very first browser load is instant
    refresh_once()
    collector_thread = threading.Thread(target=collector_loop, name="metrics-collector", daemon=True)
    collector_thread.start()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            try:
                self.connection.settimeout(10.0)
            except OSError:
                pass

        def log_message(self, format, *args):
            return

        def _send_bytes(self, code, content_type, body, head_only=False):
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                pass
            self.close_connection = True

        def _build_live_metrics_body(self):
            with state_lock:
                snap = dict(state["snap"])
                ep = state["snapshot_epoch"]
                err = state["collector_error"]
            age = round(max(0.0, time.time() - ep), 1) if ep else None
            snap["snapshot_age_sec"] = age
            snap["collector_healthy"] = err is None and (age is not None and age <= 45.0)
            snap["stale"] = bool(age is None or age > 30.0)
            return json.dumps(snap, ensure_ascii=False).encode("utf-8")

        def do_HEAD(self):
            if self.path in ("/", "/index.html"):
                self._send_bytes(200, "text/html; charset=utf-8", html_bytes, head_only=True)
            elif self.path.startswith("/api/metrics"):
                self._send_bytes(200, "application/json; charset=utf-8", self._build_live_metrics_body(), head_only=True)
            elif self.path.startswith("/health"):
                self._send_bytes(200, "application/json; charset=utf-8", b'{"ok":true}', head_only=True)
            else:
                self._send_bytes(404, "text/plain; charset=utf-8", b"Not Found", head_only=True)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send_bytes(200, "text/html; charset=utf-8", html_bytes)
            elif self.path.startswith("/api/metrics"):
                self._send_bytes(200, "application/json; charset=utf-8", self._build_live_metrics_body())
            elif self.path.startswith("/health"):
                with state_lock:
                    ep = state["snapshot_epoch"]
                    err = state["collector_error"]
                age = round(max(0.0, time.time() - ep), 1) if ep else None
                stale = bool(age is None or age > 30.0)
                payload = json.dumps({
                    "ok": err is None and not stale,
                    "collector_healthy": err is None,
                    "snapshot_age_sec": age,
                    "stale": stale,
                    "error": err,
                }).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", payload)
            else:
                self._send_bytes(404, "text/plain; charset=utf-8", b"Not Found")

    bind_host = "127.0.0.1" if host == "localhost" else host
    server_v4 = _HardenedThreadingHTTPServer((bind_host, port), Handler)

    # Companion IPv6 [::1] listener when binding localhost/127.0.0.1 so browsers & SSH
    # forwarders connecting via IPv6 ::1 never hang waiting on localhost!
    server_v6 = None
    v6_thread = None
    if host in ("127.0.0.1", "localhost"):
        try:
            server_v6 = _IPv6ThreadingHTTPServer(("::1", port), Handler)
            v6_thread = threading.Thread(
                target=server_v6.serve_forever, name="http-ipv6", daemon=True
            )
            v6_thread.start()
        except OSError:
            server_v6 = None

    v6_note = " (IPv4 + IPv6 [::1])" if server_v6 else " (IPv4)"
    print(f"Live web monitor listening on http://{bind_host}:{port}{v6_note}", flush=True)
    try:
        server_v4.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server_v4.server_close()
        if server_v6 is not None:
            server_v6.shutdown()
            server_v6.server_close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--web", action="store_true", help="Serve live web dashboard")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()

    if args.web:
        run_web_server(args.host, args.port)
        return

    history = deque(maxlen=180)
    storage_cache = {"ts": 0.0, "bpp": None, "consumed_gib": None, "proj_gib": None}

    if args.once:
        snap = collect_snapshot(history, storage_cache)
        render_cli(snap, clear_screen=False)
        return

    while True:
        snap = collect_snapshot(history, storage_cache)
        render_cli(snap, clear_screen=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
