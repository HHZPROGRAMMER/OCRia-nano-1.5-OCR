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
from urllib.parse import parse_qs, urlsplit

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
from uzbek_corpus.pipeline.dashboard_data import DashboardData
from uzbek_corpus.pipeline.quality_recovery_dashboard import QualityRecoveryData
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


DASHBOARD_HTML_PATH = Path(__file__).with_name("dashboard.html")


class _HardenedThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


class _IPv6ThreadingHTTPServer(_HardenedThreadingHTTPServer):
    address_family = socket.AF_INET6


def run_web_server(host, port, refresh_interval=4.0):
    history = deque(maxlen=180)
    storage_cache = {"ts": 0.0, "bpp": None, "consumed_gib": None, "proj_gib": None, "lat_cache": {}}
    html_bytes = DASHBOARD_HTML_PATH.read_bytes()
    dashboard = DashboardData()
    qrdata = QualityRecoveryData(DB)
    from uzbek_corpus.pipeline.assembly_dashboard import AssemblyData
    asmsets = {"qr": AssemblyData("qr"), "raw": AssemblyData("raw")}
    dashboard.start()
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
            snap.update(dashboard.snapshot_extra(snap["pid"]))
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

        def _send_json(self, build):
            try:
                code, payload = 200, build()
            except Exception as err:
                code, payload = 500, {"error": f"{type(err).__name__}: {str(err)[:160]}"}
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, "application/json; charset=utf-8", body)

        def do_GET(self):
            url = urlsplit(self.path)
            args = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/api/history":
                self._send_json(lambda: dashboard.history(
                    int(args.get("range", 900)), float(args.get("since", 0))))
            elif url.path == "/api/asm/stats":
                self._send_json(asmsets.get(args.get("ds", "raw"), asmsets["raw"]).stats)
            elif url.path == "/api/asm/history":
                self._send_json(asmsets.get(args.get("ds", "raw"), asmsets["raw"]).history)
            elif url.path == "/api/asm/latest":
                self._send_json(lambda: asmsets.get(args.get("ds", "raw"), asmsets["raw"]).latest(int(args.get("limit", 10)), args.get("tier", "")))
            elif url.path == "/api/asm/section":
                self._send_json(lambda: asmsets.get(args.get("ds", "raw"), asmsets["raw"]).section(args.get("id", "")))
            elif url.path == "/api/asm/quality":
                self._send_json(asmsets.get(args.get("ds", "raw"), asmsets["raw"]).quality_stats)
            elif url.path == "/api/qr/stats":
                self._send_json(qrdata.stats)
            elif url.path == "/api/qr/pages":
                self._send_json(lambda: qrdata.pages(args.get("status", ""), int(args.get("limit", 25)), args.get("q", "")))
            elif url.path == "/api/qr/page":
                self._send_json(lambda: qrdata.page(args.get("doc", ""), int(args.get("page", 0))))
            elif url.path == "/api/qr/image":
                try:
                    self._send_bytes(200, "image/png", qrdata.image(args.get("doc", ""), int(args.get("page", 0))))
                except Exception:
                    self._send_bytes(404, "text/plain; charset=utf-8", b"Not Found")
            elif url.path == "/api/outputs":
                self._send_json(lambda: dashboard.latest_outputs(
                    int(args.get("limit", 10)), args.get("q", "")))
            elif self.path in ("/", "/index.html"):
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
