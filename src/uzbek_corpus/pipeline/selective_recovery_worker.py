"""Coordinated Production Selective Recovery Worker (ZehnMind V4.1 ONLY).

Consumes prioritized formula, table, and Unicode error items from
`quality_pipeline_v1.sqlite` (`recovery_queue_v2`), runs tiered source-aware
recovery (`Deterministic -> Native PDF Vector Tables -> Adaptive Strip-Split
300-DPI Vision` locked to `zehnmind-26b-v41`), updates `page_quality`,
`recovery_queue_v2`, and `pipeline_meta` atomically, and yields gracefully
whenever the main correction worker reports `BACKOFF` or high latency.
"""

from __future__ import annotations

import argparse
import json
import signal
import sqlite3
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any

from uzbek_corpus.config import (
    ALLOWED_MODEL,
    DB,
    LIVE_STATS_PATH,
    MILESTONE_1M_DIR,
    QUALITY_DB,
)
from uzbek_corpus.db import exclusive_lock
from uzbek_corpus.inference_concurrency import RECOVERY_SLOTS
from uzbek_corpus.model_guard import validate_model
from uzbek_corpus.qwen_client import check_api_health
from uzbek_corpus.storage import atomic_json
from uzbek_corpus.pipeline.quality_processor import (
    _content_sha256,
    _page_key,
    init_quality_db,
    rebuild_summary_tables,
)
from uzbek_corpus.pipeline.source_quality_recovery import (
    SOURCE_RECOVERY_DIR,
    recover_page_source_aware,
)
from uzbek_corpus.pipeline.semantic_recovery import SEMANTIC_FLAGS

SELECTIVE_RECOVERY_LOCK = QUALITY_DB.parent / "selective_recovery.lock"

HIGH_PRIORITY_REASONS = (
    "SYMBOL_FONT_PUA_MATH",
    "INCOMPLETE_LATEX_FRAC",
    "CORRUPTED_FORMULA_SYMBOLS",
    "UNBALANCED_MATH_BRACES",
    "TABLE_HEADER_SPLIT_ERROR",
    "TABLE_MISPLACED_CELL_COLUMN",
    "TABLE_ROW_ALIGNMENT_REVIEW",
    "NEEDS_FORMULA_RECOVERY",
    "NEEDS_TABLE_RECOVERY",
    "UNICODE_REPLACEMENT",
    "PRIVATE_USE_CHARACTER",
)


def _main_worker_is_pressured() -> tuple[bool, str]:
    """Pause remote Vision recovery if the main worker is in BACKOFF or severe server latency."""
    if not LIVE_STATS_PATH.is_file():
        return False, "no_live_stats"
    try:
        st = json.loads(LIVE_STATS_PATH.read_text(encoding="utf-8"))
        status = str(st.get("status") or "")
        if status.startswith("BACKOFF") or status == "CIRCUIT_BREAKER":
            return True, f"main_worker_{status}"
        p95 = st.get("p95_latency")
        if p95 is not None and float(p95) > 150.0:
            return True, f"main_worker_p95_{float(p95):.1f}s"
    except (OSError, ValueError):
        pass
    return False, "ok"


def _fetch_recovery_batch(qconn: sqlite3.Connection, batch_size: int = 8, *, milestone=False,
                          allow_vision=False, revisit=False) -> list[dict[str, Any]]:
    """Fetch highest-priority pending formula/table/Unicode recovery items."""
    attempt_table = "milestone_adaptive_attempts" if allow_vision else "milestone_deterministic_attempts"
    semantic = "EXISTS (SELECT 1 FROM json_each(pq.remaining_reasons_json) rf WHERE rf.value IN (" + (
        ",".join("'" + reason + "'" for reason in sorted(SEMANTIC_FLAGS))
    ) + "))"
    attempts = f"SELECT 1 FROM {attempt_table} ma WHERE ma.recovery_id=rq.recovery_id AND ma.quality_updated_at=pq.updated_at"
    if allow_vision and milestone:
        attempts = f"""SELECT 1 FROM milestone_semantic_attempts ma WHERE ma.recovery_id=rq.recovery_id
                        AND ma.quality_updated_at=pq.updated_at AND {semantic}
                        UNION ALL {attempts} AND NOT {semantic}"""
    scope = f"""
          AND EXISTS (SELECT 1 FROM frozen.snapshot_pages fp
                      WHERE fp.document_sha256=rq.document_sha256 AND fp.page=rq.page)
          AND NOT EXISTS ({attempts})
    """ if milestone else ""
    ordered_index = "INDEXED BY idx_rq2_milestone_priority" if milestone and not revisit else ""
    eligible = "rq.status IN ('exhausted','vision_candidate')" if revisit else "rq.status = 'pending'"
    rows = qconn.execute(
        f"""
        SELECT rq.recovery_id, rq.job_id, rq.document_sha256, rq.source,
               rq.pdf_path, rq.ocr_json_path, rq.page, rq.route, rq.attempts,
               rq.details_json, pq.remaining_reasons_json, pq.updated_at, pq.candidate_path
        FROM recovery_queue_v2 rq {ordered_index}
        JOIN page_quality pq ON pq.page_key = (rq.job_id || ':' || rq.page)
        WHERE {eligible}
          AND rq.route IN ('VISION_RECOVERY', 'SOURCE_VERIFICATION', 'TEXT_RECOVERY', 'CROSS_PAGE_RECONCILIATION')
          AND pq.source_verified = 0
          {scope}
          AND (
              pq.remaining_reasons_json LIKE '%FRAC%'
              OR pq.remaining_reasons_json LIKE '%SYMBOL_FONT_PUA%'
              OR pq.remaining_reasons_json LIKE '%FORMULA%'
              OR pq.remaining_reasons_json LIKE '%TABLE_%'
              OR pq.remaining_reasons_json LIKE '%UNICODE%'
              OR pq.remaining_reasons_json LIKE '%MATH%'
              OR pq.remaining_reasons_json LIKE '%BROKEN_EQUATION%'
              OR pq.remaining_reasons_json LIKE '%MEASUREMENT_UNIT%'
              OR pq.remaining_reasons_json LIKE '%TEMPERATURE_DEGREE%'
              OR pq.remaining_reasons_json LIKE '%SCIENTIFIC_NOTATION%'
              OR pq.remaining_reasons_json LIKE '%CHEMICAL_FORMULA%'
              OR pq.remaining_reasons_json LIKE '%EXERCISE_CONTENT%'
              OR pq.remaining_reasons_json LIKE '%EQUATION_NUMBER%'
              OR pq.remaining_reasons_json LIKE '%CONTENT_COMPLETENESS%'
              OR pq.remaining_reasons_json LIKE '%FRAGMENTED_MOLECULAR%'
              OR pq.remaining_reasons_json LIKE '%MISCLASSIFIED_CHEMICAL%'
              OR pq.remaining_reasons_json LIKE '%INVALID_SMILES%'
              OR pq.remaining_reasons_json LIKE '%TABLE_PROSE_CONTAMINATION%'
              OR pq.remaining_reasons_json LIKE '%TECHNICAL_%'
              OR pq.remaining_reasons_json LIKE '%ENGINEERING_TITLE_BLOCK%'
              OR pq.remaining_reasons_json LIKE '%MALFORMED_ENGINEERING_TABLE%'
              OR pq.remaining_reasons_json LIKE '%NUMERICAL_CONSISTENCY_CONFLICT%'
              OR pq.remaining_reasons_json LIKE '%HORIZONTAL_COLUMN_MERGE%'
              OR pq.remaining_reasons_json LIKE '%BORDERLESS_TABLE%'
              OR pq.remaining_reasons_json LIKE '%PARALLEL_QA%'
              OR pq.remaining_reasons_json LIKE '%MIXED_LAYOUT_READING_ORDER%'
              OR pq.remaining_reasons_json LIKE '%PROBABLE_MISSED_TABLE%'
              OR pq.remaining_reasons_json LIKE '%CONTINUITY_MISMATCH%'
              OR pq.remaining_reasons_json LIKE '%READING_ORDER%'
              OR {semantic}
          )
        ORDER BY rq.priority ASC, rq.attempts ASC, rq.rowid ASC
        LIMIT ?
        """,
        (batch_size,),
    ).fetchall()

    items = []
    for r in rows:
        items.append({
            "recovery_id": r[0],
            "job_id": r[1],
            "document_sha256": r[2],
            "source": r[3],
            "pdf_path": r[4],
            "ocr_json_path": r[5],
            "page": int(r[6]),
            "route": r[7],
            "attempts": int(r[8]),
            "details_json": r[9],
            "remaining_reasons": json.loads(r[10] or "[]"),
            "quality_updated_at": r[11],
            "candidate_path": r[12],
        })
    return items


def _recover_item(item: dict[str, Any], allow_vision: bool = True) -> dict[str, Any]:
    job_id = item["job_id"]
    pid = item["page"]
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=15) as pconn:
        row = pconn.execute(
            "SELECT output_path FROM correction_jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
    if not row or not row[0] or not Path(row[0]).is_file():
        return {"item": item, "ok": False, "error": "MISSING_CORRECTION_OUTPUT"}

    jdata = json.loads(Path(row[0]).read_text(encoding="utf-8"))
    cur_pg = next((p for p in (jdata.get("corrected") or {}).get("pages", []) if p.get("page") == pid), None)
    if cur_pg is None:
        return {"item": item, "ok": False, "error": "MISSING_PAGE_IN_CORRECTION"}

    ocr_text = ""
    ocr_context = {}
    if item["ocr_json_path"] and Path(item["ocr_json_path"]).is_file():
        try:
            odata = json.loads(Path(item["ocr_json_path"]).read_text(encoding="utf-8"))
            opg = next((p for p in odata.get("pages", []) if p.get("page") == pid), None)
            if opg:
                ocr_text = opg.get("text", "")
            for neighbor in odata.get("pages", []):
                if neighbor.get("page") == pid - 1:
                    ocr_context["previous_page"] = neighbor.get("text", "")[-450:]
                elif neighbor.get("page") == pid + 1:
                    ocr_context["next_page"] = neighbor.get("text", "")[:450]
        except Exception:
            pass

    save_d = SOURCE_RECOVERY_DIR / job_id[:2] / job_id
    if item.get("milestone_repair"):
        save_d = save_d / "SEC-v1.1" / str(time.time_ns())
    previous = None
    if item.get("candidate_path"):
        try:
            candidate = json.loads(Path(item["candidate_path"]).read_text(encoding="utf-8"))
            previous = candidate.get("page_obj")
        except (OSError, ValueError):
            pass
    rec = recover_page_source_aware(
        job_id=job_id,
        page_id=pid,
        pdf_path=item["pdf_path"],
        current_page_obj=cur_pg,
        ocr_text=ocr_text,
        document_sha256=item["document_sha256"],
        allow_vision=allow_vision,
        use_adaptive_thinking=allow_vision,
        save_dir=save_d,
        detected_reasons=tuple(item["remaining_reasons"]) if item.get("milestone_repair") else (),
        ocr_context=ocr_context,
        historical_candidate=previous,
    )
    return {
        "item": item,
        "ok": True,
        "rec": rec,
        "saved_path": str(save_d / f"page_{pid}_recovered.json"),
    }


_RAMP_LADDER = (4, 8, 16, 24, 32, 40, 48)
_TRANSIENT_ERR_MARKERS = (
    "ConnectionError", "NameResolutionError", "Timeout", "HTTP_429", "HTTP_502", "HTTP_503", "HTTP_504"
)


def _next_ramp_concurrency(current: int, max_workers: int) -> int:
    for rung in _RAMP_LADDER:
        if rung > current and rung <= max_workers:
            return rung
    return min(max_workers, current)


def _prev_ramp_concurrency(current: int) -> int:
    for rung in reversed(_RAMP_LADDER):
        if rung < current:
            return rung
    return max(2, current // 2)


def _ensure_milestone_tables(qconn: sqlite3.Connection, frozen_checkpoint: Path) -> None:
    qconn.execute("ATTACH DATABASE ? AS frozen", (frozen_checkpoint.resolve().as_uri() + "?mode=ro",))
    qconn.execute("""CREATE TABLE IF NOT EXISTS main.milestone_deterministic_attempts (
        recovery_id TEXT PRIMARY KEY, quality_updated_at TEXT NOT NULL)""")
    qconn.execute("""CREATE TABLE IF NOT EXISTS main.milestone_adaptive_attempts (
        recovery_id TEXT PRIMARY KEY, quality_updated_at TEXT NOT NULL)""")
    qconn.execute("""CREATE TABLE IF NOT EXISTS main.milestone_semantic_attempts (
        recovery_id TEXT PRIMARY KEY, quality_updated_at TEXT NOT NULL)""")
    qconn.execute("""CREATE INDEX IF NOT EXISTS idx_rq2_milestone_priority
        ON recovery_queue_v2(priority, attempts) WHERE status='pending'""")


def _fetch_eligible_items(
    batch_limit: int,
    *,
    frozen_checkpoint: Path | None,
    allow_vis: bool,
    exclude_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    qconn = init_quality_db(QUALITY_DB)
    try:
        if frozen_checkpoint:
            _ensure_milestone_tables(qconn, frozen_checkpoint)
        fetch_n = batch_limit + (len(exclude_ids) if exclude_ids else 0)
        batch = _fetch_recovery_batch(qconn, batch_size=fetch_n, milestone=bool(frozen_checkpoint), allow_vision=allow_vis)
        if not batch and frozen_checkpoint and allow_vis:
            batch = _fetch_recovery_batch(qconn, batch_size=fetch_n, milestone=True, allow_vision=True, revisit=True)
        if frozen_checkpoint:
            qconn.execute("DETACH DATABASE frozen")
            for item in batch:
                item["milestone_repair"] = True
        if exclude_ids:
            batch = [it for it in batch if it["recovery_id"] not in exclude_ids]
        return batch[:batch_limit]
    finally:
        qconn.close()


def _persist_recovery_results(
    qconn: sqlite3.Connection,
    results: list[dict[str, Any]],
    *,
    frozen_checkpoint: Path | None,
    allow_vis: bool,
    stats: Counter,
) -> int:
    """Persist completed recovery results atomically; return count of newly verified pages."""
    verified_before = stats["source_verified"]
    qconn.execute("BEGIN IMMEDIATE")
    for res in results:
        it = res["item"]
        rid = it["recovery_id"]
        pkey = _page_key(it["job_id"], it["page"])
        recovered_with_vision = res.get("allow_vision", allow_vis)
        if frozen_checkpoint:
            last_error = str((res.get("rec") or {}).get("last_error") or "")
            if any(term in last_error for term in _TRANSIENT_ERR_MARKERS):
                stats["deferred_network"] += 1
                continue
            table = "milestone_deterministic_attempts"
            if recovered_with_vision:
                table = ("milestone_semantic_attempts" if SEMANTIC_FLAGS.intersection(it["remaining_reasons"])
                         else "milestone_adaptive_attempts")
            qconn.execute(f"INSERT OR REPLACE INTO {table} VALUES (?,?)", (rid, it["quality_updated_at"]))
            result = res.get("rec") or {}
            semantic_result = result.get("semantic_recovery")
            boundary = result.get("boundary_adjudication")
            if semantic_result:
                stats["semantic_requests"] += 1
                stats["semantic_source_verified"] += int(semantic_result["accepted"] and result["status"] == "SOURCE_VERIFIED")
            if boundary:
                stats["boundary_requests"] += 1
                stats["boundary_source_verified"] += int(bool(result["page_obj"].get("verified_section_boundaries")))
            stats["input_tokens"] += int((result.get("usage") or {}).get("input_tokens") or 0)
            stats["output_tokens"] += int((result.get("usage") or {}).get("output_tokens") or 0)
            if not res["ok"] or res["rec"]["status"] != "SOURCE_VERIFIED":
                stats["deferred_pressure"] += 1
                continue
        if not res["ok"]:
            qconn.execute(
                "UPDATE recovery_queue_v2 SET status='failed', attempts=attempts+1, error=?, updated_at=CURRENT_TIMESTAMP WHERE recovery_id=?",
                (res["error"], rid),
            )
            stats["failed"] += 1
            continue

        rec = res["rec"]
        st = rec["status"]
        rem_reasons = sorted({e["reason"] for e in rec["remaining_errors"]})
        blk_counts = Counter(b.get("type", "paragraph") for b in rec["page_obj"].get("blocks", []))

        if st == "SOURCE_VERIFIED":
            promoted = qconn.execute(
                """
                UPDATE page_quality
                SET route = 'CLEAN_CANDIDATE',
                    structural_valid = 1,
                    source_verified = 1,
                    candidate_status = 'source_verified',
                    canonical_status = 'SOURCE_VERIFIED',
                    remaining_reasons_json = '[]',
                    structure_counts_json = ?,
                    block_counts_json = ?,
                    candidate_path = ?,
                    content_sha256 = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE page_key = ? AND source_verified = 0 AND updated_at = ?
                """,
                (
                    json.dumps(rec.get("structure_counts", {})),
                    json.dumps(dict(blk_counts)),
                    res["saved_path"],
                    _content_sha256(rec["page_obj"]),
                    pkey,
                    it["quality_updated_at"],
                ),
            )
            if not promoted.rowcount:
                continue
            qconn.execute(
                """
                UPDATE recovery_queue_v2
                SET status = 'validated', attempts = attempts + 1,
                    output_path = ?, error = NULL, updated_at = CURRENT_TIMESTAMP
                WHERE recovery_id = ?
                """,
                (res["saved_path"], rid),
            )
            stats["source_verified"] += 1
        elif st == "RECOVERY_PENDING" and not recovered_with_vision:
            stats["deferred_pressure"] += 1
        elif any(k in str(rec.get("last_error") or "") for k in _TRANSIENT_ERR_MARKERS):
            stats["deferred_network"] += 1
        else:
            new_rq_st = "vision_candidate" if st == "CANDIDATE_RESTORED" else "exhausted"
            qconn.execute(
                """
                UPDATE page_quality
                SET remaining_reasons_json = ?,
                    candidate_status = ?,
                    canonical_status = ?,
                    candidate_path = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE page_key = ?
                """,
                (
                    json.dumps(rem_reasons),
                    "unresolved" if st == "CANDIDATE_RESTORED" else "quarantined",
                    st,
                    res["saved_path"],
                    pkey,
                ),
            )
            qconn.execute(
                """
                UPDATE recovery_queue_v2
                SET status = ?, attempts = attempts + 1,
                    output_path = ?, error = ?, updated_at = CURRENT_TIMESTAMP
                WHERE recovery_id = ?
                """,
                (new_rq_st, res["saved_path"], rec.get("last_error"), rid),
            )
            stats[new_rq_st] += 1

        if not frozen_checkpoint:
            stats["input_tokens"] += int((rec.get("usage") or {}).get("input_tokens") or 0)
            stats["output_tokens"] += int((rec.get("usage") or {}).get("output_tokens") or 0)

    qconn.commit()
    return stats["source_verified"] - verified_before


def run_selective_recovery(
    *,
    limit: int = 20,
    concurrency: int = 2,
    watch: bool = False,
    poll_interval: int = 45,
    deterministic_only: bool = False,
    frozen_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Execute coordinated selective recovery strictly using `zehnmind-26b-v41`."""
    validate_model(ALLOWED_MODEL, allowed_model_id=ALLOWED_MODEL)
    SOURCE_RECOVERY_DIR.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    max_remote_workers = max(1, min(concurrency, RECOVERY_SLOTS if frozen_checkpoint else 4))
    remote_workers = min(4 if frozen_checkpoint else 2, max_remote_workers)
    stable_completions = 0

    def _write_progress(attempted_pps: float, verified_pps: float, allow_vis: bool, eff_workers: int, active_reqs: int) -> None:
        if not frozen_checkpoint:
            return
        atomic_json(MILESTONE_1M_DIR / "recovery_progress.json", {
            "attempted_this_run": stats["attempted"],
            "source_verified_this_run": stats["source_verified"],
            "attempted_pages_per_second": attempted_pps,
            "verified_pages_per_second": verified_pps,
            "updated_epoch": time.time(),
            "mode": "adaptive" if allow_vis else "deterministic",
            "semantic_requests": stats["semantic_requests"],
            "semantic_source_verified": stats["semantic_source_verified"],
            "boundary_requests": stats["boundary_requests"],
            "boundary_source_verified": stats["boundary_source_verified"],
            "input_tokens": stats["input_tokens"],
            "output_tokens": stats["output_tokens"],
            "unresolved_this_run": stats["deferred_pressure"],
            "concurrency": eff_workers,
            "max_concurrency": max_remote_workers,
            "active_requests": active_reqs,
        })

    def _run_once(batch_limit: int) -> int:
        nonlocal remote_workers, stable_completions
        started = time.monotonic()
        pressured, reason = _main_worker_is_pressured() if not frozen_checkpoint else (False, "milestone priority")
        allow_vis = (not deterministic_only) and (not pressured)
        if allow_vis:
            api_ok, _api_code, api_err = check_api_health(timeout=6)
            if not api_ok:
                allow_vis = False
                remote_workers = max(1, _prev_ramp_concurrency(remote_workers))
                stable_completions = 0
                print(f"[selective_recovery] Remote API unreachable ({api_err}); running deterministic-only pass (deferring Vision items safely).", flush=True)
        elif pressured and not deterministic_only:
            print(f"[selective_recovery] Main worker pressured ({reason}); running deterministic/vector-only pass.", flush=True)

        batch = _fetch_eligible_items(batch_limit, frozen_checkpoint=frozen_checkpoint, allow_vis=allow_vis)
        if not batch:
            return 0

        results = []
        eff_workers = remote_workers if allow_vis else 1
        with ThreadPoolExecutor(max_workers=eff_workers) as ex:
            futs = [ex.submit(_recover_item, it, allow_vis) for it in batch]
            for f in as_completed(futs):
                results.append(f.result())

        if allow_vis:
            transport_errors = [str((r.get("rec") or {}).get("last_error") or "") for r in results]
            if any(any(marker in error for marker in _TRANSIENT_ERR_MARKERS) for error in transport_errors):
                remote_workers = max(1, _prev_ramp_concurrency(remote_workers))
                stable_completions = 0
            elif any((r.get("rec") or {}).get("usage", {}).get("input_tokens") for r in results):
                stable_completions += len(results)
                if stable_completions >= remote_workers * 2:
                    remote_workers = _next_ramp_concurrency(remote_workers, max_remote_workers)
                    stable_completions = 0

        qconn = init_quality_db(QUALITY_DB)
        try:
            verified_now = _persist_recovery_results(
                qconn, results, frozen_checkpoint=frozen_checkpoint, allow_vis=allow_vis, stats=stats
            )
            stats["attempted"] += len(batch)
            elapsed = max(0.001, time.monotonic() - started)
            _write_progress(len(batch) / elapsed, verified_now / elapsed, allow_vis, eff_workers, 0)
            if verified_now > 0:
                rebuild_summary_tables(qconn)
            print(
                f"[selective_recovery] Batch={len(batch)} C={eff_workers}/{max_remote_workers} | "
                f"verified={stats['source_verified']} restored={stats['vision_candidate']} "
                f"quarantined={stats['exhausted']} tok_in={stats['input_tokens']:,} tok_out={stats['output_tokens']:,}",
                flush=True,
            )
            return len(batch)
        finally:
            qconn.close()

    if watch:
        stopping = False

        def drain(_signum, _frame):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGTERM, drain)
        print(
            f"[selective_recovery] Continuous adaptive watch started (model={ALLOWED_MODEL}, "
            f"start_c={remote_workers}, max_c={max_remote_workers}, poll={poll_interval}s)",
            flush=True,
        )
        run_started = time.monotonic()
        recent_events: deque[tuple[float, int, int]] = deque(maxlen=256)
        remote_latencies: deque[float] = deque(maxlen=8)
        pending_buf: deque[dict[str, Any]] = deque()
        in_flight: dict[Any, tuple[dict[str, Any], float, bool]] = {}
        last_health_check = 0.0
        last_summary_rebuild = time.monotonic()
        last_log_mono = time.monotonic()
        verified_since_rebuild = 0
        allow_vis = not deterministic_only

        with ThreadPoolExecutor(max_workers=max_remote_workers) as ex:
            while not stopping or in_flight:
                try:
                    now_m = time.monotonic()
                    if not stopping and (now_m - last_health_check) >= 20.0:
                        last_health_check = now_m
                        pressured, reason = _main_worker_is_pressured() if not frozen_checkpoint else (False, "milestone priority")
                        new_allow = (not deterministic_only) and (not pressured)
                        if new_allow:
                            api_ok, _code, api_err = check_api_health(timeout=6)
                            if not api_ok:
                                new_allow = False
                                remote_workers = max(1, _prev_ramp_concurrency(remote_workers))
                                stable_completions = 0
                                remote_latencies.clear()
                                print(f"[selective_recovery] Remote API unreachable ({api_err}); deterministic-only fallback.", flush=True)
                        if new_allow != allow_vis:
                            pending_buf.clear()
                        allow_vis = new_allow

                    target_workers = remote_workers if allow_vis else 1
                    if not stopping and len(pending_buf) < target_workers and len(in_flight) < target_workers:
                        active_ids = {it["recovery_id"] for it, _, _ in in_flight.values()} | {it["recovery_id"] for it in pending_buf}
                        fetch_sz = max(limit, target_workers * 2)
                        fetched = _fetch_eligible_items(
                            fetch_sz, frozen_checkpoint=frozen_checkpoint, allow_vis=allow_vis, exclude_ids=active_ids
                        )
                        pending_buf.extend(fetched)

                    while not stopping and len(in_flight) < target_workers and pending_buf:
                        it = pending_buf.popleft()
                        fut = ex.submit(_recover_item, it, allow_vis)
                        in_flight[fut] = (it, time.monotonic(), allow_vis)

                    if not in_flight:
                        if stopping:
                            break
                        time.sleep(max(5, poll_interval))
                        continue

                    done, _ = wait(list(in_flight.keys()), timeout=5.0, return_when=FIRST_COMPLETED)
                    if not done:
                        continue

                    completed_results = []
                    had_transient_err = False
                    remote_completions = 0
                    for fut in done:
                        it, t_sub, submitted_with_vision = in_flight.pop(fut)
                        dt_item = max(0.01, time.monotonic() - t_sub)
                        try:
                            res = fut.result()
                        except Exception as exc:
                            res = {"item": it, "ok": False, "error": f"{type(exc).__name__}:{exc}"}
                        res["allow_vision"] = submitted_with_vision
                        completed_results.append(res)
                        recovery = res.get("rec") or {}
                        if submitted_with_vision and (recovery.get("usage") or {}).get("input_tokens"):
                            remote_latencies.append(dt_item)
                            remote_completions += 1
                        last_err = str(recovery.get("last_error") or "")
                        if any(m in last_err for m in _TRANSIENT_ERR_MARKERS):
                            had_transient_err = True

                    if allow_vis:
                        avg_lat = sum(remote_latencies) / max(1, len(remote_latencies))
                        sustained_slow = len(remote_latencies) >= 4 and sum(lat > 75 for lat in remote_latencies) >= 4
                        if had_transient_err or sustained_slow:
                            new_c = max(2 if max_remote_workers >= 2 else 1, _prev_ramp_concurrency(remote_workers))
                            if new_c != remote_workers:
                                print(f"[selective_recovery] Stepping concurrency down {remote_workers} -> {new_c} (err={had_transient_err}, avg_lat={avg_lat:.1f}s)", flush=True)
                            remote_workers = new_c
                            stable_completions = 0
                            remote_latencies.clear()
                        else:
                            stable_completions += remote_completions
                            if stable_completions >= max(8, remote_workers * 2) and avg_lat < 45.0:
                                new_c = _next_ramp_concurrency(remote_workers, max_remote_workers)
                                if new_c != remote_workers:
                                    print(f"[selective_recovery] Ramping concurrency {remote_workers} -> {new_c} (avg_lat={avg_lat:.1f}s)", flush=True)
                                remote_workers = new_c
                                stable_completions = 0
                                remote_latencies.clear()

                    qconn = init_quality_db(QUALITY_DB)
                    try:
                        verified_now = _persist_recovery_results(
                            qconn, completed_results, frozen_checkpoint=frozen_checkpoint, allow_vis=allow_vis, stats=stats
                        )
                        stats["attempted"] += len(completed_results)
                        recent_events.append((time.monotonic(), len(completed_results), verified_now))
                        verified_since_rebuild += verified_now
                        if verified_since_rebuild >= 64 or (verified_since_rebuild > 0 and time.monotonic() - last_summary_rebuild >= 60.0):
                            rebuild_summary_tables(qconn)
                            verified_since_rebuild = 0
                            last_summary_rebuild = time.monotonic()
                    finally:
                        qconn.close()

                    now_m = time.monotonic()
                    cutoff = now_m - 120.0
                    win = [ev for ev in recent_events if ev[0] >= cutoff]
                    if win and (now_m - min(ev[0] for ev in win)) >= 5.0:
                        span = max(1.0, now_m - min(ev[0] for ev in win))
                        att_pps = sum(attempted for _, attempted, _ in win) / span
                        ver_pps = sum(verified for _, _, verified in win) / span
                    else:
                        span = max(1.0, now_m - run_started)
                        att_pps = stats["attempted"] / span
                        ver_pps = stats["source_verified"] / span

                    _write_progress(att_pps, ver_pps, allow_vis, remote_workers if allow_vis else 1, len(in_flight))
                    if now_m - last_log_mono >= 20.0:
                        last_log_mono = now_m
                        print(
                            f"[selective_recovery] C={remote_workers}/{max_remote_workers} active={len(in_flight)} | "
                            f"attempted={stats['attempted']} verified={stats['source_verified']} "
                            f"att_pps={att_pps:.3f} ver_pps={ver_pps:.3f} "
                            f"tok_in={stats['input_tokens']:,} tok_out={stats['output_tokens']:,}",
                            flush=True,
                        )
                except Exception as exc:
                    print(f"[selective_recovery] Continuous loop error: {type(exc).__name__}: {exc}", flush=True)
                    time.sleep(5)
    else:
        _run_once(max(1, limit))

    return dict(stats)


def cli() -> None:
    parser = argparse.ArgumentParser(
        description="Coordinated selective formula/table/Unicode recovery worker (zehnmind-26b-v41 ONLY)."
    )
    parser.add_argument("--limit", type=int, default=8, help="Batch size per pass")
    parser.add_argument("--concurrency", type=int, default=2, help=f"Adaptive target, up to {RECOVERY_SLOTS} for frozen recovery and 4 otherwise")
    parser.add_argument("--watch", action="store_true", help="Run continuously in coordinated background mode")
    parser.add_argument("--poll-interval", type=int, default=45, help="Seconds between coordinated watch batches")
    parser.add_argument("--deterministic-only", action="store_true", help="Run only deterministic + vector-PDF recovery (0 API calls)")
    parser.add_argument("--frozen-checkpoint", type=Path, help="Limit recovery to frozen milestone pages")
    args = parser.parse_args()
    if args.frozen_checkpoint and not args.frozen_checkpoint.is_file():
        parser.error("--frozen-checkpoint requires an existing checkpoint")

    # Recovery reads correction artifacts and commits to the quality checkpoint.
    # GuardedSession coordinates API capacity with correction at request time.
    with exclusive_lock(SELECTIVE_RECOVERY_LOCK):
        run_selective_recovery(
            limit=args.limit,
            concurrency=args.concurrency,
            watch=args.watch,
            poll_interval=args.poll_interval,
            deterministic_only=args.deterministic_only,
            frozen_checkpoint=args.frozen_checkpoint,
        )


if __name__ == "__main__":
    cli()
