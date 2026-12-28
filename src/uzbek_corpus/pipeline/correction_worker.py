import argparse
import json
import os
import random
import re
import shutil
import signal
import socket
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from urllib.parse import urlparse

from uzbek_corpus.config import (
    ALLOWED_CONCURRENCIES,
    ALLOWED_MODEL,
    ALLOWED_MODEL_DISPLAY,
    CORRECTION_OUTPUT,
    LEGACY_CORRECTION_OUTPUT,
    DB,
    DEFAULT_CONCURRENCY,
    INITIAL_CONCURRENCY,
    LIVE_STATS_PATH,
    LOCK,
    MAX_ATTEMPTS,
    MIN_FREE_DISK_BYTES,
    MODEL,
    REPORTED_CONTEXT_WINDOW,
    ROOT,
    SEND_LAYOUT_CONTEXT,
    ZEHNMIND_CUMULATIVE_STATS_PATH,
    get_schema_validator,
    load_api_config,
)
from uzbek_corpus.db import connect_rw, exclusive_lock
from uzbek_corpus.inference_concurrency import CORRECTION_SLOTS
from uzbek_corpus.model_guard import UnauthorizedModelError, get_blocked_request_count, validate_model
from uzbek_corpus.qwen_client import RECENT_REQUEST_LATENCIES, RequestFailure, check_api_health, correct_pages
from uzbek_corpus.storage import atomic_json, load_ocr
from uzbek_corpus.validators.layout_analyzer import analyze_layout
from uzbek_corpus.validators.layout_preprocessor import preprocess_page
from uzbek_corpus.validators.quality_gate import validate_output
from uzbek_corpus.text_integrity import sanitize_input_text
from uzbek_corpus.validators.text_normalizer import (
    detect_poetry_or_columns,
    validate_latex_formulas,
)


def _check_dns_readonly() -> tuple[bool, str]:
    """Strictly read-only DNS availability check for the configured ZehnMind V4.1 host.
    NEVER modifies system DNS or network configuration."""
    try:
        host = urlparse(load_api_config()["models_url"]).hostname or ""
        if not host:
            return False, "EMPTY_HOST"
        infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        ip = infos[0][4][0] if infos else "unknown"
        return True, f"OK:{ip}"
    except OSError as exc:
        return False, f"DNS_UNAVAILABLE:{type(exc).__name__}"


def _strip_single_column_liteparse_padding(text: str, layout_type: str) -> str:
    """Remove excessive LiteParse horizontal ASCII margin padding on single-column prose
    so ZehnMind V4.1 is not primed into whitespace/tab runaway loops. Preserves poetry,
    multi-column layouts, and tabular spacing untouched."""
    if not text or layout_type not in {"SINGLE_COLUMN", "SINGLE_COLUMN_SHORT"}:
        return text
    if detect_poetry_or_columns(text).get("is_poetry"):
        return text
    lines = text.splitlines()
    # Skip if multiple lines look like aligned table columns (internal 4+ space gaps between words)
    internal_gaps = sum(1 for ln in lines if re.search(r"\S[ \t]{4,}\S", ln))
    if internal_gaps >= 3:
        return text
    cleaned_lines = [re.sub(r"^[ \t]{4,}", "", ln).rstrip(" \t") for ln in lines]
    return "\n".join(cleaned_lines)


def _try_load_valid_result(final_path, job_id, expected_page_ids):
    if not final_path.is_file():
        return None
    try:
        previous = json.loads(final_path.read_text(encoding="utf-8"))
        if previous.get("job_id") != job_id:
            return None
        if previous.get("status") not in {"processed", "needs_recovery"}:
            return None
        corrected = previous.get("corrected")
        if not corrected:
            return None
        get_schema_validator().validate(corrected)
        if [p["page"] for p in corrected["pages"]] != expected_page_ids:
            return None
        previous.setdefault("input_tokens", 0)
        previous.setdefault("output_tokens", 0)
        previous.setdefault("elapsed_seconds", 0.0)
        previous.setdefault("page_count", len(expected_page_ids))
        previous.setdefault("error", None)
        previous["output_path"] = str(final_path)
        previous["fatal"] = False
        previous["consume_attempt"] = True
        previous["error_category"] = None
        previous["retry_after"] = None
        previous["resumed_from_disk"] = True
        previous["metrics"] = {}
        return previous
    except Exception:
        return None


def process_job(job):
    started = time.perf_counter()
    job_id = job["job_id"]
    expected_page_ids = json.loads(job["page_ids"])

    directory = CORRECTION_OUTPUT / job_id[:2] / job_id
    final_path = directory / "result.json"
    attempt_dir = directory / f"attempt_{job['attempts']}"

    usage = Counter()
    metrics = Counter()

    result = {
        "job_id": job_id,
        "sha256": job["document_sha256"],
        "source": job["source"],
        "pdf_path": job["pdf_path"],
        "ocr_json_path": job["ocr_json_path"],
        "status": "pending",
        "fatal": False,
        "error": None,
        "error_category": None,
        "consume_attempt": True,
        "retry_after": None,
        "resumed_from_disk": False,
    }

    try:
        cached = _try_load_valid_result(final_path, job_id, expected_page_ids)
        if cached is None and CORRECTION_OUTPUT != LEGACY_CORRECTION_OUTPUT:
            # Resume a result already written at the legacy location instead of re-requesting it.
            cached = _try_load_valid_result(
                LEGACY_CORRECTION_OUTPUT / job_id[:2] / job_id / "result.json",
                job_id, expected_page_ids,
            )
        if cached is not None:
            return cached

        raw = load_ocr(job["ocr_json_path"])
        pages = []
        artifacts = []
        layout_metadata = []

        for page_id in expected_page_ids:
            page = raw[page_id]
            neighbors = [
                raw[i]
                for i in range(page_id - 2, page_id + 3)
                if i in raw and i != page_id
            ]
            cleaned = preprocess_page(page, neighbors)
            if not cleaned["text"].strip():
                cleaned = {"text": page["text"], "removed_artifacts": []}

            analysis = analyze_layout(page)
            page_text_for_model = _strip_single_column_liteparse_padding(
                cleaned["text"], analysis["layout"]
            )
            page_text_for_model, char_changes = sanitize_input_text(page_text_for_model)
            entry = {"page": page_id, "text": page_text_for_model}
            if char_changes:  # request copy only; OCR source files are unchanged
                artifacts.append({"page": page_id, "type": "INPUT_CHARACTER_REPLACED",
                                  "changes": char_changes[:50], "count": len(char_changes)})

            layout_metadata.append({
                "page": page_id,
                "layout": analysis["layout"],
                "metrics": analysis.get("metrics", {}),
            })

            if SEND_LAYOUT_CONTEXT and analysis["requires_layout_context"]:
                entry["layout_type"] = analysis["layout"]
                entry["layout_items"] = [
                    {
                        "id": item["id"],
                        "text": item["text"],
                        "x": item["x"],
                        "y": item["y"],
                        "w": item["w"],
                        "h": item["h"],
                    }
                    for item in analysis["items"]
                ]

            pages.append(entry)
            for artifact in cleaned["removed_artifacts"]:
                artifacts.append({"page": page_id, **artifact})

        verified_model = validate_model(MODEL, allowed_model_id=ALLOWED_MODEL)
        result["worker_version"] = "V4-continuous-k14-v41"
        result["inference_model_id"] = verified_model
        result["served_model_id"] = verified_model
        result["model"] = verified_model
        result["processing_method"] = "v4_continuous_k14_text_correction"
        result["document_sha256"] = job["document_sha256"]
        result["layout_metadata"] = layout_metadata
        result["preprocessing_artifacts"] = artifacts

        atomic_json(
            attempt_dir / "preprocessing.json",
            {"job_id": job_id, "artifacts": artifacts, "input_pages": pages},
            fsync=False,
        )

        corrected = correct_pages(
            pages, attempt_dir, usage, metrics, validate_fn=validate_output, attempt=job["attempts"]
        )
        flags = validate_output(pages, corrected)
        # Guard mathematical formulas explicitly so degraded math is routed to targeted verification/quarantine
        for cpage in corrected.get("pages", []):
            p_text = "\n".join(b.get("text", "") for b in cpage.get("blocks", []))
            math_errs = validate_latex_formulas(p_text)
            if math_errs:
                flags.append({
                    "page": cpage["page"],
                    "reason": "NEEDS_FORMULA_RECOVERY",
                    "details": math_errs[:5],
                })
        result["corrected"] = corrected

        for artifact in artifacts:
            flags.append({
                "page": artifact["page"],
                "reason": "LAYOUT_ARTIFACT_VERIFICATION",
                "artifact": artifact,
            })

        for layout in layout_metadata:
            if layout["layout"] != "SINGLE_COLUMN":
                flags.append({
                    "page": layout["page"],
                    "reason": "READING_ORDER_REVIEW",
                    "layout": layout["layout"],
                })

        result["flags"] = flags
        result["page_count"] = len(pages)
        result["status"] = "needs_recovery" if flags else "processed"

    except UnauthorizedModelError as error:
        result["error"] = f"UnauthorizedModelError: {str(error)[:160]}"
        result["fatal"] = True
        result["error_category"] = "auth_config"
        result["consume_attempt"] = False
        result["status"] = "pending"

    except RequestFailure as error:
        result["error"] = error.reason[:200]
        result["fatal"] = error.fatal
        result["error_category"] = error.category
        result["consume_attempt"] = error.consume_attempt
        result["retry_after"] = error.retry_after

        if not error.consume_attempt:
            result["status"] = "pending"
        else:
            result["status"] = "failed" if job["attempts"] >= MAX_ATTEMPTS else "pending"

    except Exception as error:
        result["error"] = f"{type(error).__name__}: {str(error)[:160]}"
        result["error_category"] = "internal"
        result["consume_attempt"] = True
        result["status"] = "failed"

    result["input_tokens"] = usage["input_tokens"]
    result["output_tokens"] = usage["output_tokens"]
    result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    result["metrics"] = dict(metrics)
    result["output_path"] = str(final_path)

    if result["status"] in {"processed", "needs_recovery"}:
        persisted = {
            k: v for k, v in result.items()
            if k not in {
                "error_category", "consume_attempt", "retry_after",
                "resumed_from_disk", "metrics",
            }
        }
        try:
            atomic_json(final_path, persisted, fsync=True)
        except (UnicodeError, ValueError, TypeError, OSError) as error:
            # Never let one unserializable result stop the worker; the raw response stays on disk.
            result["status"] = "failed" if job["attempts"] >= MAX_ATTEMPTS else "pending"
            result["error"] = f"PERSIST_ERROR:{type(error).__name__}: {str(error)[:140]}"
            result["consume_attempt"] = True
            result["output_path"] = job.get("output_path")
    else:
        if result["consume_attempt"]:
            failure_path = attempt_dir / "failure.json"
            atomic_json(failure_path, result, fsync=False)
            result["output_path"] = str(failure_path)
        else:
            result["output_path"] = job.get("output_path")

    return result


class AdaptiveConcurrency:
    """Throughput- and stability-gated adaptive concurrency controller.

    Starts at `initial_concurrency` (default 8) and ramps upward toward
    `max_concurrency` (default 48) ONLY when API stability is clean and
    measured throughput improves (or remains non-degrading).
    """

    def __init__(self, max_concurrency, initial_concurrency=INITIAL_CONCURRENCY, enabled=True):
        levels = [c for c in ALLOWED_CONCURRENCIES if c <= max_concurrency]
        if max_concurrency not in levels:
            levels.append(max_concurrency)
        init_c = min(initial_concurrency, max_concurrency)
        if init_c not in levels:
            levels.append(init_c)
        levels.sort()

        self.levels = levels
        self.index = levels.index(init_c)
        self.enabled = enabled and len(levels) > 1
        self.infra_error_times = deque()
        self.consecutive_ok = 0
        self.last_decrease = 0.0
        self.last_increase = time.monotonic()
        self.best_throughput_at_prev_level = 0.0

    @property
    def target(self):
        return self.levels[self.index]

    def record_success(self, p95_latency=None, current_pps=None):
        self.consecutive_ok += 1
        if not self.enabled or self.index >= len(self.levels) - 1:
            return False
        now = time.monotonic()
        min_jobs = max(16, self.target * 2)
        throughput_ok = (
            current_pps is None
            or self.best_throughput_at_prev_level <= 0.0
            or current_pps >= self.best_throughput_at_prev_level * 0.95
        )
        if (
            self.consecutive_ok >= min_jobs
            and (now - self.last_decrease) >= 120.0
            and (now - self.last_increase) >= 60.0
            and (p95_latency is None or p95_latency < 120.0)
            and throughput_ok
        ):
            if current_pps is not None:
                self.best_throughput_at_prev_level = max(
                    self.best_throughput_at_prev_level, current_pps
                )
            self.index += 1
            self.consecutive_ok = 0
            self.last_increase = now
            return True
        return False

    def record_infra_error(self, immediate=False):
        self.consecutive_ok = 0
        if not self.enabled or self.index <= 0:
            return False
        now = time.monotonic()
        self.infra_error_times.append(now)
        while self.infra_error_times and (now - self.infra_error_times[0]) > 60.0:
            self.infra_error_times.popleft()
        if (now - self.last_decrease) < 30.0 and not immediate:
            return False
        if immediate or len(self.infra_error_times) >= 3:
            self.index -= 1
            self.infra_error_times.clear()
            self.last_decrease = now
            self.best_throughput_at_prev_level = 0.0
            return True
        return False


def _recover_outage_failed_jobs(conn):
    healthy, status, err = check_api_health()
    if not healthy:
        print(f"SKIP outage recovery: endpoint unhealthy ({err})", flush=True)
        return 0
    cursor = conn.execute("""
        UPDATE correction_jobs
        SET status = 'pending',
            attempts = 0,
            error = NULL,
            output_path = NULL,
            updated_at = CURRENT_TIMESTAMP
        WHERE status = 'failed'
          AND error IN (
              'HTTP_404', 'HTTP_502', 'HTTP_503', 'HTTP_504',
              'HTTP_429', 'ConnectionError', 'ReadTimeout',
              'ConnectTimeout', 'Timeout'
          )
    """)
    conn.commit()
    print(
        f"Recovered {cursor.rowcount} API-outage failed jobs to pending "
        f"(endpoint health HTTP {status}).",
        flush=True,
    )
    return cursor.rowcount


def _load_cumulative_zehnmind_stats():
    if ZEHNMIND_CUMULATIVE_STATS_PATH.is_file():
        try:
            return json.loads(ZEHNMIND_CUMULATIVE_STATS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {
        "model": ALLOWED_MODEL,
        "pages": 0,
        "jobs": 0,
        "requests": 0,
        "http_200": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }


def main(
    limit,
    max_concurrency=DEFAULT_CONCURRENCY,
    initial_concurrency=INITIAL_CONCURRENCY,
    adaptive=True,
    recover_outage_failed=False,
):
    validate_model(MODEL, allowed_model_id=ALLOWED_MODEL)
    started = time.perf_counter()
    started_iso = datetime.now().isoformat(timespec="seconds")

    base_zm = _load_cumulative_zehnmind_stats()
    totals = Counter()
    api_metrics = Counter()
    recent_completions = deque(maxlen=4000)
    recent_latencies = deque(maxlen=500)

    controller = AdaptiveConcurrency(
        max_concurrency=max_concurrency,
        initial_concurrency=initial_concurrency,
        enabled=adaptive,
    )
    shutdown_requested = False
    stop_reason = None

    def _handle_signal(signum, _frame):
        nonlocal shutdown_requested
        if not shutdown_requested:
            shutdown_requested = True
            print(f"\nSignal {signum} received: draining active requests cleanly...", flush=True)
        else:
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    last_success_iso = None
    last_error_str = None
    last_error_iso = None
    backoff_until = 0.0
    consecutive_infra_errors = 0
    consecutive_bad_requests = 0
    worker_status = "RUNNING"
    last_stats_write = [0.0]

    def write_live_stats(active_count, force=False):
        now_m = time.monotonic()
        if not force and (now_m - last_stats_write[0]) < 2.0:
            return
        last_stats_write[0] = now_m

        cutoff = time.time() - 1200.0
        while recent_completions and recent_completions[0][0] < cutoff:
            recent_completions.popleft()

        payload = {
            "pid": os.getpid(),
            "status": worker_status,
            "stop_reason": stop_reason,
            "model": MODEL,
            "active_model_display": ALLOWED_MODEL_DISPLAY,
            "reported_context_window": REPORTED_CONTEXT_WINDOW,
            "worker_version": "V4-continuous-k14-v41",
            "started_at": started_iso,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "updated_epoch": round(time.time(), 3),
            "active_requests": active_count,
            "configured_concurrency": max_concurrency,
            "initial_concurrency": initial_concurrency,
            "target_concurrency": controller.target,
            "available_slots": max(0, controller.target - active_count),
            "blocked_unauthorized_requests": get_blocked_request_count(),
            "session_jobs": totals["jobs"],
            "session_pages": totals["pages"],
            "session_processed": totals["processed"],
            "session_needs_recovery": totals["needs_recovery"],
            "session_failed": totals["failed"],
            "session_retries": totals["pending"],
            "session_resumed": totals["resumed"],
            "session_input_tokens": totals["input_tokens"],
            "session_output_tokens": totals["output_tokens"],
            "zehnmind_cumulative_pages": base_zm["pages"] + totals["pages"],
            "zehnmind_cumulative_jobs": base_zm["jobs"] + totals["jobs"],
            "zehnmind_cumulative_requests": base_zm["requests"] + api_metrics["http_200"] + api_metrics["http_429"] + api_metrics["http_502"] + api_metrics["http_503"] + api_metrics["http_504"] + api_metrics["http_400"] + api_metrics["timeouts"] + api_metrics["connection_errors"],
            "zehnmind_cumulative_http_200": base_zm["http_200"] + api_metrics["http_200"],
            "zehnmind_cumulative_input_tokens": base_zm["input_tokens"] + totals["input_tokens"],
            "zehnmind_cumulative_output_tokens": base_zm["output_tokens"] + totals["output_tokens"],
            "http_200": api_metrics["http_200"],
            "http_429": api_metrics["http_429"],
            "http_502": api_metrics["http_502"],
            "http_503": api_metrics["http_503"],
            "http_504": api_metrics["http_504"],
            "http_404": api_metrics["http_404"],
            "http_400": api_metrics["http_400"],
            "timeouts": api_metrics["timeouts"],
            "connection_errors": api_metrics["connection_errors"],
            "generation_errors": api_metrics["generation_errors"],
            "last_success_at": last_success_iso,
            "last_error": last_error_str,
            "last_error_at": last_error_iso,
            "backoff_seconds_remaining": round(max(0.0, backoff_until - time.monotonic()), 1),
            "recent_completions": list(recent_completions),
        }
        try:
            atomic_json(LIVE_STATS_PATH, payload, fsync=False)
            atomic_json(
                ZEHNMIND_CUMULATIVE_STATS_PATH,
                {
                    "model": MODEL,
                    "pages": payload["zehnmind_cumulative_pages"],
                    "jobs": payload["zehnmind_cumulative_jobs"],
                    "requests": payload["zehnmind_cumulative_requests"],
                    "http_200": payload["zehnmind_cumulative_http_200"],
                    "input_tokens": payload["zehnmind_cumulative_input_tokens"],
                    "output_tokens": payload["zehnmind_cumulative_output_tokens"],
                    "updated_at": payload["updated_at"],
                },
                fsync=False,
            )
        except OSError:
            pass

    def p95_recent_latency():
        if len(recent_latencies) < 20:
            return None
        s = sorted(recent_latencies)
        return s[int(len(s) * 0.95)]

    def p95_request_latency():
        # Backend overload signal for ramp-up: per-request latency of completed
        # streams. Falls back to job latency until enough samples exist.
        samples = list(RECENT_REQUEST_LATENCIES)
        if len(samples) < 20:
            return p95_recent_latency()
        samples.sort()
        return samples[int(len(samples) * 0.95)]

    CORRECTION_OUTPUT.mkdir(parents=True, exist_ok=True)

    with connect_rw(DB) as conn:
        ready = conn.execute(
            "SELECT value FROM run_config WHERE key = 'job_inventory_ready'"
        ).fetchone()
        assert ready and ready[0] == "true"

        recovered = conn.execute("""
            UPDATE correction_jobs
            SET status = 'pending',
                attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                updated_at = CURRENT_TIMESTAMP
            WHERE status = 'running'
        """).rowcount
        conn.commit()
        if recovered:
            print(f"Recovered {recovered} interrupted running jobs to pending.", flush=True)

        if recover_outage_failed:
            _recover_outage_failed_jobs(conn)

        healthy, h_status, h_err = check_api_health()
        if not healthy:
            worker_status = "STOPPED"
            stop_reason = f"API_HEALTH_CHECK_FAILED ({h_err})"
            write_live_stats(0, force=True)
            print(f"STOP: API health check failed ({h_err})", flush=True)
            return

        print(
            f"===== ZEHNMIND V4.1 CONTINUOUS PRODUCTION WORKER STARTED =====\n"
            f"Model: {MODEL} ({ALLOWED_MODEL_DISPLAY}) | Context: {REPORTED_CONTEXT_WINDOW:,} | "
            f"Concurrency: {controller.target} -> max {max_concurrency} (adaptive={adaptive}) | "
            f"Limit: {limit or 'Unlimited'} | API health: HTTP {h_status} | "
            f"Qwen/V4: STRICTLY BLOCKED | Fallback: DISABLED",
            flush=True,
        )

        in_flight = {}
        submitted_count = 0
        no_more_jobs = False
        last_log_time = time.monotonic()
        last_disk_check = 0.0

        with ThreadPoolExecutor(max_workers=max_concurrency) as executor:
            try:
                while True:
                    now_m = time.monotonic()
                    if (now_m - last_disk_check) >= 10.0:
                        last_disk_check = now_m
                        if shutil.disk_usage(ROOT).free < MIN_FREE_DISK_BYTES:
                            stop_reason = "SSD free space below 10 GiB"
                            print(f"STOP: {stop_reason}", flush=True)
                            shutdown_requested = True
                        elif shutil.disk_usage(CORRECTION_OUTPUT).free < MIN_FREE_DISK_BYTES:
                            stop_reason = f"Correction output volume free space below 10 GiB ({CORRECTION_OUTPUT})"
                            print(f"STOP: {stop_reason}", flush=True)
                            shutdown_requested = True

                    if not shutdown_requested and backoff_until > now_m and not in_flight:
                        worker_status = "BACKOFF"
                        write_live_stats(0, force=True)
                        time.sleep(min(5.0, backoff_until - now_m))
                        continue

                    if not shutdown_requested and not no_more_jobs and now_m >= backoff_until:
                        worker_status = "RUNNING"
                        slots = controller.target - len(in_flight)
                        if limit:
                            rem = limit - submitted_count
                            slots = min(slots, rem)
                            if rem <= 0:
                                no_more_jobs = True
                                slots = 0

                        if slots > 0:
                            # Prevent dense 1-page encyclopedia volumes (e.g. ziyouz_2555.pdf)
                            # from monopolizing all 48 slots via head-of-line blocking, and
                            # serve fresh attempts (0 -> 1 -> 2) via zero-sort idx_correction_status scans (<0.5ms!).
                            in_flight_single = sum(
                                1 for j in in_flight.values() if int(j.get("page_count") or 0) <= 1
                            )
                            max_single_slots = max(2, controller.target // 12)
                            single_cap = max(0, max_single_slots - in_flight_single)

                            rows = []
                            seen_ids = set()

                            def _fetch_tier(page_clause: str, limit_n: int) -> None:
                                if limit_n <= 0:
                                    return
                                for att_val in range(MAX_ATTEMPTS):
                                    need = limit_n - sum(1 for r in rows if (int(r["page_count"] or 0) == 1) == ("= 1" in page_clause))
                                    if need <= 0:
                                        break
                                    fetched = conn.execute(f"""
                                        SELECT * FROM correction_jobs
                                        WHERE status = 'pending' AND attempts = ? AND {page_clause}
                                        ORDER BY rowid ASC LIMIT ?
                                    """, (att_val, need)).fetchall()
                                    for r in fetched:
                                        if r["job_id"] not in seen_ids:
                                            rows.append(r)
                                            seen_ids.add(r["job_id"])

                            if single_cap > 0:
                                _fetch_tier("page_count = 1", min(slots, single_cap))

                            rem_slots = slots - len(rows)
                            if rem_slots > 0:
                                for att_val in range(MAX_ATTEMPTS):
                                    need = slots - len(rows)
                                    if need <= 0:
                                        break
                                    fetched = conn.execute("""
                                        SELECT * FROM correction_jobs
                                        WHERE status = 'pending' AND attempts = ? AND page_count >= 2
                                        ORDER BY rowid ASC LIMIT ?
                                    """, (att_val, need)).fetchall()
                                    for r in fetched:
                                        if r["job_id"] not in seen_ids:
                                            rows.append(r)
                                            seen_ids.add(r["job_id"])

                            # Fallback at tail of corpus when no multi-page jobs remain
                            if len(rows) < slots:
                                for att_val in range(MAX_ATTEMPTS):
                                    need = slots - len(rows)
                                    if need <= 0:
                                        break
                                    fetched = conn.execute("""
                                        SELECT * FROM correction_jobs
                                        WHERE status = 'pending' AND attempts = ?
                                        ORDER BY rowid ASC LIMIT ?
                                    """, (att_val, need + len(seen_ids))).fetchall()
                                    for r in fetched:
                                        if r["job_id"] not in seen_ids and len(rows) < slots:
                                            rows.append(r)
                                            seen_ids.add(r["job_id"])

                            if not rows:
                                no_more_jobs = True
                            else:
                                batch = [dict(row) for row in rows]
                                for job in batch:
                                    job["attempts"] += 1
                                    conn.execute("""
                                        UPDATE correction_jobs
                                        SET status = 'running', attempts = ?,
                                            updated_at = CURRENT_TIMESTAMP
                                        WHERE job_id = ?
                                    """, (job["attempts"], job["job_id"]))
                                conn.commit()

                                for job in batch:
                                    in_flight[executor.submit(process_job, job)] = job
                                    submitted_count += 1

                    if not in_flight:
                        if shutdown_requested or no_more_jobs:
                            break
                        continue

                    write_live_stats(len(in_flight))
                    done, _ = wait(in_flight.keys(), timeout=2.0, return_when=FIRST_COMPLETED)
                    if not done:
                        continue

                    for future in done:
                        job = in_flight.pop(future)
                        try:
                            result = future.result()
                        except Exception as error:  # isolate: one job must not stop all 48 slots
                            result = {
                                "job_id": job["job_id"],
                                "status": "failed" if job["attempts"] >= MAX_ATTEMPTS else "pending",
                                "consume_attempt": True,
                                "output_path": job.get("output_path"),
                                "input_tokens": 0, "output_tokens": 0, "elapsed_seconds": 0,
                                "error": f"WORKER_EXCEPTION:{type(error).__name__}: {str(error)[:150]}",
                            }
                            print(f"[isolated] job {job['job_id'][:12]} raised {type(error).__name__}", flush=True)

                        for k, v in result.get("metrics", {}).items():
                            api_metrics[k] += v

                        new_attempts = (
                            job["attempts"]
                            if result.get("consume_attempt", True)
                            else max(0, job["attempts"] - 1)
                        )

                        conn.execute("""
                            UPDATE correction_jobs
                            SET status = ?, attempts = ?, output_path = ?,
                                input_tokens = ?, output_tokens = ?,
                                elapsed_seconds = ?, error = ?,
                                updated_at = CURRENT_TIMESTAMP
                            WHERE job_id = ?
                        """, (
                            result["status"], new_attempts, result["output_path"],
                            result["input_tokens"], result["output_tokens"],
                            result["elapsed_seconds"], result["error"], result["job_id"],
                        ))

                        totals["jobs"] += 1
                        totals[result["status"]] += 1
                        if result.get("resumed_from_disk"):
                            totals["resumed"] += 1
                        pages_done = result.get("page_count", 0)
                        totals["pages"] += pages_done
                        totals["input_tokens"] += result["input_tokens"]
                        totals["output_tokens"] += result["output_tokens"]

                        err_cat = result.get("error_category")
                        if err_cat is None:
                            consecutive_infra_errors = 0
                            consecutive_bad_requests = 0
                            last_success_iso = datetime.now().isoformat(timespec="seconds")
                            if not result.get("resumed_from_disk"):
                                lat = result["elapsed_seconds"]
                                recent_latencies.append(lat)
                                recent_completions.append((
                                    round(time.time(), 3), pages_done,
                                    result["input_tokens"], result["output_tokens"], lat,
                                ))
                            now_ep = time.time()
                            w_span = max(min(time.perf_counter() - started, 60.0), 1.0)
                            cur_pps = sum(c[1] for c in recent_completions if now_ep - c[0] <= 60.0) / w_span
                            if controller.record_success(p95_request_latency(), current_pps=cur_pps):
                                print(
                                    f"[ADAPTIVE] Concurrency increased to {controller.target} "
                                    f"(1m throughput={cur_pps:.3f} p/s)",
                                    flush=True,
                                )
                        else:
                            last_error_str = result["error"]
                            last_error_iso = datetime.now().isoformat(timespec="seconds")
                            if err_cat == "auth_config":
                                consecutive_infra_errors += 1
                                if result.get("fatal") and "UnauthorizedModelError" in (result.get("error") or ""):
                                    stop_reason = f"Model policy violation: {result['error']}"
                                    print(f"STOP: {stop_reason}", flush=True)
                                    shutdown_requested = True
                                else:
                                    ok, _, h_er = check_api_health(timeout=10)
                                    if not ok:
                                        stop_reason = f"API configuration/auth error: {result['error']} (health={h_er})"
                                        print(f"STOP: {stop_reason}", flush=True)
                                        shutdown_requested = True
                                    else:
                                        backoff_until = max(backoff_until, time.monotonic() + 10.0 + random.uniform(0, 5))
                            elif err_cat == "rate_limit":
                                consecutive_infra_errors += 1
                                delay = result.get("retry_after") or (15.0 + random.uniform(0, 5))
                                backoff_until = max(backoff_until, time.monotonic() + delay)
                                if controller.record_infra_error(immediate=True):
                                    print(f"[ADAPTIVE] HTTP 429 -> concurrency {controller.target}, pause {delay:.1f}s", flush=True)
                            elif err_cat == "transient":
                                consecutive_infra_errors += 1
                                if controller.record_infra_error(immediate=False):
                                    print(f"[ADAPTIVE] Transient errors -> concurrency {controller.target}", flush=True)
                                if consecutive_infra_errors >= 8:
                                    delay = min(120.0, 5.0 * (2 ** min(consecutive_infra_errors - 7, 5))) + random.uniform(0, 5)
                                    backoff_until = max(backoff_until, time.monotonic() + delay)
                                    print(f"[CIRCUIT BREAKER] {consecutive_infra_errors} errors; pausing {delay:.1f}s", flush=True)
                                    if consecutive_infra_errors >= 12:
                                        dns_ok, dns_detail = _check_dns_readonly()
                                        ok, h_code, h_er = check_api_health(timeout=10) if dns_ok else (False, None, dns_detail)
                                        if not ok:
                                            # Persistent automatic API/DNS outage recovery: NEVER exit permanently on transient outage,
                                            # NEVER switch models — stay in OUTAGE_WAIT until DNS + zehnmind-26b-v41 return HTTP 200!
                                            worker_status = f"OUTAGE_WAIT ({dns_detail} | API={h_er})"
                                            last_error = f"Persistent outage recovery active: DNS={dns_detail}, API={h_er}"
                                            print(f"[OUTAGE_WAIT] Entering persistent auto-recovery ({last_error})", flush=True)
                                            write_live_stats(len(in_flight), force=True)
                                            poll_attempt = 0
                                            while not shutdown_requested:
                                                poll_wait = min(60, 20 + poll_attempt * 10)
                                                for _ in range(poll_wait // 2):
                                                    if shutdown_requested:
                                                        break
                                                    time.sleep(2.0)
                                                if shutdown_requested:
                                                    break
                                                poll_attempt += 1
                                                dns_ok, dns_detail = _check_dns_readonly()
                                                if not dns_ok:
                                                    worker_status = f"OUTAGE_WAIT ({dns_detail})"
                                                    last_error = f"Waiting for DNS resolution ({dns_detail}, poll #{poll_attempt})"
                                                    write_live_stats(len(in_flight), force=True)
                                                    continue
                                                ok, h_code, h_er = check_api_health(timeout=12)
                                                if ok:
                                                    print(
                                                        f"[AUTO-RECOVERY] DNS ({dns_detail}) & {ALLOWED_MODEL} HTTP 200 restored "
                                                        f"after {poll_attempt} poll(s) — resuming production automatically!",
                                                        flush=True,
                                                    )
                                                    consecutive_infra_errors = 0
                                                    backoff_until = 0.0
                                                    controller.best_throughput_at_prev_level = 0.0
                                                    worker_status = "RUNNING"
                                                    last_error = None
                                                    write_live_stats(len(in_flight), force=True)
                                                    break
                                                worker_status = f"OUTAGE_WAIT (DNS={dns_detail} | API={h_er})"
                                                last_error = f"Waiting for {ALLOWED_MODEL} health ({h_er}, poll #{poll_attempt})"
                                                write_live_stats(len(in_flight), force=True)
                            elif err_cat == "bad_request":
                                consecutive_bad_requests += 1
                                if consecutive_bad_requests >= 8:
                                    stop_reason = f"Repeated HTTP 400 errors: {result['error']}"
                                    print(f"STOP: {stop_reason}", flush=True)
                                    shutdown_requested = True

                    conn.commit()

                    now_m = time.monotonic()
                    if (now_m - last_log_time) >= 15.0 or totals["jobs"] % 48 == 0:
                        last_log_time = now_m
                        elapsed = max(time.perf_counter() - started, 0.001)
                        now_ep = time.time()
                        p60 = sum(c[1] for c in recent_completions if now_ep - c[0] <= 60.0)
                        print(
                            f"Jobs: {totals['jobs']:,} | Pages: {totals['pages']:,} | "
                            f"Active: {len(in_flight)}/{controller.target} | "
                            f"Proc: {totals['processed']:,} | Recov: {totals['needs_recovery']:,} | "
                            f"Fail: {totals['failed']:,} | Retry: {totals['pending']:,} | "
                            f"1m p/s: {p60/max(min(elapsed, 60.0), 1):.3f} | "
                            f"Avg p/s: {totals['pages']/elapsed:.3f}",
                            flush=True,
                        )

            except KeyboardInterrupt:
                stop_reason = "KeyboardInterrupt"
                print("\nImmediate interrupt: restoring unfinished running jobs...", flush=True)
            finally:
                if in_flight:
                    for fut, job in list(in_flight.items()):
                        if fut.done():
                            try:
                                result = fut.result()
                                new_att = (
                                    job["attempts"]
                                    if result.get("consume_attempt", True)
                                    else max(0, job["attempts"] - 1)
                                )
                                conn.execute("""
                                    UPDATE correction_jobs
                                    SET status = ?, attempts = ?, output_path = ?,
                                        input_tokens = ?, output_tokens = ?,
                                        elapsed_seconds = ?, error = ?,
                                        updated_at = CURRENT_TIMESTAMP
                                    WHERE job_id = ?
                                """, (
                                    result["status"], new_att, result["output_path"],
                                    result["input_tokens"], result["output_tokens"],
                                    result["elapsed_seconds"], result["error"], result["job_id"],
                                ))
                            except Exception:
                                pass
                        else:
                            fut.cancel()
                            conn.execute("""
                                UPDATE correction_jobs
                                SET status = 'pending',
                                    attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                                    updated_at = CURRENT_TIMESTAMP
                                WHERE job_id = ? AND status = 'running'
                            """, (job["job_id"],))
                    conn.commit()
                worker_status = "STOPPED"
                write_live_stats(0, force=True)

    print("\n===== PRODUCTION SUMMARY =====")
    print(json.dumps(dict(totals), indent=2))
    print("API Metrics:", json.dumps(dict(api_metrics), indent=2))
    print("Elapsed:", round(time.perf_counter() - started, 2))


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--initial-concurrency", type=int, default=INITIAL_CONCURRENCY)
    parser.add_argument("--no-adaptive", action="store_true")
    parser.add_argument("--recover-outage-failed", action="store_true")
    args = parser.parse_args()

    assert args.limit >= 0
    if not 1 <= args.initial_concurrency <= args.concurrency <= CORRECTION_SLOTS:
        parser.error(f"require 1 <= initial concurrency <= concurrency <= {CORRECTION_SLOTS}")

    with exclusive_lock(LOCK):
        main(
            limit=args.limit,
            max_concurrency=args.concurrency,
            initial_concurrency=args.initial_concurrency,
            adaptive=not args.no_adaptive,
            recover_outage_failed=args.recover_outage_failed,
        )


if __name__ == "__main__":
    cli()
