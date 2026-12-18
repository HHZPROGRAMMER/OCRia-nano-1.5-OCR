import argparse
import json
import os
import shutil
import sqlite3
import statistics
import threading
import time

from collections import deque
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from uzbek_corpus.config import (
    DB, FINAL_DATASET_DIR as FINAL_DIR, LIVE_STATS_PATH as LIVE_STATS,
    ROOT, TOTAL_OCR_PAGES, TOTAL_UNIQUE_PAGES,
)
STALL_THRESHOLD_SEC = 180.0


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


def _estimate_storage_metrics(conn, corrected_pages):
    sample_rows = conn.execute("""
        SELECT page_count, output_path
        FROM correction_jobs
        WHERE status IN ('processed', 'needs_recovery', 'validated')
          AND output_path IS NOT NULL
        ORDER BY updated_at DESC
        LIMIT 40
    """).fetchall()

    total_bytes = 0
    total_pages = 0
    for page_count, out_path in sample_rows:
        if not out_path:
            continue
        job_dir = Path(out_path).parent
        if not job_dir.is_dir():
            continue
        job_bytes = 0
        try:
            for fp in job_dir.rglob("*"):
                if fp.is_file():
                    job_bytes += fp.stat().st_size
        except OSError:
            continue
        if job_bytes > 0 and page_count:
            total_bytes += job_bytes
            total_pages += page_count

    if total_pages == 0:
        return None, None, None

    bytes_per_page = total_bytes / total_pages
    db_gib = DB.stat().st_size / (1024**3) if DB.is_file() else 0.0
    consumed_gib = (bytes_per_page * corrected_pages) / (1024**3) + db_gib
    projected_gib = (bytes_per_page * TOTAL_OCR_PAGES) / (1024**3) + db_gib
    return bytes_per_page, consumed_gib, projected_gib


def _query_db():
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=15) as conn:
        status_rows = conn.execute("""
            SELECT status, COUNT(*), COALESCE(SUM(page_count), 0)
            FROM correction_jobs
            GROUP BY status
        """).fetchall()

        corrected_jobs, corrected_pages, total_in_tok, total_out_tok = conn.execute("""
            SELECT
                COUNT(*),
                COALESCE(SUM(page_count), 0),
                COALESCE(SUM(input_tokens), 0),
                COALESCE(SUM(output_tokens), 0)
            FROM correction_jobs
            WHERE status IN ('processed', 'needs_recovery', 'validated')
              AND output_path IS NOT NULL
        """).fetchone()

        retry_jobs = conn.execute("""
            SELECT COUNT(*)
            FROM correction_jobs
            WHERE status = 'pending' AND attempts > 0
        """).fetchone()[0]

        first_done_ts, last_done_ts = conn.execute("""
            SELECT MIN(updated_at), MAX(updated_at)
            FROM correction_jobs
            WHERE status IN ('processed', 'needs_recovery', 'validated')
              AND output_path IS NOT NULL
        """).fetchone()

        recent_lats = [
            r[0] for r in conn.execute("""
                SELECT elapsed_seconds
                FROM correction_jobs
                WHERE status IN ('processed', 'needs_recovery', 'validated')
                  AND output_path IS NOT NULL
                  AND elapsed_seconds IS NOT NULL
                ORDER BY updated_at DESC
                LIMIT 500
            """).fetchall()
        ]

        rec_rows = conn.execute("""
            SELECT status, COUNT(*)
            FROM recovery_jobs
            GROUP BY status
        """).fetchall()

        last_err_row = conn.execute("""
            SELECT error, updated_at
            FROM correction_jobs
            WHERE error IS NOT NULL
              AND status IN ('failed', 'pending')
            ORDER BY updated_at DESC
            LIMIT 1
        """).fetchone()

        return {
            "status_map": {s: (j, p) for s, j, p in status_rows},
            "corrected_jobs": corrected_jobs or 0,
            "corrected_pages": corrected_pages or 0,
            "total_in_tok": total_in_tok or 0,
            "total_out_tok": total_out_tok or 0,
            "retry_jobs": retry_jobs or 0,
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


def collect_snapshot(history, storage_cache):
    db_info = _query_db()
    live = _read_live_stats()
    now_mono = time.monotonic()
    now_epoch = time.time()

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

    if (now_mono - storage_cache["ts"]) >= 120.0 or storage_cache["bpp"] is None:
        with sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=15) as conn:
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
    active_req = running_jobs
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
            active_req = live.get("active_requests", running_jobs)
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

    return {
        "status": prod_status,
        "pid": worker_pid if live_fresh else None,
        "model": live.get("model", "qwen4-35b") if live else "qwen4-35b",
        "worker_version": live.get("worker_version", "V4") if live_fresh else "legacy",
        "total_ocr_pages": TOTAL_OCR_PAGES,
        "total_unique_pages": TOTAL_UNIQUE_PAGES,
        "corrected_pages": corrected_pages,
        "corrected_jobs": db_info["corrected_jobs"],
        "remaining_pages": remaining_pages,
        "progress_percent": round(progress, 4),
        "active_requests": active_req,
        "configured_concurrency": conf_conc,
        "available_slots": avail_slots,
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
            "recovery_queue": f"{rec_done:,} candidates / {rec_total:,} queued tasks",
            "final_validated": f"{validated_pages:,} / {TOTAL_OCR_PAGES:,}",
            "final_export": _check_final_shards(),
        },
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
        f"Model:                   {snap['model']}",
        "",
        f"[{bar}] {snap['progress_percent']:.4f}%",
        "",
        f"Total OCR pages:         {snap['total_ocr_pages']:,} (of {snap['total_unique_pages']:,} unique PDF pages)",
        f"Successfully corrected:  {snap['corrected_pages']:,} ({snap['corrected_jobs']:,} jobs)",
        f"Remaining:               {snap['remaining_pages']:,}",
        f"Progress:                {snap['progress_percent']:.4f}%",
        "",
        f"Active requests:         {snap['active_requests']}",
        f"Configured concurrency:  {snap['configured_concurrency'] if snap['configured_concurrency'] is not None else 'N/A'}",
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
        "",
        f"Last successful request: {snap['last_success']}",
        f"Last error:              {snap['last_error']}",
        f"Last update:             {snap['updated_at']}",
        "=" * 64,
    ]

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
      <div class="sub" id="meta">Model: qwen4-35b • Connecting...</div>
    </div>
    <div style="display:flex;align-items:center;gap:10px;">
      <span class="pill"><span class="dot" id="dot"></span><span id="status">LOADING</span></span>
      <button id="toggleBtn" onclick="togglePause()">Pause</button>
    </div>
  </header>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;">
      <div>
        <span class="kpi-big" id="donePages">—</span>
        <span class="kpi-sub"> / <span id="totalPages">2,111,344</span> pages corrected</span>
      </div>
      <div class="kpi-big" style="color:var(--accent)" id="pct">0.0000%</div>
    </div>
    <div class="bar-bg"><div class="bar-fill" id="bar"></div></div>
    <div class="footer">
      <span>Remaining: <strong id="remPages">—</strong></span>
      <span>Session elapsed: <strong id="sessTime">—</strong></span>
      <span>Total span: <strong id="prodSpan">—</strong></span>
      <span>ETA remaining: <strong id="etaRem">—</strong> (<span id="etaTs">—</span>)</span>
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
      <div class="kpi-title">Concurrency & Jobs</div>
      <div class="kpi-big"><span id="activeReq">—</span> <span style="font-size:16px;color:var(--muted)">/ <span id="confConc">—</span> slots</span></div>
      <div class="kpi-sub">Available slots: <strong id="availSlots">—</strong></div>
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
    <div class="kpi-title">Pipeline Stages</div>
    <table>
      <tr><td>1. OCR Available</td><td id="st1">—</td></tr>
      <tr><td>2. Qwen Corrected</td><td id="st2">—</td></tr>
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
const fmt = n => (n === null || n === undefined) ? 'N/A' : Number(n).toLocaleString();
const fmtF = (n, d=3, s='') => (n === null || n === undefined) ? 'N/A' : Number(n).toFixed(d) + s;

function togglePause() {
  paused = !paused;
  document.getElementById('toggleBtn').textContent = paused ? 'Resume' : 'Pause';
}

function drawSpark(arr) {
  const svg = document.getElementById('spark');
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
  if (paused) return;
  try {
    const res = await fetch('/api/metrics', {cache: 'no-store'});
    const d = await res.json();
    document.getElementById('status').textContent = d.status;
    const dot = document.getElementById('dot');
    dot.className = 'dot' + (d.status.startsWith('RUNNING') ? '' : (d.status.startsWith('BACKOFF') ? ' warn' : ' err'));
    document.getElementById('meta').textContent = `Model: ${d.model} • Worker: ${d.worker_version}${d.pid ? ' (PID ' + d.pid + ')' : ''}`;

    document.getElementById('donePages').textContent = fmt(d.corrected_pages);
    document.getElementById('totalPages').textContent = fmt(d.total_ocr_pages);
    document.getElementById('pct').textContent = d.progress_percent.toFixed(4) + '%';
    document.getElementById('bar').style.width = Math.min(100, d.progress_percent) + '%';
    document.getElementById('remPages').textContent = fmt(d.remaining_pages);
    document.getElementById('sessTime').textContent = d.timing.session_elapsed;
    document.getElementById('prodSpan').textContent = d.timing.total_prod_elapsed;
    document.getElementById('etaRem').textContent = d.timing.eta_remaining;
    document.getElementById('etaTs').textContent = d.timing.eta_timestamp;

    const tp = d.throughput;
    document.getElementById('tp5m').textContent = fmtF(tp.m5 ?? tp.m1 ?? tp.session, 3, ' p/s');
    document.getElementById('tpDay').textContent = `${fmt(tp.pages_per_day)} pages/day • ${fmt(tp.pages_per_hour)} pages/hr`;
    document.getElementById('tpCur').textContent = fmtF(tp.current, 3, ' p/s');
    document.getElementById('tp1m').textContent = fmtF(tp.m1, 3, ' p/s');
    document.getElementById('tp5mRow').textContent = fmtF(tp.m5, 3, ' p/s');
    document.getElementById('tp15m').textContent = fmtF(tp.m15, 3, ' p/s');
    document.getElementById('tpSess').textContent = fmtF(tp.session, 3, ' p/s');
    drawSpark(tp.sparkline_30s);

    document.getElementById('activeReq').textContent = fmt(d.active_requests);
    document.getElementById('confConc').textContent = fmt(d.configured_concurrency);
    document.getElementById('availSlots').textContent = fmt(d.available_slots);
    document.getElementById('pendingJobs').textContent = fmt(d.pending_jobs);
    document.getElementById('failedJobs').textContent = fmt(d.failed_jobs);
    document.getElementById('retryJobs').textContent = fmt(d.retry_jobs);
    document.getElementById('recPages').textContent = `${fmt(d.needs_recovery_pages)} (${fmt(d.needs_recovery_jobs)} jobs)`;
    document.getElementById('procPages').textContent = fmt(d.processed_pages);
    document.getElementById('valPages').textContent = fmt(d.validated_pages);

    document.getElementById('outTps').textContent = fmtF(d.tokens.output_per_sec, 1, ' tok/s');
    document.getElementById('inTps').textContent = fmtF(d.tokens.input_per_sec, 1);
    document.getElementById('totInTok').textContent = fmt(d.tokens.total_input);
    document.getElementById('totOutTok').textContent = fmt(d.tokens.total_output);
    document.getElementById('latAvg').textContent = fmtF(d.latency.avg, 2, 's');
    document.getElementById('latP50').textContent = fmtF(d.latency.p50, 2, 's');
    document.getElementById('latP95').textContent = `${fmtF(d.latency.p95, 2, 's')} / ${fmtF(d.latency.p99, 2, 's')}`;

    document.getElementById('http200').textContent = fmt(d.http.http_200);
    document.getElementById('httpErr').textContent = `${fmt(d.http.http_429)} / ${fmt(d.http.http_502)}`;
    document.getElementById('netErr').textContent = `${fmt(d.http.timeouts)} / ${fmt(d.http.connection_errors)}`;
    document.getElementById('ssdFree').textContent = fmtF(d.storage.ssd_free_gib, 2, ' GiB');
    document.getElementById('storUsed').textContent = fmtF(d.storage.consumed_gib, 2, ' GiB');
    document.getElementById('storProj').textContent = fmtF(d.storage.projected_gib, 2, ' GiB');

    document.getElementById('st1').textContent = d.stages.ocr_available;
    document.getElementById('st2').textContent = d.stages.qwen_corrected;
    document.getElementById('st3').textContent = d.stages.recovery_queue;
    document.getElementById('st4').textContent = d.stages.final_validated;
    document.getElementById('st5').textContent = d.stages.final_export;

    document.getElementById('lastOk').textContent = d.last_success;
    document.getElementById('lastErr').textContent = d.last_error;
    document.getElementById('updatedAt').textContent = d.updated_at;
  } catch (e) {
    document.getElementById('status').textContent = 'DISCONNECTED';
    document.getElementById('dot').className = 'dot err';
  }
}

refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


def run_web_server(host, port):
    history = deque(maxlen=180)
    storage_cache = {"ts": 0.0, "bpp": None, "consumed_gib": None, "proj_gib": None}
    cache_lock = threading.Lock()
    cached = {"ts": 0.0, "body": b"{}"}

    def get_cached_json():
        with cache_lock:
            now = time.monotonic()
            if (now - cached["ts"]) >= 2.0:
                snap = collect_snapshot(history, storage_cache)
                cached["body"] = json.dumps(snap, ensure_ascii=False).encode("utf-8")
                cached["ts"] = now
            return cached["body"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/api/metrics"):
                body = get_cached_json()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Live web monitor listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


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
