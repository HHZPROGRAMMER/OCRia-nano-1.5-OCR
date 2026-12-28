"""Read-only telemetry for the web dashboard: history, slots, volumes, recent outputs.

Every series is built from records the pipeline already writes. Nothing here takes a
lock, writes to a production database or sends a model request. The only file written
is the dashboard's own storage-sample log, because no component records disk usage.
"""

import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from array import array
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from uzbek_corpus.config import (
    API_AUDIT_PATH,
    DB,
    LEGACY_CORRECTION_OUTPUT,
    LIVE_STATS_PATH,
    MIN_FREE_DISK_BYTES,
    ROOT,
)
from uzbek_corpus.inference_concurrency import TOTAL_SLOTS

GIB = 1024**3
SSD_RESERVE_GIB = 100  # operator policy; the worker's own hard stop is MIN_FREE_DISK_BYTES
NVME_ROOT = Path("/home/intern/OCRia_Production_Storage")
STORAGE_LOG = NVME_ROOT / "dashboard_telemetry" / "storage_history.jsonl"
CORRECTION_UNIT = "ocr-corpus-correction"
HISTORY_SEC = 86400
BUCKET = 15
RANGES = {300: 15, 900: 30, 3600: 60, 21600: 300, 86400: 600}  # range -> point spacing (s)
DONE = ("processed", "needs_recovery", "validated")
_DONE_SQL = "('processed','needs_recovery','validated')"
_ACTIVE_RE = re.compile(r"Active: (\d+)/(\d+)")


def _ro():
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=10)
    conn.execute("PRAGMA query_only=ON")
    return conn


def _pct(vals, q):
    return vals[min(len(vals) - 1, int(len(vals) * q))] if vals else None


def _round(v, n=2):
    return None if v is None else round(v, n)


def slot_states():
    """Per-slot state from held file locks, without competing for them."""
    directory = ROOT / "checkpoints" / "inference_slots"
    inodes, states = {}, ["missing"] * TOTAL_SLOTS
    for i in range(TOTAL_SLOTS):
        try:
            st = (directory / f"{i:02d}.lock").stat()
        except OSError:
            continue
        inodes[os.major(st.st_dev), os.minor(st.st_dev), st.st_ino] = i
        states[i] = "free"
    with open("/proc/locks") as locks:
        for line in locks:
            f = line.split()
            if f[1:4] != ["FLOCK", "ADVISORY", "WRITE"]:
                continue
            major, minor, inode = f[5].split(":")
            i = inodes.get((int(major, 16), int(minor, 16), int(inode)))
            if i is not None:
                states[i] = "active"
    return states


def _job_sizes(out_path):
    """(logical, allocated) bytes for one job directory, including its attempts."""
    logical = allocated = 0
    base = os.path.dirname(out_path)
    for cur, _, files in os.walk(base):
        allocated += os.stat(cur).st_blocks * 512
        for name in files:
            st = os.stat(os.path.join(cur, name))
            logical += st.st_size
            allocated += st.st_blocks * 512
    return logical, allocated


class DashboardData:
    def __init__(self):
        self.lock = threading.Lock()
        self.jobs = {}      # bucket -> [pages, input tokens, output tokens]
        self.reqs = {}      # bucket -> {"lat": array, conn, timeout, h429, h5xx, aborts}
        self.conc = {}      # bucket -> [active sum, samples, last target]
        self.disk = {}      # bucket -> (ssd used, nvme used) bytes
        self.coverage = {}
        self.errors = {}
        self.outputs = {}
        self.recent = deque(maxlen=200)
        self._running = set()
        self._last_completion = 0.0
        self._last_journal = 0.0
        self._audit_offset = None
        self._cache = {}
        self._text_cache = {}

    # ---- collection -------------------------------------------------------
    def start(self):
        threading.Thread(target=self._loop, name="dashboard-telemetry", daemon=True).start()
        threading.Thread(target=self._output_size_loop, name="dashboard-sizes", daemon=True).start()

    def _guard(self, name, fn):
        try:
            fn()
            self.errors.pop(name, None)
        except Exception as err:
            self.errors[name] = f"{type(err).__name__}: {str(err)[:120]}"

    def _loop(self):
        self._load_disk_log()
        next_disk = next_journal = 0.0
        while True:
            now = time.time()
            if now >= next_disk:
                self._guard("storage", self._sample_disk)
                next_disk = now + 60
            if "jobs" not in self.coverage:
                self._guard("jobs", self._backfill_jobs)
            self._guard("live", self._poll_live)
            self._guard("requests", self._poll_audit)
            if now >= next_journal:
                self._guard("concurrency", self._poll_journal)
                next_journal = now + 60
            self._guard("outputs", self._poll_outputs)
            self._prune()
            time.sleep(4)

    def _live(self):
        return json.loads(LIVE_STATS_PATH.read_text(encoding="utf-8"))

    def _add_job(self, ts, pages, tok_in, tok_out):
        b = self.jobs.setdefault(int(ts // BUCKET), [0, 0, 0])
        b[0] += pages
        b[1] += tok_in or 0
        b[2] += tok_out or 0

    def _backfill_jobs(self):
        """One checkpoint read at startup; live worker telemetry takes over from there."""
        now = time.time()
        cutoff = now - HISTORY_SEC
        try:
            done = self._live().get("recent_completions") or []
        except (OSError, ValueError):
            done = []
        handover = done[0][0] if done and done[0][0] > cutoff else now
        with _ro() as conn:
            rows = conn.execute(
                f"""SELECT job_id, CAST(strftime('%s', updated_at) AS INTEGER) AS t,
                           page_count, input_tokens, output_tokens
                    FROM correction_jobs
                    WHERE status IN {_DONE_SQL} AND output_path IS NOT NULL
                      AND updated_at >= datetime(?, 'unixepoch')""",
                (int(cutoff),),
            ).fetchall()
        rows.sort(key=lambda r: r[1])
        with self.lock:
            for _, t, pages, tok_in, tok_out in rows:
                if t < handover:
                    self._add_job(t, pages, tok_in, tok_out)
            self._last_completion = handover - 0.0005
            self.coverage["jobs"] = cutoff
        self._remember([r[0] for r in rows[-self.recent.maxlen:]])

    def _poll_live(self):
        done = self._live().get("recent_completions") or []
        with self.lock:
            # Jobs can share a millisecond, so advance the marker only after the whole list.
            new = [c for c in done if c[0] > self._last_completion]
            for c in new:
                self._add_job(c[0], c[1], c[2], c[3])
            if new:
                self._last_completion = max(c[0] for c in new)

    def _poll_audit(self):
        size = API_AUDIT_PATH.stat().st_size
        first = self._audit_offset is None or size < self._audit_offset
        cutoff = time.time() - HISTORY_SEC
        with API_AUDIT_PATH.open("rb") as f:
            if first:
                span = 32 << 20
                while True:  # widen the tail until it reaches back a full day
                    start = max(0, size - span)
                    f.seek(start)
                    if start:
                        f.readline()
                    begin = f.tell()
                    oldest = self._audit_time(f.readline())
                    if start == 0 or (oldest and oldest <= cutoff):
                        break
                    span *= 2
                self._audit_offset = begin
                self.coverage["requests"] = max(cutoff, oldest or cutoff)
            f.seek(self._audit_offset)
            while True:
                chunk = f.read(8 << 20)
                end = chunk.rfind(b"\n") + 1
                if not end:
                    break
                with self.lock:
                    for line in chunk[:end].splitlines():
                        self._add_request(line, cutoff)
                self._audit_offset += end
                f.seek(self._audit_offset)

    @staticmethod
    def _audit_time(line):
        try:
            return datetime.fromisoformat(json.loads(line)["timestamp_utc"]).timestamp()
        except (ValueError, KeyError, TypeError):
            return None

    def _add_request(self, line, cutoff):
        try:
            r = json.loads(line)
            ts = datetime.fromisoformat(r["timestamp_utc"]).timestamp()
        except (ValueError, KeyError, TypeError):
            return
        if ts < cutoff or r.get("direction") != "outbound_inference":
            return
        b = self.reqs.setdefault(int(ts // BUCKET), {
            "lat": array("f"), "conn": 0, "timeout": 0, "h429": 0, "h5xx": 0, "aborts": 0,
        })
        status, code = r.get("status"), r.get("http_status")
        if status == "success":
            b["lat"].append(r.get("latency_sec") or 0.0)
        elif status == "conn_error":
            b["conn"] += 1
        elif status == "timeout":
            b["timeout"] += 1
        elif status == "stream_aborted_loop":
            b["aborts"] += 1
        elif code == 429:
            b["h429"] += 1
        elif code and code >= 500:
            b["h5xx"] += 1

    def _poll_journal(self):
        """The worker logs 'Active: used/target' about every 15 s; no other record of it exists."""
        since = self._last_journal or time.time() - HISTORY_SEC
        out = subprocess.run(
            ["journalctl", "-u", CORRECTION_UNIT, "--since", f"@{int(since)}",
             "-o", "short-unix", "--no-pager", "-q"],
            capture_output=True, text=True, timeout=60,
        ).stdout
        with self.lock:
            for line in out.splitlines():
                m = _ACTIVE_RE.search(line)
                if not m:
                    continue
                ts = float(line.split(None, 1)[0])
                if ts <= self._last_journal:
                    continue
                self.coverage.setdefault("concurrency", ts)
                b = self.conc.setdefault(int(ts // BUCKET), [0, 0, 0])
                b[0] += int(m[1])
                b[1] += 1
                b[2] = int(m[2])
                self._last_journal = ts

    def _load_disk_log(self):
        cutoff = time.time() - HISTORY_SEC
        try:
            with STORAGE_LOG.open("rb") as f:
                f.seek(max(0, STORAGE_LOG.stat().st_size - 300_000))
                lines = f.read().splitlines()
        except OSError:
            return
        for line in lines:
            try:
                t, ssd, nvme = json.loads(line)
            except (ValueError, TypeError):
                continue
            if t >= cutoff:
                self.coverage.setdefault("storage", t)
                self.disk[int(t // BUCKET)] = (ssd, nvme)

    def _sample_disk(self):
        now = int(time.time())
        ssd, nvme = shutil.disk_usage(ROOT), shutil.disk_usage(NVME_ROOT)
        with self.lock:
            self.coverage.setdefault("storage", now)
            self.disk[now // BUCKET] = (ssd.used, nvme.used)
        STORAGE_LOG.parent.mkdir(exist_ok=True)
        with STORAGE_LOG.open("a") as f:
            f.write(json.dumps([now, ssd.used, nvme.used]) + "\n")

    def _prune(self):
        now = time.time()
        oldest = int((now - HISTORY_SEC) // BUCKET)
        with self.lock:
            for series in (self.jobs, self.reqs, self.conc, self.disk):
                for k in [k for k in series if k < oldest]:
                    del series[k]

    # ---- recent outputs ---------------------------------------------------
    _META = ("job_id, document_sha256, source, pdf_path, status, output_path, elapsed_seconds, "
             "CAST(strftime('%s', updated_at) AS INTEGER) AS t, page_count")

    def _lookup(self, conn, job_ids):
        marks = ",".join("?" * len(job_ids))
        return conn.execute(
            f"SELECT {self._META} FROM correction_jobs WHERE job_id IN ({marks})", job_ids
        ).fetchall()

    def _remember(self, job_ids):
        if not job_ids:
            return
        with _ro() as conn:
            rows = self._lookup(conn, job_ids)
        rows = sorted((r for r in rows if r[4] in DONE and r[5]), key=lambda r: r[7])
        with self.lock:
            known = {r[0] for r in self.recent}
            self.recent.extend(r for r in rows if r[0] not in known)

    def _poll_outputs(self):
        """Follow the indexed 'running' rows; a job that leaves the set is looked up by key."""
        with _ro() as conn:
            running = {r[0] for r in conn.execute(
                "SELECT job_id FROM correction_jobs WHERE status = 'running'")}
        finished = list(self._running - running)
        self._running = running
        self._remember(finished)

    def _pages(self, row):
        """Per-page plain text and flags for one job, parsed once."""
        job_id, sha, source, pdf, status, path, elapsed, t, count = row
        key = (job_id, t)
        if key in self._text_cache:
            return self._text_cache[key]
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        flags = {}
        for f in data.get("flags") or []:
            detail = (f.get("artifact") or {}).get("type") if isinstance(f.get("artifact"), dict) else None
            label = f"{f.get('reason')} ({detail})" if detail else str(f.get("reason"))
            page_flags = flags.setdefault(f.get("page"), [])
            if label not in page_flags:
                page_flags.append(label)
        pages = [{
            "key": f"{job_id}:{p['page']}:{t}",
            "job_id": job_id, "document": sha, "source": source,
            "pdf": os.path.basename(pdf or ""), "pdf_path": pdf, "page": p["page"],
            "completed_epoch": t, "job_latency_sec": elapsed, "job_pages": count,
            "status": status, "flags": flags.get(p["page"], []),
            "text": "\n\n".join(b.get("text", "") for b in p.get("blocks", [])),
            "output_path": path, "volume": "NVMe" if path.startswith(str(NVME_ROOT)) else "SSD",
        } for p in (data.get("corrected") or {}).get("pages", [])]
        if len(self._text_cache) >= 400:
            for old in list(self._text_cache)[:200]:
                self._text_cache.pop(old, None)
        self._text_cache[key] = pages
        return pages

    def latest_outputs(self, limit=10, query=""):
        limit = limit if limit in (5, 10, 25, 50) else 10
        query = query.strip().lower()[:200]
        with self.lock:
            rows = list(self.recent)[::-1]
        scope = f"the {len(rows)} most recently completed jobs"
        if re.fullmatch(r"[0-9a-f]{8,64}", query):  # document id: indexed range lookup
            with _ro() as conn:
                found = conn.execute(
                    f"""SELECT {self._META} FROM correction_jobs
                        WHERE document_sha256 >= ? AND document_sha256 < ? LIMIT 100""",
                    (query, query + "g"),
                ).fetchall()
            found = [r for r in found if r[4] in DONE and r[5]]
            if found:
                rows = sorted(found, key=lambda r: -r[7])
                scope = "completed jobs of the matching document (first 100)"
        items = []
        for row in rows:
            for page in self._pages(row):
                if query and not any(query in str(page[k]).lower() for k in
                                     ("text", "document", "job_id", "pdf", "source", "flags")):
                    continue
                items.append(page)
                if len(items) >= limit:
                    return {"items": items, "scope": scope}
        return {"items": items, "scope": scope}

    # ---- storage ----------------------------------------------------------
    def _output_size_loop(self):
        while True:
            self._guard("output_sizes", self._estimate_outputs)
            time.sleep(900)

    def _estimate_outputs(self):
        """Mean size of a random sample of job directories times the exact job count."""
        groups = {"nvme": (str(NVME_ROOT), 200), "ssd": (str(LEGACY_CORRECTION_OUTPUT), 60)}
        counts, picks = dict.fromkeys(groups, 0), {name: [] for name in groups}
        with _ro() as conn:
            for (path,) in conn.execute(
                    f"SELECT output_path FROM correction_jobs WHERE status IN {_DONE_SQL} AND output_path IS NOT NULL"):
                for name, (prefix, n) in groups.items():
                    if path.startswith(prefix):  # reservoir sample: uniform, constant memory
                        counts[name] += 1
                        if len(picks[name]) < n:
                            picks[name].append(path)
                        elif (j := random.randrange(counts[name])) < n:
                            picks[name][j] = path
                        break
        result = {}
        for name in groups:
            sizes = []
            for p in picks[name]:
                try:
                    sizes.append(_job_sizes(p))
                except OSError:
                    continue
            if sizes:
                scale = counts[name] / len(sizes) / GIB
                result[name] = {
                    "jobs": counts[name], "sampled_jobs": len(sizes),
                    "logical_gib": round(sum(s[0] for s in sizes) * scale, 2),
                    "allocated_gib": round(sum(s[1] for s in sizes) * scale, 2),
                }
        self.outputs = result

    def storage(self, worker_pid):
        directory = None
        if worker_pid:  # the worker's own setting, not this process's environment
            try:
                env = Path(f"/proc/{worker_pid}/environ").read_bytes().split(b"\0")
                prefix = b"UZBEK_CORPUS_CORRECTION_OUTPUT="
                directory = next((e[len(prefix):].decode() for e in env if e.startswith(prefix)),
                                 str(LEGACY_CORRECTION_OUTPUT))
            except OSError:
                pass

        def volume(path):
            u = shutil.disk_usage(path)
            return {"total_gib": round(u.total / GIB, 1), "used_gib": round(u.used / GIB, 1),
                    "free_gib": round(u.free / GIB, 2)}

        ssd, nvme = volume(ROOT), volume(NVME_ROOT)
        hard = MIN_FREE_DISK_BYTES / GIB
        ssd.update(reserve_gib=SSD_RESERVE_GIB, hard_stop_gib=hard, mount=str(ROOT),
                   status="critical" if ssd["free_gib"] < 2 * hard
                   else "warning" if ssd["free_gib"] < SSD_RESERVE_GIB else "ok",
                   outputs=self.outputs.get("ssd"))
        nvme.update(hard_stop_gib=hard, mount=str(NVME_ROOT),
                    status="critical" if nvme["free_gib"] < 2 * hard else "ok",
                    outputs=self.outputs.get("nvme"))
        return {"ssd": ssd, "nvme": nvme, "output_directory": directory}

    # ---- API --------------------------------------------------------------
    def snapshot_extra(self, worker_pid):
        """Extra fields for /api/metrics."""
        now_b = int(time.time() // BUCKET)
        with self.lock:
            lat = sorted(v for k, b in self.reqs.items() if k >= now_b - 60 for v in b["lat"])
            hour = [b[0] for k, b in self.jobs.items() if now_b - 240 <= k < now_b]
        try:
            live = self._live()
        except (OSError, ValueError):
            live = {}
        return {
            "request_latency": {
                "window_sec": 900, "requests": len(lat),
                "avg": _round(sum(lat) / len(lat)) if lat else None,
                "p50": _round(_pct(lat, .5)), "p95": _round(_pct(lat, .95)), "p99": _round(_pct(lat, .99)),
            },
            "pages_last_hour": sum(hour) if "jobs" in self.coverage else None,
            "slots": slot_states(),
            "adaptive_target": live.get("target_concurrency"),
            "generation_errors": live.get("generation_errors"),
            "backoff_sec": live.get("backoff_seconds_remaining"),
            "worker_started_at": live.get("started_at"),
            "storage_detail": self.storage(worker_pid),
            "telemetry_errors": dict(self.errors),
        }

    def history(self, span, since=0.0):
        """Closed points only, so an unfinished interval never shows as a drop."""
        span = span if span in RANGES else 900
        step = RANGES[span]
        now = time.time()
        end = int((now - 6) // step)
        start = max(int((now - span) // step) + 1, int(since // step) + 1)
        cache_key = (span, start, end)
        cached = self._cache.get(cache_key)
        if cached and now - cached[0] < 10:
            return cached[1]
        ratio = step // BUCKET
        keys = ("t", "pages_s", "in_s", "out_s", "lat_avg", "lat_p95", "active", "target",
                "conn", "timeout", "h429", "h5xx", "aborts", "ssd_used", "nvme_used")
        out = {k: [] for k in keys}
        with self.lock:
            coverage = dict(self.coverage)

            def covered(name, t):
                return name in coverage and t >= coverage[name] - step

            for point in range(start, end):
                t = point * step
                ks = range(point * ratio, (point + 1) * ratio)
                out["t"].append(t)
                jobs = [self.jobs[k] for k in ks if k in self.jobs]
                ok = covered("jobs", t)
                for i, name in enumerate(("pages_s", "in_s", "out_s")):
                    out[name].append(round(sum(j[i] for j in jobs) / step, 3) if ok else None)
                reqs = [self.reqs[k] for k in ks if k in self.reqs]
                lat = sorted(v for r in reqs for v in r["lat"])
                out["lat_avg"].append(_round(sum(lat) / len(lat)) if lat else None)
                out["lat_p95"].append(_round(_pct(lat, .95)))
                ok = covered("requests", t)
                for name in ("conn", "timeout", "h429", "h5xx", "aborts"):
                    out[name].append(sum(r[name] for r in reqs) if ok else None)
                conc = [self.conc[k] for k in ks if k in self.conc]
                n = sum(c[1] for c in conc)
                out["active"].append(round(sum(c[0] for c in conc) / n, 1) if n else None)
                out["target"].append(min(c[2] for c in conc) if n else None)
                disk = [self.disk[k] for k in ks if k in self.disk]
                out["ssd_used"].append(round(disk[-1][0] / GIB, 3) if disk else None)
                out["nvme_used"].append(round(disk[-1][1] / GIB, 3) if disk else None)
        result = {"range": span, "step": step, "now": now, "coverage": coverage, "series": out}
        if len(self._cache) > 40:
            self._cache.clear()
        self._cache[cache_key] = (now, result)
        return result
