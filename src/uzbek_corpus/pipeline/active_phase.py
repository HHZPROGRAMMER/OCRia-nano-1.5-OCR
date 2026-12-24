"""Read-only split of live correction progress into the delivered milestone and the active phase.

Milestone membership is the frozen snapshot manifest (`snapshot_pages`). It is matched page by
page against the production checkpoint once, in a background thread. After that, only the status
of the milestone jobs is re-read. Active-phase figures are live corpus totals minus those jobs.
"""

import json
import sqlite3
import threading
import time
from collections import defaultdict
from pathlib import Path

DONE = ("processed", "needs_recovery", "validated")
RECHECK_SEC = 600.0
RETRY_SEC = 60.0
V5_METADATA = Path("/mnt/external_ssd/Uzbek_Corpus_1M_Delivery/metadata/v5/metadata.json")
# Recorded from a read-only `lakectl fs stat` and `lakectl log`. The dashboard never contacts lakeFS.
LAKEFS_DELIVERY = {
    "status": "DELIVERED",
    "uri": "lakefs://llm/hasan-uzbek-corpus-v5/cpt/v5_2026_12_24/",
    "commit": "f6d59d4bd8ee384c71da28081ab96f62dc705ead1e1c5439b9c00d8db18595bf",
    "committed_at": "2026-12-24 16:32:16 +05",
    "verified_on": "2026-12-24",
}


def _connect(path):
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    conn.execute("PRAGMA query_only=ON")
    return conn


def load_membership(snapshot_db):
    """Return {job_id: {(document, page), ...}} from the frozen manifest."""
    pages = defaultdict(set)
    conn = _connect(snapshot_db)
    try:
        for job, doc, page in conn.execute("SELECT job_id, document_sha256, page FROM snapshot_pages"):
            pages[job].add((doc, page))
    finally:
        conn.close()
    return dict(pages)


def verify_membership(production_db, membership):
    """Count frozen pages whose identity matches the production checkpoint exactly."""
    matched = 0
    conn = _connect(production_db)
    try:
        for job, doc, ids in conn.execute("SELECT job_id, document_sha256, page_ids FROM correction_jobs"):
            frozen = membership.get(job)
            if frozen is not None and frozen == {(doc, int(p)) for p in json.loads(ids)}:
                matched += len(frozen)
    finally:
        conn.close()
    return matched


def milestone_status(production_db, job_ids):
    """Return live (jobs, pages) per status for milestone jobs, plus those with corrected output."""
    status = defaultdict(lambda: [0, 0])
    corrected = [0, 0]
    conn = _connect(production_db)
    try:
        for job, st, count, has_out in conn.execute(
            "SELECT job_id, status, page_count, (output_path IS NOT NULL AND output_path != '') FROM correction_jobs"
        ):
            if job not in job_ids:
                continue
            status[st][0] += 1
            status[st][1] += count
            if st in DONE and has_out:
                corrected[0] += 1
                corrected[1] += count
    finally:
        conn.close()
    return {"status": {k: tuple(v) for k, v in status.items()}, "corrected": tuple(corrected)}


class MilestoneTracker:
    """Keeps the milestone's page accounting current without blocking the metrics collector."""

    def __init__(self, snapshot_db, production_db):
        self.snapshot_db, self.production_db = snapshot_db, production_db
        self.data = None
        self.error = None
        self._thread = None

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="milestone-tracker", daemon=True)
            self._thread.start()

    def load(self):
        membership = load_membership(self.snapshot_db)
        self._pages = sum(map(len, membership.values()))
        self._matched = verify_membership(self.production_db, membership)
        self._jobs = frozenset(membership)
        self.refresh()

    def refresh(self):
        self.data = {
            "frozen_pages": self._pages,
            "matched_pages": self._matched,
            "identity_verified": self._pages > 0 and self._matched == self._pages,
            "jobs": len(self._jobs),
            **milestone_status(self.production_db, self._jobs),
        }
        self.error = None

    def _loop(self):
        while True:
            try:
                self.load() if self.data is None else self.refresh()
            except (OSError, sqlite3.Error, ValueError) as err:
                self.error = f"{type(err).__name__}: {str(err)[:120]}"
            time.sleep(RECHECK_SEC if self.error is None else RETRY_SEC)


def build_active_phase(tracker, status_map, corrected_pages, corrected_jobs, total_pages, eta_rate):
    """Live corpus totals minus verified milestone jobs."""
    data = tracker.data
    if not data or not data["identity_verified"]:
        reason = tracker.error or ("MILESTONE_IDENTITY_MISMATCH" if data else "VERIFYING_MILESTONE_PAGES")
        return {"available": False, "reason": reason}

    def pages(st):
        return status_map.get(st, (0, 0))[1] - data["status"].get(st, (0, 0))[1]

    def jobs(st):
        return status_map.get(st, (0, 0))[0] - data["status"].get(st, (0, 0))[0]

    total = total_pages - data["frozen_pages"]
    done = corrected_pages - data["corrected"][1]
    remaining = total - done
    return {
        "available": True,
        "total_pages": total,
        "processed_pages": done,
        "processed_jobs": corrected_jobs - data["corrected"][0],
        "remaining_pages": remaining,
        "progress_percent": round(done / total * 100.0, 4) if total else 0.0,
        "clean_pages": pages("processed"),
        "recovery_required_pages": pages("needs_recovery"),
        "final_validated_pages": pages("validated"),
        # Counted as remaining: jobs closed for recovery without any corrected output.
        "no_output_pages": sum(map(pages, DONE)) - done,
        "pending_pages": pages("pending"),
        "running_pages": pages("running"),
        "failed_pages": pages("failed"),
        "pending_jobs": jobs("pending"),
        "eta_sec": round(remaining / eta_rate) if eta_rate else None,
    }


_v5_cache = {"mtime": None, "data": {}}


def milestone_card(tracker):
    """Delivered milestone facts, read from the V5 manifest and the frozen snapshot."""
    try:
        mtime = V5_METADATA.stat().st_mtime
        if mtime != _v5_cache["mtime"]:
            _v5_cache.update(data=json.loads(V5_METADATA.read_text(encoding="utf-8")), mtime=mtime)
    except (OSError, ValueError):
        pass
    meta, data = _v5_cache["data"], tracker.data or {}
    return {
        "frozen_pages": data.get("frozen_pages", meta.get("frozen_snapshot_pages")),
        "matched_pages": data.get("matched_pages"),
        "identity_verified": data.get("identity_verified"),
        "represented_pages": meta.get("snapshot_pages_represented_in_jsonl"),
        "sections": meta.get("jsonl_rows"),
        "training_tokens": meta.get("actual_training_tokens"),
        "dataset_sha256": meta.get("dataset_sha256"),
        "lakefs": LAKEFS_DELIVERY,
    }
