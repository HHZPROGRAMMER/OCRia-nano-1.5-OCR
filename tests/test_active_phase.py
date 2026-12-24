import sqlite3
import tempfile
import unittest
from pathlib import Path

from uzbek_corpus.pipeline.active_phase import MilestoneTracker, build_active_phase


class ActivePhaseTest(unittest.TestCase):
    def _tracker(self, folder, frozen):
        snap, prod = Path(folder) / "snap.sqlite", Path(folder) / "prod.sqlite"
        with sqlite3.connect(snap) as conn:
            conn.execute("CREATE TABLE snapshot_pages (document_sha256, page, job_id)")
            conn.executemany("INSERT INTO snapshot_pages VALUES (?,?,?)", frozen)
        with sqlite3.connect(prod) as conn:
            conn.execute("CREATE TABLE correction_jobs (job_id, document_sha256, page_ids, page_count, status, output_path)")
            conn.executemany("INSERT INTO correction_jobs VALUES (?,?,?,?,?,?)", [
                ("m1", "a", "[1, 2]", 2, "needs_recovery", "x"),
                ("a1", "a", "[3, 4]", 2, "processed", "x"),
                ("a2", "b", "[1]", 1, "needs_recovery", None),
                ("a3", "b", "[2, 3]", 2, "pending", None),
            ])
        tracker = MilestoneTracker(snap, prod)
        tracker.load()
        return tracker

    STATUS = {"needs_recovery": (2, 3), "processed": (1, 2), "pending": (1, 2)}

    def test_excludes_milestone_and_balances(self):
        with tempfile.TemporaryDirectory() as folder:
            tracker = self._tracker(folder, [("a", 1, "m1"), ("a", 2, "m1")])
            phase = build_active_phase(tracker, self.STATUS, 4, 2, 7, 1.0)
        self.assertEqual((phase["total_pages"], phase["processed_pages"], phase["remaining_pages"]), (5, 2, 3))
        self.assertEqual((phase["clean_pages"], phase["recovery_required_pages"], phase["no_output_pages"]), (2, 1, 1))
        self.assertEqual(phase["remaining_pages"], phase["pending_pages"] + phase["no_output_pages"])

    def test_identity_mismatch_withholds_figures(self):
        with tempfile.TemporaryDirectory() as folder:
            tracker = self._tracker(folder, [("a", 1, "m1"), ("a", 9, "m1")])
            phase = build_active_phase(tracker, self.STATUS, 4, 2, 7, 1.0)
        self.assertFalse(phase["available"])


if __name__ == "__main__":
    unittest.main()
