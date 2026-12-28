import json
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from uzbek_corpus.pipeline import dashboard_data as dd
from uzbek_corpus.pipeline.monitor import DASHBOARD_HTML_PATH


class HistoryTest(unittest.TestCase):
    def test_rates_gaps_and_open_interval(self):
        d = dd.DashboardData()
        now = 1_800_000_000.0
        d.coverage = {"jobs": now - 120, "requests": now - 120}
        d._add_job(now - 40, 30, 3000, 1500)
        d._add_job(now - 1, 999, 0, 0)  # interval still open
        with mock.patch.object(dd.time, "time", return_value=now):
            s = d.history(300)["series"]
        self.assertNotIn(999 / 15, s["pages_s"])
        self.assertIn(2.0, s["pages_s"])
        self.assertIsNone(s["pages_s"][0])       # before coverage: unknown, not zero
        self.assertEqual(s["pages_s"][-1], 0)    # covered and idle: a real zero
        self.assertTrue(all(v is None for v in s["lat_avg"] + s["ssd_used"]))

    def test_jobs_sharing_a_timestamp_are_all_counted_once(self):
        d = dd.DashboardData()
        live = {"recent_completions": [[100.5, 4, 1, 1, 9.0], [100.5, 3, 1, 1, 9.0]]}
        with mock.patch.object(d, "_live", return_value=live):
            d._poll_live()
            d._poll_live()
        self.assertEqual(sum(b[0] for b in d.jobs.values()), 7)

    def test_audit_tail_is_incremental_and_ignores_partial_lines(self):
        def line(status, **kw):
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
            return json.dumps({"timestamp_utc": stamp, "direction": "outbound_inference", "status": status, **kw})
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp, "audit.jsonl")
            log.write_text(line("success", latency_sec=5) + "\n" + line("conn_error")[:20])
            d = dd.DashboardData()
            with mock.patch.object(dd, "API_AUDIT_PATH", log):
                d._poll_audit()
                log.write_text(log.read_text()[:-20] + line("conn_error") + "\n"
                               + line("http_error", http_status=502) + "\n")
                d._poll_audit()
                d._poll_audit()
            total = {k: sum(b[k] for b in d.reqs.values()) for k in ("conn", "h5xx", "h429")}
            self.assertEqual(total, {"conn": 1, "h5xx": 1, "h429": 0})
            self.assertEqual(sum(len(b["lat"]) for b in d.reqs.values()), 1)


class OutputsTest(unittest.TestCase):
    def test_pages_flags_and_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "result.json")
            path.write_text(json.dumps({
                "flags": [{"page": 7, "reason": "NUMBER_REVIEW"}, {"page": 7, "reason": "NUMBER_REVIEW"}],
                "corrected": {"pages": [
                    {"page": 7, "blocks": [{"type": "paragraph", "text": "<b>Oʻzbek</b>"}]},
                    {"page": 8, "blocks": [{"type": "paragraph", "text": "ikkinchi"}]}]}}))
            d = dd.DashboardData()
            d.recent.append(("j1", "zz", "S", "/x/book.pdf", "needs_recovery", str(path), 9.5, 1000, 2))
            first = d.latest_outputs(5)["items"][0]
            self.assertEqual((first["page"], first["flags"], first["text"]), (7, ["NUMBER_REVIEW"], "<b>Oʻzbek</b>"))
            self.assertEqual([i["page"] for i in d.latest_outputs(5, "IKKINCHI")["items"]], [8])
            self.assertEqual(d.latest_outputs(5, "absent")["items"], [])


class PageTest(unittest.TestCase):
    def test_ids_are_unique_and_every_updated_id_exists(self):
        html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
        ids = re.findall(r'\bid="([\w-]+)"', html)
        self.assertEqual(len(ids), len(set(ids)))
        used = set(re.findall(r"set(?:Text|Width|Dot)\('([\w-]+)'", html))
        self.assertEqual(used - set(ids), set())


if __name__ == "__main__":
    unittest.main()
