import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from uzbek_corpus.pipeline import correction_worker as cw


class CorrectionOutputLocationTest(unittest.TestCase):
    def test_env_override_and_default(self):
        code = "from uzbek_corpus import config as c; print(c.CORRECTION_OUTPUT); print(c.LEGACY_CORRECTION_OUTPUT)"
        env = dict(os.environ, PYTHONPATH="src")
        env.pop("UZBEK_CORPUS_CORRECTION_OUTPUT", None)
        out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).split()
        self.assertEqual(out[0], out[1])  # rollback: no env var -> legacy SSD location
        env["UZBEK_CORPUS_CORRECTION_OUTPUT"] = "/tmp/new_out"
        out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).split()
        self.assertEqual(out[0], "/tmp/new_out")
        self.assertNotEqual(out[0], out[1])

    def test_resume_from_legacy_location_without_request(self):
        job_id = "abcdef0123"
        with tempfile.TemporaryDirectory() as tmp:
            legacy, new = Path(tmp, "legacy"), Path(tmp, "new")
            legacy_result = legacy / job_id[:2] / job_id / "result.json"
            legacy_result.parent.mkdir(parents=True)
            legacy_result.write_text(json.dumps({
                "job_id": job_id, "status": "processed",
                "corrected": {"pages": [{"page": 3, "blocks": []}]},
            }))
            job = {"job_id": job_id, "page_ids": "[3]", "attempts": 0, "document_sha256": "x",
                   "source": "s", "pdf_path": "p", "ocr_json_path": "/nonexistent"}
            stub = mock.Mock()
            with mock.patch.object(cw, "CORRECTION_OUTPUT", new), \
                 mock.patch.object(cw, "LEGACY_CORRECTION_OUTPUT", legacy), \
                 mock.patch.object(cw, "get_schema_validator", return_value=stub), \
                 mock.patch.object(cw, "correct_pages", side_effect=AssertionError("no request")):
                result = cw.process_job(job)
            self.assertTrue(result["resumed_from_disk"])
            self.assertEqual(result["output_path"], str(legacy_result))
            self.assertFalse(any(new.rglob("*")))

    def test_request_latency_buffer_is_bounded(self):
        from uzbek_corpus.qwen_client import RECENT_REQUEST_LATENCIES
        self.assertEqual(RECENT_REQUEST_LATENCIES.maxlen, 500)


if __name__ == "__main__":
    unittest.main()
