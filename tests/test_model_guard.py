"""Offline mocked-transport security tests for Uzbek Corpus fail-closed model guard.

Verifies zero network transmission for qwen4-35b, zehnmind-26b-v4, zehnmind-26b,
unknown models, environment overrides, fallback payloads, and GuardedSession.
"""

import os
import unittest
from unittest.mock import MagicMock, patch

from uzbek_corpus.config import ALLOWED_MODEL, MODEL, load_api_config
from uzbek_corpus.model_guard import (
    GuardedSession,
    UnauthorizedModelError,
    get_blocked_request_count,
    reset_blocked_request_count,
    set_audit_path,
    validate_model,
    validate_outgoing_payload,
)


class TestProductionModelGuard(unittest.TestCase):
    def setUp(self):
        set_audit_path(None)
        reset_blocked_request_count()

    def test_config_locked_to_zehnmind_v41(self):
        self.assertEqual(ALLOWED_MODEL, "zehnmind-26b-v41")
        self.assertEqual(MODEL, "zehnmind-26b-v41")

    def test_env_override_cannot_enable_qwen(self):
        load_api_config.cache_clear()
        with patch.dict(os.environ, {"MODEL_NAME": "qwen4-35b"}, clear=False):
            cfg = load_api_config()
            self.assertEqual(cfg["model"], "zehnmind-26b-v41")
            self.assertFalse(cfg["qwen_requests_allowed"])
            self.assertFalse(cfg["zehnmind_v4_allowed"])
            self.assertFalse(cfg["model_fallback_allowed"])
            self.assertTrue(cfg["fail_closed"])

    def test_prohibited_models_rejected_locally(self):
        for bad in (
            "qwen4-35b",
            "QWEN4-35B",
            "qwen-2.5",
            "zehnmind-26b-v4",
            "zehnmind-26b",
            "other-model",
            "",
            None,
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(UnauthorizedModelError):
                    validate_model(bad)
        self.assertEqual(get_blocked_request_count(), 8)

    def test_allowed_model_accepted(self):
        self.assertEqual(validate_model("zehnmind-26b-v41"), "zehnmind-26b-v41")
        self.assertEqual(get_blocked_request_count(), 0)

    def test_fallback_keys_rejected(self):
        for key in ("fallback_model", "fallback_models", "models", "route"):
            with self.assertRaises(UnauthorizedModelError):
                validate_outgoing_payload({"model": ALLOWED_MODEL, key: "qwen4-35b"})

    def test_guarded_session_blocks_before_transport(self):
        sess = GuardedSession(allowed_model_id=ALLOWED_MODEL)
        with patch("requests.Session.request") as mock_super_req:
            for bad_model in ("qwen4-35b", "zehnmind-26b-v4", "zehnmind-26b", ""):
                with self.assertRaises(UnauthorizedModelError):
                    sess.post(
                        "http://127.0.0.1:9999/v1/chat/completions",
                        json={"model": bad_model, "messages": []},
                    )
            # Even raw JSON string body is blocked
            with self.assertRaises(UnauthorizedModelError):
                sess.post(
                    "http://127.0.0.1:9999/v1/chat/completions",
                    data='{"model": "qwen4-35b", "messages": []}',
                )
            # Zero network calls reached requests.Session.request!
            self.assertEqual(mock_super_req.call_count, 0)

            # Authorized model passes through to mocked transport
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_super_req.return_value = mock_resp
            resp = sess.post(
                "http://127.0.0.1:9999/v1/chat/completions",
                json={"model": ALLOWED_MODEL, "messages": []},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(mock_super_req.call_count, 1)


if __name__ == "__main__":
    unittest.main()
