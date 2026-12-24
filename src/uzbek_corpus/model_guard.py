"""Centralized fail-closed API request model guard for Uzbek Pretraining Corpus.

Policy (non-negotiable):
  - ALLOWED_MODEL = "zehnmind-26b-v41" (exact match only)
  - QWEN_REQUESTS_ALLOWED = False
  - ZEHNMIND_V4_ALLOWED = False
  - MODEL_FALLBACK_ALLOWED = False
  - AUTOMATIC_MODEL_SWITCHING = False
  - FAIL_CLOSED = True

Every outgoing chat/completions HTTP payload is validated immediately before any
network socket is opened. Unauthorized models raise UnauthorizedModelError locally
with zero network transmission.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from uzbek_corpus.inference_concurrency import reserve_inference_slot

ALLOWED_MODEL = "zehnmind-26b-v41"
ALLOWED_MODEL_DISPLAY = "ZehnMind-26B V4.1"
QWEN_REQUESTS_ALLOWED = False
ZEHNMIND_V4_ALLOWED = False
MODEL_FALLBACK_ALLOWED = False
AUTOMATIC_MODEL_SWITCHING = False
FAIL_CLOSED = True

BLOCKED_MODELS = frozenset(
    {
        "qwen4-35b",
        "Qwen4-35B",
        "Qwen4-35B-A3B",
        "Qwen4-35B-A3B-NVFP4",
        "Qwen4-35B-A3B-FP8",
        "zehnmind-26b",
        "zehnmind-26b-v4",
    }
)
FORBIDDEN_ROUTING_KEYS = (
    "fallback_model",
    "fallback_models",
    "models",
    "route",
    "auto_switch",
)


class UnauthorizedModelError(RuntimeError):
    """Raised before network I/O if an outgoing request targets an unauthorized model."""


_STATS_LOCK = threading.Lock()
_BLOCKED_COUNT = 0
_AUDIT_PATH: Path | None = None


def set_audit_path(path: Path | None) -> None:
    global _AUDIT_PATH
    with _STATS_LOCK:
        _AUDIT_PATH = Path(path) if path is not None else None


def get_blocked_request_count() -> int:
    with _STATS_LOCK:
        return _BLOCKED_COUNT


def reset_blocked_request_count() -> None:
    global _BLOCKED_COUNT
    with _STATS_LOCK:
        _BLOCKED_COUNT = 0


def _record_blocked(model_id: Any, reason: str) -> None:
    global _BLOCKED_COUNT
    with _STATS_LOCK:
        _BLOCKED_COUNT += 1
        ap = _AUDIT_PATH
    if ap is not None:
        try:
            ap.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "event": "blocked_unauthorized_request",
                "requested_model": repr(model_id),
                "allowed_model": ALLOWED_MODEL,
                "reason": reason,
            }
            with ap.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass


def validate_model(model_id: Any, allowed_model_id: str = ALLOWED_MODEL) -> str:
    """Enforce exact model allowlist matching (fail-closed)."""
    if not isinstance(allowed_model_id, str) or not allowed_model_id.strip():
        _record_blocked(model_id, "missing_allowed_model")
        raise UnauthorizedModelError("Authorized model is not configured (fail-closed)")

    if allowed_model_id != ALLOWED_MODEL:
        _record_blocked(model_id, "allowlist_drift")
        raise UnauthorizedModelError(
            f"Allowlist drift rejected: {allowed_model_id!r} != {ALLOWED_MODEL!r}"
        )

    if not isinstance(model_id, str) or not model_id:
        _record_blocked(model_id, "missing_model_id")
        raise UnauthorizedModelError(f"Missing or invalid model identifier: {model_id!r}")

    if model_id != model_id.strip():
        _record_blocked(model_id, "whitespace_model_id")
        raise UnauthorizedModelError(
            f"Model identifier contains leading/trailing whitespace: {model_id!r}"
        )

    if "qwen" in model_id.casefold():
        _record_blocked(model_id, "qwen_prohibited")
        raise UnauthorizedModelError(
            f"Qwen inference requests are strictly prohibited: {model_id!r}"
        )

    if model_id in BLOCKED_MODELS:
        _record_blocked(model_id, "explicitly_blocked_model")
        raise UnauthorizedModelError(
            f"Model identifier is strictly prohibited: {model_id!r}"
        )

    if model_id != allowed_model_id:
        _record_blocked(model_id, "not_in_allowlist")
        raise UnauthorizedModelError(
            f"Unauthorized inference model: {model_id!r} (only {allowed_model_id!r} allowed)"
        )

    return model_id


def validate_outgoing_payload(
    payload: Any,
    allowed_model_id: str = ALLOWED_MODEL,
) -> dict[str, Any]:
    """Validate an outgoing chat/completions JSON payload before HTTP transmission."""
    if not isinstance(payload, dict):
        _record_blocked(None, "non_dict_payload")
        raise UnauthorizedModelError("Outgoing inference payload must be a dict")

    validate_model(payload.get("model"), allowed_model_id=allowed_model_id)

    for key in FORBIDDEN_ROUTING_KEYS:
        if key in payload:
            _record_blocked(payload.get("model"), f"forbidden_key:{key}")
            raise UnauthorizedModelError(f"Forbidden fallback/routing key in payload: {key!r}")

    return payload


class GuardedSession(requests.Session):
    """requests.Session enforcing fail-closed model validation before every inference POST."""

    def __init__(self, allowed_model_id: str = ALLOWED_MODEL, *, correction: bool = False) -> None:
        super().__init__()
        self.allowed_model_id = validate_model(allowed_model_id)
        self.correction = correction

    def request(self, method: str, url: str, *args: Any, **kwargs: Any) -> requests.Response:
        if str(method).upper() != "POST":
            return super().request(method, url, *args, **kwargs)

        payload = kwargs.get("json")
        if payload is None and kwargs.get("data") is not None:
            raw_data = kwargs["data"]
            if isinstance(raw_data, (bytes, bytearray)):
                raw_data = raw_data.decode("utf-8", errors="replace")
            if isinstance(raw_data, str):
                try:
                    payload = json.loads(raw_data)
                except ValueError:
                    payload = None
        validate_outgoing_payload(payload, allowed_model_id=self.allowed_model_id)

        try:
            slot = reserve_inference_slot(correction=self.correction)
        except OSError as error:
            raise requests.ConnectionError("Unable to reserve corpus inference capacity") from error
        try:
            kwargs["allow_redirects"] = False
            response = super().request(method, url, *args, **kwargs)
            if kwargs.get("stream"):
                # The streaming callers close the response on completion and on error.
                close_response = response.close

                def close_stream():
                    try:
                        close_response()
                    finally:
                        slot.close()

                response.close = close_stream
            else:
                slot.close()
            return response
        except BaseException:
            slot.close()
            raise
