import json
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone

import jsonschema

from uzbek_corpus.loop_detection import detect_loop
from uzbek_corpus.text_integrity import output_unicode_problems
import requests
from requests.adapters import HTTPAdapter

from uzbek_corpus.config import (
    ALLOWED_MODEL,
    API_AUDIT_PATH,
    MAX_TOKENS,
    load_api_config,
    load_prompt,
    load_schema,
)
from uzbek_corpus.model_guard import (
    GuardedSession,
    UnauthorizedModelError,
    validate_model,
    validate_outgoing_payload,
)
from uzbek_corpus.storage import atomic_json

_LOCAL = threading.local()
# Per-request latency of completed (non-aborted) HTTP 200 streams. Used by the
# adaptive controller as its backend-overload signal; job latency also includes
# in-job retries and splits, which are not backend overload.
RECENT_REQUEST_LATENCIES = deque(maxlen=500)
_AUDIT_LOCK = threading.Lock()
# Genuine degeneration loop detectors (NEVER false-trigger on 10-space indentation,
# Markdown table separators `|---|`, ToC dot leaders `......`, or fill-in blanks `______`!)
_TRUE_WORD_LOOP_RE = re.compile(r"([A-Za-z0-9\u0400-\u052F\u0600-\u06FF]{2,12})\1{9,}")
_TRUE_WS_LOOP_RE = re.compile(r"(?:[ \t\r\n]|\\n|\\t){120,}")
_TRUE_PHRASE_LOOP_RE = re.compile(r"([^\s]{12,64})\1{7,}")
# Multi-word phrase repetition WITH spaces (starts with real letter/digit so NEVER matches
# table borders |---|, ToC dot leaders ......, fill blanks ______, or indentation!)
_TRUE_MULTIWORD_LOOP_RE = re.compile(r"([A-Za-z0-9\u0400-\u052F\u0600-\u06FF][^\"{}\n]{11,90})\1{4,}")


def has_true_degeneration_loop(text: str) -> str | None:
    """Return loop reason string if text contains a genuine runaway loop, else None."""
    if not text or len(text) < 120:
        return None
    if _TRUE_WS_LOOP_RE.search(text):
        return "WHITESPACE_RUNAWAY_LOOP"
    if _TRUE_WORD_LOOP_RE.search(text):
        return "TOKEN_REPETITION_LOOP"
    if _TRUE_PHRASE_LOOP_RE.search(text):
        return "PHRASE_REPETITION_LOOP"
    if _TRUE_MULTIWORD_LOOP_RE.search(text):
        return "MULTIWORD_PHRASE_LOOP"
    return None


def _append_inference_audit(model_id, served_model, http_status, status_str, latency_sec, in_tok, out_tok, finish_reason=None, error=None):
    try:
        API_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "direction": "outbound_inference",
            "requested_model": model_id,
            "served_model": served_model,
            "http_status": http_status,
            "status": status_str,
            "latency_sec": round(latency_sec, 4),
            "input_tokens": int(in_tok or 0),
            "output_tokens": int(out_tok or 0),
            "finish_reason": finish_reason,
            "error": str(error)[:200] if error else None,
        }
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with _AUDIT_LOCK:
            with API_AUDIT_PATH.open("a", encoding="utf-8") as f:
                f.write(line)
    except OSError:
        pass


def get_session(*, correction=False):
    """Return a thread-local pooled GuardedSession enforcing ZehnMind V4.1 allowlist."""
    session_attr = "correction_session" if correction else "session"
    session = getattr(_LOCAL, session_attr, None)
    if session is None:
        api = load_api_config()
        session = GuardedSession(allowed_model_id=ALLOWED_MODEL, correction=correction)
        adapter = HTTPAdapter(
            pool_connections=2,
            pool_maxsize=4,
            max_retries=0,
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update({
            "Authorization": f"Bearer {api['api_key']}",
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        })
        setattr(_LOCAL, session_attr, session)
    return session


def check_api_health(timeout=15):
    """Probe /v1/models to verify endpoint availability, auth, and exact ALLOWED_MODEL presence."""
    api = load_api_config()
    try:
        resp = requests.get(
            api["models_url"],
            headers={"Authorization": f"Bearer {api['api_key']}"},
            timeout=timeout,
            allow_redirects=False,
        )
        if resp.status_code == 200:
            try:
                data = resp.json()
                ids = [m.get("id") for m in (data.get("data") or [])]
                if ALLOWED_MODEL not in ids:
                    return False, 200, f"MODEL_UNAVAILABLE:{ALLOWED_MODEL}"
            except ValueError:
                pass
            return True, 200, None
        return False, resp.status_code, f"HTTP_{resp.status_code}"
    except requests.RequestException as err:
        return False, None, type(err).__name__


class RequestFailure(Exception):
    def __init__(
        self,
        reason,
        category="generation",
        split=False,
        fatal=False,
        consume_attempt=True,
        http_status=None,
        retry_after=None,
    ):
        super().__init__(reason)
        self.reason = reason
        self.category = category
        self.split = split
        self.fatal = fatal
        self.consume_attempt = consume_attempt
        self.http_status = http_status
        self.retry_after = retry_after


def parse_retry_after(header_value):
    if not header_value:
        return None
    try:
        val = float(header_value)
        if val > 0:
            return min(max(val, 5.0), 120.0)
    except ValueError:
        pass
    return None


def classify_http_400(body_text):
    lowered = (body_text or "").lower()
    context_hints = (
        "maximum context length",
        "context_length",
        "max_tokens",
        "too many tokens",
        "token limit",
        "exceeds the model",
    )
    if any(hint in lowered for hint in context_hints):
        return RequestFailure(
            "HTTP_400_CONTEXT_LENGTH",
            category="bad_request",
            split=True,
            fatal=False,
            consume_attempt=True,
            http_status=400,
        )

    config_hints = (
        "model not found",
        "does not exist",
        "invalid_api_key",
        "json_schema",
        "response_format",
        "unsupported",
    )
    if any(hint in lowered for hint in config_hints):
        return RequestFailure(
            "HTTP_400_CONFIG",
            category="auth_config",
            split=False,
            fatal=True,
            consume_attempt=False,
            http_status=400,
        )

    return RequestFailure(
        "HTTP_400_PAYLOAD",
        category="bad_request",
        split=True,
        fatal=False,
        consume_attempt=True,
        http_status=400,
    )


def request_qwen(pages, directory, label, usage, metrics, validate_fn, depth=0, attempt=1):
    api = load_api_config()
    model_id = validate_model(api["model"], allowed_model_id=ALLOWED_MODEL)
    input_chars = sum(len(p.get("text") or "") for p in pages)
    # Tighter safe dynamic ceiling: Uzbek text is ~0.50-0.58 tok/char, so 0.85x + 2048 gives
    # ~1.7x-2.0x faithful output headroom while cutting worst-case runaway loop latency in half.
    dyn_max_tokens = min(MAX_TOKENS, max(4096, int(input_chars * 0.85) + 2048))
    max_expected_out_chars = max(5500, int(input_chars * 2.25) + 1500)
    loop_source = "\n".join(p.get("text") or "" for p in pages)  # LOOP-v2: repeats present in the source are not loops
    is_retry = (depth > 0) or (attempt >= 2)
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": load_prompt()},
            {
                "role": "user",
                "content": json.dumps({"pages": pages}, ensure_ascii=False),
            },
        ],
        "temperature": 0.0,
        "repetition_penalty": 1.10 if is_retry else 1.05,
        "presence_penalty": 0.30 if is_retry else 0.0,
        "max_tokens": dyn_max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ocr_restoration",
                "strict": True,
                "schema": load_schema(),
            },
        },
    }
    validate_outgoing_payload(payload, allowed_model_id=ALLOWED_MODEL)

    t_req0 = time.perf_counter()
    try:
        response = get_session(correction=True).post(
            api["chat_url"],
            json=payload,
            timeout=(15, 240),
            allow_redirects=False,
            stream=True,
        )
    except UnauthorizedModelError:
        raise
    except requests.Timeout as error:
        metrics["timeouts"] += 1
        _append_inference_audit(model_id, None, None, "timeout", time.perf_counter() - t_req0, 0, 0, error=type(error).__name__)
        raise RequestFailure(
            type(error).__name__,
            category="transient",
            consume_attempt=False,
        ) from error
    except requests.RequestException as error:
        metrics["connection_errors"] += 1
        _append_inference_audit(model_id, None, None, "conn_error", time.perf_counter() - t_req0, 0, 0, error=type(error).__name__)
        raise RequestFailure(
            type(error).__name__,
            category="transient",
            consume_attempt=False,
        ) from error

    status = response.status_code

    if status == 200:
        metrics["http_200"] += 1
    else:
        req_lat = time.perf_counter() - t_req0
        body_snippet = ""
        try:
            body_snippet = response.text[:1000]
        except Exception:
            pass
        response.close()
        metrics[f"http_{status}"] += 1
        _append_inference_audit(model_id, None, status, "http_error", req_lat, 0, 0, error=f"HTTP_{status}")

        if status == 429:
            raise RequestFailure(
                "HTTP_429",
                category="rate_limit",
                consume_attempt=False,
                http_status=429,
                retry_after=parse_retry_after(response.headers.get("Retry-After")),
            )

        if status in {401, 403, 404}:
            raise RequestFailure(
                f"HTTP_{status}",
                category="auth_config",
                fatal=True,
                consume_attempt=False,
                http_status=status,
            )

        if status == 400:
            raise classify_http_400(body_snippet)

        raise RequestFailure(
            f"HTTP_{status}",
            category="transient",
            consume_attempt=False,
            http_status=status,
        )

    # Consume SSE stream with immediate in-flight whitespace/repetition abort
    chunks = []
    tail_buf = ""
    finish_reason = None
    served_model = model_id
    in_tok = 0
    out_tok = 0
    aborted_loop_reason = None
    content_type = (response.headers.get("Content-Type") or "").lower()

    try:
        if "text/event-stream" in content_type:
            checked_len = 0
            streamed_chars = 0
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                if raw_line.startswith("data:"):
                    data_str = raw_line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        evt = json.loads(data_str)
                    except ValueError:
                        continue
                    if evt.get("model"):
                        served_model = evt["model"]
                    if evt.get("usage"):
                        u = evt["usage"]
                        in_tok = int(u.get("prompt_tokens") or in_tok)
                        out_tok = int(u.get("completion_tokens") or out_tok)
                    ev_choices = evt.get("choices") or []
                    if ev_choices:
                        c0 = ev_choices[0]
                        if c0.get("finish_reason"):
                            finish_reason = c0["finish_reason"]
                        delta = c0.get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            chunks.append(piece)
                            streamed_chars += len(piece)
                            tail_buf = (tail_buf + piece)[-1024:]
                            checked_len += len(piece)
                            if streamed_chars > max_expected_out_chars:
                                aborted_loop_reason = "OUTPUT_EXPANSION_LOOP"
                                break
                            if checked_len >= 120:
                                checked_len = 0
                                loop_r = detect_loop(tail_buf, loop_source)
                                if loop_r:
                                    aborted_loop_reason = loop_r
                                    break
            raw_content = "".join(chunks)
            data = {
                "model": served_model,
                "choices": [{"finish_reason": finish_reason or ("stream_aborted" if aborted_loop_reason else "stop"), "message": {"content": raw_content}}],
                "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok},
                "_streamed": True,
                "_aborted_loop": aborted_loop_reason,
            }
        else:
            data = response.json()
            served_model = data.get("model") or model_id
            tokens = data.get("usage") or {}
            in_tok = int(tokens.get("prompt_tokens") or 0)
            out_tok = int(tokens.get("completion_tokens") or 0)
            c0 = (data.get("choices") or [{}])[0]
            finish_reason = c0.get("finish_reason")
            raw_content = (c0.get("message") or {}).get("content") or ""
            aborted_loop_reason = detect_loop(raw_content, loop_source)
    except requests.Timeout as error:
        metrics["timeouts"] += 1
        _append_inference_audit(model_id, served_model, 200, "timeout", time.perf_counter() - t_req0, in_tok, out_tok, error="StreamReadTimeout")
        raise RequestFailure("StreamReadTimeout", category="transient", consume_attempt=False) from error
    except requests.RequestException as error:
        metrics["connection_errors"] += 1
        _append_inference_audit(model_id, served_model, 200, "conn_error", time.perf_counter() - t_req0, in_tok, out_tok, error=type(error).__name__)
        raise RequestFailure(type(error).__name__, category="transient", consume_attempt=False) from error
    except ValueError as error:
        metrics["generation_errors"] += 1
        raise RequestFailure("InvalidResponseJSON", category="transient", consume_attempt=False, http_status=200) from error
    finally:
        response.close()

    req_lat = time.perf_counter() - t_req0

    atomic_json(
        directory / f"raw_{label}.json",
        {
            **data,
            "_inference_model_id": model_id,
            "_authorized_allowlist": ALLOWED_MODEL,
        },
        fsync=False,
    )

    usage["input_tokens"] += in_tok
    usage["output_tokens"] += out_tok

    if aborted_loop_reason:
        metrics["generation_errors"] += 1
        _append_inference_audit(model_id, served_model, 200, "stream_aborted_loop", req_lat, in_tok, out_tok, finish_reason="stream_aborted", error=aborted_loop_reason)
        raise RequestFailure(
            f"STREAM_ABORT:{aborted_loop_reason}",
            category="generation",
            split=True,
            consume_attempt=True,
            http_status=200,
        )

    RECENT_REQUEST_LATENCIES.append(req_lat)

    try:
        _append_inference_audit(model_id, served_model, 200, "success", req_lat, in_tok, out_tok, finish_reason=finish_reason)
        if finish_reason != "stop":
            raise ValueError("INCOMPLETE_GENERATION")

        loop_r = detect_loop(raw_content or "", loop_source)
        if loop_r:
            raise ValueError(f"DEGENERATION_LOOP_DETECTED:{loop_r}")

        corrected = json.loads(raw_content)
        bad_unicode = output_unicode_problems(corrected)
        if bad_unicode:  # e.g. a mis-escaped LaTeX backslash decoded as "\\udddd"
            raise ValueError(f"INVALID_UNICODE_SURROGATE:{bad_unicode[0]['codepoint']}@{bad_unicode[0]['path']}")
        validate_fn(pages, corrected)
        return corrected
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        jsonschema.ValidationError,
    ) as error:
        metrics["generation_errors"] += 1
        raise RequestFailure(
            f"{type(error).__name__}: {str(error)[:120]}",
            category="generation",
            split=True,
            consume_attempt=True,
            http_status=200,
        ) from error


def correct_pages(pages, directory, usage, metrics, validate_fn, label="full", depth=0, attempt=1):
    """Bounded recursive binary splitting (up to depth 2: 4 -> 2+2 -> 1+1)."""
    try:
        return request_qwen(pages, directory, label, usage, metrics, validate_fn, depth=depth, attempt=attempt)
    except RequestFailure as error:
        if not error.split or len(pages) < 2 or depth >= 2:
            raise

    midpoint = len(pages) // 2
    left_label = "left" if label == "full" else f"{label}_L"
    right_label = "right" if label == "full" else f"{label}_R"

    left = correct_pages(
        pages[:midpoint], directory, usage, metrics, validate_fn,
        label=left_label, depth=depth + 1, attempt=attempt,
    )
    right = correct_pages(
        pages[midpoint:], directory, usage, metrics, validate_fn,
        label=right_label, depth=depth + 1, attempt=attempt,
    )
    return {
        "pages": left["pages"] + right["pages"],
        "issues": left["issues"] + right["issues"],
    }
