import json
import threading

import jsonschema
import requests
from requests.adapters import HTTPAdapter

from uzbek_corpus.config import (
    MAX_TOKENS,
    load_api_config,
    load_prompt,
    load_schema,
)
from uzbek_corpus.storage import atomic_json

_LOCAL = threading.local()


def get_session():
    """Return a thread-local pooled requests.Session configured with API auth."""
    if not hasattr(_LOCAL, "session"):
        api = load_api_config()
        session = requests.Session()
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
        _LOCAL.session = session
    return _LOCAL.session


def check_api_health(timeout=15):
    """Probe /v1/models to verify endpoint availability and auth."""
    api = load_api_config()
    try:
        resp = requests.get(
            api["models_url"],
            headers={"Authorization": f"Bearer {api['api_key']}"},
            timeout=timeout,
            allow_redirects=False,
        )
        if resp.status_code == 200:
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


def request_qwen(pages, directory, label, usage, metrics, validate_fn):
    api = load_api_config()
    payload = {
        "model": api["model"],
        "messages": [
            {"role": "system", "content": load_prompt()},
            {
                "role": "user",
                "content": json.dumps({"pages": pages}, ensure_ascii=False),
            },
        ],
        "temperature": 0.0,
        "repetition_penalty": 1.05,
        "max_tokens": MAX_TOKENS,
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

    try:
        response = get_session().post(
            api["chat_url"],
            json=payload,
            timeout=(15, 300),
            allow_redirects=False,
        )
    except requests.Timeout as error:
        metrics["timeouts"] += 1
        raise RequestFailure(
            type(error).__name__,
            category="transient",
            consume_attempt=False,
        ) from error
    except requests.RequestException as error:
        metrics["connection_errors"] += 1
        raise RequestFailure(
            type(error).__name__,
            category="transient",
            consume_attempt=False,
        ) from error

    status = response.status_code

    if status == 200:
        metrics["http_200"] += 1
    else:
        metrics[f"http_{status}"] += 1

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
            raise classify_http_400(response.text[:1000])

        raise RequestFailure(
            f"HTTP_{status}",
            category="transient",
            consume_attempt=False,
            http_status=status,
        )

    try:
        data = response.json()
    except ValueError as error:
        metrics["generation_errors"] += 1
        raise RequestFailure(
            "InvalidResponseJSON",
            category="transient",
            consume_attempt=False,
            http_status=200,
        ) from error

    atomic_json(directory / f"raw_{label}.json", data, fsync=False)

    tokens = data.get("usage") or {}
    usage["input_tokens"] += tokens.get("prompt_tokens", 0)
    usage["output_tokens"] += tokens.get("completion_tokens", 0)

    try:
        choice = data["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError("INCOMPLETE_GENERATION")

        corrected = json.loads(choice["message"]["content"])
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


def correct_pages(pages, directory, usage, metrics, validate_fn, label="full", depth=0):
    """Bounded recursive binary splitting (up to depth 2: 4 -> 2+2 -> 1+1)."""
    try:
        return request_qwen(pages, directory, label, usage, metrics, validate_fn)
    except RequestFailure as error:
        if not error.split or len(pages) < 2 or depth >= 2:
            raise

    midpoint = len(pages) // 2
    left_label = "left" if label == "full" else f"{label}_L"
    right_label = "right" if label == "full" else f"{label}_R"

    left = correct_pages(
        pages[:midpoint], directory, usage, metrics, validate_fn,
        label=left_label, depth=depth + 1,
    )
    right = correct_pages(
        pages[midpoint:], directory, usage, metrics, validate_fn,
        label=right_label, depth=depth + 1,
    )
    return {
        "pages": left["pages"] + right["pages"],
        "issues": left["issues"] + right["issues"],
    }
