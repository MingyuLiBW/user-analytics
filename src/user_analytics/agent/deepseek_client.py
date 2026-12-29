"""Optional DeepSeek Chat Completions adapter using the standard library."""

import json
import os
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from math import isfinite
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from user_analytics.agent.client import ModelClientError, ModelResponse, TokenUsage, ToolCall


_DEFAULT_BASE_URL = "https://api.deepseek.com"
_DEFAULT_MODEL = "deepseek-flash"
_MAX_RESPONSE_BYTES = 1024 * 1024


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = build_opener(_NoRedirect())


class DeepSeekClient:
    """Configure from the environment when explicitly instantiated."""

    def __init__(self, *, environ=None):
        settings = os.environ if environ is None else environ
        key = settings.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise ModelClientError("missing_api_key")
        if any(ord(character) < 33 or ord(character) > 126 for character in key):
            raise ModelClientError("invalid_configuration")
        base = settings.get("DEEPSEEK_BASE_URL", _DEFAULT_BASE_URL).strip().rstrip("/")
        model = settings.get("DEEPSEEK_MODEL", _DEFAULT_MODEL).strip()
        try:
            url = urlsplit(base)
            if (
                url.scheme != "https" or not url.hostname or url.username is not None
                or url.query or url.fragment or not model
            ):
                raise ValueError
        except ValueError:
            raise ModelClientError("invalid_configuration") from None
        self._key = key
        self._endpoint = f"{base}/chat/completions"
        self._model = model

    def complete(self, *, messages, tools, timeout):
        payload = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "thinking": {"type": "disabled"},
            "max_tokens": 2048,
        }
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        body = json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8")
        request = Request(
            self._endpoint, data=body, method="POST",
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
        )
        try:
            with _OPENER.open(request, timeout=timeout) as response:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
        except HTTPError as error:
            failure = _http_failure(error)
            error.close()
            raise failure from None
        except TimeoutError:
            raise ModelClientError("timeout", retryable=True) from None
        except URLError as error:
            code = "timeout" if isinstance(error.reason, TimeoutError) else "connection_error"
            raise ModelClientError(code, retryable=True) from None
        except (OSError, HTTPException):
            raise ModelClientError("connection_error", retryable=True) from None

        if len(raw) > _MAX_RESPONSE_BYTES:
            raise ModelClientError("invalid_response")
        try:
            return _decode_response(json.loads(raw))
        except (KeyError, IndexError, TypeError, ValueError, RecursionError):
            raise ModelClientError("invalid_response") from None


def _retry_after(value):
    if not value:
        return None
    try:
        seconds = float(value) if value.isascii() and value.isdigit() else (
            parsedate_to_datetime(value) - datetime.now(timezone.utc)
        ).total_seconds()
        return max(0.0, seconds) if isfinite(seconds) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _http_failure(error):
    if error.code == 408:
        return ModelClientError("timeout", retryable=True)
    if error.code == 429 or 500 <= error.code <= 599:
        raw_delay = error.headers.get("Retry-After") if error.headers else None
        code = "rate_limit" if error.code == 429 else "service_error"
        return ModelClientError(code, retryable=True, retry_after=_retry_after(raw_delay))
    if error.code in (401, 403):
        return ModelClientError("authentication_error")
    return ModelClientError("request_rejected")


def _decode_response(body):
    choice = body["choices"][0]
    message = choice["message"]
    if message.get("role") != "assistant":
        raise ValueError
    content = message.get("content")
    raw_calls = message.get("tool_calls")
    if (content is not None and not isinstance(content, str)) or (
        raw_calls is not None and not isinstance(raw_calls, list)
    ):
        raise ValueError

    calls = []
    for item in raw_calls or []:
        if item["type"] != "function":
            raise ValueError
        function = item["function"]
        call = ToolCall(item["id"], function["name"], function["arguments"])
        if not all(isinstance(value, str) for value in (call.id, call.name, call.arguments)):
            raise ValueError
        calls.append(call)
    raw_usage = body.get("usage")
    usage = None
    if isinstance(raw_usage, dict):
        counts = {key: raw_usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        usage = TokenUsage(**{
            key: value if type(value) is int and value >= 0 else None for key, value in counts.items()
        })
    reason = choice.get("finish_reason")
    if reason is not None and not isinstance(reason, str):
        raise ValueError
    return ModelResponse(content, tuple(calls), usage, reason)
