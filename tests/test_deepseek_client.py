"""Mocked DeepSeek wire protocol tests. The network is never called."""

import io
import json
from email.message import Message
from urllib.error import HTTPError, URLError

import pandas as pd
import pytest

from user_analytics.agent import execute_tool, get_tool_definitions
from user_analytics.agent import deepseek_client
from user_analytics.agent.client import ModelClientError, TokenUsage, ToolCall
from user_analytics.agent.deepseek_client import DeepSeekClient


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-test-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://test.example/v1/")
    monkeypatch.setenv("DEEPSEEK_MODEL", "test-model")
    return DeepSeekClient()


def complete(adapter):
    return adapter.complete(
        messages=[{"role": "user", "content": "你好"}],
        tools=get_tool_definitions(), timeout=2.75,
    )


def test_mock_wire_request_and_response_ignore_reasoning(adapter, monkeypatch):
    def mocked_open(request, *, timeout):
        assert request.full_url == "https://test.example/v1/chat/completions"
        assert request.get_method() == "POST"
        assert request.get_header("Authorization") == "Bearer fake-test-key"
        assert timeout == 2.75
        body = json.loads(request.data)
        assert body["model"] == "test-model"
        assert body["messages"] == [{"role": "user", "content": "你好"}]
        assert body["tools"] == get_tool_definitions()
        assert body["tool_choice"] == "auto"
        assert body["thinking"] == {"type": "disabled"}
        assert body["stream"] is False
        return io.BytesIO(json.dumps({
            "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "reasoning_content": "private trace",
                "tool_calls": [{"id": "t1", "type": "function", "function": {
                    "name": "get_dataset_schema", "arguments": "{}",
                }}],
            }}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 9, "total_tokens": 59},
        }).encode())

    monkeypatch.setattr(deepseek_client._OPENER, "open", mocked_open)
    response = complete(adapter)
    assert response.tool_calls == (ToolCall("t1", "get_dataset_schema", "{}"),)
    assert response.usage == TokenUsage(50, 9, 59)
    assert response.content is None
    assert "private trace" not in repr(response)
    assert "fake-test-key" not in repr(adapter)


@pytest.mark.parametrize(("status", "code", "retryable"), [
    (400, "request_rejected", False), (401, "authentication_error", False),
    (403, "authentication_error", False), (408, "timeout", True),
    (429, "rate_limit", True), (500, "service_error", True), (503, "service_error", True),
])
def test_http_error_classification_and_safe_messages(adapter, monkeypatch, status, code, retryable):
    def mocked_open(*args, **kwargs):
        headers = Message()
        headers["Retry-After"] = "3"
        raise HTTPError(
            "https://test.example/v1/chat/completions", status, "private detail", headers,
            io.BytesIO(b"private response"),
        )

    monkeypatch.setattr(deepseek_client._OPENER, "open", mocked_open)
    with pytest.raises(ModelClientError) as caught:
        complete(adapter)
    error = caught.value
    assert error.code == code
    assert error.retryable is retryable
    assert error.retry_after == (3.0 if status in (429, 500, 503) else None)
    assert "private" not in str(error)


@pytest.mark.parametrize(("failure", "code"), [
    (TimeoutError("private"), "timeout"), (URLError(TimeoutError("private")), "timeout"),
    (URLError("private"), "connection_error"),
])
def test_transport_exceptions_can_be_retried(adapter, monkeypatch, failure, code):
    def mocked_open(*args, **kwargs):
        raise failure

    monkeypatch.setattr(deepseek_client._OPENER, "open", mocked_open)
    with pytest.raises(ModelClientError) as caught:
        complete(adapter)
    assert caught.value.code == code
    assert caught.value.retryable
    assert "private" not in str(caught.value)


@pytest.mark.parametrize("body", [
    b"not JSON", b"[]", b'{"choices":[]}',
    b'{"choices":[{"message":{"role":"system","content":"private"}}]}',
    b'{"choices":[{"message":{"role":"assistant","tool_calls":[{"type":"server_tool"}]}}]}',
])
def test_bad_wire_response_is_not_retried(adapter, monkeypatch, body):
    monkeypatch.setattr(deepseek_client._OPENER, "open", lambda *a, **kw: io.BytesIO(body))
    with pytest.raises(ModelClientError) as caught:
        complete(adapter)
    assert caught.value.code == "invalid_response"
    assert not caught.value.retryable


def test_missing_key_does_not_disable_existing_analysis(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ModelClientError) as caught:
        DeepSeekClient()
    assert caught.value.code == "missing_api_key"
    result = execute_tool(
        "get_data_quality", {}, pd.DataFrame({"visits": [1, 2, 3]}), allowed_columns=["visits"],
    )
    assert result.model_payload["ok"]


def test_insecure_base_url_is_rejected(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-test-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "http://test.example")
    with pytest.raises(ModelClientError) as caught:
        DeepSeekClient()
    assert caught.value.code == "invalid_configuration"
