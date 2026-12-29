"""Provider-neutral model messages and failures used by the agent runner."""

from dataclasses import dataclass
from typing import Protocol, TypedDict


class FunctionArguments(TypedDict):
    name: str
    arguments: str


class FunctionCallMessage(TypedDict):
    id: str
    type: str
    function: FunctionArguments


class Message(TypedDict, total=False):
    role: str
    content: str | None
    tool_calls: list[FunctionCallMessage]
    tool_call_id: str


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str

    def message(self) -> FunctionCallMessage:
        return {
            "id": self.id, "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class ModelResponse:
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage | None = None
    finish_reason: str | None = None


class ModelClient(Protocol):
    def complete(self, *, messages: list[Message], tools: list[dict], timeout: float) -> ModelResponse:
        """Return the next assistant turn within the requested transport timeout."""
        ...


class ModelClientError(Exception):
    """A categorized failure. The runner reports a fixed message for each code."""

    def __init__(self, code: str, *, retryable: bool = False, retry_after: float | None = None):
        super().__init__(code)
        self.code = code
        self.retryable = retryable
        self.retry_after = retry_after
