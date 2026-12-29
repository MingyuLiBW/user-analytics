"""Runtime limits, private task state, and safe public execution records."""

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

from user_analytics.agent.client import Message, TokenUsage
from user_analytics.agent.facts import Fact, summary_table


RunStatus = Literal[
    "completed", "clarification_required", "invalid_input", "invalid_response",
    "model_error", "deadline_exceeded", "model_request_limit", "tool_call_limit",
    "repeated_tool_calls", "policy_unresolved",
]


@dataclass(frozen=True)
class RuntimeLimits:
    max_model_requests: int = 8
    max_tool_calls: int = 12
    request_timeout: float = 15.0
    task_timeout: float = 60.0
    max_retries: int = 2
    retry_delay: float = 0.25

    def __post_init__(self):
        for value in (self.max_model_requests, self.max_tool_calls):
            if type(value) is not int or value < 1:
                raise ValueError("Request and tool limits must be positive integers.")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("Retry limit must be a non-negative integer.")
        for value in (self.request_timeout, self.task_timeout, self.retry_delay):
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError("Timeouts and retry delay must be finite and positive.")


@dataclass(frozen=True)
class ToolRecord:
    name: str
    parameters: dict[str, int | str]
    model_round: int
    elapsed_seconds: float
    ok: bool
    error_code: str | None = None


@dataclass(frozen=True)
class ModelRequestRecord:
    model_round: int
    attempt: int
    elapsed_seconds: float
    status: str
    usage: TokenUsage | None = None


@dataclass(frozen=True)
class ReliabilityRecord:
    clarification_triggered: bool = False
    blocked_tool_calls: int = 0
    validation_status: str = "not_applicable"
    checked_claims: int = 0
    inconsistencies: int = 0
    correction_requests: int = 0
    fallback_used: bool = False
    recovered: bool = False
    correction_usage: TokenUsage | None = None
    correction_seconds: float = 0.0
    validation_seconds: float = 0.0


@dataclass(frozen=True)
class IntentDiagnostic:
    confirmed_fields: tuple[str, ...] = ()
    recognized_k: tuple[int, ...] = ()
    auto_k_authorized: bool = False
    missing_parameters: tuple[str, ...] = ()
    history_used: bool = False
    reviewing_existing_fit: bool = False
    evaluated_best_k: int | None = None
    fitted_k: int | None = None
    task_intent: str = "new_analysis"
    history_result_loaded: bool = False
    reused_analysis: tuple[str, ...] = ()
    merged_parameters: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionDiagnostic:
    name: str
    parameters: dict
    model_round: int
    status: str
    reason_code: str | None = None
    reason: str | None = None
    missing_parameters: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunResult:
    status: RunStatus
    answer: str | None
    elapsed_seconds: float
    model_requests: tuple[ModelRequestRecord, ...]
    tool_calls: tuple[ToolRecord, ...]
    token_usage: TokenUsage | None
    error_code: str | None = None
    message: str | None = None
    reliability: ReliabilityRecord = field(default_factory=ReliabilityRecord)
    fact_summary: str | None = None
    intent_diagnostic: IntentDiagnostic | None = None
    execution_diagnostics: tuple[ExecutionDiagnostic, ...] = ()


def _total_usage(records):
    usage = [request.usage for request in records if request.usage is not None]

    def sum_reported(name):
        values = [getattr(item, name) for item in usage]
        values = [value for value in values if type(value) is int and value >= 0]
        return sum(values) if values else None

    return TokenUsage(
        sum_reported("prompt_tokens"), sum_reported("completion_tokens"), sum_reported("total_tokens"),
    ) if usage else None


@dataclass
class _RunState:
    started_at: float
    messages: list[Message] = field(default_factory=list, repr=False)
    requests: list[ModelRequestRecord] = field(default_factory=list)
    tools: list[ToolRecord] = field(default_factory=list)
    seen_calls: set[tuple[str, str]] = field(default_factory=set, repr=False)
    model_round: int = 1
    intent_diagnostic: IntentDiagnostic | None = None
    execution_diagnostics: list[ExecutionDiagnostic] = field(default_factory=list)
    seen_policy_rejections: set[tuple[str, str, str]] = field(default_factory=set, repr=False)
    unresolved_policy: tuple[str, str] | None = None
    facts: list[Fact] = field(default_factory=list, repr=False)
    unresolved_features: dict | None = field(default=None, repr=False)
    blocked_tool_calls: int = 0
    validation_status: str = "not_applicable"
    checked_claims: int = 0
    inconsistencies: int = 0
    correction_start: int | None = None
    correction_seconds: float = 0.0
    validation_seconds: float = 0.0
    fallback_used: bool = False
    recovered: bool = False

    def result(self, status, now, *, answer=None, error_code=None, message=None):
        correction = self.requests[self.correction_start:] if self.correction_start is not None else []
        return RunResult(
            status, answer, now - self.started_at, tuple(self.requests), tuple(self.tools),
            _total_usage(self.requests), error_code, message,
            ReliabilityRecord(
                status == "clarification_required", self.blocked_tool_calls, self.validation_status,
                self.checked_claims, self.inconsistencies, len(correction), self.fallback_used,
                self.recovered, _total_usage(correction), self.correction_seconds, self.validation_seconds,
            ),
            summary_table(self.facts) if self.facts else None,
            self.intent_diagnostic, tuple(self.execution_diagnostics),
        )
