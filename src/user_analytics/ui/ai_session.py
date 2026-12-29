"""Streamlit-session-owned chat state and explicit one-shot request submission."""

import re
from dataclasses import dataclass, field
from uuid import uuid4

from user_analytics.agent.client import ModelClientError
from user_analytics.agent.memory import ConversationMemory, LocalArtifact, MemoryLimits
from user_analytics.agent.runner import AgentRunner
from user_analytics.agent.state import RunResult, RuntimeLimits
from user_analytics.ui.upload_state import CHAT_STATE_KEY


_SENSITIVE = re.compile(
    r"(?:^|_)(?:id|uuid|guid|name|fullname|firstname|lastname|email|e_mail|phone|mobile|tel|address|"
    r"passport|ssn|contact|account_number|customer_number|member_number|身份证|姓名|地址)(?:_|$)"
    r"|客户编号|会员编号|手机号|手机号码|电话|电子邮箱|邮箱|身份证|姓[名氏]|联系地址|收货地址|客户名|会员名|真实姓名",
    re.I,
)
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PHONE = re.compile(r"^\+?\d[\d ().-]{8,16}\d$")
_MAX_VISIBLE_TURNS = 24
_MAX_RESULT_TURNS = 5


def default_shareable_fields(dataframe):
    """Cautious default only. Users still review and approve fields before sending."""
    approved = []
    for name in dataframe.columns:
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
        normalized = re.sub(r"[\s.-]+", "_", spaced).lower()
        # A numeric engagement metric such as mobile_days is not a contact number.
        signals = normalized.endswith(("_days", "_count", "_rate", "_flag", "_status", "_duration"))
        if _SENSITIVE.search(normalized) and not signals:
            continue
        sample = dataframe[name].dropna().head(25)
        if sample.size and all(isinstance(value, str) for value in sample):
            emails = sum(bool(_EMAIL.fullmatch(value.strip())) for value in sample)
            phones = sum(bool(_PHONE.fullmatch(value.strip())) for value in sample)
            if max(emails, phones) and max(emails, phones) / sample.size >= 0.5:
                continue
        approved.append(name)
    return tuple(approved)


@dataclass
class ChatTurn:
    question: str
    answer: str
    result: RunResult | None = None
    artifacts: tuple[LocalArtifact, ...] = field(default=(), repr=False)


@dataclass
class ChatSession:
    dataset_id: str
    fields: tuple[str, ...]
    customer_id: str | None = None
    limits: MemoryLimits = field(default_factory=MemoryLimits)
    turns: list[ChatTurn] = field(default_factory=list, repr=False)
    pending: tuple[str, str] | None = None
    memory: ConversationMemory = field(init=False, repr=False)

    def __post_init__(self):
        self.memory = ConversationMemory(self.dataset_id, self.fields, self.limits)

    def enqueue(self, question):
        question = question.strip()
        if question and self.pending is None:
            self.pending = (uuid4().hex, question[:3000])

    def clear(self):
        self.turns.clear()
        self.pending = None
        self.memory = ConversationMemory(self.dataset_id, self.fields, self.limits)

    def consume(self, dataframe, create_client):
        """Claim before doing I/O so a later rerun never replays a completed submission."""
        submission, self.pending = self.pending, None
        if submission is None or not self.fields:
            return None
        _, question = submission
        artifacts = []
        plan = self.memory.prepare(question)
        try:
            client = create_client()
            result = AgentRunner(client, limits=RuntimeLimits(max_retries=0)).run(
                question, dataframe, allowed_columns=self.fields, customer_id_column=self.customer_id,
                conversation_plan=plan, cached_segmentation=self.memory.latest_segmentation,
                on_local_result=artifacts.append,
            )
            answer = result.answer or result.message or "This request could not be completed. Please try again."
            self.memory.accept(question, answer, result.status, plan, artifacts)
            if result.intent_diagnostic and result.intent_diagnostic.history_result_loaded:
                artifacts.extend(plan.historical_results)
            turn = ChatTurn(question, answer, result, tuple(artifacts))
        except ModelClientError as error:
            if error.code == "missing_api_key":
                answer = "DeepSeek is not configured. Add DEEPSEEK_API_KEY to the server environment or the project's .env file."
            else:
                answer = "The DeepSeek configuration is unavailable. Check the server settings and submit again."
            turn = ChatTurn(question, answer)
        self.turns.append(turn)
        self.turns[:] = self.turns[-_MAX_VISIBLE_TURNS:]
        for older in self.turns[:-_MAX_RESULT_TURNS]:
            older.artifacts = ()
        return turn


def session_for(state, dataset_id, fields, customer_id=None, *, limits=None):
    """Reset the full memory whenever the active data or allowed disclosure changes."""
    scope = tuple(field for field in fields if field != customer_id)
    settings = limits or MemoryLimits()
    session = state.get(CHAT_STATE_KEY)
    if session is None or (session.dataset_id, session.fields, session.customer_id, session.limits) != (
        dataset_id, scope, customer_id, settings,
    ):
        session = ChatSession(dataset_id, scope, customer_id, settings)
        state[CHAT_STATE_KEY] = session
    return session
