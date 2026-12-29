"""Offline regressions across chat memory, runtime, uploads, and native UI."""

import io
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from user_analytics.agent.client import ModelClientError, ModelResponse, TokenUsage, ToolCall
from user_analytics.agent.memory import ConversationMemory, MemoryLimits
from user_analytics.agent.settings import create_server_client
from user_analytics.agent.tools import execute_tool
from user_analytics.ui.ai_results import result_view
from user_analytics.ui.ai_session import ChatSession, default_shareable_fields, session_for
from user_analytics.ui.pages import ai_data_analyst
from user_analytics.ui.upload_state import CHAT_STATE_KEY, clear_uploaded_data, sync_uploaded_data


class Fake:
    def __init__(self, *script):
        self.script = deque(script)
        self.requests = []

    def complete(self, *, messages, tools, timeout):
        self.requests.append((messages, tools))
        result = self.script.popleft()
        if isinstance(result, Exception):
            raise result
        return result(messages) if callable(result) else result


class Upload(io.BytesIO):
    def __init__(self, file_id, content):
        super().__init__(content)
        self.file_id = file_id
        self.name = "synthetic.csv"
        self.size = len(content)


def invoke(name, id_, **kwargs):
    return ModelResponse(tool_calls=(ToolCall(id_, name, json.dumps(kwargs)),))


def done(text="Analysis complete."):
    return ModelResponse(content=text, usage=TokenUsage(12, 4, 16))


def ask(session, fake, frame, question):
    session.enqueue(question)
    return session.consume(frame, lambda: fake)


def context(messages):
    return json.loads(messages[1]["content"])["conversation_context"]


def latest_tool(messages):
    return json.loads([message["content"] for message in messages if message["role"] == "tool"][-1])


@pytest.fixture
def source():
    return pd.DataFrame({
        "spend": [1., 2., 3., 4., 5., 20., 21., 22., 23., 24., 40., 41.],
        "visits": [1, 3, 2, 4, 6, 9, 8, 10, 11, 12, 16, 17],
        "orders": [1, 3, 2, 2, 5, 5, 6, 8, 9, 16, 19, 20],
        "customer_id": [f"PRIVATE-ACTUAL-{i}" for i in range(12)],
    })


FIELDS = ("spend", "visits", "orders")


def test_five_turn_conversation_preserves_parameters_waits_for_k_and_reuses_local_fit(source):
    def confirm_changed_method(messages):
        saved = context(messages)
        assert saved["analysis_state"]["resolved_fields"] == ["spend", "visits"]
        assert saved["analysis_state"]["correlation_method"] == "spearman"
        return invoke("get_correlation", "s", columns=["spend", "visits"], method="spearman")

    def fit_after_evaluation(messages):
        data = latest_tool(messages)["data"]["evaluations"]
        k = max(data, key=lambda row: row["Silhouette Score"])["K"]
        return invoke("run_customer_segmentation", "fit", features=["spend", "visits"], n_clusters=k)

    def use_existing(messages):
        saved = context(messages)
        assert saved["analysis_state"]["action"] == "explain_existing_segmentation"
        assert saved["recent_result"]["features"] == ["spend", "visits"]
        return done("The fitted groups differ in their average spend and visits.")

    fake = Fake(
        invoke("get_correlation", "p", columns=["spend", "visits"]), done(),
        confirm_changed_method, done(),
        invoke("run_customer_segmentation", "premature", features=["spend", "visits"], n_clusters=3),
        invoke("evaluate_clusters", "e", features=["spend", "visits"], k_values=[2, 3]),
        fit_after_evaluation, done(),
        use_existing,
    )
    chat = ChatSession("dataset-one", FIELDS, customer_id="customer_id")
    first = ask(chat, fake, source, "分析 spend 和 visits 的相关性。")
    assert first.artifacts[0].arguments["method"] == "pearson"
    second = ask(chat, fake, source, "换成Spearman再算一次。")
    assert second.artifacts[0].arguments["method"] == "spearman"
    third = ask(chat, fake, source, "用这两个字段做客户分群。")
    assert third.result.status == "clarification_required"
    assert chat.memory.pending.fields == ("spend", "visits")
    fourth = ask(chat, fake, source, "自动选择合适的K值。")
    assert fourth.result.status == "completed"
    assert [x.name for x in fourth.artifacts] == ["evaluate_clusters", "run_customer_segmentation"]
    assert chat.memory.pending is None
    before = len(fake.requests)
    fifth = ask(chat, fake, source, "各个群体有什么区别？")
    assert len(fake.requests) == before + 1
    assert fifth.result.tool_calls == ()
    assert fifth.artifacts[0] is chat.memory.latest_segmentation
    payloads = json.dumps(fake.requests, ensure_ascii=False)
    assert "PRIVATE-ACTUAL" not in payloads and "customer_id" not in payloads
    assert "local_result" not in payloads and "sample_indices" not in payloads


def test_latest_field_replacement_and_method_are_enforced(source):
    fake = Fake(
        invoke("get_correlation", "first", columns=["spend", "visits"], method="spearman"), done(),
        invoke("get_correlation", "wrong", columns=["spend", "visits"], method="spearman"),
        invoke("get_correlation", "right", columns=["spend", "orders"], method="pearson"), done(),
    )
    chat = ChatSession("one", FIELDS)
    ask(chat, fake, source, "Compare spend and visits with Spearman.")
    second = ask(chat, fake, source, "Replace visits with orders and use Pearson.")
    assert second.result.tool_calls[0].error_code == "conversation_parameters_changed"
    assert second.artifacts[-1].arguments == {"columns": ["spend", "orders"], "method": "pearson"}
    assert chat.memory.recent_fields == ("spend", "orders")


def test_full_clarification_reply_merges_fields_and_count(source):
    fake = Fake(
        done("需要澄清：请选择字段和 K。"),
        invoke("run_customer_segmentation", "fit", features=["orders", "visits"], n_clusters=2), done(),
    )
    chat = ChatSession("one", FIELDS)
    assert ask(chat, fake, source, "帮我做客户分群。").result.status == "clarification_required"
    result = ask(chat, fake, source, "用 orders 和 visits 分成两组。")
    assert result.result.status == "completed" and len(result.artifacts) == 1


def test_clustering_infinities_return_only_safe_alternatives_and_keep_missing_logic(source):
    dirty = source.assign(spend=[np.inf, *source.spend.iloc[1:]], visits=[np.nan, *source.visits.iloc[1:]])
    result = execute_tool("run_customer_segmentation", {"features": ["spend", "visits"], "n_clusters": 2},
                          dirty, allowed_columns=FIELDS)
    error = result.model_payload["error"]
    assert error["code"] == "nonfinite_clustering_features"
    assert error["details"]["invalid_features"] == ["spend"]
    assert error["details"]["alternative_fields"] == ["orders"]
    good = execute_tool("run_customer_segmentation", {"features": ["visits", "orders"], "n_clusters": 2},
                        dirty, allowed_columns=FIELDS)
    assert good.model_payload["ok"]
    quality = execute_tool("get_data_quality", {}, dirty, allowed_columns=FIELDS).model_payload["data"]
    assert quality["missing"]["total_missing"] == 1
    assert [row["non_finite_count"] for row in quality["outliers"]] == [1, 0, 0]


def test_explicit_bad_feature_cannot_be_silently_replaced_after_quality(source):
    dirty = source.copy()
    dirty.loc[0, "spend"] = np.inf
    fake = Fake(
        invoke("get_data_quality", "q"),
        invoke("run_customer_segmentation", "bad", features=["spend", "visits"], n_clusters=2),
        invoke("run_customer_segmentation", "replacement", features=["orders", "visits"], n_clusters=2),
    )
    result = ask(ChatSession("one", FIELDS), fake, dirty, "用 spend 和 visits 将客户分成 2 群。")
    assert result.result.status == "clarification_required"
    assert result.result.reliability.blocked_tool_calls == 1
    assert result.result.tool_calls[1].error_code == "nonfinite_clustering_features"


def test_memory_bound_uses_summary_without_replaying_tool_protocol():
    memory = ConversationMemory("one", FIELDS, limits=MemoryLimits(history_messages=4, context_tokens=400))
    memory.recent_fields = ("spend", "visits")
    memory.last_analysis = "get_correlation"
    for _ in range(10):
        memory.history.append(("旧对话" * 500, "总结" * 500))
    plan = memory.prepare("Try Spearman again.")
    blob = json.loads(plan.model_json)
    assert len(plan.model_json.encode("ascii")) + 32 <= 400
    assert plan.correlation_fields == ("spend", "visits")
    assert len(blob.get("history", [])) <= 4
    assert "tool_call_id" not in plan.model_json


def test_repeating_confirmed_segmentation_uses_matching_local_artifact(source):
    fake = Fake(
        invoke("run_customer_segmentation", "a", features=["spend", "visits"], n_clusters=2), done(),
        invoke("run_customer_segmentation", "b", features=["spend", "visits"], n_clusters=2), done(),
    )
    chat = ChatSession("one", FIELDS)
    question = "用 spend 与 visits 把客户分成 2 群。"
    first = ask(chat, fake, source, question)
    second = ask(chat, fake, source, question)
    assert first.artifacts[0].result is second.artifacts[0].result


def test_upload_reruns_header_changes_and_invalid_replacement_clear_memory():
    state = {}
    csv = b"spend,visits\n3,2\n5,4\n"
    first = sync_uploaded_data(state, Upload("one", csv))
    dataset_id = state["uploaded_dataset_id"]
    chat = session_for(state, dataset_id, ("spend", "visits"))
    assert sync_uploaded_data(state, Upload("one", csv)) is first
    assert sync_uploaded_data(state, None) is first
    assert session_for(state, dataset_id, ("spend", "visits")) is chat

    reparsed = sync_uploaded_data(state, None, has_header=False)
    assert list(reparsed.columns) == ["Column_1", "Column_2"]
    assert state["uploaded_dataset_id"] != dataset_id and CHAT_STATE_KEY not in state
    session_for(state, state["uploaded_dataset_id"], ("Column_1",))
    with pytest.raises(ValueError):
        sync_uploaded_data(state, Upload("bad", b"a,b\n1,2,3"))
    assert state["uploaded_dataframe"] is None and CHAT_STATE_KEY not in state


def test_two_sessions_and_authorization_change_and_clear_are_isolated(source):
    left, right = {}, {}
    first = session_for(left, "same-dataset-id", FIELDS)
    second = session_for(right, "same-dataset-id", FIELDS)
    ask(first, Fake(done()), source, "Hello")
    assert not second.turns
    first.clear()
    assert first.dataset_id == "same-dataset-id" and not first.turns
    ask(first, Fake(done()), source, "Hello again")
    narrowed = session_for(left, "same-dataset-id", FIELDS[:2], customer_id="orders")
    assert narrowed is not first and not narrowed.turns
    assert narrowed.customer_id == "orders"
    replaced = session_for(left, "new-dataset-id", FIELDS[:2])
    assert replaced is not narrowed
    clear_uploaded_data(left)
    assert CHAT_STATE_KEY not in left and right[CHAT_STATE_KEY] is second


def test_submission_consumed_only_once_even_on_rerun(source):
    chat = ChatSession("one", FIELDS)
    fake = Fake(done("first"), done("intentional repeat"))
    chat.enqueue("Same question")
    chat.enqueue("Competing double event")
    first = chat.consume(source, lambda: fake)
    assert chat.consume(source, lambda: fake) is None
    assert len(fake.requests) == 1 and first.question == "Same question"
    ask(chat, fake, source, "Same question")
    assert len(fake.requests) == 2


def test_local_result_chart_matches_calculation_and_not_model_text(source):
    fake = Fake(invoke("get_correlation", "c", columns=["spend", "visits"]), done("Correlation summary."))
    turn = ask(ChatSession("one", FIELDS), fake, source, "correlate spend and visits")
    artifact = turn.artifacts[0]
    view = result_view(artifact)
    pd.testing.assert_frame_equal(view.tables[0][1], source[["spend", "visits"]].corr())
    np.testing.assert_allclose(view.figures[0][1].data[0].z, view.tables[0][1].to_numpy())


def test_api_failure_is_safe_and_answer_validation_can_degrade(source):
    failed = ask(ChatSession("one", FIELDS), Fake(ModelClientError("rate_limit", retryable=True)), source, "Hello")
    assert failed.result.status == "model_error" and failed.result.error_code == "rate_limit"
    assert "rate limiting" in failed.answer
    degraded = ask(
        ChatSession("one", FIELDS),
        Fake(invoke("get_data_quality", "q"), done("184 位客户。"), done("184 位客户。")),
        source, "检查数据质量。",
    )
    assert degraded.result.reliability.fallback_used
    assert "184 位客户" not in degraded.answer and degraded.artifacts[0].name == "get_data_quality"


def test_default_authorization_uses_value_patterns_and_field_names():
    frame = pd.DataFrame({
        "customerID": [1], "first_name": ["X"], "手机号": ["13317293241"], "alternate": ["x@example.org"],
        "mobile_days": [4], "spend": [12],
    })
    assert default_shareable_fields(frame) == ("mobile_days", "spend")


def test_config_dotenv_without_process_mutation(tmp_path, monkeypatch):
    for key in ("DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ModelClientError, match="missing_api_key"):
        create_server_client(tmp_path)
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=artificial-test-value\n", encoding="utf-8")
    assert "artificial-test-value" not in repr(create_server_client(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "artificial-environment-value")
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY='ignored invalid line", encoding="utf-8")
    assert create_server_client(tmp_path) is not None


def _app():
    return AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=15)


def test_native_page_without_data_or_api_key(source, monkeypatch):
    def missing(_):
        raise ModelClientError("missing_api_key")
    monkeypatch.setattr(ai_data_analyst, "create_server_client", missing)
    at = _app().run()
    at.sidebar.button(key="nav_ai_analyst").click().run()
    assert not at.exception
    assert any("Upload a CSV" in box.value for box in at.info)
    at.session_state["uploaded_dataframe"] = source
    at.session_state["uploaded_dataset_id"] = "app-test"
    at.session_state["uploaded_filename"] = "example.csv"
    at.run()
    assert not at.exception and any("DeepSeek is not configured" in box.value for box in at.info)
    assert at.chat_input[0].disabled
    at.sidebar.button(key="nav_data_quality").click().run()
    assert not at.exception
    assert any("Data Quality" in title.value for title in at.title)


def test_native_chat_reruns_and_navigation_keep_history_and_render_chart(source, monkeypatch):
    fake = Fake(invoke("get_correlation", "c", columns=["spend", "visits"]), done("Native chat result."))
    monkeypatch.setattr(ai_data_analyst, "create_server_client", lambda _: fake)
    at = _app().run()
    at.session_state["uploaded_dataframe"] = source
    at.session_state["uploaded_dataset_id"] = "native"
    at.session_state["uploaded_filename"] = "example.csv"
    at.sidebar.button(key="nav_ai_analyst").click().run()
    at.chat_input[0].set_value("Correlation of spend and visits").run()
    assert not at.exception
    assert any("Native chat result." in item.value for item in at.markdown)
    assert len(at.get("plotly_chart")) == 1
    assert len(at.dataframe) >= 2
    at.run()
    at.sidebar.button(key="nav_data_explorer").click().run()
    at.sidebar.button(key="nav_ai_analyst").click().run()
    assert not at.exception and len(fake.requests) == 2
    assert len(at.session_state[CHAT_STATE_KEY].turns) == 1
    next(button for button in at.button if button.label == "Clear conversation").click().run()
    assert not at.exception and not at.session_state[CHAT_STATE_KEY].turns
    assert at.session_state["uploaded_dataset_id"] == "native"


def test_latest_cluster_parameters_and_referenced_profile_are_distinct(source):
    def check_k(messages):
        payload = context(messages)["analysis_state"]
        assert payload["resolved_fields"] == ["spend", "visits"]
        assert payload["confirmed_cluster_count"] == 3
        assert payload["confirmed_random_state"] == 17
        return invoke("run_customer_segmentation", "three", features=["spend", "visits"], n_clusters=3, random_state=17)
    fake = Fake(
        invoke("run_customer_segmentation", "two", features=["spend", "visits"], n_clusters=2, random_state=17), done(),
        check_k, done(), done("The latest three groups differ in spend."),
    )
    chat = ChatSession("one", FIELDS)
    ask(chat, fake, source, "Segment by spend and visits into 2 groups, seed 17.")
    changed = ask(chat, fake, source, "Keep the same features but use 3 groups.")
    assert changed.artifacts[0].arguments["n_clusters"] == 3
    profile = ask(chat, fake, source, "What distinguishes the groups from the latest fit?")
    assert not profile.result.tool_calls
    assert profile.artifacts[0].arguments["n_clusters"] == 3


def test_previous_correlation_explanation_references_only_aggregate(source):
    def justify(messages):
        payload = context(messages)
        assert payload["analysis_state"]["action"] == "explain_existing_correlation"
        assert payload["recent_result"]["pair_counts"][0][1] == 12
        return done("Valid pairs: 12.")
    fake = Fake(invoke("get_correlation", "first", columns=["spend", "visits"], method="pearson"), done(), justify)
    chat = ChatSession("one", FIELDS)
    ask(chat, fake, source, "Compute the Pearson correlation between spend and visits.")
    answer = ask(chat, fake, source, "How many finite observation pairs did you use last time?")
    assert answer.result.status == "completed" and answer.result.tool_calls == ()


def test_model_cannot_drop_one_of_three_explicitly_requested_features(source):
    from user_analytics.agent.policy import ToolExecutionPolicy

    policy = ToolExecutionPolicy("请用 spend、visits、orders 分成 2 群。", FIELDS)
    assert policy.block("run_customer_segmentation", {"features": ["spend", "visits"], "n_clusters": 2})
    assert not policy.block("run_customer_segmentation", {"features": ["spend", "visits", "orders"], "n_clusters": 2})


def test_nonfinite_clarification_keeps_fixed_k_and_seed_for_explicit_replacement(source):
    source = source.copy()
    source.loc[0, "spend"] = np.inf
    fake = Fake(
        invoke("run_customer_segmentation", "invalid", features=["spend", "visits"], n_clusters=3, random_state=17),
        done("The fit did not complete. Which other feature do you want?"),
        invoke("run_customer_segmentation", "valid", features=["orders", "visits"], n_clusters=3, random_state=17),
        done("The updated fit succeeded."),
    )
    chat = ChatSession("one", FIELDS)
    invalid = ask(chat, fake, source, "Use spend and visits to segment into 3 groups, seed 17.")
    assert invalid.result.status == "clarification_required"
    assert "spend" in invalid.answer and "orders" in invalid.answer
    assert (chat.memory.pending.cluster_count, chat.memory.pending.random_state) == (3, 17)
    replaced = ask(chat, fake, source, "Replace spend with orders and keep the same K and seed.")
    assert replaced.result.status == "completed"
    assert replaced.artifacts[0].arguments["features"] == ["orders", "visits"]
    assert (replaced.artifacts[0].arguments["n_clusters"], replaced.artifacts[0].arguments["random_state"]) == (3, 17)


def test_evaluation_range_is_not_a_confirmed_single_k():
    memory = ConversationMemory("one", FIELDS)
    plan = memory.prepare("用 spend 和 visits，比较 K=2 到 K=4，随机种子固定为 19。")
    context_state = json.loads(plan.model_json)["analysis_state"]
    assert "confirmed_cluster_count" not in context_state
    assert context_state["confirmed_random_state"] == 19
    assert context_state["action"] == "evaluate_k"
