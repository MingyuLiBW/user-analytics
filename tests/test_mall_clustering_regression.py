"""Regression coverage for mixed-language clustering requests and Streamlit diagnostics."""

import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from user_analytics.agent.client import ModelResponse, ToolCall
from user_analytics.agent.intent import parse_k_intent, resolve_fields
from user_analytics.agent.memory import ConversationMemory
from user_analytics.agent.policy import ToolExecutionPolicy
from user_analytics.ui.ai_session import ChatSession
from user_analytics.ui.pages import ai_data_analyst
from user_analytics.ui.upload_state import CHAT_STATE_KEY


FIELDS = ("Genre", "Age", "Annual Income (k$)", "Spending Score (1-100)")
PAIR = list(FIELDS[2:])
FIXED = "使用 Annual Income (k$) 和 Spending Score (1-100) 两个字段进行K-means聚类，明确指定K=5，直接执行并展示聚类结果。"
AUTO = "根据年收入和消费评分进行客户分群，自动选择合适的聚类数量。"
CLARIFY = "请按年收入和消费评分给客户做分群。"


@pytest.fixture
def frame():
    centers = [(24, 20), (27, 75), (55, 50), (90, 18), (92, 80)]
    rng = np.random.default_rng(771)
    return pd.DataFrame({
        "Genre": ["A", "B"] * 100,
        "Age": rng.integers(19, 68, 200),
        PAIR[0]: np.concatenate([rng.normal(x, 3, 40) for x, _ in centers]),
        PAIR[1]: np.concatenate([rng.normal(y, 4, 40) for _, y in centers]),
    })


def ask_for(name, id_, **args):
    return ModelResponse(tool_calls=(ToolCall(id_, name, json.dumps(args)),))


def fit(id_="fit", features=None, k=5):
    return ask_for("run_customer_segmentation", id_, features=features or PAIR, n_clusters=k)


def candidates():
    return ask_for("evaluate_clusters", "evaluate", features=PAIR, k_values=[2, 3, 4, 5, 6])


def best_fit(messages):
    result = json.loads(messages[-1]["content"])
    best = max(result["data"]["evaluations"], key=lambda row: row["Silhouette Score"])
    return fit(k=best["K"])


def done():
    return ModelResponse(content="已完成并附上本地聚类计算结果。")


class Script:
    def __init__(self, *responses):
        self.responses = deque(responses)
        self.requests = []

    def complete(self, *, messages, tools, timeout):
        self.requests.append(messages)
        response = self.responses.popleft()
        return response(messages) if callable(response) else response


def send(chat, frame, client, question):
    chat.enqueue(question)
    return chat.consume(frame, lambda: client)


@pytest.mark.parametrize("question", [
    "明确指定K=5直接执行", "设置Ｋ＝５", "请按K值为5执行", "分成5类", "聚成五组",
    "cluster the dataset with K = 5", "use a K value of 5", "先前 K=3，现在改用K=5",
])
def test_same_fixed_k_parser_accepts_mixed_language_and_chinese_boundaries(question):
    assert parse_k_intent(question).fixed == 5


def test_range_units_and_automatic_delegation_are_not_fixed_values():
    assert parse_k_intent("比较K=2到K=6").has_range
    assert parse_k_intent("比较K=2到K=6").fixed is None
    assert parse_k_intent(FIXED).fixed == 5
    assert parse_k_intent("考虑 Annual Income (k$) 和 Spending Score (1-100)").fixed is None
    assert parse_k_intent("K=12").invalid
    assert parse_k_intent("K=-5").invalid
    assert parse_k_intent("之前K=5，现在自动选择最佳K值").auto
    assert not parse_k_intent("请不要自动选择K").auto


def test_fields_resolve_only_to_approved_unambiguous_schema_names():
    assert resolve_fields(AUTO, FIELDS) == tuple(PAIR)
    assert resolve_fields(FIXED, FIELDS) == tuple(PAIR)
    assert resolve_fields("Use Annual Income and Spending Score", FIELDS) == tuple(PAIR)
    assert resolve_fields("按年收入聚类", (PAIR[0], "Annual Income (USD)")) == ()
    assert resolve_fields("按年收入和消费评分聚类", (PAIR[0],)) == (PAIR[0],)
    assert resolve_fields("按 Age 和 Weight (kg)", ("Age", "Weight (kg)", "Other")) == ("Age", "Weight (kg)")


def test_first_turn_fixed_k_fits_with_no_clarification(frame):
    fake = Script(fit(), done())
    turn = send(ChatSession("fixed", FIELDS), frame, fake, FIXED)
    assert turn.result.status == "completed"
    assert turn.result.intent_diagnostic.recognized_k == (5,)
    assert not turn.result.intent_diagnostic.history_used
    assert turn.artifacts[0].arguments["n_clusters"] == 5
    assert sum(turn.artifacts[0].result.local_result["summary"]["Sample Count"]) == 200
    assert turn.result.reliability.blocked_tool_calls == 0


def test_first_turn_auto_requires_evidence_then_accepts_winner(frame):
    fake = Script(fit(id_="too_early"), candidates(), best_fit, done())
    turn = send(ChatSession("auto", FIELDS), frame, fake, AUTO)
    assert turn.result.status == "completed"
    assert turn.result.intent_diagnostic.auto_k_authorized
    assert turn.result.execution_diagnostics[0].reason_code == "k_evaluation_required"
    assert [a.name for a in turn.artifacts] == ["evaluate_clusters", "run_customer_segmentation"]
    evidence, fitted = turn.artifacts
    scores = evidence.result.model_payload["data"]["evaluations"]
    assert fitted.arguments["n_clusters"] == max(scores, key=lambda item: item["Silhouette Score"])["K"]


@pytest.mark.parametrize("answer,auto", [("K值为5，执行。", False), ("授权你根据轮廓系数自动选择最佳K值，并直接完成聚类分析。", True)])
def test_pending_fields_are_retained_after_resolving_only_k(frame, answer, auto):
    script = [fit(id_="during_clarification"), candidates(), best_fit, done()] if auto else [
        fit(id_="during_clarification"), fit(), done(),
    ]
    fake = Script(*script)
    chat = ChatSession("clarification", FIELDS)
    before = send(chat, frame, fake, CLARIFY)
    assert before.result.status == "clarification_required"
    assert before.result.intent_diagnostic.missing_parameters == ("cluster_count",)
    assert chat.memory.pending.fields == tuple(PAIR)
    after = send(chat, frame, fake, answer)
    assert after.result.status == "completed" and chat.memory.pending is None
    assert after.result.intent_diagnostic.history_used
    assert after.result.intent_diagnostic.auto_k_authorized is auto


def test_switch_between_automatic_and_fixed_count_in_both_directions(frame):
    fake = Script(candidates(), best_fit, done(), fit(k=4), done(), candidates(), best_fit, done())
    chat = ChatSession("switch", FIELDS)
    assert send(chat, frame, fake, AUTO).result.status == "completed"
    fixed = send(chat, frame, fake, "沿用这两个字段，K改为4，重新聚类。")
    assert fixed.result.intent_diagnostic.recognized_k == (4,)
    assert not fixed.result.intent_diagnostic.auto_k_authorized
    auto = send(chat, frame, fake, "继续使用同样的字段，现在根据轮廓系数自动选择最佳 K 值。")
    assert auto.result.intent_diagnostic.auto_k_authorized
    assert auto.result.intent_diagnostic.recognized_k == ()
    assert [a.name for a in auto.artifacts] == ["evaluate_clusters", "run_customer_segmentation"]


def test_model_parameter_mismatch_is_repairable_and_diagnostics_redact_unapproved_fields(frame):
    def repaired(messages):
        error = json.loads(messages[-1]["content"])["error"]
        assert error["code"] == "confirmed_k_mismatch"
        assert error["details"]["confirmed_k"] == [5]
        return fit()

    fake = Script(fit("bad_field", ["Age", "UNAPPROVED-SECRET"]), fit("wrong_k", k=3), repaired, done())
    result = send(ChatSession("repair", FIELDS), frame, fake, FIXED).result
    assert result.status == "completed"
    first, second, third = result.execution_diagnostics
    assert (first.reason_code, second.reason_code, third.status) == (
        "confirmed_features_mismatch", "confirmed_k_mismatch", "executed",
    )
    assert first.parameters["features"] == ["Age"] and first.parameters["features_not_displayed"] == 1
    assert "UNAPPROVED" not in repr(result.execution_diagnostics)
    assert not result.reliability.clarification_triggered


def test_profile_explanation_does_not_refit_and_explicit_refit_is_distinct(frame):
    fake = Script(fit(id_="first"), done(), fit(id_="unnecessary"), done(), fit(id_="refit"), done())
    chat = ChatSession("profile", FIELDS)
    initial = send(chat, frame, fake, FIXED)
    profile = send(chat, frame, fake, "解释已有分群结果，各群有什么区别？")
    assert profile.result.intent_diagnostic.reviewing_existing_fit
    assert profile.artifacts[0] is initial.artifacts[0]
    assert profile.result.execution_diagnostics[0].reason_code == "profile_review_only"
    again = send(chat, frame, fake, "使用相同字段，指定K值为5，重新进行聚类。")
    assert again.result.status == "completed"
    assert again.artifacts[0].result.local_result is not initial.artifacts[0].result.local_result


def test_only_actual_missing_item_is_asked_and_latest_fields_override_old(frame):
    fake = Script(fit(), fit(features=["Age", PAIR[0]], k=4), done())
    chat = ChatSession("switch_fields", FIELDS)
    ask_fields = send(chat, frame, fake, "请做客户分群，K值为5。")
    assert ask_fields.result.intent_diagnostic.missing_parameters == ("features",)
    assert "几个客户群" not in ask_fields.answer
    after = send(chat, frame, fake, f"改用 Age 与 {PAIR[0]}，明确指定K=4。")
    assert after.result.intent_diagnostic.confirmed_fields == ("Age", PAIR[0])
    assert after.artifacts[0].arguments["n_clusters"] == 4
    assert chat.memory.pending is None


def test_memory_recognizes_fixed_count_without_losing_pending_fields():
    memory = ConversationMemory("plan", FIELDS)
    first = memory.prepare(CLARIFY)
    memory.accept(CLARIFY, "请指定 K", "clarification_required", first, [])
    plan = memory.prepare("明确指定K=5。")
    assert plan.authorization.features == tuple(PAIR)
    assert plan.authorization.cluster_count == 5


def _app(frame, fake, monkeypatch):
    monkeypatch.setattr(ai_data_analyst, "create_server_client", lambda _: fake)
    root = Path(__file__).parents[1]
    app = AppTest.from_file(str(root / "app.py"), default_timeout=15).run()
    app.session_state["uploaded_dataframe"] = frame
    app.session_state["uploaded_dataset_id"] = "synthetic-mall"
    app.session_state["uploaded_filename"] = "synthetic_mall.csv"
    app.sidebar.radio[0].set_value("AI Data Analyst").run()
    return app


def test_streamlit_fresh_explicit_k_renders_clusters_profiles_and_plot(frame, monkeypatch):
    app = _app(frame, Script(fit(), done()), monkeypatch)
    app.chat_input[0].set_value(FIXED).run()
    assert not app.exception
    turn = app.session_state[CHAT_STATE_KEY].turns[-1]
    assert turn.result.status == "completed"
    assert turn.artifacts[0].arguments["n_clusters"] == 5
    assert any(item.label == "Execution diagnostics" for item in app.expander)
    assert any("recognized_k" in str(item.value) and "5" in str(item.value) for item in app.json)
    assert len(app.dataframe) >= 2
    assert len(app.get("plotly_chart")) >= 1


def test_streamlit_pending_auto_authorization_preserves_fields_and_shows_precise_reason(frame, monkeypatch):
    fake = Script(fit("blocked"), candidates(), best_fit, done())
    app = _app(frame, fake, monkeypatch)
    app.chat_input[0].set_value(CLARIFY).run()
    assert not app.exception
    turn = app.session_state[CHAT_STATE_KEY].turns[-1]
    assert turn.result.execution_diagnostics[0].reason_code == "clustering_k_required"
    assert any("clustering_k_required" in node.value for node in app.text)
    app.chat_input[0].set_value("授权你根据轮廓系数自动选择最佳K值，并直接完成聚类分析。").run()
    assert not app.exception
    state = app.session_state[CHAT_STATE_KEY]
    assert state.memory.pending is None
    assert [artifact.name for artifact in state.turns[-1].artifacts] == ["evaluate_clusters", "run_customer_segmentation"]
    assert state.turns[-1].result.intent_diagnostic.history_used
    assert len(app.get("plotly_chart")) >= 3


def test_streamlit_six_turns_reuse_evaluation_and_compare_two_saved_fits(frame, monkeypatch):
    def check_read(expected, ks=None):
        def answer(messages):
            context = json.loads(messages[1]["content"])["conversation_context"]
            summaries = context["historical_results"]
            assert [row["tool"] for row in summaries] == expected
            if ks is not None:
                assert [row["data"]["requested_clusters"] for row in summaries] == ks
            if expected[0] == "evaluate_clusters":
                values = summaries[0]["data"]
                assert values["best_k"] == 5
                assert all("Inertia" in row and "Silhouette Score" in row for row in values["evaluations"])
            return done()
        return answer

    fitted = ["run_customer_segmentation"]
    fake = Script(candidates(), best_fit, done(),
                  check_read(["evaluate_clusters", *fitted]), check_read(fitted, [5]), check_read(fitted, [5]),
                  fit(k=3), done(), check_read(fitted * 2, [3, 5]))
    app = _app(frame, fake, monkeypatch)
    questions = [
        "根据年收入和消费评分自动进行客户分群。",
        "为什么选择这个聚类数量？其他聚类数量的表现怎么样？",
        "各个群体有什么特征？",
        "哪个群体最有商业价值？",
        "改成三类试试。",
        "和之前五类的结果有什么区别？",
    ]
    for question in questions:
        app.chat_input[0].set_value(question).run()
        assert not app.exception
    turns = app.session_state[CHAT_STATE_KEY].turns
    assert [len(turn.result.tool_calls) for turn in turns] == [2, 0, 0, 0, 1, 0]
    assert [turn.result.intent_diagnostic.task_intent for turn in turns] == [
        "new_analysis", "explain_history", "explain_history", "explain_history",
        "modify_parameters", "compare_history",
    ]
    assert [turns[i].result.intent_diagnostic.history_result_loaded for i in (1, 2, 3, 5)] == [True] * 4
    assert any("reused_analysis" in str(item.value) for item in app.json)
    assert len(app.get("plotly_chart")) >= 2


def test_missing_evaluation_is_not_treated_as_missing_fields(frame):
    fake = Script(fit(), done())
    chat = ChatSession("only-fitted", FIELDS)
    send(chat, frame, fake, FIXED)
    result = send(chat, frame, fake, "为什么选这个聚类数量？").result
    assert "候选 K 的评估结果" in result.answer
    assert not result.model_requests and not result.intent_diagnostic.missing_parameters
    assert not result.intent_diagnostic.history_result_loaded


def test_knowledge_and_quality_history_do_not_enter_clustering_policy(frame):
    fake = Script(ask_for("get_data_quality", "quality"), done(), done(), done())
    chat = ChatSession("other-analysis", FIELDS)
    send(chat, frame, fake, "检查数据质量。")
    reviewed = send(chat, frame, fake, "上次的数据质量结果怎么解释？").result
    assert reviewed.intent_diagnostic.reused_analysis == ("get_data_quality",)
    assert not reviewed.tool_calls
    knowledge = send(chat, frame, fake, "什么是聚类？").result
    assert knowledge.intent_diagnostic.task_intent == "knowledge_question"
    assert not knowledge.intent_diagnostic.history_result_loaded


REVISION_QUESTIONS = [
    "使用年收入和消费评分自动分群。",
    "为什么选择这个聚类数量？",
    "各个群体有什么特点？",
    "改成三类。",
    "和之前五类的结果有什么区别？",
    "把年收入换成年龄，其他条件保持不变，再进行一次分析。",
    "把消费评分换成年收入。",
    "重新自动选择最佳聚类数量。",
    "随机种子改为100，其他条件不变。",
    "对比修改前后的聚类结果。",
]


def test_streamlit_ten_turn_revision_sequence_checks_actual_parameters(frame, monkeypatch):
    switched = ["Age", PAIR[1]]
    final_fields = ["Age", PAIR[0]]

    def corrected(messages):
        error = json.loads(messages[-1]["content"])["error"]
        assert error["code"] == "confirmed_k_mismatch"
        assert error["details"]["confirmed_k"] == [3]
        return fit("correct_k", switched, 3)

    def auto_fit(messages):
        data = json.loads(messages[-1]["content"])["data"]
        winner = max(data["evaluations"], key=lambda row: row["Silhouette Score"])["K"]
        return fit("new_winner", final_fields, winner)

    app = _app(frame, Script(
        candidates(), best_fit, done(), done(), done(), fit("three", k=3), done(), done(),
        fit("wrong_five", switched, 5), corrected, done(), fit("replaced", final_fields, 3), done(),
        ask_for("evaluate_clusters", "new_evaluation", features=final_fields, k_values=[2, 3, 4, 5]),
        auto_fit, done(),
        lambda m: ask_for("run_customer_segmentation", "seed", features=final_fields,
                          n_clusters=json.loads(m[1]["content"])["execution_intent"]["confirmed_k"][0], random_state=100),
        done(), done(),
    ), monkeypatch)
    for question in REVISION_QUESTIONS:
        app.chat_input[0].set_value(question).run()
        assert not app.exception
    turns = app.session_state[CHAT_STATE_KEY].turns
    assert [t.result.status for t in turns] == ["completed"] * 10
    assert [len(t.result.tool_calls) for t in turns] == [2, 0, 0, 1, 0, 2, 1, 2, 1, 0]
    assert turns[5].result.execution_diagnostics[0].reason_code == "confirmed_k_mismatch"
    assert turns[5].artifacts[0].arguments == {"features": switched, "n_clusters": 3, "random_state": 42}
    assert turns[6].artifacts[0].arguments == {"features": final_fields, "n_clusters": 3, "random_state": 42}
    assert turns[7].artifacts[0].arguments["features"] == final_fields
    assert turns[8].artifacts[0].arguments["random_state"] == 100
    assert turns[9].result.intent_diagnostic.history_result_loaded
    assert [a.arguments["random_state"] for a in turns[9].artifacts] == [100, 42]


def test_english_operand_with_spaces_and_correlation_method_inheritance(frame):
    fake = Script(ask_for("get_correlation", "before", columns=PAIR, method="spearman"), done(),
                  ask_for("get_correlation", "after", columns=["Age", PAIR[1]], method="spearman"), done())
    chat = ChatSession("corr-task", FIELDS)
    send(chat, frame, fake, f"Compute Spearman between {PAIR[0]} and {PAIR[1]}.")
    result = send(chat, frame, fake, f"Replace {PAIR[0]} with Age, keep everything else unchanged.")
    assert result.result.status == "completed"
    assert result.artifacts[0].arguments["method"] == "spearman"
    assert result.artifacts[0].arguments["columns"] == ["Age", PAIR[1]]


def test_descriptive_task_reuses_unmodified_columns(frame):
    fake = Script(ask_for("describe_columns", "before", columns=PAIR), done(),
                  ask_for("describe_columns", "after", columns=["Age", PAIR[1]]), done())
    chat = ChatSession("description", FIELDS)
    send(chat, frame, fake, "给年收入和消费评分做描述统计。")
    result = send(chat, frame, fake, "将年收入替换为年龄。")
    assert result.result.status == "completed"
    assert result.artifacts[0].arguments["columns"] == ["Age", PAIR[1]]


def test_unknown_replacement_does_not_replace_active_fit(frame):
    fake = Script(fit(k=3), done())
    chat = ChatSession("ambiguous", FIELDS)
    send(chat, frame, fake, f"按 {PAIR[0]} 和 {PAIR[1]} 分成3类")
    result = send(chat, frame, fake, "把工资等级换成年龄。")
    assert result.result.error_code == "task_merge_ambiguous"
    assert not result.result.model_requests
    assert chat.memory.active_tasks["run_customer_segmentation"].k == 3



def test_confirmed_revision_gets_one_execution_reminder_and_uses_local_fit_on_length(frame):
    fake = Script(fit(k=3), done(), ModelResponse(content="需要澄清：沿用 K=3 吗？"),
                  fit("new_fields", ["Age", PAIR[1]], 3), ModelResponse(content="partial", finish_reason="length"))
    chat = ChatSession("revision-recovery", FIELDS)
    send(chat, frame, fake, FIXED.replace("K=5", "K=3"))
    item = send(chat, frame, fake, "把年收入换成年龄。")
    assert item.result.status == "completed" and item.result.reliability.fallback_used
    assert item.artifacts[0].arguments["n_clusters"] == 3
    assert "拟合已成功" in item.answer


ENGLISH_AUTO = (
    "Segment customers based on annual income and spending scores, "
    "with automatic selection of the optimal number of clusters."
)


@pytest.mark.parametrize("sentence", [
    "Automatically determine the optimal number of clusters.",
    "Choose the best K based on silhouette scores.",
    "Please select the appropriate number of groups for me.",
    "The cluster count should be determined automatically.",
])
def test_english_auto_count_resolves_pending_fields(sentence):
    memory = ConversationMemory("english", FIELDS)
    question = "Group customers by income and spending score."
    plan = memory.prepare(question)
    assert plan.authorization.features == tuple(PAIR)
    assert not plan.authorization.auto_select_k
    assert ToolExecutionPolicy(question, FIELDS, plan.authorization).question.startswith("How many groups")
    memory.accept(question, "How many groups?", "clarification_required", plan, [])
    followup = memory.prepare(sentence)
    assert followup.authorization.features == tuple(PAIR)
    assert followup.authorization.auto_select_k


@pytest.mark.parametrize("question", [
    "Use annual income and spending scores for clustering.",
    "Use ANNUAL   INCOME ( K$ ) and SPENDING SCORE ( 1-100 ) for clustering.",
    "Group customers by income and spending score.",
])
def test_english_fields_normalize_tokens_and_unit_notation(question):
    assert resolve_fields(question, FIELDS) == tuple(PAIR)


def test_english_policy_blocks_ambiguous_fields_and_negated_delegation():
    extra = (*FIELDS, "Annual Income (USD)", "Monthly Income (k$)")
    question = "Group customers by age, income and spending scores. Choose the best K."
    policy = ToolExecutionPolicy(question, extra)
    rejected = policy.inspect("evaluate_clusters", {"features": ["Age", PAIR[0], PAIR[1]]})
    assert rejected.code == "clustering_features_required"
    assert "ambiguous" in policy.question
    assert resolve_fields("Use Annual Income (USD) with spending scores.", extra) == ("Annual Income (USD)", PAIR[1])
    assert resolve_fields("Use annual income (EUR) and spending scores.", extra) == (PAIR[1],)
    assert resolve_fields("Use annual income, not spending scores.", FIELDS) == (PAIR[0],)
    for text in (
        "Do not automatically determine the optimal number of clusters.",
        "Group customers without automatically choosing K.",
        "How should I choose the best K based on silhouette scores?",
        "Why did you choose the best K?",
    ):
        assert not parse_k_intent(text).auto
    choice = ToolExecutionPolicy("Group customers by age and income with K=3 or K=5.", FIELDS)
    assert "cluster_count" in choice.missing()


def test_english_streamlit_multi_turn_history_and_revision(frame, monkeypatch):
    def english_answer(messages):
        assert "Answer this turn in English" in messages[0]["content"]
        assert json.loads(messages[1]["content"])["response_language"] == "English"
        return ModelResponse(content="Here is the result of the analysis.")

    app = _app(frame, Script(
        candidates(), best_fit, english_answer, english_answer, english_answer,
        fit("replacement", ["Age", PAIR[1]]), english_answer,
        fit("three", ["Age", PAIR[1]], 3), english_answer,
    ), monkeypatch)
    for question in (
        ENGLISH_AUTO,
        "Why did you choose five clusters?",
        "Which segment has the greatest business potential?",
        "Replace annual income with age and keep everything else unchanged.",
        "Keep the same features but change K to three.",
    ):
        app.chat_input[0].set_value(question).run()
        assert not app.exception
    turns = app.session_state[CHAT_STATE_KEY].turns
    assert [t.result.status for t in turns] == ["completed"] * 5
    assert [len(t.result.tool_calls) for t in turns] == [2, 0, 0, 1, 1]
    assert turns[0].result.intent_diagnostic.auto_k_authorized
    assert [a.name for a in turns[1].artifacts] == ["evaluate_clusters", "run_customer_segmentation"]
    assert turns[2].result.intent_diagnostic.history_result_loaded
    assert turns[3].artifacts[0].arguments == {"features": ["Age", PAIR[1]], "n_clusters": 5, "random_state": 42}
    assert turns[4].artifacts[0].arguments == {"features": ["Age", PAIR[1]], "n_clusters": 3, "random_state": 42}
    assert app.get("plotly_chart")


def test_english_missing_result_revision_and_service_messages(frame):
    from user_analytics.agent.client import ModelClientError

    chat = ChatSession("english-errors", FIELDS)
    assert "candidate K" in send(chat, frame, Script(), "Why did you choose five clusters?").answer
    assert "no matching completed analysis" in send(
        chat, frame, Script(), "Replace annual income with age and keep everything else unchanged."
    ).answer

    class Unavailable:
        def complete(self, **kwargs):
            raise ModelClientError("timeout")

    assert send(chat, frame, Unavailable(), "Describe the spending score.").answer == "The model request timed out."


def test_english_streamlit_resumes_pending_fit_after_model_stops_at_evaluation(frame, monkeypatch):
    def complete_pending_fit(messages):
        instruction = json.loads(messages[-1]["content"])
        assert instruction["evaluated_best_k"] == 5
        assert "Finish the original segmentation" in instruction["request"]
        return fit("resumed")

    fake = Script(ModelResponse(content="Which K should I use?"), candidates(),
                  ModelResponse(content="The best K has been selected."), complete_pending_fit,
                  ModelResponse(content="The requested segmentation is complete."))
    app = _app(frame, fake, monkeypatch)
    for question in ("Group customers by income and spending score.", "Choose the best K based on silhouette scores."):
        app.chat_input[0].set_value(question).run()
        assert not app.exception
    first, second = app.session_state[CHAT_STATE_KEY].turns
    assert first.result.status == "clarification_required"
    assert first.result.intent_diagnostic.missing_parameters == ("cluster_count",)
    assert first.answer.startswith("How many groups")
    assert second.result.status == "completed"
    assert [item.name for item in second.artifacts] == ["evaluate_clusters", "run_customer_segmentation"]
    assert second.artifacts[-1].arguments == {"features": PAIR, "n_clusters": 5, "random_state": 42}
