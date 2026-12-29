"""Offline regressions for execution policy and typed statistical facts."""

import json

import numpy as np
import pandas as pd
import pytest

from user_analytics.agent import AgentRunner, ClusteringAuthorization, RuntimeLimits
from user_analytics.agent.client import ModelClientError, ModelResponse, TokenUsage, ToolCall
from user_analytics.agent.facts import Fact, extract_facts
from user_analytics.agent.output_validation import validate_answer
from user_analytics.agent.policy import ToolExecutionPolicy
from user_analytics.agent.tools import execute_tool


class ScriptedClient:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.messages = []
        self.tools = []

    def complete(self, *, messages, tools, timeout):
        self.messages.append(messages)
        self.tools.append(tools)
        item = next(self.responses)
        if isinstance(item, Exception):
            raise item
        return item


def use(name, id_, **args):
    return ToolCall(id_, name, json.dumps(args))


def calls(*items):
    return ModelResponse(tool_calls=items)


def reply(text, tokens=None):
    return ModelResponse(content=text, usage=TokenUsage(total_tokens=tokens) if tokens else None)


def sample(n=184):
    frame = pd.DataFrame({
        "revenue_net": np.arange(n, dtype=float),
        "active_days": np.arange(n, dtype=int) % 13,
        "queue_delay": [10., 11., 12., 13., 14., 400., np.inf, -np.inf, np.inf, -np.inf, np.nan, np.nan] + [15.] * (n - 12),
        "internal_ref": [f"PRIVATE-ROW-{idx % (n - 4)}" for idx in range(n)],
    })
    return frame


FIELDS = ["revenue_net", "active_days", "queue_delay"]


def quality_reply(client, frame=None, **kwargs):
    frame = sample() if frame is None else frame
    return AgentRunner(client).run("检查数据质量", frame, allowed_columns=FIELDS, **kwargs)


def test_customer_records_and_confirmed_distinct_customers_remain_separate():
    frame = sample()
    model = ScriptedClient(reply("总记录数为184；独立客户数为180。"))
    result = quality_reply(model, frame, customer_id_column="internal_ref")
    assert result.status == "completed"
    assert result.reliability.validation_status == "partially_verified"
    assert result.reliability.checked_claims == 2
    assert result.reliability.correction_requests == 0
    serialized = json.dumps(model.messages)
    assert "authorized_distinct_customer_count" in serialized
    assert "PRIVATE-ROW" not in serialized and "internal_ref" not in serialized
    assert "独立客户数" in result.fact_summary and "180" in result.fact_summary


def test_authorized_customer_identifier_is_removed_even_if_in_fields():
    model = ScriptedClient(reply("总记录数为184。"))
    AgentRunner(model).run("查看行数", sample(), allowed_columns=[*FIELDS, "internal_ref"],
                           customer_id_column="internal_ref")
    context = json.loads(model.messages[0][1]["content"])
    schema = context["dataset_context"]["data"]
    assert all(row["column"] != "internal_ref" for row in schema["fields"])
    assert context["authorized_distinct_customer_count"] == 180


@pytest.mark.parametrize("phrase", ["共有184位客户。", "There are 184 customers.", "独立客户数为184。"])
def test_unconfirmed_customer_counts_are_rejected(phrase):
    model = ScriptedClient(reply(phrase), reply("总记录数为184。"))
    result = quality_reply(model)
    assert result.reliability.inconsistencies == 1
    assert result.reliability.recovered
    assert result.answer == "总记录数为184。"
    assert model.tools[-1] == []


def test_customer_records_wording_is_not_a_customer_count():
    facts = [Fact("records", 73, "schema")]
    for phrase in ("共有 73 条客户记录。", "There are 73 customer records."):
        assert not validate_answer(phrase, facts).issues


@pytest.mark.parametrize(("p", "claim", "fails"), [
    (91.93548, "群 1 的主会籍占比超过 92%。", True),
    (91.9999, "群 1 的主会籍占比在 92% 以上。", True),
    (92.0001, "群 1 的主会籍占比超过 92%。", False),
    (74.9945, "群 4 的最高频类别占比至少 75%。", True),
])
def test_threshold_uses_unrounded_value(p, claim, fails):
    facts = [Fact("mode_rate", p, "clustering", "percent", ("plan",), 4 if "群 4" in claim else 1)]
    result = validate_answer(claim, facts)
    assert bool(result.issues) is fails
    assert result.checked == 1


def test_shared_threshold_checks_all_referenced_groups():
    facts = [
        Fact("mode_rate", 93.44, "cluster", "percent", ("tier",), 0),
        Fact("mode_rate", 91.93548, "cluster", "percent", ("tier",), 1),
        Fact("mode_rate", 100.0, "cluster", "percent", ("tier",), 2),
    ]
    model_answer = "群 0、群 1 各含两种会籍（主会籍占比均在 92% 以上）。"
    assert validate_answer(model_answer, facts).issues[0].code == "threshold_mismatch"
    assert not validate_answer("群 0、群 2 的主会籍占比均超过 92%。", facts).issues
    assert not validate_answer("群 0 的主会籍占比高 1.50 个百分点。", facts).issues


def test_quality_facts_have_separate_denominators_and_are_not_interchangeable():
    frame = sample()
    payload = execute_tool("get_data_quality", {}, frame, allowed_columns=FIELDS).model_payload
    facts = extract_facts("get_data_quality", payload)
    metrics = {fact.metric: fact for fact in facts if fact.fields == ("queue_delay",)}
    assert metrics["missing"].value == 2 and metrics["missing"].denominator == 184
    assert metrics["nonfinite"].value == 4 and metrics["nonfinite"].denominator == 184
    assert metrics["iqr"].value == 0 and metrics["iqr"].denominator == 178
    result = validate_answer("queue_delay 非有限值为 2；queue_delay 缺失值为 4。", facts)
    assert {issue.metric for issue in result.issues} == {"missing", "nonfinite"}
    assert not validate_answer("queue_delay 缺失值为 2；queue_delay 非有限值为 4。", facts).issues


def test_wrong_global_iqr_claim_and_scoped_count_from_live_failure():
    facts = [
        Fact("nonfinite", 4, "quality", fields=("latency_ms",), denominator=121),
        Fact("iqr", 1, "quality", fields=("latency_ms",), denominator=116),
        Fact("nonfinite", 0, "description", fields=("active_days",), denominator=121),
    ]
    answer = "有 1 行 latency_ms 非有限值。数值字段未发现 IQR 异常值。"
    issues = validate_answer(answer, facts).issues
    assert {issue.metric for issue in issues} == {"nonfinite", "iqr"}


@pytest.mark.parametrize("question", [
    "为下一次活动对访客做分组。",
    "Segment the audience for the campaign.",
    "做客户聚类看看。",
])
def test_underspecified_clustering_allows_schema_but_stops_before_execution(question):
    features = ["revenue_net", "active_days"]
    model = ScriptedClient(
        calls(use("get_dataset_schema", "s")),
        calls(use("get_data_quality", "q"), use("evaluate_clusters", "k", features=features, k_values=[2, 3])),
    )
    result = AgentRunner(model).run(question, sample(), allowed_columns=FIELDS)
    assert result.status == "clarification_required"
    assert result.reliability.clarification_triggered
    assert result.reliability.blocked_tool_calls == 2
    assert [item.name for item in result.tool_calls] == ["get_dataset_schema"]


@pytest.mark.parametrize("question", [
    "为营销分群，允许你自行选择合适字段和群数。",
    "Segment customers for retention. You may choose the features and number of groups.",
    "用 revenue_net 和 active_days 将客户划分成 3 个群。",
])
def test_autonomous_or_explicit_valid_plan_executes(question):
    features = ["revenue_net", "active_days"]
    frame = sample()
    policy = ToolExecutionPolicy(question, FIELDS)
    responses = []
    if policy.auto_k:
        report = execute_tool("evaluate_clusters", {"features": features, "k_values": [2, 3]},
                              frame, allowed_columns=FIELDS).model_payload["data"]
        winner = max(report["evaluations"], key=lambda row: row["Silhouette Score"])["K"]
        responses.append(calls(use("evaluate_clusters", "k", features=features, k_values=[2, 3])))
    else:
        winner = 3
    responses.extend((calls(use("run_customer_segmentation", "s", features=features, n_clusters=winner)), reply("已完成分群。")))
    result = AgentRunner(ScriptedClient(*responses)).run(question, frame, allowed_columns=FIELDS)
    assert result.status == "completed"
    assert [item.name for item in result.tool_calls] == (
        ["evaluate_clusters", "run_customer_segmentation"] if policy.auto_k else ["run_customer_segmentation"]
    )
    assert all(item.ok for item in result.tool_calls)
    assert result.reliability.blocked_tool_calls == 0


def test_model_cannot_expand_user_feature_scope_or_bypass_denial():
    args = {"features": ["revenue_net", "active_days", "queue_delay"], "n_clusters": 4}
    policy = ToolExecutionPolicy("仅用 revenue_net 与 active_days 分成 3 群，不要自行选择其他字段。", FIELDS)
    assert policy.block("run_customer_segmentation", args)
    assert not policy.block("run_customer_segmentation", {"features": FIELDS[:2], "n_clusters": 3})


def test_structured_app_authorization_handles_aliases_without_trusting_model():
    model = ScriptedClient(calls(use(
        "run_customer_segmentation", "s", features=["revenue_net", "active_days"], n_clusters=3,
    )), reply("已完成。"))
    result = AgentRunner(model).run("请按已选方案执行。", sample(), allowed_columns=FIELDS,
                                    clustering_authorization=ClusteringAuthorization(tuple(FIELDS[:2]), 3))
    assert result.status == "completed" and result.tool_calls[0].ok


def test_correction_counts_extra_requests_tokens_and_does_not_repeat_tools():
    client = ScriptedClient(
        calls(use("get_data_quality", "quality")),
        reply("queue_delay 的非有限值数为 1。"),
        reply("queue_delay 的非有限值数为 4，缺失值数为 2。", tokens=18),
    )
    result = quality_reply(client)
    assert result.status == "completed"
    assert result.answer == "queue_delay 的非有限值数为 4，缺失值数为 2。"
    assert len(result.tool_calls) == 1
    assert len(result.model_requests) == 3
    assert result.reliability.correction_requests == 1
    assert result.reliability.correction_usage.total_tokens == 18
    assert result.reliability.recovered and not result.reliability.fallback_used
    assert not client.tools[2]


@pytest.mark.parametrize("failure", [
    reply("queue_delay 的非有限值数为 2。"),
    calls(use("get_data_quality", "retry-illegal")),
    ModelClientError("timeout", retryable=True),
])
def test_failed_correction_falls_back_and_never_shows_bad_answer(failure):
    client = ScriptedClient(calls(use("get_data_quality", "quality")),
                            reply("queue_delay 的非有限值数为 9。"), failure)
    result = quality_reply(client)
    assert result.status == "completed"
    assert result.reliability.validation_status == "deterministic_fallback"
    assert result.reliability.correction_requests == 1
    assert result.reliability.fallback_used
    assert "非有限值数为 9" not in result.answer
    assert "非有限值数 · queue_delay | 4" in result.answer
    assert len(result.tool_calls) == 1


def test_no_request_budget_for_correction_uses_safe_fallback():
    client = ScriptedClient(calls(use("get_data_quality", "q")), reply("queue_delay 非有限值为 9。"))
    result = AgentRunner(client, limits=RuntimeLimits(max_model_requests=2)).run(
        "检查数据质量", sample(), allowed_columns=FIELDS,
    )
    assert result.reliability.correction_requests == 0
    assert result.reliability.fallback_used
    assert len(client.messages) == 2


def test_multiround_claim_does_not_borrow_value_from_another_field():
    facts = extract_facts("get_data_quality", execute_tool(
        "get_data_quality", {}, sample(), allowed_columns=FIELDS,
    ).model_payload)
    later = extract_facts("describe_columns", execute_tool(
        "describe_columns", {"columns": ["active_days"]}, sample(), allowed_columns=FIELDS,
    ).model_payload)
    assert validate_answer("queue_delay 非有限值数为 0。", facts + later).issues
    assert not validate_answer("active_days 非有限值数为 0。", facts + later).issues


def test_multi_field_names_and_counts_are_not_hardcoded():
    frame = sample(137).rename(columns={"queue_delay": "wait_msec"})
    fields = ["revenue_net", "active_days", "wait_msec"]
    model = ScriptedClient(calls(use("get_data_quality", "quality")),
                           reply("wait_msec 缺失值为 2；非有限值为 4。"))
    result = AgentRunner(model).run("请做质检", frame, allowed_columns=fields)
    assert result.reliability.checked_claims == 2
    assert result.reliability.inconsistencies == 0
    assert "137" in result.fact_summary


def test_nonduplicate_records_do_not_match_duplicate_metric():
    facts = [
        Fact("records", 170, "schema"),
        Fact("duplicates", 3, "quality"),
        Fact("distinct_records", 167, "quality"),
        Fact("customers", 166, "authorized_local_id"),
    ]
    answer = "总记录数170；非重复记录数167；独立客户数166；重复记录数3。"
    assert not validate_answer(answer, facts).issues
    wrong = validate_answer("非重复记录数3。", facts)
    assert [issue.metric for issue in wrong.issues] == ["distinct_records"]


def test_vertical_statistics_and_numeric_group_labels_are_checked():
    facts = [
        Fact("mean", 6.191, "description", "number", ("basket",)),
        Fact("mode_rate", 91.9355, "cluster", "percent", ("tier",), group=1),
        Fact("segment_records", 29, "cluster", group=1),
    ]
    answer = (
        "### basket 汇总统计\n\n| 指标 | 数值 |\n|---|---|\n| 均值 | 6.19 |\n\n"
        "| 群 | 记录数 | 最常见会籍占比 |\n|---|---|---|\n| 1 | 29 | 91.94% |"
    )
    result = validate_answer(answer, facts)
    assert result.checked == 3
    assert not result.issues
    wrong = validate_answer(answer.replace("91.94%", "92.04%"), facts)
    assert wrong.issues[0].metric == "mode_rate"


def test_nonfinite_definition_does_not_include_nan_in_a_metric_row():
    facts = [Fact("nonfinite", 4, "quality", fields=("field_x",))]
    answer = "### field_x 专项\n\n| 指标 | 数值 |\n|---|---|\n| 非有限值数（NaN/inf） | 4 |"
    assert validate_answer(answer, facts).issues[0].code == "nonfinite_scope_mismatch"


def test_permission_to_choose_features_does_not_override_fixed_k():
    policy = ToolExecutionPolicy("允许你自行选择特征，固定 2 群。", FIELDS)
    params = {"features": FIELDS[:2], "n_clusters": 3}
    assert policy.block("run_customer_segmentation", params)
    assert not policy.block("run_customer_segmentation", {**params, "n_clusters": 2})


def test_counts_can_be_matched_to_a_named_method_and_pair():
    facts = [
        Fact("correlation", 0.1234, "correlation", "number", ("u", "v"), method="pearson"),
        Fact("correlation", 0.5678, "correlation", "number", ("u", "v"), method="spearman"),
        Fact("correlation", 0.9367, "correlation", "number", ("a", "b"), method="spearman"),
    ]
    assert not validate_answer("u 和 v 的 Pearson 为 0.1234，Spearman 为 0.5678。", facts).issues
    wrong = validate_answer("u 和 v 的 Spearman 为 0.9367。", facts)
    assert wrong.issues[0].metric == "correlation"
