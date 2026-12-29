"""Single-task model/tool loop with bounded requests and safe execution records."""

import json
from copy import deepcopy
from dataclasses import replace
from math import isfinite
from time import monotonic, sleep

from user_analytics.agent.client import ModelClient, ModelClientError, ModelResponse, TokenUsage, ToolCall
from user_analytics.agent.facts import Fact, extract_facts, summary_table
from user_analytics.agent.intent import prefers_english
from user_analytics.agent.memory import LocalArtifact
from user_analytics.agent.output_validation import validate_answer
from user_analytics.agent.policy import CLUSTER_TOOLS, PolicyRejection, ToolExecutionPolicy
from user_analytics.agent.prompts import CLARIFICATION_PREFIX, SYSTEM_PROMPT
from user_analytics.agent.state import (
    ExecutionDiagnostic, IntentDiagnostic, ModelRequestRecord, RunResult, RuntimeLimits, ToolRecord, _RunState,
)
from user_analytics.agent.tools import clustering_feature_error, execute_tool, get_tool_definitions, tool_input_error
from user_analytics.agent.validation import ToolInputError
from user_analytics.agent.validation import MAX_ARGUMENT_BYTES


_MODEL_ERRORS = {
    "timeout": "模型请求超时。",
    "rate_limit": "模型服务触发限流。",
    "connection_error": "暂时无法连接模型服务。",
    "service_error": "模型服务暂时不可用。",
    "authentication_error": "模型服务拒绝了身份认证。",
    "request_rejected": "模型服务拒绝了请求。",
    "invalid_response": "模型返回了无效或不完整的响应。",
    "missing_api_key": "未配置模型 API 密钥。",
    "invalid_configuration": "模型客户端配置无效。",
    "client_error": "模型客户端执行失败。",
}
_ENGLISH_ERRORS = {
    "timeout": "The model request timed out.",
    "rate_limit": "The model service is rate limiting requests.",
    "connection_error": "Unable to connect to the model service.",
    "service_error": "The model service is temporarily unavailable.",
    "authentication_error": "The model service rejected authentication.",
    "request_rejected": "The model service rejected the request.",
    "invalid_response": "The model returned an invalid or incomplete response.",
    "response_truncated": "The model response was truncated.",
    "missing_api_key": "The model API key is not configured.",
    "invalid_configuration": "The model client configuration is invalid.",
    "client_error": "The model client could not complete the request.",
}
_ENGLISH_STOPS = {
    "deadline_exceeded": "The task reached its time limit.",
    "model_request_limit": "The model request budget was exhausted.",
    "tool_call_limit": "The tool call budget was exhausted.",
    "repeated_tool_calls": "The model repeated a tool call already handled. The task stopped.",
}
_RETRYABLE_CODES = {"timeout", "rate_limit", "connection_error", "service_error"}


class _StopRun(Exception):
    def __init__(self, status, message, *, code=None):
        self.status = status
        self.message = message
        self.code = code


class AgentRunner:
    """Run one isolated task per invocation. The client sees only protocol messages."""

    def __init__(self, client: ModelClient, *, limits: RuntimeLimits | None = None, clock=monotonic, wait=sleep):
        self._client = client
        self._limits = limits if limits is not None else RuntimeLimits()
        self._clock = clock
        self._wait = wait

    def run(
        self, question, dataframe, *, allowed_columns, customer_id_column=None, clustering_authorization=None,
        conversation_plan=None, cached_segmentation=None, on_local_result=None,
    ) -> RunResult:
        state = _RunState(self._clock())
        english = prefers_english(question)
        if not isinstance(question, str) or not question.strip():
            return state.result("invalid_input", self._clock(), message="请输入分析问题。")

        definitions = get_tool_definitions()
        registered = {item["function"]["name"] for item in definitions}
        try:
            # Compute approved metadata through the same boundary as a tool call.
            # This is initial context, not a model-requested tool call.
            if customer_id_column is not None:
                if (
                    not isinstance(customer_id_column, str) or dataframe is None
                    or not hasattr(dataframe, "columns") or customer_id_column not in dataframe.columns
                    or not dataframe.columns.is_unique
                ):
                    return state.result("invalid_input", self._clock(), message="The unique customer ID configuration is invalid." if english else "独立客户标识配置无效。")
                allowed_columns = tuple(field for field in (allowed_columns or ()) if field != customer_id_column)
            read_only = bool(conversation_plan and (
                conversation_plan.historical_question or conversation_plan.task_intent == "knowledge_question"
            ))
            previous = conversation_plan.historical_results if conversation_plan else ()
            available = [name for name in (allowed_columns or ()) if dataframe is not None and name in dataframe.columns] if read_only else []
            if read_only:
                context_payload = {"ok": True, "data": {"approved_fields": available}} if conversation_plan.historical_question else None
            else:
                context_payload = execute_tool("get_dataset_schema", {}, dataframe, allowed_columns=allowed_columns).model_payload
                state.facts.extend(extract_facts("get_dataset_schema", context_payload))
                available = [row["column"] for row in context_payload.get("data", {}).get("fields", [])]
            authorization = clustering_authorization or (conversation_plan.authorization if conversation_plan else None)
            user_payload = {"question": question.strip(), "response_language": "English" if english else "Chinese"}
            if context_payload is not None:
                user_payload["dataset_context"] = context_payload
            if conversation_plan is not None:
                user_payload["conversation_context"] = json.loads(conversation_plan.model_json)
            if not self._matching_local_scope(cached_segmentation, dataframe, allowed_columns):
                cached_segmentation = None
            profile_followup = bool(conversation_plan and conversation_plan.profile_followup and cached_segmentation)
            policy = ToolExecutionPolicy(question, available, authorization, review_existing=profile_followup, read_only=read_only)
            state.intent_diagnostic = IntentDiagnostic(
                policy.ordered_fields, tuple(sorted(policy.cluster_counts)), policy.auto_k,
                policy.missing() if policy.needs_clarification else (),
                bool(conversation_plan and conversation_plan.history_used), profile_followup,
            )
            loaded = bool(previous) and all(
                item.source_identity == id(dataframe) and item.approved_fields == tuple(allowed_columns or ())
                for item in previous
            )
            reused = tuple(
                f"{item.name} (K={item.arguments['n_clusters']})" if "n_clusters" in item.arguments else item.name
                for item in previous
            ) if loaded else ()
            if conversation_plan:
                state.intent_diagnostic = replace(
                    state.intent_diagnostic, task_intent=conversation_plan.task_intent,
                    history_result_loaded=loaded, reused_analysis=reused,
                )
            if read_only:
                definitions = []
                if conversation_plan.historical_question and not loaded:
                    action = user_payload["conversation_context"]["analysis_state"]
                    missing_k = action.get("comparison_k")
                    what = {"explain_existing_k_evaluation": "候选 K 的评估结果",
                            "explain_existing_segmentation": "可供引用的已拟合分群结果",
                            "explain_existing_correlation": "已完成的相关性结果"}.get(action.get("action"), "所指的历史分析结果")
                    if missing_k is not None:
                        what = f"完整的当前分群及 K={missing_k} 的历史拟合结果"
                    if english:
                        what = {
                            "explain_existing_k_evaluation": "a saved comparison of candidate K values",
                            "explain_existing_segmentation": "a saved segmentation fit",
                            "explain_existing_correlation": "a saved correlation result",
                        }.get(action.get("action"), "the referenced analysis result")
                        if missing_k is not None:
                            what = f"both the current fit and an earlier K={missing_k} fit"
                        return state.result("completed", self._clock(), answer=f"This session does not have {what} to explain or compare.")
                    return state.result("completed", self._clock(), answer=f"当前会话没有保存{what}，暂时无法解释或比较。")
                for item in previous:
                    state.facts.extend(extract_facts(item.name, item.result.model_payload, _encode(item.arguments, sort_keys=True)))
                user_payload["read_only_instruction"] = (
                    "Explain or compare only the supplied saved results. Distinguish evaluated K from fitted K. "
                    "For business value, name the proxy and limitations; do not infer profitability or compare cluster IDs across fits."
                )
                if loaded and not user_payload["conversation_context"].get("historical_results"):
                    return state.result("completed", self._clock(), answer=(
                        ("Saved results exceed the context budget. Here is a local summary.\n\n" if english
                         else "历史结果超出本轮上下文预算，以下为本地摘要。\n\n")
                        + summary_table(state.facts, question=question)
                    ))
            if conversation_plan and conversation_plan.merge_error:
                state.intent_diagnostic = replace(state.intent_diagnostic, missing_parameters=("field_replacement",))
                return state.result("clarification_required", self._clock(), answer=conversation_plan.merge_error,
                                    error_code="task_merge_ambiguous")
            if conversation_plan and conversation_plan.merged_task:
                task = conversation_plan.merged_task
                state.intent_diagnostic = replace(state.intent_diagnostic, merged_parameters={
                    "tool": task.tool, "fields": list(task.fields), "k": task.k, "k_mode": task.k_mode,
                    "random_state": task.seed, "method": task.method, "preprocessing": task.preprocessing,
                })
            if policy.clustering_requested:
                user_payload["execution_intent"] = {
                    **policy.guidance(), "missing_parameters": list(state.intent_diagnostic.missing_parameters),
                }
            if profile_followup and not loaded:
                state.facts.extend(extract_facts(
                    "run_customer_segmentation", cached_segmentation.result.model_payload,
                    _encode(cached_segmentation.arguments, sort_keys=True),
                ))
            if customer_id_column is not None and not read_only and context_payload.get("ok"):
                try:
                    ids = dataframe[customer_id_column]
                    customers = int(ids.nunique(dropna=True))
                    id_observations = int(ids.count())
                except (TypeError, ValueError):
                    return state.result("invalid_input", self._clock(), message="Could not count unique customers using the configured ID field." if english else "无法按配置的标识字段统计独立客户。")
                state.facts.append(Fact("customers", customers, "authorized_local_id",
                                        denominator=id_observations, basis="非空标识去重"))
                user_payload["authorized_distinct_customer_count"] = customers
            state.messages.extend([
                {"role": "system", "content": SYSTEM_PROMPT + ("\nAnswer this turn in English, including clarification and error messages." if english else "")},
                {"role": "user", "content": _encode(user_payload)},
            ])
            revision_reminded = False
            while True:
                response = self._request_model(state, definitions)
                if not response.tool_calls:
                    if state.unresolved_features is not None and (not policy.auto_select or policy.locked_fields):
                        state.intent_diagnostic = replace(state.intent_diagnostic, missing_parameters=("replacement_features",))
                        return state.result("clarification_required", self._clock(),
                                            answer=policy.replace_infinite_question(state.unresolved_features),
                                            error_code="nonfinite_clustering_features")
                    if policy.needs_clarification:
                        return state.result("clarification_required", self._clock(), answer=policy.question)
                    if state.unresolved_policy:
                        code, reason = state.unresolved_policy
                        return state.result("policy_unresolved", self._clock(), error_code=code, message=reason)
                    task = conversation_plan.merged_task if conversation_plan else None
                    pending_fit = (
                        policy.auto_k and conversation_plan is not None
                        and conversation_plan.task_intent == "answer_clarification"
                        and user_payload["conversation_context"]["analysis_state"].get("action") == "segment_customers"
                        and state.intent_diagnostic.evaluated_best_k is not None
                        and state.intent_diagnostic.fitted_k is None
                    )
                    if pending_fit:
                        if not revision_reminded:
                            revision_reminded = True
                            state.messages.extend([
                                {"role": "assistant", "content": response.content},
                                {"role": "user", "content": _encode({
                                    "request": "Finish the original segmentation request. The user supplied the requested authorization. Use the best evaluated K and the same features and seed to fit the clusters now.",
                                    "evaluated_best_k": state.intent_diagnostic.evaluated_best_k,
                                })},
                            ])
                            state.model_round += 1
                            continue
                        return state.result("policy_unresolved", self._clock(), error_code="pending_fit_not_executed",
                                            message=("K was evaluated, but the model did not complete the requested fit."
                                                     if english else "已评估 K 值，但模型未完成请求的分群拟合。"))
                    if (
                        task and task.result is not None and conversation_plan.task_intent == "modify_parameters"
                        and not any(item.name == task.tool for item in state.tools)
                    ):
                        if not revision_reminded:
                            revision_reminded = True
                            state.messages.extend([
                                {"role": "assistant", "content": response.content},
                                {"role": "user", "content": _encode({
                                    "request": "The user already instructed this revision. Run the confirmed task; do not ask for confirmation again.",
                                    "merged_parameters": state.intent_diagnostic.merged_parameters,
                                })},
                            ])
                            state.model_round += 1
                            continue
                        return state.result("policy_unresolved", self._clock(), error_code="revision_not_executed",
                                            message=("The model did not apply the confirmed revision. No new result was produced." if english else "参数已确认，但模型仍未执行本轮修改。没有生成新分析结果。"))
                    return self._finish_answer(state, response.content.strip(), question)

                self._execute_batch(
                    state, response, registered, dataframe, allowed_columns, policy,
                    conversation_plan, cached_segmentation, on_local_result,
                )
                state.model_round += 1
        except _StopRun as stop:
            if stop.status == "clarification_required":
                return state.result(stop.status, self._clock(), answer=stop.message, error_code=stop.code)
            if stop.code == "response_truncated" and state.intent_diagnostic and state.intent_diagnostic.fitted_k is not None:
                state.fallback_used = True
                state.recovered = True
                state.validation_status = "deterministic_fallback"
                return state.result("completed", self._clock(),
                                    answer=("The fit succeeded, but the model response was truncated. Here is the local summary.\n\n"
                                            if english else "拟合已成功，模型说明因长度限制未完成。以下为本轮本地计算摘要。\n\n")
                                    + summary_table(state.facts, limit=36, question=question))
            message = stop.message
            if english:
                message = _ENGLISH_STOPS.get(stop.status, _ENGLISH_ERRORS.get(stop.code, message))
            return state.result(stop.status, self._clock(), error_code=stop.code, message=message)

    def _finish_answer(self, state, answer, question):
        english = prefers_english(question)
        if answer.startswith(CLARIFICATION_PREFIX):
            return state.result("clarification_required", self._clock(),
                                answer=answer[len(CLARIFICATION_PREFIX):].strip())
        validation = self._check_answer(state, answer)
        if not validation.issues:
            return state.result("completed", self._clock(), answer=answer)

        state.correction_start = len(state.requests)
        started = self._clock()
        try:
            state.messages.extend([
                {"role": "assistant", "content": answer},
                {"role": "user", "content": _encode({
                    "kind": "output_correction",
                    "request": "上一答复存在可确认的统计错误。请只用以下事实和原工具证据重新回答原问题。"
                               "不要调用工具，也不要重述未经确认的数字或阈值判断。"
                               "按记录数报告群大小；没有授权的独立客户数时不得给出该数字。",
                    "issues": [{"metric": item.metric, "code": item.code, "facts": item.fact_labels}
                               for item in validation.issues],
                    "reference_facts": summary_table(state.facts, limit=32, question=question),
                })},
            ])
            state.model_round += 1
            correction = self._request_model(state, [], allow_retries=False)
            if not correction.tool_calls and not correction.content.strip().startswith(CLARIFICATION_PREFIX):
                revised = correction.content.strip()
                verification = self._check_answer(state, revised)
                if not verification.issues and verification.checked:
                    state.recovered = True
                    state.correction_seconds = self._clock() - started
                    return state.result("completed", self._clock(), answer=revised)
        except _StopRun:
            pass  # Preserve the verified local analysis when the correction cannot be obtained safely.
        state.correction_seconds = self._clock() - started
        state.fallback_used = True
        state.recovered = any(fact.source != "get_dataset_schema" for fact in state.facts)
        state.validation_status = "deterministic_fallback"
        answer = ("The model’s statistical claims did not pass verification. Here is the local statistical summary.\n\n" if english else "模型答复中的统计表述未能通过核对。以下为程序从当前工具结果提取的统计摘要。\n\n")
        answer += summary_table(state.facts, limit=36, question=question)
        if any(item.metric == "correlation" for item in state.facts):
            answer += "\n\nCorrelation measures association and does not establish causation." if english else "\n\n相关性描述关联，不能据此证明因果。"
        if any(item.metric == "iqr" for item in state.facts):
            answer += "\n\nIQR flags potential outliers. Missing and non-finite values are counted separately." if english else "\n\nIQR 只标记潜在异常。缺失值和非有限值单独统计。"
        return state.result("completed", self._clock(), answer=answer)

    def _check_answer(self, state, answer):
        started = self._clock()
        result = validate_answer(answer, state.facts)
        state.validation_seconds += self._clock() - started
        state.validation_status = result.status
        state.checked_claims += result.checked
        state.inconsistencies += len(result.issues)
        return result

    def _remaining_time(self, state):
        remaining = self._limits.task_timeout - (self._clock() - state.started_at)
        if remaining <= 0:
            raise _StopRun("deadline_exceeded", "任务达到时间上限。")
        return remaining

    def _request_model(self, state, definitions, *, allow_retries=True):
        attempt = 0
        while True:
            remaining = self._remaining_time(state)
            if len(state.requests) >= self._limits.max_model_requests:
                raise _StopRun("model_request_limit", "已达到模型请求次数上限。")
            attempt += 1
            started = self._clock()
            timeout = min(self._limits.request_timeout, remaining)
            usage = None
            try:
                response = self._client.complete(
                    messages=deepcopy(state.messages), tools=deepcopy(definitions),
                    timeout=timeout,
                )
            except ModelClientError as error:
                code = error.code if error.code in _MODEL_ERRORS else "client_error"
                retryable = error.retryable and code in _RETRYABLE_CODES
                retry_after = error.retry_after
            except Exception:
                code, retryable, retry_after = "client_error", False, None
            else:
                elapsed = self._clock() - started
                if isinstance(response, ModelResponse) and isinstance(response.usage, TokenUsage):
                    usage = response.usage
                if elapsed <= timeout:
                    try:
                        self._validate_response(response)
                    except _StopRun as invalid:
                        state.requests.append(ModelRequestRecord(
                            state.model_round, attempt, elapsed, "invalid_response", usage,
                        ))
                        if isinstance(response, ModelResponse) and response.finish_reason == "length":
                            raise _StopRun(invalid.status, invalid.message, code="response_truncated") from None
                        raise
                    state.requests.append(ModelRequestRecord(state.model_round, attempt, elapsed, "received", usage))
                    self._remaining_time(state)
                    return response
                code, retryable, retry_after = "timeout", True, None

            state.requests.append(ModelRequestRecord(
                state.model_round, attempt, self._clock() - started, code, usage,
            ))
            remaining = self._remaining_time(state)
            if not allow_retries or not retryable or attempt > self._limits.max_retries:
                status = "invalid_response" if code == "invalid_response" else "model_error"
                raise _StopRun(status, _MODEL_ERRORS[code], code=code)
            if len(state.requests) >= self._limits.max_model_requests:
                raise _StopRun("model_request_limit", "已达到模型请求次数上限。", code=code)
            delay = self._limits.retry_delay * 2 ** min(attempt - 1, 6)
            if type(retry_after) in (int, float) and isfinite(retry_after) and retry_after >= 0:
                delay = max(delay, retry_after)
            if delay >= remaining:
                raise _StopRun("deadline_exceeded", "剩余任务时间不足以等待模型重试。", code=code)
            self._wait(delay)

    @staticmethod
    def _validate_response(response):
        def invalid():
            return _StopRun("invalid_response", _MODEL_ERRORS["invalid_response"], code="invalid_response")

        if not isinstance(response, ModelResponse) or response.finish_reason not in (None, "stop", "tool_calls"):
            raise invalid()
        if response.content is not None and not isinstance(response.content, str):
            raise invalid()
        if not isinstance(response.tool_calls, tuple):
            raise invalid()
        if not response.tool_calls:
            if (
                not response.content or not response.content.strip() or response.finish_reason == "tool_calls"
                or response.content.strip() == CLARIFICATION_PREFIX
            ):
                raise invalid()
            return
        ids = set()
        for call in response.tool_calls:
            if (
                not isinstance(call, ToolCall) or not isinstance(call.id, str) or not call.id.strip()
                or call.id in ids or not isinstance(call.name, str) or not call.name.strip()
                or not isinstance(call.arguments, str)
            ):
                raise invalid()
            ids.add(call.id)

    def _execute_batch(
        self, state, response, registered, dataframe, allowed_columns, policy,
        conversation_plan, cached_segmentation, on_local_result,
    ):
        calls = response.tool_calls
        if len(state.tools) + len(calls) > self._limits.max_tool_calls:
            raise _StopRun("tool_call_limit", "已达到工具调用次数上限。")
        # Avoid partial batches, which could leave tool_call_id entries unanswered.
        if len(state.requests) >= self._limits.max_model_requests:
            raise _StopRun("model_request_limit", "剩余模型请求次数不足以处理工具结果。")
        parsed = [_safe_argument_object(call.arguments) for call in calls]
        rejections = [policy.inspect(call.name, args, model_round=state.model_round)
                      for call, args in zip(calls, parsed)]
        if state.unresolved_features is not None and (not policy.auto_select or policy.locked_fields):
            rejections = [
                PolicyRejection("replacement_features_required",
                                "The user must approve a replacement for the non-finite feature.", ("replacement_features",))
                if issue and issue.code == "confirmed_features_mismatch" else issue
                for issue in rejections
            ]
        missing = next((issue for issue in rejections if issue and issue.missing), None)
        if missing:
            for call, args, issue in zip(calls, parsed, rejections):
                if issue:
                    state.blocked_tool_calls += 1
                self._diagnose(state, call.name, args, registered, allowed_columns, issue, paused=not issue)
            state.intent_diagnostic = replace(state.intent_diagnostic, missing_parameters=missing.missing)
            question = (policy.replace_infinite_question(state.unresolved_features)
                        if missing.code == "replacement_features_required" else policy.question_for(missing.missing))
            raise _StopRun("clarification_required", question, code=missing.code)
        signatures = [
            (call.name, _argument_signature(call.arguments, args))
            for call, args in zip(calls, parsed)
        ]
        if all(
            (*signature, issue.code) in state.seen_policy_rejections if issue else signature in state.seen_calls
            for signature, issue in zip(signatures, rejections)
        ):
            for call, args, issue in zip(calls, parsed, rejections):
                if issue:
                    state.blocked_tool_calls += 1
                self._diagnose(state, call.name, args, registered, allowed_columns, issue)
            error_code = next((issue.code for issue in rejections if issue), None)
            raise _StopRun("repeated_tool_calls", "模型重复了已处理的工具调用，任务已停止。", code=error_code)

        state.messages.append({
            "role": "assistant", "content": response.content,
            "tool_calls": [call.message() for call in calls],
        })
        for call, args, signature, issue in zip(calls, parsed, signatures, rejections):
            self._remaining_time(state)
            started = self._clock()
            if issue:
                state.blocked_tool_calls += 1
                state.seen_policy_rejections.add((*signature, issue.code))
                if issue.code not in {"profile_review_only", "history_read_only"}:
                    state.unresolved_policy = (issue.code, issue.reason)
                payload = tool_input_error(ToolInputError(
                    issue.code, issue.reason, details=policy.guidance(args),
                )).model_payload
            elif signature in state.seen_calls:
                payload = {"ok": False, "error": {
                    "code": "repeated_tool_call",
                    "message": "This tool call was already handled. Use its previous result or change the parameters.",
                }}
            else:
                state.seen_calls.add(signature)
                result = self._local_tool(
                    state, call, args, dataframe, allowed_columns, conversation_plan, cached_segmentation,
                )
                payload = result.model_payload
                params = self._effective_params(call.name, args)
                scope = _encode(params, sort_keys=True) if call.name in {
                    "run_customer_segmentation", "evaluate_clusters"
                } else None
                state.facts.extend(extract_facts(call.name, payload, scope))
                if payload["ok"] and on_local_result is not None:
                    on_local_result(LocalArtifact(call.name, params, result, id(dataframe), tuple(allowed_columns or ())))
            if call.name in CLUSTER_TOOLS:
                if payload["ok"]:
                    state.unresolved_features = None
                    if call.name == "evaluate_clusters":
                        best_k = policy.accept_evaluation(payload, state.model_round)
                        if best_k is not None:
                            state.intent_diagnostic = replace(state.intent_diagnostic, evaluated_best_k=best_k)
                        if state.unresolved_policy and state.unresolved_policy[0] == "confirmed_features_mismatch":
                            state.unresolved_policy = None
                    else:
                        state.unresolved_policy = None
                        fitted_k = payload.get("data", {}).get("requested_clusters")
                        state.intent_diagnostic = replace(state.intent_diagnostic, fitted_k=fitted_k)
                elif payload["error"]["code"] == "nonfinite_clustering_features":
                    state.unresolved_features = payload["error"]["details"]
            elapsed = self._clock() - started
            known = call.name in registered
            state.tools.append(ToolRecord(
                call.name if known else "<unregistered>",
                _record_parameters(args) if known else {},
                state.model_round, elapsed, payload["ok"],
                None if payload["ok"] else payload["error"]["code"],
            ))
            self._diagnose(
                state, call.name, args, registered, allowed_columns, issue,
                tool_error=None if payload["ok"] else payload["error"]["code"],
            )
            self._remaining_time(state)
            state.messages.append({"role": "tool", "tool_call_id": call.id, "content": _encode(payload)})

    @staticmethod
    def _diagnose(state, name, args, registered, approved, issue, *, paused=False, tool_error=None):
        known = name in registered
        params = _diagnostic_parameters(args, approved) if known else {}
        status = "blocked" if issue else "paused" if paused else "tool_error" if tool_error else "executed"
        code = issue.code if issue else "batch_paused" if paused else tool_error
        reason = issue.reason if issue else "Batch paused for user confirmation." if paused else None
        state.execution_diagnostics.append(ExecutionDiagnostic(
            name if known else "<unregistered>", params, state.model_round, status,
            code, reason, issue.missing if issue else (),
        ))


    @staticmethod
    def _matching_local_scope(artifact, dataframe, allowed_columns):
        return (
            artifact is not None and artifact.name == "run_customer_segmentation"
            and artifact.source_identity == id(dataframe)
            and artifact.approved_fields == tuple(allowed_columns or ())
        )

    @staticmethod
    def _effective_params(name, arguments):
        params = dict(arguments or {})
        if name == "get_correlation":
            params.setdefault("method", "pearson")
        if name in {"evaluate_clusters", "run_customer_segmentation"}:
            params.setdefault("random_state", 42)
        return params

    def _local_tool(self, state, call, arguments, dataframe, allowed_columns, plan, cached):
        params = self._effective_params(call.name, arguments)
        if call.name == "describe_columns" and arguments is not None and plan and plan.merged_task:
            task = plan.merged_task
            columns = params.get("columns")
            if task.tool == call.name and isinstance(columns, list) and columns != list(task.fields):
                return tool_input_error(ToolInputError(
                    "conversation_parameters_changed", "Use the merged task fields.",
                    details={"columns": list(task.fields)},
                ))
        if call.name == "get_correlation" and arguments is not None and plan is not None:
            columns = params.get("columns")
            wrong_fields = (
                plan.correlation_fields and isinstance(columns, list)
                and all(isinstance(field, str) for field in columns) and set(columns) != set(plan.correlation_fields)
            )
            wrong_method = plan.correlation_method and params["method"] != plan.correlation_method
            if wrong_fields or wrong_method:
                return tool_input_error(ToolInputError(
                    "conversation_parameters_changed", "Use the latest user-confirmed correlation fields and method.",
                    details={"columns": list(plan.correlation_fields), "method": plan.correlation_method},
                ))
        if (
            call.name in {"run_customer_segmentation", "evaluate_clusters"} and arguments is not None
            and plan is not None and plan.cluster_seed is not None and params["random_state"] != plan.cluster_seed
        ):
            return tool_input_error(ToolInputError(
                "conversation_parameters_changed", "Use the latest user-confirmed random seed.",
                details={"random_state": plan.cluster_seed},
            ))
        if (
            call.name == "run_customer_segmentation" and cached is not None and params == cached.arguments
            and not (plan is not None and plan.force_refit)
        ):
            return cached.result
        if call.name in {"evaluate_clusters", "run_customer_segmentation"} and arguments is not None:
            features = params.get("features")
            known = {fact.fields[0]: fact.value for fact in state.facts
                     if fact.source == "get_data_quality" and fact.metric == "nonfinite" and len(fact.fields) == 1}
            if (
                known and isinstance(features, list) and all(isinstance(field, str) for field in features)
                and set(features) <= set(allowed_columns or ())
                and any(known.get(field, 0) > 0 for field in features)
            ):
                error = clustering_feature_error(dataframe.loc[:, list(allowed_columns)], features, known_nonfinite=known)
                if error is not None:
                    return tool_input_error(error)
        return execute_tool(call.name, call.arguments, dataframe, allowed_columns=allowed_columns)


def _encode(value, *, sort_keys=False):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=sort_keys, separators=(",", ":"))


def _safe_argument_object(raw):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError
        return result

    def number(value):
        result = float(value)
        if not isfinite(result):
            raise ValueError
        return result

    if len(raw) > MAX_ARGUMENT_BYTES:
        return None
    try:
        value = json.loads(raw, object_pairs_hook=unique, parse_float=number, parse_constant=number)
        return value if isinstance(value, dict) else None
    except (ValueError, RecursionError):
        return None


def _argument_signature(raw, parsed):
    if parsed is not None:
        try:
            return _encode(parsed, sort_keys=True)
        except (ValueError, RecursionError):
            pass
    return raw


def _record_parameters(arguments):
    """Keep validated shapes and bounded settings; omit dataset field names."""
    if arguments is None:
        return {}
    result = {}
    for name in ("columns", "features", "k_values"):
        value = arguments.get(name)
        if isinstance(value, list):
            result[f"{name}_count"] = len(value)
    method = arguments.get("method")
    if method in ("pearson", "spearman"):
        result["method"] = method
    clusters = arguments.get("n_clusters")
    if type(clusters) is int and 2 <= clusters <= 10:
        result["n_clusters"] = clusters
    return result


def _diagnostic_parameters(arguments, approved):
    """Expose approved field labels and bounded numeric settings, never arbitrary model text."""
    result = _record_parameters(arguments)
    if arguments is None:
        return result
    fields = set(approved or ())
    for name in ("features", "columns"):
        requested = arguments.get(name)
        if isinstance(requested, list):
            visible = [item for item in requested[:32] if isinstance(item, str) and item in fields]
            result[name] = visible
            if len(visible) < len(requested):
                result[f"{name}_not_displayed"] = len(requested) - len(visible)
    candidates = arguments.get("k_values")
    if isinstance(candidates, list):
        result["k_values"] = [item for item in candidates[:16] if type(item) is int and 0 <= item <= 1000]
    seed = arguments.get("random_state")
    if type(seed) is int and 0 <= seed <= 2**32 - 1:
        result["random_state"] = seed
    count = arguments.get("n_clusters")
    if type(count) is int and 0 <= count <= 1000:
        result["n_clusters"] = count
    return result
