"""Dataset-scoped conversational memory. Local artifacts never enter model history."""

import json
import re
from dataclasses import dataclass, field

from user_analytics.agent.intent import CLUSTER_REQUEST, parse_field_intent, parse_k_intent, prefers_english, resolve_fields
from user_analytics.agent.policy import ClusteringAuthorization, authorize_feature_selection
from user_analytics.agent.tools import ToolResult


_REFERENCE = re.compile(r"这些字段|这两个字段|这两[个项列]|同样(?:的)?字段|上(?:一)?次|上(?:一)?轮|之前|沿用|刚才|重算|再算|这几个|same (?:fields|columns|features)|those (?:fields|columns)|these two|previous|earlier|last (?:time|result|run|analysis)|again|instead", re.I)
_CLUSTER = CLUSTER_REQUEST
_PROFILE = re.compile(r"画像|群(?:体|组|之间|有何|有什么)|各(?:个)?[群簇]|groups?|profiles?|clusters?|segments?", re.I)
_DIFFERENCE = re.compile(r"区别|差异|特点|特征|解释|对比|画像|different|distinguish|compare|differences?|profiles?|describe", re.I)
_METHOD = re.compile(r"(?<![a-z])(pearson|spearman)(?![a-z])|皮尔逊|斯皮尔曼|秩相关", re.I)
_SEED = re.compile(r"(?:随机种子|random(?: state| seed)?|seed)\s*(?:用|为|设为|改为|改成|固定为|固定|to|[=:：])?\s*(\d{1,10})(?!\d)", re.I)
_REPLACE = re.compile(r"(?:把|将)\s*(?P<zh_from>[^，。；!?]+?)\s*(?:换成|替换为|改成|替换成)\s*(?P<zh_to>[^，。；!?]+)|"
                      r"\b(?:replace|swap)\s+(?P<en_from>.+?)\s+(?:with|for)\s+(?P<en_to>[^,;!?]+)", re.I)
_KEEP = re.compile(r"其他条件|其他参数|其余条件|保持不变|照旧|keep.{0,30}(?:same|unchanged)|all else equal|same settings", re.I)
_BEFORE_AFTER = re.compile(r"前后|修改前|改动前|before and after|previous versus|previous and current", re.I)

_REFIT = re.compile(r"(?<!不)(?<!不要)(?<!无需)(?:重新(?:进行|执行)?(?:分群|聚类|拟合)|再(?:做|跑).{0,8}(?:分群|聚类))"
                     r"|(?<!don't )(?<!not )(?<!without )\b(?:refit|re[- ]?cluster)\b", re.I)
_NEW_TOPIC = re.compile(r"质量|缺失|相关性|描述统计|\bquality\b|\bcorrelation\b|\bdescriptive\b", re.I)
_FIT = "run_customer_segmentation"
_ANALYTIC = {"get_correlation", "describe_columns", "evaluate_clusters", _FIT}
_READ_ACT = re.compile(r"为什么|为何|怎么选|怎么样|如何解读|解释|含义|表现|有什么|区别|差异|特征|特点|价值|哪个|对比|比较|why|explain|interpret|meaning|distinguish|compare|difference|profile|valuable|business potential|which|how did", re.I)
_PAST = re.compile(r"这个|这次|这些|其他|已有|上次|上轮|之前|此前|刚才|结果|各群|各个群|latest|previous|earlier|existing|those|that|other|already", re.I)
_EVALUATION = re.compile(r"数量|群数|簇数|轮廓|候选|inertia|silhouette|cluster count|candidate|(?<![a-z])k(?![a-z])", re.I)
_COMPARE_PAST = re.compile(r"对比|比较|区别|差异|compare|difference|versus", re.I)
_CHANGE = re.compile(r"改(?:为|成|用)|换成|替换|试试|重算|再算|switch|change|instead|try|recalculate", re.I)
_GENERAL = re.compile(r"^(?:请问[，, ]*)?(?:什么是|何谓|如何计算|一般|what is|how (?:does|is|do)|define)", re.I)
_EXECUTE = re.compile(r"请(?:用|按|对|先|帮)|直接执行|重新|计算|拟合|自动选|\b(?:run|compute|fit|evaluate)\b", re.I)
_MAX_QUESTION = 3000
_MAX_ANSWER = 650


@dataclass(frozen=True)
class MemoryLimits:
    history_messages: int = 8
    context_tokens: int = 3800

    def __post_init__(self):
        if type(self.history_messages) is not int or not 0 <= self.history_messages <= 40:
            raise ValueError("History messages must be an integer from 0 to 40.")
        if type(self.context_tokens) is not int or not 256 <= self.context_tokens <= 16000:
            raise ValueError("Context budget must be an integer from 256 to 16000.")


@dataclass(frozen=True)
class LocalArtifact:
    name: str
    arguments: dict
    result: ToolResult = field(repr=False)
    source_identity: int = field(repr=False)
    approved_fields: tuple[str, ...] = field(repr=False)


@dataclass(frozen=True)
class PendingQuestion:
    question: str
    clarification: str
    fields: tuple[str, ...]
    action: str | None
    cluster_count: int | None = None
    random_state: int | None = None
    auto_k: bool = False


@dataclass(frozen=True)
class TurnPlan:
    model_json: str
    authorization: ClusteringAuthorization | None
    correlation_fields: tuple[str, ...] = ()
    correlation_method: str | None = None
    profile_followup: bool = False
    pending_action: str | None = None
    fields: tuple[str, ...] = ()
    cluster_seed: int | None = None
    prior_correlation: dict | None = field(default=None, repr=False)
    history_used: bool = False
    force_refit: bool = False
    task_intent: str = "new_analysis"
    historical_results: tuple[LocalArtifact, ...] = field(default=(), repr=False)
    historical_question: bool = False
    merged_task: "AnalysisTask | None" = field(default=None, repr=False)
    merge_error: str | None = None


def _encoded(payload):
    return json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _fields(arguments):
    values = arguments.get("columns", arguments.get("features", ()))
    return tuple(values) if isinstance(values, (list, tuple)) else ()


def _method(question):
    found = _METHOD.search(question)
    if found is None:
        return None
    value = found[0].casefold()
    return "pearson" if value in ("pearson", "皮尔逊") else "spearman"


@dataclass(frozen=True)
class AnalysisTask:
    """A successful, scoped configuration, or its proposed next revision."""

    dataset_id: str
    approved_fields: tuple[str, ...]
    tool: str
    fields: tuple[str, ...]
    k: int | None = None
    seed: int | None = None
    k_mode: str | None = None
    method: str | None = None
    result: LocalArtifact | None = field(default=None, repr=False)

    @property
    def preprocessing(self):
        if self.tool == _FIT:
            return "numeric_median_then_standard_scale;categorical_mode_then_one_hot"
        return None


def _replace_fields(edit, allowed, base, *, english):
    old, new = (parse_field_intent(part, allowed) for part in
                (edit["zh_from"] or edit["en_from"], edit["zh_to"] or edit["en_to"]))
    if old.ambiguous or new.ambiguous or len(old.fields) != 1 or len(new.fields) != 1:
        return (), ("Please identify the current and replacement fields by their exact approved names."
                    if english else "请分别确认要替换的原字段和新字段，两个名称都需要在已授权列中唯一匹配。")
    old, new = old.fields, new.fields
    if old[0] not in base:
        return (), (f"The last matching analysis did not use {old[0]}. Which field should I replace?"
                    if english else f"上一次匹配的成功分析未使用 {old[0]}，请确认要替换哪个字段。")
    updated = tuple(new[0] if name == old[0] else name for name in base)
    if len(set(updated)) != len(updated):
        return (), ("That replacement would duplicate an existing field. Choose another approved field."
                    if english else "替换会产生重复字段，请指定另一个已授权字段。")
    return updated, None


def _scoped_fields(question, allowed, previous, *, referenced):
    matched = parse_field_intent(question, allowed)
    return matched.fields or (previous if referenced and not matched.ambiguous else ())


def _compact(tool):
    """Extract only known numeric summaries. Never inspect ToolResult.local_result."""
    data = tool.result.model_payload.get("data", {})
    if tool.name == _FIT:
        result = {key: data[key] for key in ("features", "sample_count", "requested_clusters", "random_state",
                                             "clusters", "numeric_profile", "categorical_profile", "actual_clusters", "inertia", "silhouette") if key in data}
        for key in ("numeric_profile", "categorical_profile"):
            if key in result:
                result[key + "_total"] = len(result[key])
                result[key] = result[key][:10]
        return result
    if tool.name == "evaluate_clusters":
        result = {key: data[key] for key in ("features", "evaluations", "random_state") if key in data}
        if result.get("evaluations"):
            result["best_k"] = max(result["evaluations"], key=lambda row: (row["Silhouette Score"], -row["K"]))["K"]
        return result
    if tool.name == "get_correlation":
        return {key: data[key] for key in ("method", "fields", "matrix", "pair_counts") if key in data}
    if tool.name == "describe_columns":
        return {key: data.get(key, [])[:5] for key in ("numeric", "categorical")}
    if tool.name == "get_data_quality":
        return {
            "duplicates": data.get("duplicates"),
            "total_missing_in_approved_fields": data.get("missing", {}).get("total_missing"),
            "nonfinite_fields": [
                {"field": row["column"], "count": row["non_finite_count"]}
                for row in data.get("outliers", []) if row["non_finite_count"]
            ][:12],
        }
    if tool.name == "get_dataset_schema":
        return {k: data[k] for k in ("row_count", "visible_field_count", "fields") if k in data}
    return {}


@dataclass
class ConversationMemory:
    dataset_id: str
    allowed_fields: tuple[str, ...]
    limits: MemoryLimits = field(default_factory=MemoryLimits)
    history: list[tuple[str, str]] = field(default_factory=list, repr=False)
    recent_fields: tuple[str, ...] = ()
    last_parameters: dict = field(default_factory=dict)
    last_analysis: str | None = None
    pending: PendingQuestion | None = None
    summaries: dict = field(default_factory=dict, repr=False)
    latest_segmentation: LocalArtifact | None = field(default=None, repr=False)

    saved_results: dict[str, LocalArtifact] = field(default_factory=dict, repr=False)
    fitted_results: list[LocalArtifact] = field(default_factory=list, repr=False)
    last_result_name: str | None = None
    active_tasks: dict[str, AnalysisTask] = field(default_factory=dict, repr=False)
    active_task_name: str | None = None

    def _task(self, tool):
        task = self.active_tasks.get(tool)
        if task and (task.dataset_id, task.approved_fields) == (self.dataset_id, self.allowed_fields):
            return task
        return None

    def _historical(self, question, parsed_k):
        """Resolve a read operation against the result type, not the mention of an analysis name."""
        if _GENERAL.search(question) and not _PAST.search(question):
            return "knowledge_question", (), False, "knowledge_question"
        if parsed_k.auto or (_CHANGE.search(question) and not _BEFORE_AFTER.search(question)) or _REFIT.search(question):
            return None
        comparison = bool(_COMPARE_PAST.search(question) and (_PAST.search(question) or _BEFORE_AFTER.search(question)))
        why_count = bool(parsed_k.fixed is not None and re.search(r"\b(?:why|explain|how did)\b", question, re.I))
        read = bool(_READ_ACT.search(question) and (_PAST.search(question) or _PROFILE.search(question) or why_count))
        if not (comparison or read) or _EXECUTE.search(question) and not _PAST.search(question):
            return None
        saved = self.saved_results
        if _CLUSTER.search(question) or _PROFILE.search(question) or why_count or comparison and parsed_k.fixed is not None:
            if _EVALUATION.search(question) or why_count:
                name = "evaluate_clusters"
                assets = tuple(a for a in (saved.get(name), self.latest_segmentation) if a is not None)
                if name not in saved:
                    assets = ()
            elif comparison and (parsed_k.fixed is not None or _BEFORE_AFTER.search(question)):
                name = _FIT
                previous = next((a for a in reversed(self.fitted_results)
                                 if (parsed_k.fixed is None or a.arguments.get("n_clusters") == parsed_k.fixed)
                                 and a is not self.latest_segmentation), None)
                assets = (self.latest_segmentation, previous) if self.latest_segmentation and previous else ()
            else:
                name = _FIT
                assets = (self.latest_segmentation,) if self.latest_segmentation else ()
        else:
            topics = (
                (r"相关|配对|correlat|pairs?|pearson|spearman", "get_correlation"),
                (r"缺失|异常|质量|missing|outlier|quality", "get_data_quality"),
                (r"均值|中位数|描述|mean|median|descriptive", "describe_columns"),
                (r"结构|类型|schema|dtype", "get_dataset_schema"),
            )
            name = next((tool for pattern, tool in topics if re.search(pattern, question, re.I)),
                        self.last_result_name or self.last_analysis)
            if name is None and not _PAST.search(question):
                return None
            assets = (saved[name],) if name in saved else ()
        action = {
            _FIT: "explain_existing_segmentation",
            "evaluate_clusters": "explain_existing_k_evaluation",
            "get_correlation": "explain_existing_correlation",
        }.get(name, "explain_existing_analysis")
        return ("compare_history" if comparison else "explain_history"), assets, True, action

    def prepare(self, question):
        method = _method(question)
        active_cluster = self.last_analysis in {_FIT, "evaluate_clusters"}
        parsed_k = parse_k_intent(question, allow_bare=bool(self.pending or active_cluster))
        historical = self._historical(question, parsed_k)
        if historical:
            intent, assets, wants_history, action = historical
            summaries = [{"tool": item.name, "data": _compact(item)} for item in assets]
            payload = {"analysis_state": {"action": action, "task_intent": intent}}
            if summaries:
                payload["historical_results"] = summaries
                if len(summaries) == 1:
                    payload["recent_result"] = summaries[0]["data"]  # legacy one-result context
                if not self._fits(payload):
                    payload.pop("recent_result", None)
                if not self._fits(payload):
                    for item in summaries:
                        item["data"].pop("categorical_profile", None)
                        if "numeric_profile" in item["data"]:
                            item["data"]["numeric_profile"] = item["data"]["numeric_profile"][:5]
                if not self._fits(payload):
                    payload.pop("historical_results", None)
            payload["analysis_state"]["requested_history"] = action
            if intent == "compare_history" and parsed_k.fixed is not None:
                payload["analysis_state"]["comparison_k"] = parsed_k.fixed
            return TurnPlan(
                _encoded(payload), None, profile_followup=action == "explain_existing_segmentation" and bool(assets),
                history_used=bool(assets), task_intent=intent, historical_results=assets,
                historical_question=wants_history,
            )
        count, auto_k = parsed_k.fixed, parsed_k.auto
        auto_fields = authorize_feature_selection(question)
        explicit = bool(resolve_fields(question, self.allowed_fields))
        continuer = bool(_REFERENCE.search(question) or auto_k or count is not None or _SEED.search(question))
        new_topic = bool(_NEW_TOPIC.search(question) and not _CLUSTER.search(question) and not auto_k and count is None)
        continuing = bool(self.pending and not new_topic and (
            continuer or explicit or auto_fields or _CLUSTER.search(question)
        ))
        if continuing and count is None and not auto_k and not parsed_k.has_range:
            count = self.pending.cluster_count
            auto_k = count is None and self.pending.auto_k and not parsed_k.auto_denied
        edit = _REPLACE.search(question)
        explicit_seed_match = _SEED.search(question)
        modifying = bool(edit or _KEEP.search(question) or explicit_seed_match or _CHANGE.search(question) or _REFIT.search(question))
        topic = ("get_correlation" if method or re.search(r"相关|correlat", question, re.I) else
                 "describe_columns" if re.search(r"描述统计|descriptive|summari[sz]e", question, re.I) else
                 _FIT if _CLUSTER.search(question) or auto_k or count is not None or explicit_seed_match else
                 self.active_task_name)
        anchor = self._task(topic) if modifying or auto_k or count is not None else None
        fit_anchor = self.latest_segmentation if topic == _FIT and (anchor or auto_k or count is not None) else None
        base_fields = (self.pending.fields if continuing and self.pending.fields else
                       anchor.fields if anchor else _fields(fit_anchor.arguments) if fit_anchor else self.recent_fields)
        if edit and not anchor and not (continuing and self.pending.fields):
            merge_error = ("There is no matching completed analysis to revise. Please specify the analysis settings first."
                           if prefers_english(question) else "当前会话没有匹配的成功分析配置，无法确定要保留的字段和参数，请先指定分析配置。")
            fields = ()
        elif edit:
            fields, merge_error = _replace_fields(edit, self.allowed_fields, base_fields, english=prefers_english(question))
        else:
            merge_error = None
            fields = _scoped_fields(
                question, self.allowed_fields, base_fields,
                referenced=not auto_fields and bool(anchor or _REFERENCE.search(question) or continuing or auto_k
                            or count and (active_cluster or fit_anchor is not None) or method and self.last_analysis == "get_correlation"),
            )
        if anchor and anchor.tool == _FIT and count is None and not auto_k and not parsed_k.has_range:
            count = anchor.k
        profile = bool(self.latest_segmentation and _PROFILE.search(question) and _DIFFERENCE.search(question)
                       and not explicit and count is None and not auto_k and not auto_fields and not _REFIT.search(question))
        force_refit = bool(_REFIT.search(question))
        if profile:
            fields = ()
        cluster = bool(_CLUSTER.search(question) or continuing and self.pending.action == "segmentation"
                       or auto_k or profile or anchor is not None and anchor.tool == _FIT or count is not None and (active_cluster or fit_anchor is not None) or parsed_k.has_range)
        explicit_seed = _SEED.search(question)
        seed = int(explicit_seed[1]) if explicit_seed and int(explicit_seed[1]) <= 2**32 - 1 else None
        if seed is None and continuing:
            seed = self.pending.random_state
        if seed is None and anchor and anchor.tool == _FIT:
            seed = anchor.seed
        if seed is None and active_cluster and continuer and not profile:
            seed = self.last_parameters.get("random_state")
        previous_correlation = bool(self.last_analysis == "get_correlation" and _REFERENCE.search(question)
                                    and re.search(r"配对|解释|怎么看|理解|pairs?|interpret|explain|mean", question, re.I)
                                    and not explicit and not method)
        correlation = bool(method or previous_correlation or re.search(r"相关|correlat", question, re.I)
                           or _REPLACE.search(question) and self.last_analysis == "get_correlation")
        correlation = correlation or bool(anchor and anchor.tool == "get_correlation")
        if correlation and method is None and anchor and anchor.tool == "get_correlation":
            method = anchor.method
        correlation_fields = fields if correlation and len(fields) >= 2 else ()
        if correlation and method is None and _REFERENCE.search(question):
            method = self.last_parameters.get("method")
        # Only inherit a cluster count on a clear follow-up. A new analysis starts with no
        # confirmed K unless the current question provides one.
        auth = None
        if cluster and not profile and (fields or count is not None or auto_k or continuing or auto_fields):
            auth = ClusteringAuthorization(
                features=fields, cluster_count=count, auto_select=auto_fields, auto_select_k=auto_k,
                continuing=bool(continuing or _REFERENCE.search(question) or auto_k or anchor),
            )

        merged = None
        if cluster and not profile or anchor and anchor.tool in ("get_correlation", "describe_columns"):
            merged = AnalysisTask(self.dataset_id, self.allowed_fields, _FIT if cluster else anchor.tool, fields,
                                  count, seed, "automatic" if auto_k else "fixed" if count is not None else None, method, anchor.result if anchor else None)
        state = {}
        if merged:
            state["merged_task"] = {"tool": merged.tool, "fields": list(merged.fields), "k": merged.k,
                                    "k_mode": merged.k_mode, "random_state": merged.seed, "method": merged.method}
        if fields:
            state["resolved_fields"] = list(fields)
        if method:
            state["correlation_method"] = method
        if count is not None:
            state["confirmed_cluster_count"] = count
        if auto_k:
            state["auto_select_cluster_count"] = True
        if seed is not None and cluster and not profile:
            state["confirmed_random_state"] = seed
        if continuing:
            state["pending_request"] = self.pending.question[:_MAX_QUESTION]
            state["pending_clarification"] = self.pending.clarification[:480]
        if cluster and not profile:
            original_request = self.pending.question if continuing else question
            state["action"] = ("evaluate_k" if re.search(r"评估|比较|evaluate|compare", original_request, re.I)
                               else "segment_customers")
        if profile:
            state["action"] = "explain_existing_segmentation"
        if previous_correlation:
            state["action"] = "explain_existing_correlation"
        selected_summary = (
            self.summaries.get(_FIT) if profile else
            None if auto_k else
            self.summaries.get("get_correlation") if previous_correlation else None
        )
        payload = {"analysis_state": state}
        if self._fits({**payload, "recent_result": selected_summary}) and selected_summary:
            payload["recent_result"] = selected_summary
        elif selected_summary:
            slim = {key: selected_summary[key] for key in ("features", "sample_count", "clusters", "evaluations") if key in selected_summary}
            if self._fits({**payload, "recent_result": slim}):
                payload["recent_result"] = slim
        history = []
        for user, assistant in reversed(self.history):
            pair = [{"role": "user", "text": user[:_MAX_QUESTION]}, {"role": "assistant", "text": assistant[:_MAX_ANSWER]}]
            if len(history) + 2 > self.limits.history_messages:
                break
            # Never create a half-message pair; shrink old turns instead of raw tool transcripts.
            for cap in (None, 280, 100):
                candidate = pair if cap is None else [{**m, "text": m["text"][:cap]} for m in pair]
                if self._fits({**payload, "history": candidate + history}):
                    history = candidate + history
                    break
            else:
                break
        if history:
            payload["history"] = history
        if not self._fits(payload):
            # Keep trusted resolved parameters in TurnPlan even if rich context cannot fit.
            payload = {"analysis_state": {key: value for key, value in state.items()
                                          if key in {"action", "correlation_method", "confirmed_cluster_count",
                                                     "auto_select_cluster_count", "confirmed_random_state"}}}
        return TurnPlan(
            _encoded(payload), auth, correlation_fields, method if correlation else None, profile,
            "segmentation" if cluster and not profile else None, fields, seed if cluster and not profile else None,
            selected_summary if previous_correlation and payload.get("recent_result") is selected_summary else None,
            bool(anchor or history or continuing or fields and not explicit and base_fields or profile), force_refit,
            "answer_clarification" if continuing else "modify_parameters" if modifying or anchor else "new_analysis",
            merged_task=merged, merge_error=merge_error,
        )

    def _fits(self, payload):
        # ASCII-escaped byte length plus framing reserve is deliberately conservative.
        return len(_encoded(payload).encode("ascii")) + 32 <= self.limits.context_tokens

    def accept(self, question, answer, status, plan, artifacts):
        self.history.append((question[:_MAX_QUESTION], answer[:_MAX_ANSWER]))
        self.history[:] = self.history[-max(1, self.limits.history_messages // 2):]
        if status == "clarification_required":
            count = plan.authorization.cluster_count if plan.authorization is not None else None
            auto_k = bool(plan.authorization and plan.authorization.auto_select_k and count is None)
            self.pending = PendingQuestion(question, answer, plan.fields, plan.pending_action, count, plan.cluster_seed, auto_k)
        elif not plan.historical_question and plan.task_intent != "knowledge_question":
            self.pending = None
        if status not in ("completed", "clarification_required") and not artifacts:
            return
        for artifact in artifacts:
            self.saved_results[artifact.name] = artifact
            self.last_result_name = artifact.name
            compact = _compact(artifact)
            if compact:
                self.summaries[artifact.name] = compact
            if artifact.name in _ANALYTIC:
                fields = _fields(artifact.arguments)
                if fields:
                    self.recent_fields = fields
                self.last_parameters = {
                    key: artifact.arguments[key] for key in ("method", "n_clusters", "k_values", "random_state")
                    if key in artifact.arguments
                }
                self.last_analysis = artifact.name
            if artifact.name in _ANALYTIC:
                args = artifact.arguments
                self.active_tasks[artifact.name] = AnalysisTask(
                    self.dataset_id, self.allowed_fields, artifact.name, _fields(args),
                    args.get("n_clusters"), args.get("random_state"),
                    ("automatic" if plan.authorization and plan.authorization.auto_select_k else "fixed") if artifact.name == _FIT else None,
                    args.get("method"), artifact,
                )
                self.active_task_name = artifact.name
            if artifact.name == _FIT:
                self.latest_segmentation = artifact
                self.fitted_results[:] = [item for item in self.fitted_results if item.arguments != artifact.arguments]
                self.fitted_results.append(artifact)
                self.fitted_results[:] = self.fitted_results[-4:]
