"""Server-side authorization for model-selected clustering operations."""

import re
from dataclasses import dataclass

from user_analytics.agent.intent import CLUSTER_REQUEST, MAX_K, MIN_K, normalized, parse_field_intent, parse_k_intent, prefers_english


CLUSTER_TOOLS = {"evaluate_clusters", "run_customer_segmentation"}
_COMPARE = re.compile(r"评估|比较|候选|轮廓|选.{0,5}簇数|evaluat|compar|candidate|silhouette", re.I)
_AUTO_FEATURES = re.compile(
    r"(?:自动|自行|自主|由你|你来|授权你|允许你).{0,20}(?:字段|变量|特征)"
    r"|(?:choose|pick|select)\s+(?:(?:which|the|your|suitable|appropriate|best|relevant|analysis)\s+){0,4}(?:features|fields|columns|variables)\b", re.I,
)
_DENY = re.compile(r"(?:不要|别|不允许|禁止|不得|没授权).{0,12}(?:自动|自行|自主|你决定|由你)|\b(?:do not|don't|never)\b.{0,35}(?:choose|pick|select|decide)", re.I)
_ASK_ONLY = re.compile(r"如何|什么是|是什么|能否证明|能证明|^why\b|^what is\b|^how (?:does|would)\b", re.I)


def authorize_feature_selection(text):
    return bool(_AUTO_FEATURES.search(text) and not _DENY.search(text))


@dataclass(frozen=True)
class ClusteringAuthorization:
    """Optional trusted application input. A model cannot supply this object."""

    features: tuple[str, ...] = ()
    cluster_count: int | None = None
    auto_select: bool = False
    auto_select_k: bool = False
    continuing: bool = False


@dataclass(frozen=True)
class PolicyRejection:
    code: str
    reason: str
    missing: tuple[str, ...] = ()


class ToolExecutionPolicy:
    """Bind calls to user-approved fields and an explicit or evaluated K."""

    def __init__(self, question, approved_fields, authorization=None, *, review_existing=False, read_only=False):
        text = normalized(question)
        self.english = prefers_english(question)
        self.approved_fields = tuple(approved_fields)
        self.review_existing = review_existing
        self.read_only = read_only
        auth = authorization or ClusteringAuthorization()
        current = parse_k_intent(text)
        stated = parse_field_intent(text, approved_fields)
        self.ambiguous_fields = stated.ambiguous
        ordered = auth.features or stated.fields
        self.ordered_fields = tuple(field for field in ordered if field in approved_fields)
        self.fields = set(self.ordered_fields)
        self.auto_select = auth.auto_select or authorize_feature_selection(text)
        fixed = current.fixed if current.fixed is not None else None if current.auto or current.has_range else auth.cluster_count
        self.ambiguous_k = current.ambiguous
        self.cluster_counts = {fixed} if fixed is not None and not self.ambiguous_k else set()
        self.auto_k = not self.ambiguous_k and fixed is None and (current.auto or not current.has_range and not current.auto_denied and auth.auto_select_k)
        self.locked_fields = bool(self.ordered_fields)
        self.comparison = bool(current.has_range or _COMPARE.search(text))
        self.clustering_requested = not (review_existing or read_only) and (
            auth.continuing or bool(CLUSTER_REQUEST.search(text) and not _ASK_ONLY.search(text))
        )
        self.evaluated = {}

    def missing(self, *, fit=False):
        result = []
        if self.ambiguous_fields or (not self.auto_select and len(self.fields) < 2):
            result.append("features")
        if any(not MIN_K <= value <= MAX_K for value in self.cluster_counts):
            result.append("valid_cluster_count")
        elif self.ambiguous_k or not self.cluster_counts and not self.auto_k and (fit or not self.comparison):
            result.append("cluster_count")
        return tuple(result)

    @property
    def needs_clarification(self):
        return self.clustering_requested and bool(self.missing())

    def inspect(self, name, params, *, model_round=None):
        if self.review_existing and name in CLUSTER_TOOLS:
            return PolicyRejection("profile_review_only", "The user asked to explain the stored fit, not to refit or evaluate K.")
        if self.read_only:
            return PolicyRejection("history_read_only", "Use the supplied result summaries. Do not run an analysis tool for this read-only question.")
        if name not in CLUSTER_TOOLS:
            if self.needs_clarification and name != "get_dataset_schema":
                return self._missing_rejection(self.missing())
            return None
        missing = self.missing(fit=name == "run_customer_segmentation")
        if missing:
            return self._missing_rejection(missing)
        if not isinstance(params, dict):
            return None  # Existing tool validation handles malformed arguments.
        features = params.get("features")
        valid_features = isinstance(features, list) and all(isinstance(field, str) for field in features)
        if valid_features and (self.locked_fields or not self.auto_select) and set(features) != self.fields:
            return PolicyRejection("confirmed_features_mismatch", "Requested fields differ from the user-confirmed fields. Use those exact field names.")
        count = params.get("n_clusters")
        if name == "run_customer_segmentation" and type(count) is int:
            if self.cluster_counts and count not in self.cluster_counts:
                return PolicyRejection("confirmed_k_mismatch", "Requested K differs from the user's fixed K. Use the confirmed value.")
            if self.auto_k and valid_features and model_round is not None:
                key = self._fit_key(features, params.get("random_state", 42))
                match = self.evaluated.get(key)
                if not match or match[0] >= model_round:
                    return PolicyRejection("k_evaluation_required", "Evaluate candidate K values for the selected fields and seed, then use the result to fit.")
                if count != match[1]:
                    return PolicyRejection("evaluated_k_mismatch", "Use the K with the highest silhouette score from the completed evaluation.")
        return None

    def block(self, name, params):
        """Convenience predicate for callers inspecting authorization only."""
        return self.inspect(name, params) is not None

    def accept_evaluation(self, payload, model_round):
        if not self.auto_k or not payload.get("ok"):
            return
        data = payload.get("data", {})
        values = data.get("evaluations") or []
        if not values:
            return
        best = max(values, key=lambda item: (item["Silhouette Score"], -item["K"]))
        self.evaluated[self._fit_key(data["features"], data["random_state"])] = (model_round, best["K"])
        return best["K"]

    def guidance(self, params=None):
        info = {
            "confirmed_features": list(self.ordered_fields),
            "confirmed_k": sorted(self.cluster_counts),
            "auto_k_authorized": self.auto_k,
        }
        if isinstance(params, dict) and isinstance(params.get("features"), list):
            match = self.evaluated.get(self._fit_key(params["features"], params.get("random_state", 42)))
            if match:
                info["highest_silhouette_k"] = match[1]
        return info

    @staticmethod
    def _fit_key(features, seed):
        if any(not isinstance(field, str) for field in features) or type(seed) is not int:
            return None
        return tuple(sorted(features)), seed

    @staticmethod
    def _missing_rejection(missing):
        code = {
            ("features",): "clustering_features_required",
            ("cluster_count",): "clustering_k_required",
            ("valid_cluster_count",): "clustering_k_out_of_range",
        }.get(missing, "clustering_parameters_required")
        return PolicyRejection(code, "Clustering requires user confirmation for: " + ", ".join(missing) + ".", missing)

    def replace_infinite_question(self, details):
        invalid = ", ".join(details["invalid_features"])
        alternatives = ", ".join(details["alternative_fields"])
        if self.english:
            available = f" Approved alternatives: {alternatives}." if alternatives else ""
            return f"{invalid} contains +inf or -inf and cannot be fitted.{available} Which replacement should I use?"
        available = f"可选的已批准字段包括 {alternatives}。" if alternatives else ""
        return f"{invalid} 含无穷值，不能用于聚类。{available}请确认替换字段，我不会自行更改你的字段。"

    def question_for(self, missing):
        messages = []
        if "features" in missing and self.ambiguous_fields:
            messages.append(
                "A field reference is ambiguous. Please give the exact approved column names, including units where applicable."
                if self.english else "字段名称存在歧义，请提供已授权列的准确名称（必要时包含单位）。"
            )
        elif "features" in missing:
            messages.append(
                "Which approved fields should I use for clustering? Select at least two, or authorize me to choose."
                if self.english else "请指定至少两个用于分群的已授权字段，或授权我选择字段。"
            )
        if "valid_cluster_count" in missing:
            messages.append(
                f"Please provide a K from {MIN_K} to {MAX_K}."
                if self.english else f"请将 K 指定为 {MIN_K} 到 {MAX_K} 之间的整数。"
            )
        if "cluster_count" in missing:
            messages.append(
                "How many groups should I fit, or may I choose the count using model evaluation?"
                if self.english else "请指定需要几个客户群，或授权我根据评估结果选择群数。"
            )
        return " ".join(messages) if self.english else "".join(messages)

    @property
    def question(self):
        return self.question_for(self.missing())
