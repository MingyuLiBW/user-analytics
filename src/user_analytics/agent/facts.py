"""Typed aggregate facts sourced only from allowed tool payloads."""

from dataclasses import dataclass
from math import isfinite

from user_analytics.agent.intent import mentions_field, prefers_english


LABELS = {
    "records": "总记录数", "distinct_records": "非重复记录数", "customers": "独立客户数",
    "duplicates": "重复记录数", "valid": "有效样本数", "pairs": "有效配对数",
    "missing": "缺失值数", "nonfinite": "非有限值数", "iqr": "IQR潜在异常数",
    "missing_rate": "缺失率", "duplicate_rate": "重复率", "iqr_rate": "IQR潜在异常率",
    "invalid": "缺失与非有限合计", "invalid_rate": "缺失与非有限合计比例",
    "mean": "均值", "median": "中位数", "categories": "类别数", "mode_count": "最高频类别次数",
    "mode_rate": "主类别占比", "segment_rate": "分群记录占比", "segment_records": "群内记录数",
    "correlation": "相关系数", "inertia": "惯性", "silhouette": "轮廓系数",
    "cluster_count": "实际群数", "best_k": "轮廓系数最高的K",
}


_ENGLISH_LABELS = dict(zip(LABELS, (
    "Total records", "Distinct records", "Unique customers", "Duplicate records",
    "Valid observations", "Valid pairs", "Missing values", "Non-finite values", "Potential IQR outliers",
    "Missing rate", "Duplicate rate", "Potential IQR outlier rate", "Missing or non-finite values",
    "Missing or non-finite rate", "Mean", "Median", "Categories", "Most frequent category count",
    "Dominant category share", "Segment record share", "Segment records", "Correlation",
    "Inertia", "Silhouette score", "Fitted cluster count", "K with highest silhouette score",
)))

_ENGLISH_BASIS = {
    "源表行": "Source rows", "非空标识去重": "Distinct non-empty identifiers",
    "该字段": "This field", "有限观测": "Finite observations", "成对有限观测": "Finite observation pairs",
    "非空类别观测": "Non-empty category observations", "列出的字段用于拟合": "Listed fields used for fitting",
    "预处理后参与拟合的记录": "Records fitted after preprocessing", "纳入分群的记录": "Records included in fit",
    "群内字段有限观测": "Finite observations within segment",
    "群内该类别字段非空记录": "Non-empty category records within segment",
}


@dataclass(frozen=True)
class Fact:
    metric: str
    value: float | int
    source: str
    unit: str = "count"
    fields: tuple[str, ...] = ()
    group: int | None = None
    method: str | None = None
    denominator: int | None = None
    basis: str | None = None
    analysis_scope: str | None = None

    def label(self, *, english=False):
        parts = [(_ENGLISH_LABELS if english else LABELS)[self.metric], " / ".join(self.fields), self.method or ""]
        if self.group is not None:
            parts.append(f"{'K=' if self.source == 'evaluate_clusters' else 'Segment ' if english else '群 '}{self.group}")
        return " · ".join(part for part in parts if part)

    def display(self, *, english=False):
        if self.unit == "percent":
            return f"{self.value:.2f}%"
        if self.unit == "percentage_point":
            return f"{self.value:.2f}" + (" percentage points" if english else " 个百分点")
        return str(int(self.value)) if self.unit == "count" else f"{self.value:.4f}"


_REQUIRED = {
    "get_data_quality": {"duplicates", "missing", "outliers"},
    "describe_columns": {"numeric", "categorical"},
    "get_correlation": {"fields", "matrix", "pair_counts", "method"},
    "evaluate_clusters": {"evaluations"},
    "run_customer_segmentation": {
        "sample_count", "actual_clusters", "silhouette", "inertia", "clusters",
        "numeric_profile", "categorical_profile",
    },
}


def extract_facts(source, payload, analysis_scope=None):
    if not payload.get("ok"):
        return ()
    d = payload.get("data")
    if not isinstance(d, dict) or not _REQUIRED.get(source, set()) <= d.keys():
        return ()
    facts = []

    def add(metric, value, unit="count", *, fields=(), group=None, method=None, denominator=None, basis=None):
        if type(value) in (float, int) and isfinite(value):
            facts.append(Fact(metric, value, source, unit, fields, group, method, denominator, basis, analysis_scope))

    if source == "get_dataset_schema":
        add("records", d.get("row_count"), basis="源表行")
    elif source == "get_data_quality":
        dup = d["duplicates"]
        n = dup["row_count"]
        add("duplicates", dup["duplicate_count"], denominator=n, basis="整行比较")
        add("distinct_records", n - dup["duplicate_count"], denominator=n, basis="整行去重")
        add("duplicate_rate", dup["duplicate_percentage"], "percent", denominator=n, basis="源表行")
        missing = d["missing"]
        add("missing", missing["total_missing"], denominator=missing["total_cells"], basis="批准字段单元格")
        add("missing_rate", missing["missing_percentage"], "percent", denominator=missing["total_cells"], basis="批准字段单元格")
        for row in missing["per_column"]:
            field = (row["column"],)
            add("missing", row["missing_count"], fields=field, denominator=n, basis="源表行")
            add("missing_rate", row["missing_percentage"], "percent", fields=field, denominator=n, basis="源表行")
        for row in d["outliers"]:
            field = (row["column"],)
            valid = row["valid_values"]
            invalid = row["non_finite_count"] + row["missing_count"]
            add("valid", valid, fields=field, denominator=n, basis="有限观测")
            add("nonfinite", row["non_finite_count"], fields=field, denominator=n, basis="源表行，排除缺失")
            add("invalid", invalid, fields=field, denominator=n, basis="源表行")
            if n:
                add("invalid_rate", invalid / n * 100, "percent", fields=field, denominator=n, basis="源表行")
            add("iqr", row["outlier_count"], fields=field, denominator=valid, basis="有限观测")
            add("iqr_rate", row["outlier_percentage"], "percent", fields=field, denominator=valid, basis="有限观测")
    elif source == "describe_columns":
        for row in d["numeric"]:
            field = (row["field"],)
            for metric, key in (("valid", "count"), ("missing", "missing_count"), ("nonfinite", "non_finite_count")):
                add(metric, row[key], fields=field, basis="该字段")
            for metric in ("mean", "median"):
                add(metric, row[metric], "number", fields=field, denominator=row["count"], basis="有限观测")
        for row in d["categorical"]:
            for metric, key in (("valid", "count"), ("categories", "unique_count"), ("mode_count", "most_frequent_count")):
                add(metric, row[key], fields=(row["field"],), denominator=row["count"], basis="非空类别观测")
    elif source == "get_correlation":
        for i, left in enumerate(d["fields"]):
            for j in range(i + 1, len(d["fields"])):
                n = d["pair_counts"][i][j]
                fields = (left, d["fields"][j])
                add("pairs", n, fields=fields, method=d["method"], basis="成对有限观测")
                add("correlation", d["matrix"][i][j], "number", fields=fields, method=d["method"],
                    denominator=n, basis="成对有限观测")
    elif source == "evaluate_clusters":
        for row in d["evaluations"]:
            add("inertia", row["Inertia"], "number", group=row["K"])
            add("silhouette", row["Silhouette Score"], "number", group=row["K"])
        if d["evaluations"]:
            add("best_k", max(d["evaluations"], key=lambda row: row["Silhouette Score"])["K"])
    elif source == "run_customer_segmentation":
        add("cluster_count", d["actual_clusters"], fields=tuple(d.get("features", ())), basis="列出的字段用于拟合")
        add("valid", d["sample_count"], fields=tuple(d.get("features", ())), basis="预处理后参与拟合的记录")
        add("silhouette", d["silhouette"], "number")
        add("inertia", d["inertia"], "number")
        for row in d["clusters"]:
            add("segment_records", row["Sample Count"], group=row["Cluster"],
                denominator=d["sample_count"], basis="纳入分群的记录")
            add("segment_rate", row["Sample Proportion"] * 100, "percent", group=row["Cluster"],
                denominator=d["sample_count"], basis="纳入分群的记录")
        for row in d["numeric_profile"]:
            for metric in ("mean", "median"):
                add(metric, row[metric], "number", fields=(row["field"],), group=row["cluster"],
                    denominator=row["count"], basis="群内字段有限观测")
        for row in d["categorical_profile"]:
            p = row["most_frequent_proportion"]
            add("mode_rate", p * 100 if p is not None else None, "percent", fields=(row["field"],),
                group=row["cluster"], denominator=row["count"], basis="群内该类别字段非空记录")
    return tuple(dict.fromkeys(facts))


def summary_table(facts, *, limit=24, question=None):
    english = question is not None and prefers_english(question)
    # Prefer task results to context, and the most recent sources when calls disagree.
    unique = {}
    for item in facts:
        key = (item.metric, item.fields, item.group, item.method, item.analysis_scope)
        unique[key] = item
    selected = list(unique.values())
    if not selected:
        return "No statistics could be confirmed from tool results." if english else "目前没有可从工具结果确认的统计数字。"
    priority = {"records", "customers", "distinct_records", "duplicates", "missing", "nonfinite", "iqr",
                "pairs", "correlation", "best_k", "mean", "median", "segment_records", "mode_rate"}
    if question:
        task_sources = {
            "run_customer_segmentation": ("分群", "客群", "聚类", "cluster", "segment"),
            "evaluate_clusters": ("轮廓", "群数", "簇数", "evaluate", "silhouette"),
            "get_correlation": ("相关", "pearson", "spearman", "correlat"),
            "describe_columns": ("描述", "均值", "中位数", "summar", "median", "mean"),
            "get_data_quality": ("质量", "缺失", "异常", "quality", "missing", "outlier"),
        }
        targets = {src for src, words in task_sources.items() if any(word in question.casefold() for word in words)}
        if "run_customer_segmentation" in targets:
            targets.add("evaluate_clusters")
        selected = sorted(selected, key=lambda fact: (
            fact.source not in targets,
            not (fact.metric in {"cluster_count", "valid", "segment_records", "segment_rate"}
                 and fact.source == "run_customer_segmentation"),
            not any(mentions_field(question, name) for name in fact.fields),
            fact.metric not in priority,
        ))
    elif len(selected) > limit:
        selected = sorted(selected, key=lambda fact: fact.metric not in priority)
    lines = ["| Metric | Value | Basis / denominator | Source |" if english else "| 指标 | 数值 | 口径 / 分母 | 来源 |", "|---|---:|---|---|"]
    for fact in selected[:limit]:
        label = fact.label(english=english).replace("|", r"\|").replace("\r", " ").replace("\n", " ")
        basis = (_ENGLISH_BASIS.get(fact.basis) if english else fact.basis) or "—"
        if fact.denominator is not None:
            basis += f" / {fact.denominator}"
        lines.append(f"| {label} | {fact.display(english=english)} | {basis} | {fact.source} |")
    if len(selected) > limit:
        omitted = len(selected) - limit
        lines.append(f"\n{omitted} additional facts are omitted from this preview." if english else f"\n另有 {omitted} 项已提取事实未在预览中显示。")
    return "\n".join(lines)
