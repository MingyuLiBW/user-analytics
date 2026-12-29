"""Check identifiable numerical claims. Unmatched natural language remains unverified."""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from user_analytics.agent.intent import mentions_field


_NUMBER = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_COUNT_LABELS = {
    "customers": r"独立客户(?:数(?:量)?)?|唯一客户(?:数)?|去重客户(?:数)?|(?:有效)?客户(?:总数|数目|数量)|unique customers?|distinct customers?",
    "records": r"总记录数(?:量)?|总行数|记录总数|total (?:rows|records)",
    "distinct_records": r"非重复(?:记录|行)(?:数)?|去重后(?:的)?(?:记录|行)(?:数)?|distinct (?:rows|records)",
    "duplicates": r"(?<!非)(?<!不)(?<!非整行)(?<!非完全)(?:整行|完全)?重复(?:记录|行)(?:数)?|(?<!non-)duplicate (?:rows|records)",
    "nonfinite": r"非有限(?:值|数)(?:数(?:量)?)?|无穷(?:值|数)(?:数(?:量)?)?|non[- ]?finite(?: values?)?",
    "iqr": r"IQR\s*(?:潜在)?(?:离群|异常)(?:点|值)?(?:数(?:量)?)?|IQR\s*outliers?",
    "missing": r"缺失(?:值|记录)(?:数(?:量)?)?|缺失数|missing values?",
    "pairs": r"有效(?:观测)?配对数|有效观测对数|有效(?:观测)?对数|valid pairs?",
    "valid": r"有效样本数(?:量)?|有效值数|非空记录数|valid (?:sample count|observations)",
    "categories": r"(?:不同)?类别数|unique categor(?:y count|ies)",
    "mode_count": r"最高频类别次数|出现最多的类别出现次数|mode count",
}
_MODE = r"(?:主(?:会员籍|会籍|类别)|最常见(?:的)?(?:会员籍|会籍|类别)|最常(?:会员籍|会籍|类别)|众数类别|最高频类别|dominant (?:category|tier)|modal (?:category|tier))"
_SHARE = r"(?:占比|比例|份额|频率|share|proportion|%|percent)"
_GROUP = re.compile(r"(?:群|簇|cluster)\s*#?\s*(\d+)", re.I)
_CUSTOMER_UNITS = re.compile(rf"(?P<num>{_NUMBER})\s*(?:位|名|个)?\s*客户(?![端级群组资料标记])|(?P<en>{_NUMBER})\s+(?:unique\s+|distinct\s+)?customers?\b(?!\s+(?:records?|rows?|observations?))", re.I)
_COMPARE = re.compile(
    rf"(?P<op>不低于|不少于|至少|高于|超过|大于|低于|小于|至多|不超过|at least|more than|greater than|above|below|<=|>=|<|>)"
    rf"\s*(?P<value>{_NUMBER})\s*%|(?P<lower>{_NUMBER})\s*%\s*(?P<suffix>以上|以下)", re.I,
)
_NUMBER_CLAIMS = {
    "mean": r"(?:平均值|均值|平均(?:月)?消费额|mean)",
    "median": r"(?:中位数|median)",
}
_CORR = re.compile(
    rf"(?P<method>pearson|spearman)\s*(?:秩?相关系数|相关|[rρ])?\s*(?:约为|约|为|[：:=≈])?\s*(?P<value>{_NUMBER})",
    re.I,
)
_BEST_K = re.compile(r"推荐\s*K\s*(?:为|等于|=|：|:)?\s*(\d+)", re.I)
_NO_IQR = re.compile(r"(?:未发现|未检测到|没有|不存在|无)\s*(?:任何|明显)?\s*IQR\s*(?:潜在)?(?:异常|离群)", re.I)


@dataclass(frozen=True)
class ValidationIssue:
    metric: str
    code: str
    fact_labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class ValidationResult:
    status: str
    checked: int
    issues: tuple[ValidationIssue, ...]


def _equal(displayed, value):
    try:
        display = Decimal(displayed)
        actual = Decimal(str(value))
        radius = abs(Decimal(1).scaleb(display.as_tuple().exponent)) / 2
        return abs(display - actual) <= radius + max(abs(actual) * Decimal("1e-12"), Decimal("1e-12"))
    except (InvalidOperation, OverflowError):
        return False


def _holds(value, threshold, op):
    x, y = Decimal(str(value)), Decimal(threshold)
    if op in ("以下", "至多", "不超过", "<="):
        return x <= y
    if op in ("低于", "小于", "below", "<"):
        return x < y
    if op in ("以上", "不低于", "不少于", "至少", "at least", ">="):
        return x >= y
    return x > y


def _scope_candidates(facts, metric, clause, line, *, unit=None, group=None, method_override=None):
    candidates = [fact for fact in facts if fact.metric == metric and (unit is None or fact.unit == unit)]
    known_fields = {field for fact in facts for field in fact.fields}
    fields = {field for field in known_fields if mentions_field(clause, field)}
    if not fields and clause != line:
        in_line = {field for field in known_fields if mentions_field(line, field)}
        if len(in_line) == 1:
            fields = in_line
    if fields:
        with_field = [fact for fact in candidates if fields <= set(fact.fields)]
        if with_field or metric not in {"records", "customers", "duplicates", "distinct_records"}:
            candidates = with_field
    elif any(not fact.fields for fact in candidates):
        candidates = [fact for fact in candidates if not fact.fields]
    groups = {group} if group is not None else {int(value) for value in _GROUP.findall(clause)}
    if groups:
        candidates = [fact for fact in candidates if fact.group in groups]
    elif any(fact.group is None for fact in candidates):
        candidates = [fact for fact in candidates if fact.group is None]
    if method_override:
        candidates = [fact for fact in candidates if fact.method == method_override]
    else:
        methods = {method for method in ("pearson", "spearman") if method in clause.casefold()}
        if len(methods) == 1 and any(fact.method in methods for fact in candidates):
            candidates = [fact for fact in candidates if fact.method in methods]
    return candidates


def _count_claims(clause, metric, label):
    if metric == "customers":
        for match in _CUSTOMER_UNITS.finditer(clause):
            if not match[0].endswith(("客户群", "customers groups")):
                yield match["num"] or match["en"]
    # The optional field token supports descriptions such as "4 个 clicks 非有限值".
    before = rf"(?P<value>{_NUMBER})\s*(?:个|条|位|行|项|对|名)?\s*(?:[A-Za-z_]\w*\s+)?(?:{label})"
    after = rf"(?:{label})\s*(?:为|是|有|共|[：:=])?\s*(?P<value>{_NUMBER})(?![\d.%])"
    seen = set()
    for expression in (before, after):
        for match in re.finditer(expression, clause, re.I):
            start, end = match.span("value")
            # Numeric identifiers, percentages, multipliers and interval endpoints are not counts.
            if (
                (start, end) in seen or start and (clause[start - 1].isascii() and clause[start - 1].isalnum()
                                                   or clause[start - 1] in "_./")
                or re.match(r"\s*(?:%|个百分点|倍|/)", clause[end:])
            ):
                continue
            seen.add((start, end))
            yield match["value"]


def _table_rows(lines):
    headers = None
    heading = ""
    for line in lines:
        if not line.startswith("|"):
            headers = None
            if line.startswith("#") or line.endswith(("汇总统计", "专项统计", "描述统计", "专项")):
                heading = line
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if all(re.fullmatch(r"[:-]+", cell) for cell in cells):
            continue
        if headers is None:
            headers = cells
            continue
        if len(cells) == len(headers):
            yield headers, cells, heading


def validate_answer(answer, facts):
    """Validate scoped claims and expose the limits of lexical coverage."""
    normalized = unicodedata.normalize("NFKC", answer).replace("*", "").replace(chr(96), "")
    lines = [line.strip() for line in normalized.splitlines()]
    checked = 0
    issues = set()

    def check(metric, displayed, candidates, *, threshold=None, op=None):
        nonlocal checked
        values = {fact.value for fact in candidates}
        labels = tuple(sorted({fact.label() for fact in candidates}))
        if metric == "customers" and not values:
            issues.add(ValidationIssue(metric, "customer_count_not_authorized"))
            return
        if not values or threshold is None and len(values) != 1:
            return
        checked += 1
        ok = all(_holds(value, threshold, op) for value in values) if threshold is not None else _equal(displayed, next(iter(values)))
        if not ok:
            issues.add(ValidationIssue(metric, "threshold_mismatch" if threshold is not None else "value_mismatch", labels))

    for line in lines:
        if line.startswith("|"):
            continue
        for clause in re.split(r"[。；;，,、\n]", line):
            for metric, label in _COUNT_LABELS.items():
                for value in _count_claims(clause, metric, label):
                    check(metric, value, _scope_candidates(facts, metric, clause, line, unit="count"))
            if _NO_IQR.search(clause):
                check("iqr", "0", _scope_candidates(facts, "iqr", clause, line), threshold="0", op="<=")
            for metric, label in _NUMBER_CLAIMS.items():
                for match in re.finditer(
                    rf"{label}\s*(?:约为|约|为|[：:=≈])?\s*({_NUMBER})(?![\d.%])", clause, re.I,
                ):
                    check(metric, match[1], _scope_candidates(facts, metric, clause, line, unit="number"))
            for match in _CORR.finditer(clause):
                check("correlation", match["value"], _scope_candidates(
                    facts, "correlation", clause, line, method_override=match["method"].casefold(),
                ))
            for match in _BEST_K.finditer(clause):
                check("best_k", match[1], _scope_candidates(facts, "best_k", clause, line))
        if "百分点" not in line and re.search(_MODE + r".{0,22}" + _SHARE, line, re.I):
            for match in _COMPARE.finditer(line):
                candidates = _scope_candidates(
                    facts, "mode_rate", line, line, unit="percent",
                )
                # Omit ambiguous categories without a referenced field or identified groups.
                if len({item.fields for item in candidates}) <= 1 and (
                    _GROUP.search(line) or re.search(r"均|都|各群|all|every", line, re.I)
                ):
                    check("mode_rate", None, candidates, threshold=match["value"] or match["lower"],
                          op=(match["op"] or match["suffix"]).casefold())

    for headers, cells, heading in _table_rows(lines):
        if headers[0].casefold() in {"指标", "统计量", "项目", "metric"} and len(cells) >= 2:
            label = cells[0]
            value_match = re.match(rf"^({_NUMBER})(%?)(?=$|\s|[（(])", cells[1])
            if value_match:
                metric = None
                method = next((name for name in ("pearson", "spearman") if name in label.casefold()), None)
                if method and re.search(r"相关|coefficient", label, re.I):
                    metric = "correlation"
                if metric is None:
                    metric = next((key for key, pattern in _COUNT_LABELS.items() if re.search(pattern, label, re.I)), None)
                if metric is None:
                    metric = next((key for key, pattern in _NUMBER_CLAIMS.items() if re.search(pattern, label, re.I)), None)
                if metric is not None and not value_match[2]:
                    scope = label + " " + heading
                    check(metric, value_match[1], _scope_candidates(
                        facts, metric, scope, scope, method_override=method,
                    ))
                    if metric == "nonfinite" and re.search(r"(?:非有限值|non[- ]?finite)[^()（）]{0,5}[（(][^()（）]*\bNaN\b", label, re.I):
                        issues.add(ValidationIssue("nonfinite", "nonfinite_scope_mismatch"))
        context = " ".join(cells[:1])
        group_match = _GROUP.search(context)
        group = int(group_match[1]) if group_match else None
        if group is None and headers[0].strip().casefold() in {"k", "群", "簇", "群号", "簇编号", "cluster"} and context.isascii() and context.isdigit():
            group = int(context)
        method = context.casefold() if context.casefold() in {"pearson", "spearman"} else None
        for header, cell in zip(headers[1:], cells[1:]):
            match = re.fullmatch(rf"({_NUMBER})\s*(%)?", cell)
            if not match:
                continue
            value, percent = match.groups()
            if percent:
                metric = (
                    "mode_rate" if re.search(_MODE, header, re.I) else
                    "missing_rate" if "缺失" in header else
                    "iqr_rate" if "IQR" in header.upper() else
                    "invalid_rate" if "无效" in header else
                    "segment_rate" if group is not None and re.search(_SHARE, header, re.I) else None
                )
            else:
                metric = next((key for key, pattern in _COUNT_LABELS.items() if re.fullmatch(pattern, header, re.I)), None)
                if group is not None and metric is None and header in {"人数", "记录数", "样本数", "客户记录数"}:
                    metric = "segment_records"
                if metric is None and re.search(r"惯性|inertia", header, re.I):
                    metric = "inertia"
                if metric is None and re.search(r"轮廓|silhouette", header, re.I):
                    metric = "silhouette"
                if metric is None and (method and re.search(r"系数|coefficient", header, re.I)
                                       or re.search(r"pearson|spearman", header, re.I)):
                    metric = "correlation"
                if metric is None and re.search(r"中位数|均值|平均", header):
                    metric = "median" if "中位数" in header else "mean"
            if metric:
                scope = context + " " + header
                if "无效" in headers[0] or any("无效记录合计" in item for item in headers):
                    if percent and "占总行数" in header:
                        metric = "invalid_rate"
                check(metric, value, _scope_candidates(facts, metric, scope, scope, group=group, method_override=method))

    issues = tuple(sorted(issues, key=lambda issue: (issue.metric, issue.code, issue.fact_labels)))
    return ValidationResult("inconsistent" if issues else "partially_verified" if checked else "not_verifiable", checked, issues)
