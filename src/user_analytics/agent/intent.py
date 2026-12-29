"""Deterministic bilingual parsing of user-confirmed clustering parameters."""

import re
import unicodedata
from dataclasses import dataclass


MIN_K, MAX_K = 2, 10
CLUSTER_REQUEST = re.compile(
    r"分群|聚类|分组|分簇|客群|cluster(?:ing)?\b|segment(?:ation)?\b"
    r"|\b(?:group|divide|split)\s+(?:(?:the|our|these)\s+)?(?:customers|clients|users)\b", re.I,
)
_K = r"(?<![a-z0-9_])k(?![a-z0-9_$-])"
_K_WORDS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
    range(21),
))
_K_SPEC = rf"{_K}\s*(?:值|value)?\s*(?:固定为|设(?:定)?为|改为|改成|取值为|取|为|等于|选|[=:]|is\b|of\b|to\b|equals?\b)?\s*"
_NUM = r"(?:[+-]?\d{1,8}(?!\d|\.\d)|[零一二两三四五六七八九十]{1,3})"
_NUM = rf"(?:{_NUM}|(?<![a-z])(?:{'|'.join(_K_WORDS)})\b)"
_K_RANGE = re.compile(
    rf"{_K_SPEC}{_NUM}\s*(?:到|至|[-–—~～、]|through\b|to\b)\s*(?:{_K_SPEC})?{_NUM}", re.I,
)
_K_FIXED = re.compile(
    rf"{_K_SPEC}(?P<k>{_NUM})"
    rf"|(?<![\d.])(?P<groups>{_NUM})\s*(?:个\s*)?(?:类(?!别字段)|群(?!体画像)|簇|组|clusters?\b|groups?\b|segments?\b)",
    re.I,
)
_NUMBER = re.compile(rf"^\s*(?P<k>{_NUM})\s*[。.!！]?\s*$")
_AUTO_K = re.compile(
    rf"(?:自动|自行|自主|授权你|允许你|由你|你来|你决定|交给你).{{0,32}}(?:{_K}|(?:聚类|分群|客户群|群组|簇)?数量|群数|簇数|分几[群组类])"
    rf"|(?:自动|自主).{{0,8}}(?:进行|完成|执行)?(?:客户)?(?:分群|聚类)"
    rf"|(?:{_K}|群数|簇数|聚类数量).{{0,18}}(?:自动|自行|由你|你定)",
    re.I,
)
_K_TARGET = rf"(?:{_K}|cluster count|number of (?:clusters|groups|segments))"
_SELECTION = r"(?:choos(?:e|ing)|pick(?:ing)?|select(?:ion|ing)?|determin(?:e|ation|ing)|decid(?:e|ing)|optimi[sz](?:e|ation|ing))"
_AUTO_K_EN = re.compile(
    rf"\b(?:automatic(?:ally)?|autonomously)\s+(?:\w+\s+){{0,2}}{_SELECTION}\b[^,.;?!]{{0,65}}{_K_TARGET}"
    rf"|\b{_SELECTION}\b[^,.;?!]{{0,50}}{_K_TARGET}[^,.;?!]{{0,30}}\b(?:automatically|for me|yourself)\b"
    rf"|\b(?:you (?:may|can|should)|please)\s+{_SELECTION}\b[^,.;?!]{{0,55}}{_K_TARGET}"
    rf"|\b(?:choose|pick|select|determine|find|decide)\s+(?:the\s+)?(?:best|optimal|most suitable|appropriate)\s+{_K_TARGET}"
    rf"|{_K_TARGET}\s+(?:should be |is |to be )?(?:chosen|picked|selected|determined)\s+automatically\b",
    re.I,
)
_DENY_AUTO = re.compile(
    r"(?:不要|禁止|不许|不允许|不授权|别).{0,12}(?:自动|自行|自主|你选|你定)"
    r"|\b(?:do\s+not|don['’]t|never|not|without|avoid|disable|no)\b[^,.;?!]{0,38}"
    r"\b(?:choos\w*|pick\w*|select\w*|determin\w*|decid\w*|automatic(?:ally)?)\b", re.I,
)
_INFORMATIONAL = re.compile(r"^\s*(?:why|how (?!about\b)|what (?:is|are|would)|explain|tell me (?:why|how))\b", re.I)
_NEGATED_PREFIX = re.compile(
    r"(?:不要|别用|不用|排除|不使用)\s*$|"
    r"\b(?:not|never|without|except|exclude|avoid|don['’]t|do not)\s+(?:(?:use|using|include|group by|choose|select|set|change|fit|to|the)\s+)*$",
    re.I,
)
_SWITCH = re.compile(r"改为|改成|现在|改用|改选|instead|switch|now", re.I)
_DIGITS = dict(zip("零一二两三四五六七八九", (0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
_UNIT = re.compile(r"\s*[\[(][^)\]]*[\])]\s*$")

# Map common business concepts to field labels, never to a particular dataset.
# A concept resolves only when exactly one approved field matches it.
_FIELD_CONCEPTS = (
    (r"\bannual\s+(?:income|earnings|salary)\b|\byearly\s+(?:income|earnings|salary)\b|年收入|年度收入|年薪",
     r"年度?收入|年薪|\b(?:annual|yearly)\s+(?:income|earnings|salary)\b"),
    (r"\b(?:spending|spend|consumption)\s+score\b|消费评分|消费得分|消费分数",
     r"消费(?:评分|得分|分数)|\b(?:spending|spend|consumption)\s+score\b"),
    (r"\b(?:monthly spend(?:ing)?|monthly consumption)\b|月消费|每月消费",
     r"月消费|每月消费|\bmonthly\s+(?:spend(?:ing)?|consumption)\b"),
    (r"\b(?:visits?|visit count|visit frequency)\b|访问次数|到访次数|到访频率",
     r"访(?:问|次)|到访|\b(?:visits?|visit count|visit frequency)\b"),
    (r"\bage\b|年龄|岁数", r"年龄|\bage\b"),
)


def normalized(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _literal_match(text, label):
    if not label:
        return None
    return re.search(r"(?<![a-z0-9_])" + re.escape(label) + r"(?![a-z0-9_])", text)


def mentions_field(text, field):
    """Exact schema match. Used by numerical output verification as well."""
    return bool(_literal_match(normalized(text), normalized(field)))


def prefers_english(text):
    return isinstance(text, str) and not re.search(r"[\u3400-\u9fff]", text)


def _field_text(text):
    value = re.sub(r"\s+", " ", normalized(text)).strip()
    return re.sub(r"([\[(])\s+|\s+([\])])", lambda match: match[1] or match[2], value)


def _core_pattern(core):
    words = core.split()
    last = words[-1]
    if re.fullmatch(r"[a-z]{3,}", last) and not last.endswith(("ss", "us", "is")):
        if last.endswith("s"):
            last = re.escape(last[:-1]) + "s?"
        else:
            last = re.escape(last) + "s?"
    else:
        last = re.escape(last)
    return r"(?<![a-z0-9_])" + r"[ _-]+".join([*(re.escape(word) for word in words[:-1]), last]) + r"(?![a-z0-9_])"


def _negated(text, start):
    return bool(_NEGATED_PREFIX.search(text[:start]))


@dataclass(frozen=True)
class FieldIntent:
    fields: tuple[str, ...]
    ambiguous: bool = False


def parse_field_intent(text, approved):
    """Bind each mention against the approved schema, preserving its exact column name."""
    question = _field_text(text)
    names = {field: _field_text(field) for field in approved if isinstance(field, str) and field.strip()}
    cores = {field: re.sub(r"[_-]+", " ", _UNIT.sub("", label)).strip() for field, label in names.items()}
    exact = {}
    for field, label in names.items():
        # A bare field name may also describe a unit-qualified column. Match both as cores.
        if _UNIT.search(label):
            match = _literal_match(question, label)
            if match and not _negated(question, match.start()):
                exact.setdefault(match.span(), set()).add(field)
    candidates = {}
    for field, core in cores.items():
        if core:
            for match in re.finditer(_core_pattern(core), question):
                candidates.setdefault(match.span(), set()).add(field)
    for label, phrase in _FIELD_CONCEPTS:
        matching_fields = {field for field, core in cores.items() if re.search(label, core)}
        if matching_fields:
            for match in re.finditer(phrase, question):
                candidates.setdefault(match.span(), set()).update(matching_fields)
    income = {field for field, core in cores.items() if re.search(r"\b(?:income|earnings|salary)\b", core)}
    if income:
        for match in re.finditer(r"\b(?:income|earnings|salary)\b", question):
            candidates.setdefault(match.span(), set()).update(income)

    hits = {}
    ambiguous = False
    accepted_spans = list(exact)
    for span, fields in sorted(candidates.items(), key=lambda item: (-(item[0][1] - item[0][0]), item[0])):
        start, end = span
        if any(left <= start and end <= right for left, right in accepted_spans):
            continue
        if _negated(question, start):
            accepted_spans.append(span)
            continue
        # Resolve explicit units only by full-name matching, never by an unqualified alias.
        if re.match(r"\s*[\[(][^)\]]+[\])]", question[end:]):
            accepted_spans.append(span)
            ambiguous = True
            continue
        accepted_spans.append(span)
        if len(fields) == 1:
            hits.setdefault(next(iter(fields)), start)
        else:
            ambiguous = True
    for span, fields in exact.items():
        if len(fields) == 1:
            field = next(iter(fields))
            hits[field] = min(span[0], hits.get(field, span[0]))
        else:
            ambiguous = True
    return FieldIntent(tuple(sorted(hits, key=hits.get)), ambiguous)


def resolve_fields(text, approved):
    return parse_field_intent(text, approved).fields


def _number(value):
    if value in _K_WORDS:
        return _K_WORDS[value]
    if value.isascii() and value.lstrip("+-").isdigit():
        return int(value)
    if "十" in value:
        tens, units = value.split("十", 1)
        return _DIGITS.get(tens, 1) * 10 + _DIGITS.get(units, 0)
    return _DIGITS.get(value)


@dataclass(frozen=True)
class KIntent:
    fixed: int | None
    auto: bool
    has_range: bool
    invalid: bool
    auto_denied: bool
    ambiguous: bool = False


def parse_k_intent(question, *, allow_bare=False):
    """One K parser for conversation state and the execution policy."""
    text = normalized(question)
    has_range = _K_RANGE.search(text) is not None
    without_ranges = _K_RANGE.sub(lambda item: " " * (item.end() - item.start()), text)
    matches = [m for m in _K_FIXED.finditer(without_ranges) if not _negated(without_ranges, m.start())]
    fixed_match = matches[-1] if matches else _NUMBER.fullmatch(without_ranges) if allow_bare else None
    fixed = _number(fixed_match["k"] or fixed_match.groupdict().get("groups")) if fixed_match else None
    auto_match = (_AUTO_K.search(text) or _AUTO_K_EN.search(text)) if not _INFORMATIONAL.search(text) else None
    denied = bool(_DENY_AUTO.search(text))
    auto = bool(auto_match and not denied)
    if fixed is not None and auto and fixed_match:
        suffix = text[fixed_match.end():]
        if _SWITCH.search(suffix) and (_AUTO_K.search(suffix) or _AUTO_K_EN.search(suffix)):
            fixed = None
        else:
            auto = False
    offered = {_number(match["k"] or match["groups"]) for match in matches}
    ambiguous = len(offered) > 1 and bool(re.search(r"\bor\b|或者|或是|还是", without_ranges))
    if ambiguous:
        fixed, auto = None, False
    invalid = fixed is not None and not MIN_K <= fixed <= MAX_K
    return KIntent(fixed, auto, has_range, invalid, denied, ambiguous)
