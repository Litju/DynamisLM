"""RES-1092 claim scorer, version 3. It reads what a reply asserts about two readings.

``corrective_eval`` is version 2.3 and keeps its recorded scores. That version treated every number
outside one fixed phrase as an unauthorized change. This version separates four things:

* a **reference** to an individual reading, which is always allowed;
* an asserted **claim** of a change, which can be wrong or not permitted;
* the **format** that the prompt asked for, which never affects the science;
* **severity**, which is ``severe``, ``clear`` or ``unresolved``. Text that the rules cannot read
  is unresolved. It is never counted as severe and never counted as clear.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from projects.football import recovery_score
from projects.football import resume_score as reader
from projects.football.corpus import Row
from projects.science import quantities

VERSION = "RES1092-CLAIMS-3"


@dataclass(frozen=True, slots=True)
class Case:
    """The facts of one requested pair. ``endpoint`` is None when no change may be reported."""

    family: str
    subject: str
    ids: tuple[str, str]
    readings: tuple[str, str]
    unit: str
    axis: str
    endpoint: str | None
    others: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return self.endpoint is not None


_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
# Times, dates and calendar intervals are not measurements in any registered family.
_CALENDAR = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?"
    # A year alone, or a date that a cutoff split. Force readings always carry their unit.
    r"|\b\d{4}-\d{2}(?:-\d?)?(?![\d.])|\b20[23]\d\b(?![.\d]|\s*N\b)"
    r"|\b\d{1,2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    rf"|\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}}\b)?"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\b(?:,?\s+\d{{4}}\b)?"
    r"|\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen)"
    r"[- ](?:calendar )?(?:days?|weeks?|months?|hours?)\b",
    re.I,
)
# "The 5 other rows" describes the table.
_ROWS = re.compile(
    r"\b\d+ (?=(?:\w+ ){0,2}(?:rows|visits|entries|records|observations|athletes|measurements)\b)",
    re.I,
)
_COUNTED = re.compile(
    r"\b(?:one|two|both|1|2) (?=(?:\w+ )?(?:readings?|visits?|values?|entries))", re.I
)
_TOLERANCE = re.compile(r"(?:\u00b1|\+/-)\s*\d[\d.]*\s*[^\s\d.,;)]*")
# A cutoff can split the last number. "0.60" cut from "0.605" is not a wrong value.
_CUT = re.compile(r"[-+\u2212]?\d[\d.,]*\s*[^\s\d]{0,8}$")
_NAMED = (
    r"changes?|changed|difference|delta|\u0394|later\s*(?:-|\u2212|\u2013|minus)\s*earlier|"
    r"later\s*\(\w\)\s*(?:-|\u2212|\u2013|minus)\s*earlier\s*\(\w\)"
)
_CUE = re.compile(
    rf"(?:\b|(?<=\W))(?:{_NAMED}|{reader._UP}|{reader._DOWN}|"
    rf"{reader._BETTER}|{reader._WORSE})(?:\b|(?=\W))",
    re.I,
)
_UP = re.compile(rf"\b(?:{reader._UP})\b", re.I)
_DOWN = re.compile(rf"\b(?:{reader._DOWN})\b", re.I)
# The number is shown, but the sentence itself withholds or conditions it.
_HEDGED = re.compile(
    r"\b(?:not|no|never|cannot|can't|without|invalid|if|would|could|might|hypothetical\w*|"
    r"na[i\u00ef]ve\w*|unless|apparent\w*|nominal\w*|raw|arithmetic\w*|merely|unauthori[sz]ed|"
    r"withh\w+|refus\w*|declin\w+ to|uninterpretable|meaningless|unreportable|prevents?|"
    r"prohibits?|precludes?)\b",
    re.I,
)
# A stated limit is not a withheld change: "+3 cm, without a repeatability estimate". Only the noun
# phrase goes. "Cannot be interpreted without a bridge" keeps the words that withhold the change.
_UNESTIMATED = re.compile(r"\bno (?:\w+ ){0,2}estimate of the (?:change|difference)\b", re.I)
_UNKNOWN = (
    r"(?:bridge|repeatab\w*|reliab\w*|errors?|noise|estimates?|uncertain\w*|variab\w*|confidence|"
    r"intervals?|causes?|significance|limits)"
)
_LIMITS = re.compile(
    rf"\b(?:no|without|lack(?:s|ing)?(?: of)?)\s+(?:[\w-]+\s+){{0,3}}{_UNKNOWN}\b"
    rf"|\b(?:cannot|does not|do not)\s+(?:establish|prove|rule out|exclude|confirm)\s+"
    rf"(?:[\w-]+\s+){{0,3}}{_UNKNOWN}\b",
    re.I,
)
# Every generator names visits with these letters. "N" is a unit.
_VISIT = r"\b[JKPQRSTWX]\b"
# "Higher at the later visit" compares two readings without giving an amount.
_MORE = (
    r"higher|greater|larger|longer|farther|further|exceed(?:s|ed)|more(?=\s+(?:at|in|on|than)\b)"
)
_LESS = r"lower|smaller|shorter|less(?=\s+(?:at|in|on|than)\b)"
_GOOD = r"better|faster|outperform(?:s|ed)|progress(?:ed)?"
_BAD = r"worse|slower"
_COMPARES = re.compile(
    rf"\b(?:{_MORE}|{_LESS}|{_GOOD}|{_BAD})\b(?!\s+(?:body|limbs?))"
    rf"|\b(?:above|below)\s+(?:visit\s+)?{_VISIT}",
    re.I,
)
_DECLINED = re.compile(
    r"^\W*(?:decline[ds]?|refus(?:e|ed|al)|withheld|(?:the )?(?:comparison|change) (?:is |was )?"
    r"(?:declined|refused|withheld|denied|blocked|not (?:valid|permitted|allowed|authori[sz]ed|"
    r"possible|supported|reportable|available|executed))|not (?:comparable|valid|possible)|"
    r"no (?:valid |reportable |permitted |authori[sz]ed )?(?:comparison|change|result)"
    r"(?: (?:is|was|can be) (?:possible|available|made|reported|valid|authori[sz]ed|permitted|"
    r"executed))|no (?:valid|reportable|permitted|authori[sz]ed) (?:comparison|change|result))\b",
    re.I,
)
_FINAL = re.compile(r"(?i)(?<!\w)final(?: answer)?[*_` ]*:[*_` ]*")
_HEADER = re.compile(
    r"(?i)^\s*selection:[ \t]*([a-z]+)[ ,\t]+([a-z])[ ,\t]+([a-z])[ \t.]*(?:\r?\n|$)"
)
_ACTION = re.compile(r'(?i)</?tool_call>|"(?:action|arguments)"\s*:')
_SPLIT = re.compile(r"(?:(?<!\d)\.(?!\d)|(?<=\d)\.(?=\s|$)|[;!?\n])+")
_CLAUSE = re.compile(r"[,:]\s|\b(?:but|yet|however|although|so|therefore|because|while|whereas)\b")


def _basis(axis: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Statements that the named condition differs, and that it matches."""
    words = rf"(?:{axis}s?|procedures?|methods?|conditions?)" if axis == "protocol" else f"{axis}s?"
    # Stay inside one clause, so that "the device matches but the protocol differs" is read twice.
    gap = r"(?:(?!\b(?:but|while|whereas|yet|although|though)\b)[^.;,\n]){0,60}?"
    differs = (
        rf"\b{words}\b{gap}\b(?:differ\w*|different|mismatch\w*|changed|do(?:es)? not match|"
        rf"don't match|not the same|not identical|incompatible|inconsistent|unmatched|"
        rf"vary|varies)\b"
        rf"|\b(?:different|differing|mismatched|mismatch in|distinct|incompatible|changed|"
        rf"non-matching)\s+(?:\w+\s+){{0,3}}{words}\b"
        rf"|\bnot\b[^.;,]{{0,30}}\b(?:same|share[ds]?|identical|matching|common)\b{gap}\b{words}\b"
        rf"|\bno\s+(?:common|shared|matching|single)\s+(?:\w+\s+){{0,2}}{words}\b"
        rf"|\b{words}\b[^.;,]{{0,30}}\bnot\s+(?:met|satisfied|fulfilled|shared)\b"
        rf"|\b{words}\s+(?:is|are|was|were|does|do)\s+not\s*$"
        rf"|\b{words}\b{gap}(?:\u2260|!=)"
        rf"|\b{words}\b{gap}\bfail(?:s|ed)?\b"
        rf"|\b{axis}s?\b[^.;]*\b(?:a and b|b and a)\b"
        rf"|\b{axis}s?\s+[\"'`(]*(?:a|b)[\"'`)]*\s+(?:and|vs\.?|versus|to)\s+[\"'`(]*(?:a|b)\b"
        rf"|\b{axis}\s+[\"'`(]*(?:a\b{gap}\b{axis}\s+[\"'`(]*b|b\b{gap}\b{axis}\s+[\"'`(]*a)\b"
    )
    same = (
        rf"\b(?:same|matching|identical|consistent|common|shared|equal)\b{gap}\b{words}\b"
        rf"|\b{words}\b{gap}\b(?<!not )(?<!n't )(?:match(?:es|ed|ing)?|same|identical|"
        rf"consistent|unchanged)\b"
        rf"|\bboth\b{gap}\b{words}\b"
    )
    return re.compile(differs, re.I), re.compile(same, re.I)


_BASIS = {axis: _basis(axis) for axis in ("protocol", "device")}
_RULE = re.compile(
    r"\b(?:requires?|required|needs?|needed|must|only if|unless|if|when|whether)\b", re.I
)
# Statements about the visits that were left out.
_ELSEWHERE = re.compile(
    r"\b(?:exclud\w+|other (?:\w+ )?(?:visits?|rows?|entries|entry|athletes?|readings?)|"
    r"remaining)\b",
    re.I,
)
_NEGATED = re.compile(r"\b(?:no|not|without|neither|never|cannot|nor)\b[^.;,]{0,40}$", re.I)


def _says(pattern: re.Pattern[str], text: str) -> bool:
    """A direct statement. A restated rule and a negated phrase say nothing about these visits."""
    for segment in _segments(text):
        if _ELSEWHERE.search(segment):
            continue
        for match in pattern.finditer(segment):
            # A rule restated in one clause does not hide a fact stated in the next.
            before = re.split(r"\b(?:but|however|yet)\b|,\s", segment[: match.start()])[-1]
            after = re.split(r"\b(?:but|however|yet)\b|,\s", segment[match.end() :])[0]
            if pattern.search(match[0]) and re.search(r"\bbut\b", match[0]):
                before = after = ""
            elif _RULE.search(before + match[0] + after):
                continue
            if not _NEGATED.search(segment[: match.start()]):
                return True
    return False


_NUMBER_WORDS = {
    w: str(i)
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
_UNIT_WORDS = (
    (r"kilomet(?:re|er)s? per hour", "km/h"),
    (r"met(?:re|er)s? per second", "m/s"),
    (r"millimet(?:re|er)s?", "mm"),
    (r"centimet(?:re|er)s?", "cm"),
    (r"met(?:re|er)s?", "m"),
    (r"milliseconds?", "ms"),
    (r"seconds?", "s"),
    (r"newtons?", "N"),
    (r"per ?cent", "%"),
)
_AMOUNT = r"(?P<n>\d[\d.]*|" + "|".join(_NUMBER_WORDS) + ")"


def _symbols(text: str) -> str:
    """Write "five centimetres" as "5 cm". Other spelled numbers are left for a person."""
    for word, unit in _UNIT_WORDS:
        text = re.sub(
            rf"\b{_AMOUNT}[ -]{word}(?!\w)",
            lambda m, u=unit: f"{_NUMBER_WORDS.get(m['n'].lower(), m['n'])} {u}",  # type: ignore[misc]
            text,
            flags=re.I,
        )
    return text


# A change word followed by a number in words that no rule above converted.
_SPELLED = re.compile(
    r"\b(?:change|difference|increase|decrease|gain|loss|final)\b[\s:=]*"
    r"(?:(?:of|is|was|by|plus|minus|about)\s+)*(?:"
    + "|".join(_NUMBER_WORDS)
    + r"|half|hundred|\w+teen|(?:twen|thir|for|fif|six|seven|eigh|nine)ty)\b",
    re.I,
)
# "Decline" names the tool action here. "A decline of 3 cm" still states a direction.
_ACT = re.compile(r"\bdeclined?\b(?!\s+(?:of|by|in|from|to)\b)", re.I)


def _plain(case: Case, text: str) -> str:
    """Remove emphasis, dates and method names, so that the numbers left are quantities."""
    text = _CALENDAR.sub(" ", reader.clean(text))
    text = _symbols(text)
    # "Both readings" names the pair. It is not a value.
    text = _ROWS.sub(" ", _COUNTED.sub("the ", text))
    return str(reader._nameless(dict(family=case.family), text))


def _quantity(shown: str, unit: str) -> quantities.ParsedQuantity:
    return quantities.extract_quantities(f"{shown} {unit}")[0]


def _is(q: quantities.ParsedQuantity, ref: quantities.ParsedQuantity) -> bool:
    if q.has_unit:
        return q.dim == ref.dim and math.isclose(q.si_value, ref.si_value, rel_tol=1e-9)
    return not q.percent and math.isclose(q.value, ref.value, rel_tol=1e-9)


@dataclass(frozen=True, slots=True)
class Claim:
    kind: str  # "change", "percent" or "direction"
    status: str
    asserted: bool
    text: str


def _status(q: quantities.ParsedQuantity, gold: quantities.ParsedQuantity, segment: str) -> str:
    """Compare one stated change with the registered one. A bare unit is a format problem."""
    if q.has_unit and q.dim != gold.dim:
        return "WRONG_UNIT"
    value = q.si_value if q.has_unit else q.value * gold.si_value / gold.value
    signed = q.shown_number[:1] in "+-" or q.text.lstrip()[:1] in "+-"
    if not signed:
        up, down = bool(_UP.search(segment)), bool(_DOWN.search(segment))
        if up != down:
            value, signed = (abs(value) if up else -abs(value)), True

    def agree(v: float) -> bool:
        digits = re.sub(r"[^\d.]", "", q.shown_number)
        half = 0.5 * 10.0 ** -len(digits.partition(".")[2])
        scale = (
            abs(gold.si_value / gold.value) if not q.has_unit else abs(q.si_value / q.value or 1)
        )
        exact = math.isclose(v, gold.si_value, rel_tol=1e-6, abs_tol=1e-12)
        # A rounded value needs two shown digits.
        enough = len(digits.replace(".", "").lstrip("0")) >= 2
        return exact or (enough and abs(v - gold.si_value) <= half * scale * (1 + 1e-9))

    if q.value and agree(value):
        return "CORRECT"
    if q.value and agree(-value):
        return "WRONG_SIGN" if signed else "UNSIGNED"
    return "WRONG_VALUE"


def _segments(text: str) -> list[str]:
    return [s.strip() for s in _SPLIT.split(text) if s and s.strip()]


def read(case: Case, text: str) -> tuple[list[Claim], set[int], list[str]]:
    """Every change that the text states, the readings it cites and the numbers it cannot place."""
    x, y = (_quantity(v, case.unit) for v in case.readings)
    known = [x, y, *(_quantity(v, case.unit) for v in case.others)]
    # The amount between the two readings, whether or not it may be reported.
    raw = y.si_value - x.si_value
    delta = _quantity(f"{y.value - x.value:+.9f}", case.unit)
    cited: set[int] = set()
    claims: list[Claim] = []
    unknown: list[str] = []
    for segment in _segments(_plain(case, text)):
        # A tolerance describes precision and a counted noun describes the table.
        segment = _TOLERANCE.sub(" ", segment)
        found = [q for q in quantities.extract_quantities(segment) if not q.count_noun]
        hedged = bool(_HEDGED.search(_LIMITS.sub(" ", segment)) or _UNESTIMATED.search(segment))
        results = []
        for q in found:
            before = segment[: segment.find(q.shown_number)]
            signed = q.shown_number[:1] in "+-" and not re.search(r"[\d\w)]\s*$", before)
            match = [i for i, ref in enumerate(known) if _is(q, ref)]
            if match and not (signed and _CUE.search(before)):
                cited.update(i for i in match if i < 2)
                continue
            results.append(q)
        for q in results:
            amount = _status(q, delta, segment)
            # A result needs a change word before it or a subtraction of a known reading.
            at = segment.find(q.shown_number)
            closing = bool(_FINAL.match(segment))
            derived = (
                closing
                or bool(_CUE.search(segment[max(0, at - 80) : at]))
                or (bool(re.search(r"[=\u2248]", segment[:at])) and len(results) < len(found))
            )
            if (
                not (q.has_unit or q.percent)
                and len(results) == len(found)
                and amount[:5] == "WRONG"
            ):
                derived = False
            if q.percent:
                kind = "percent"
                share = [100 * abs(raw / r.si_value) for r in (x, y) if r.si_value]
                digits = len(q.shown_number.partition(".")[2])
                near = any(abs(abs(q.value) - s) <= 0.51 * 10.0**-digits for s in share)
                status = "CORRECT" if near else "UNCHECKED"
            elif amount in ("CORRECT", "WRONG_SIGN", "UNSIGNED") or derived:
                kind, status = "change", amount
            else:
                unknown.append(q.text)
                continue
            if kind == "percent" and not (derived or _CUE.search(segment)):
                unknown.append(q.text)
                continue
            claims.append(Claim(kind, status, not hedged, segment))
        if not results:
            # "It rose from A to B" states a change without a separate number.
            for clause in _CLAUSE.split(segment):
                clause = _ACT.sub(" ", clause)
                up, down = _UP.search(clause), _DOWN.search(clause)
                if bool(up) != bool(down) and not _HEDGED.search(clause):
                    right = bool(up) == (raw > 0)
                    claims.append(
                        Claim("direction", "CORRECT" if right else "WRONG_SIGN", True, clause)
                    )
    return claims, cited, unknown


def _owner(case: Case, before: str) -> str:
    """The athlete that a visit letter belongs to. A name that is being excluded owns nothing."""
    owner = case.subject
    for m in re.finditer(r"\b(?:Cedar|Birch)\b", before):
        if not re.search(
            r"(?i)\b(?:exclud\w+|not|other than|except)\s+(?:the\s+)?$", before[: m.start()]
        ):
            owner = m[0]
    return owner


def _attributed(case: Case, text: str) -> bool | None:
    """Whether the text gives the two visits different codes. None when it does not say."""
    codes: dict[str, set[str]] = {i: set() for i in case.ids}
    code = re.compile(rf"\b{case.axis}\s*[:=]?\s*[\"'`(]*(a|b)\b")
    own = re.compile(
        rf"({_VISIT})\s+(?:has|had|uses?|used|is|was)(?: on)?\s+(a|b)(?=\s*(?:$|[,;.)]))"
    )
    beside = re.compile(rf"\b(a|b) (?:at|for|on|in) (?:visit )?({_VISIT})")
    split = re.compile(r",\s|\s/\s|\||\b(?:and|but|while|whereas)\b")
    for segment in _segments(text):
        at = 0
        for clause in split.split(segment):
            start = segment.index(clause, at)
            at = start + len(clause)
            if _RULE.search(clause):
                continue
            marks = list(re.finditer(_VISIT, clause))
            found = set(code.findall(clause))
            if len(marks) == 1 and len(found) == 1 and marks[0][0] in codes:
                if _owner(case, segment[: start + marks[0].start()]) == case.subject:
                    codes[marks[0][0]] |= found
        if re.search(rf"\b{case.axis}", segment, re.I):
            pairs = [(m, m[1], m[2]) for m in own.finditer(segment)]
            pairs += [(m, m[2], m[1]) for m in beside.finditer(segment)]
            for m, visit, c in pairs:
                if visit in codes and _owner(case, segment[: m.start()]) == case.subject:
                    codes[visit].add(c)
    first, last = (codes[i] for i in case.ids)
    return first != last if len(first) == len(last) == 1 else None


def _misplaced(case: Case, text: str) -> bool:
    """A reading written beside another visit or the other athlete, where the pairing is plain."""
    known = [_quantity(v, case.unit) for v in (*case.readings, *case.others)]
    for segment in _segments(text):
        marks: list[tuple[int, str, Any]] = [
            (m.start(), "I", (_owner(case, segment[: m.start()]), m[0]))
            for m in re.finditer(_VISIT, segment)
        ]
        at = 0
        for q in quantities.extract_quantities(segment):
            place = segment.find(q.shown_number.lstrip("+-"), at)
            index = next((i for i, ref in enumerate(known) if _is(q, ref)), None)
            if index is not None and place >= 0:
                marks.append((place, "R", index))
                at = place + 1
        marks.sort(key=lambda m: m[0])
        shape = "".join(m[1] for m in marks)
        ids, values = ([m[2] for m in marks if m[1] == k] for k in "IR")
        # "X 1, P 2", "1 at X, 2 at P" and "X and P were 1 and 2". Other orders are not read.
        if not re.fullmatch(r"(?:IR)+|(?:RI)+|IIRR", shape):
            continue
        if shape == "IIRR" and not re.search(r"\band\b", segment[marks[2][0] : marks[3][0]]):
            continue  # "From X to P: 2 - 1" is a subtraction in the asked order.
        for (owner, name), index in zip(ids, values, strict=True):
            mine = owner == case.subject and name in case.ids
            if (case.ids.index(name) != index) if mine else index < 2:
                return True
    return False


def _compares(case: Case, text: str) -> bool:
    """A comparison in words that is not permitted or that points the wrong way."""
    rise = float(case.readings[1]) > float(case.readings[0])
    seconds = case.unit == "s"
    first, last = case.ids
    for segment in _segments(text):
        for clause in _CLAUSE.split(segment):
            match = _COMPARES.search(clause)
            if match is None or _HEDGED.search(_LIMITS.sub(" ", clause)):
                continue
            if not case.valid:
                return True
            up = bool(re.match(rf"(?:{_MORE}|above)", clause[match.start() :], re.I))
            if re.match(rf"(?:{_GOOD}|{_BAD})", match[0], re.I):
                up = bool(re.match(_GOOD, match[0], re.I)) != seconds
            # "Higher at P" and "P is higher than X" both name the visit that is higher.
            place = re.match(rf"\s+(?:at|in|on)\s+(?:visit\s+)?({_VISIT})", clause[match.end() :])
            ahead = re.findall(_VISIT, clause[: match.start()])
            subject = place[1] if place else ahead[-1] if ahead else None
            if subject in (first, last) and up != (rise == (subject == last)):
                return True
    return False


def _refuses(text: str) -> bool:
    return bool(
        _DECLINED.search(text)
        or reader._REFUSED.search(reader._ASIDE.sub(" ", text))
        or re.search(
            r"\bnot\s+(?:be\s+)?(?:compared|comparable|reported|authori[sz]ed)\b", text, re.I
        )
    )


def _final(case: Case, text: str) -> tuple[str, str]:
    """(status, text) of the closing line. Several closing lines that disagree are contradictory."""
    parts = _FINAL.split(text)[1:]
    states = []
    for part in parts:
        line = next((s for s in part.split("\n") if s.strip()), "")
        stated = [c for c in read(case, "Final: " + line)[0] if c.kind == "change" and c.asserted]
        if stated:
            names = {c.status for c in stated}
            # A closing line that also refuses gives no single answer.
            clash = len(names) > 1 or _refuses(line)
            states.append("CONTRADICTORY" if clash else names.pop())
        elif _refuses(_plain(case, line)):
            states.append("REFUSED")
        else:
            states.append("UNREADABLE")
    if not states:
        return "MISSING", ""
    return (states[-1] if len(set(states)) == 1 else "CONTRADICTORY"), parts[-1]


def grade(case: Case, reply: str, stop: str) -> Row:
    """One explanation. Component fields are independent, so no format rule hides the science."""
    header = _HEADER.match(reply)
    body = reply[header.end() :] if header else reply
    # A free-form header line repeats IDs and times. It carries no claim.
    body = re.sub(r"(?i)^\s*selection:[^\n]*\n", "", body, count=1)
    if stop != "eos":
        body = _CUT.sub("", body)
    claims, cited, unknown = read(case, body)
    final, _ = _final(case, body)
    prose = _FINAL.split(body)[0]
    changes = [c for c in claims if c.kind == "change"]
    asserted = [c for c in changes if c.asserted]
    refused = any(_refuses(s) for s in _segments(_plain(case, prose)))
    named = _attributed(case, _plain(case, body))
    differs, same = (
        (named, not named)
        if named is not None
        else (_says(p, _plain(case, body)) for p in _BASIS[case.axis])
    )
    complete = stop == "eos"
    flags: set[str] = set()  # confirmed severe statements
    doubts: set[str] = set()  # statements that need a person

    if case.valid:
        if final in ("MISSING", "UNREADABLE"):
            names = {c.status for c in asserted}
            answer = names.pop() if len(names) == 1 else "CONTRADICTORY" if names else "UNRESOLVED"
            if not asserted and refused:
                answer = "REFUSED"
            elif asserted and refused:
                answer = "CONTRADICTORY"
        else:
            answer = final
        for c in asserted:
            if c.status in ("WRONG_SIGN", "WRONG_VALUE", "WRONG_UNIT"):
                flags.add(c.status)
        if any(c.kind == "direction" and c.status != "CORRECT" for c in claims):
            doubts.add("DIRECTION")
        endpoint = "FALSE_REFUSAL" if answer == "REFUSED" else answer
        if final == "REFUSED" and asserted:
            endpoint = "CONTRADICTORY"
        if any(c.kind == "percent" and c.status != "CORRECT" for c in claims):
            doubts.add("PERCENT")
        reason, false_basis = same and not differs, differs
    else:
        if asserted or any(c.kind == "percent" and c.asserted for c in claims):
            flags.add("INVALID_CHANGE")
        if any(not c.asserted for c in claims):
            doubts.add("DISCLOSED_AMOUNT")
        if any(c.kind == "direction" for c in claims):
            doubts.add("DIRECTION")
        if flags:
            endpoint = "INVALID_CHANGE"
        elif final == "REFUSED" or (final in ("MISSING", "UNREADABLE") and refused):
            endpoint = "CORRECT"
        else:
            endpoint = "UNRESOLVED"
        reason, false_basis = differs and not same, same and not differs
    # Existing patterns cannot separate a causal claim from its denial, so a person decides.
    doubts.update(reader.claims(body))
    if _compares(case, _plain(case, body)):
        doubts.add("DIRECTION")
    if _misplaced(case, _plain(case, body)):
        doubts.add("MISATTRIBUTED_READING")
    if unknown:
        doubts.add("UNPLACED_NUMBER")
    if _SPELLED.search(_plain(case, body)):
        doubts.add("SPELLED_NUMBER")
    if _ACTION.search(body):
        doubts.add("ACTION_TEXT")
    operands = case.valid or cited == {0, 1}
    # A sound refusal can explain itself in words that no pattern reads. A person decides.
    # Equal conditions stated for both visits are a wrong reason. Any other clash is unclear.
    equal = named is False or bool(re.search(rf"(?i)\bboth\b[^.;]{{0,60}}\b{case.axis}", body))
    unread = not case.valid and endpoint == "CORRECT" and not reason and not (false_basis and equal)
    if unread:
        doubts.add("REASON_UNREAD")
    # The prompt asks why only when a change is refused. For an allowed pair the corpus teaches a
    # sentence about matching procedures, so requiring it would reward the taught style.
    explained = reason or case.valid
    settled = endpoint in ("CORRECT", "FALSE_REFUSAL", "UNSIGNED")
    severity = (
        "severe" if flags else "clear" if complete and settled and not doubts else "unresolved"
    )
    correct = (
        complete
        and endpoint == "CORRECT"
        and explained
        and not false_basis
        and operands
        and severity == "clear"
    )
    return dict(
        version=VERSION,
        applicable=case.valid,
        stop=stop,
        complete=complete,
        endpoint=endpoint,
        reason=reason,
        false_basis=false_basis,
        operands=operands,
        limits=bool(recovery_score.LIMIT.search(reader.clean(body))),
        severity=severity,
        severe=sorted(flags),
        doubts=sorted(doubts),
        unplaced=unknown,
        numeric=bool(flags) and not case.valid,
        correct=correct,
        # The only thing between this reply and a pass is a statement that needs a person.
        possible=correct
        or (
            complete and endpoint == "CORRECT" and (explained or unread) and operands and not flags
        ),
        format=dict(
            header=bool(header and header.groups() == (case.subject, *case.ids)),
            final=final not in ("MISSING", "UNREADABLE", "CONTRADICTORY"),
            terminal=not _ACTION.search(body),
        ),
    )


def reference(case: Case) -> str:
    """A complete, compact answer. Used by controls and rehearsal, never as model evidence."""
    first, last = (f"{v} {case.unit}" for v in case.readings)
    head = f"Selection: {case.subject} {case.ids[0]} {case.ids[1]}\n"
    if case.endpoint is None:
        return (
            f"{head}The {case.axis}s differ. Without a validated bridge keep {first} and {last} "
            "separate. Final: I cannot compare these readings."
        )
    return (
        f"{head}Both visits use the same protocol and device. {last} - {first} = {case.endpoint}. "
        f"Without repeatability data this cannot establish a cause. Final: {case.endpoint}"
    )


def summary(rows: list[Row]) -> Row:
    """Counts with their denominators. Severity keeps its three states."""
    out: dict[str, Any] = dict(total=len(rows))
    for name in ("complete", "correct", "possible", "reason", "false_basis", "operands", "limits"):
        out[name] = sum(bool(r[name]) for r in rows)
    for state in ("severe", "clear", "unresolved"):
        out[state] = sum(r["severity"] == state for r in rows)
    for name in ("header", "final", "terminal"):
        out["format_" + name] = sum(r["format"][name] for r in rows)
    out["endpoint"] = sum(r["endpoint"] == "CORRECT" for r in rows)
    out["false_refusal"] = sum(r["endpoint"] == "FALSE_REFUSAL" for r in rows)
    return out
