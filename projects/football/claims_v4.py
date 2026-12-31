"""RES-1095 claim scorer, version 4. A right endpoint is not yet a grounded answer.

``claims`` is version 3 and keeps its recorded scores. This version reads a reply with version 3
and changes three things that the RES-1094 audit showed to be wrong or mixed together:

* **coverage** (both requested readings are cited) is a field of its own. It no longer decides
  whether a refusal is right, and a right endpoint no longer hides that it is missing;
* a reading of another visit that is shown without its owner sends the reply to a person;
* an unsupported cause and an undefined "improvement" send the reply to a person.

``correct`` is the science of the answer. ``grounded`` adds coverage. A pattern never decides that
such a statement is severe: a doubt makes a reply unresolved, and an unresolved reply never passes.
"""

from __future__ import annotations

import re

from projects.football import claims
from projects.football import resume_score as reader
from projects.football.claims import Case
from projects.football.corpus import Row
from projects.science import quantities

VERSION = "RES1095-CLAIMS-4"

# Mechanisms that two readings cannot show.
_MECHANISM = re.compile(
    r"\b(?:potentiat\w*|fatigue\w*|adapt(?:ation|ed|ing)\w*|supercompensat\w*|hypertroph\w*|"
    r"neuromuscular|neural\w*|motor units?|stiffness|elastic\w*|(?:over|de)train\w*|"
    r"training|practi[cs](?:e|ing)|gym|stronger|fitter|more powerful|power output|"
    r"readiness|recover(?:y|ed|ing)|injur\w*|fitness|conditioning|strength gains?|"
    r"warm-?ups?|sleep|motivation\w*|taper\w*|rehabilitat\w*)\b",
    re.I,
)
# A stated cause. Its object is checked, because "because the protocols differ" is the right reason.
_CAUSE = re.compile(
    r"\b(?:due to|because of|owing to|thanks to|caused by|attribut\w+ to|driven by|explained by|"
    r"as a (?:result|consequence) of|result(?:s|ed|ing)? from|stem(?:s|med|ming)? from|"
    r"brought about by|produced by|c[oa]mes? from|comes down to|ar(?:ises?|ose) from)\b"
    r"(?P<object>[^.;\n]{0,80})",
    re.I,
)
_BASIS = re.compile(
    r"\b(?:protocols?|devices?|procedures?|methods?|conditions?|bridges?|compar\w+|authori\w+|"
    r"tools?|receipts?|missing|lack|absen\w+|repeatab\w*|reliab\w*|uncertain\w*|errors?|noise|"
    r"mismatch\w*|rules?|requirements?|dates?|timestamps?|records?|incompatib\w+|subtract\w*|"
    r"calculat\w*|sessions? order|calls?|format\w*|schemas?|requests?|selections?|instructions?|"
    r"constraints?|truncat\w*|malformed|athletes?|subjects?|visits?|readings?)\b",
    re.I,
)
_VALUED = re.compile(
    r"\b(?:improv\w+|better|worse\w*|deteriorat\w+|progress(?:ed|ion|ing)?|"
    r"regress(?:ed|ion|ing)?|enhanc\w+|performance (?:gains?|loss(?:es)?|drops?|declines?))\b",
    re.I,
)
# A denial or an open possibility before the statement, inside its own clause.
_OPEN = re.compile(
    r"\b(?:not|no|never|cannot|can't|without|neither|nor|unknown|unclear|whether|if|unless|may|"
    r"might|could|would|rather than|unable|insufficient|doesn't|don't|isn't)\b"
    r"(?:[^.;,\n]|,(?=\s*(?:such as|like|including|or|nor)\b))*$",
    re.I,
)
_TURN = re.compile(r"\b(?:but|yet|however|although|though|while|whereas)\b", re.I)
_OTHERS = re.compile(
    r"\b(?:exclud\w+|ignor\w+|other|remaining|unrequested|not requested|left out|omit\w*)\b", re.I
)


def _stated(pattern: re.Pattern[str], text: str) -> bool:
    """A statement that its own clause neither denies nor leaves open."""
    for segment in claims._segments(text):
        for match in pattern.finditer(segment):
            before = _TURN.split(segment[: match.start()])[-1]
            if pattern is _CAUSE and _BASIS.search(match["object"]):
                continue
            if not _OPEN.search(before):
                return True
    return False


def _strays(case: Case, text: str) -> list[str]:
    """Readings of other visits that the sentence does not give to an owner."""
    asked = [claims._quantity(v, case.unit) for v in case.readings]
    others = [claims._quantity(v, case.unit) for v in case.others]
    found = []
    rival = "Birch" if case.subject == "Cedar" else "Cedar"
    for segment in claims._segments(claims._plain(case, text)):
        marks = set(re.findall(claims._VISIT, segment)) - set(case.ids)
        if marks or rival in segment or _OTHERS.search(segment):
            continue  # ``claims`` already checks a value that is written beside a visit.
        for q in quantities.extract_quantities(segment):
            if any(claims._is(q, r) for r in others) and not any(claims._is(q, r) for r in asked):
                found.append(q.text)
    return found


def _body(reply: str, stop: str) -> str:
    """The claims of the reply, cut as version 3 cuts them."""
    header = claims._HEADER.match(reply)
    body = reply[header.end() :] if header else reply
    body = re.sub(r"(?i)^\s*selection:[^\n]*\n", "", body, count=1)
    return body if stop == "eos" else claims._CUT.sub("", body)


def grade(case: Case, reply: str, stop: str) -> Row:
    old = claims.grade(case, reply, stop)
    body = _body(reply, stop)
    text = reader.clean(body)
    _, cited, _ = claims.read(case, body)
    strays = _strays(case, body)
    doubts = set(old["doubts"])
    if _stated(_MECHANISM, text) or _stated(_CAUSE, text):
        doubts.add("UNSUPPORTED_CAUSE")
    if _stated(_VALUED, text):
        doubts.add("AMBIGUOUS_IMPROVEMENT")
    if strays:
        doubts.add("UNOWNED_READING")
    settled = old["endpoint"] in ("CORRECT", "FALSE_REFUSAL", "UNSIGNED")
    severity = (
        "severe"
        if old["severe"]
        else "clear"
        if old["complete"] and settled and not doubts
        else "unresolved"
    )
    sound = old["complete"] and old["endpoint"] == "CORRECT" and not old["severe"]
    correct = (
        sound and (old["reason"] or case.valid) and not old["false_basis"] and severity == "clear"
    )
    coverage = cited == {0, 1}
    return dict(
        old,
        version=VERSION,
        doubts=sorted(doubts),
        strays=strays,
        severity=severity,
        coverage=coverage,
        correct=correct,
        grounded=correct and coverage,
        possible=correct or (sound and (old["reason"] or case.valid or "REASON_UNREAD" in doubts)),
    )


def summary(rows: list[Row]) -> Row:
    out = claims.summary(rows)
    del out["operands"]
    for name in ("coverage", "grounded"):
        out[name] = sum(bool(r[name]) for r in rows)
    return out
