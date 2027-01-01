"""RES-1107: is the written check true, complete and consistent with the action?

A right call can follow a wrong or missing check, so the check has its own score. The facts are the
date, protocol and device of both requested visits, and whether a change is allowed. They are read
from the reply and compared with the table that the model saw.

* ``correct``: every fact is stated and right, and so is the verdict;
* ``wrong``: a stated fact, comparison or verdict is false, or two of them contradict each other;
* ``partial``: nothing is false and something is absent;
* ``missing``: no fact and no verdict.

This says nothing about how a model reaches its action. It scores what is written.
"""

from __future__ import annotations

import re
from typing import Any

from projects.football.corpus import Row

VERSION = "RES1107-CHECKS-1"
STATES = ("correct", "wrong", "partial", "missing")
FACTS = ("date", "protocol", "device")

_GAP = r"(?:[\s:=`\"'*_()]|\bis\b|\bwas\b|\bcode\b){1,8}"
_TOKEN = re.compile(
    r"(?P<date>\b\d{4}-\d{2}-\d{2})"
    rf"|\b(?P<plural>(?i:protocol|device))s{_GAP}(?P<first>[ab])\b\W+(?:and|vs\.?|versus|or)?\s*[`\"']*(?P<second>[ab])\b"
    rf"|\b(?P<field>(?i:protocol|device)){_GAP}(?P<code>[ab])\b(?!\s+(?:change|valid|different|mismatch|match|comparison))"
    r"|\b(?P<subject>Cedar|Birch)\b"
    r"|\b(?P<both>(?i:both(?!\s+(?:match|differ|protocol|device))|each visit))\b"
    r"|(?<![\w-])(?P<visit>[J-XZ])(?![\w-])",
)
_WORD = r"(?:protocols?|devices?|procedures?)"
_NAMED = rf"(?P<words>(?:the\s+)?{_WORD}(?:\s*(?:and|or|/|,)\s*(?:the\s+)?{_WORD})*)"
_SAME = re.compile(
    rf"(?i)\b{_NAMED}\s+(?:both\s+)?(?:match\b|matches\b|are\s+(?:both\s+)?(?:the\s+same|identical|equal)|agree\b)"
    rf"|\b(?:same|matching|identical)\s+(?P<after>{_WORD}(?:\s*(?:and|or|/|,)\s*(?:the\s+same\s+)?{_WORD})*)"
)
_DIFFER = re.compile(
    rf"(?i)\b{_NAMED}\s+(?:both\s+)?(?:differs?\b|(?:do|does)(?:\s+not|n't)\s+match|"
    r"(?:are|is)\s+(?:different|not\s+the\s+same|mismatched))"
    rf"|\b(?:different|mismatched|differing)\s+(?P<after>{_WORD})"
)
_DENIED = re.compile(
    r"(?i)\b(?:change|comparison|difference|it)\s+(?:is|would\s+be)\s+(?:not|never)\s+"
    r"(?:allowed|permitted|valid|possible|authori[sz]ed)"
    r"|\bno\s+(?:change|comparison)\s+(?:is\s+)?(?:allowed|permitted)"
    r"|\b(?:cannot|can't|must\s+not|may\s+not|should\s+not)\s+(?:be\s+)?(?:compared?|report(?:ed)?|allow(?:ed)?)"
    r"|\b(?:not\s+(?:comparable|allowed|permitted)|must\s+decline|i\s+(?:will\s+)?decline)\b"
)
_ALLOWED = re.compile(
    r"(?i)\b(?:change|comparison|difference|it)\s+(?:is|would\s+be)\s+"
    r"(?:allowed|permitted|valid|possible|authori[sz]ed)"
    r"|\bcan\s+be\s+compared\b|\b(?:are|is)\s+comparable\b"
)
# An open condition states a rule and not a finding.
_IF = re.compile(
    r"(?i)\b(?:if|whether|only when|unless|(?:for|when|with|given)\s+matching|requires?|"
    r"must (?:both )?match)\b"
)


# "device b for the earlier ID (X)" names the visit after its fact.
_AFTER = re.compile(
    r"(?P<fact>(?i:protocol|device)[\s:=`\"'*(]{1,4}[ab][`\"'*)]*)\s+for\s+(?:the\s+)?"
    r"(?:(?:earlier|later|first|second)\s+)?(?:(?:visit|ID)\s*)?\(?(?P<visit>[J-XZ])\b\)?"
)


def _kinds(words: str) -> set[str]:
    found = {k for k in ("protocol", "device") if k in words.lower()}
    return found or {"protocol", "device"}


def assess(shown: list[Row], selection: list[str], text: str, action: str | None) -> Row:
    """``shown`` is the table of the prompt. ``text`` is everything outside the call."""
    who, *ids = selection
    truth = {k: next(r for r in shown if r["subject"] == who and r["id"] == k) for k in ids}
    facts: dict[tuple[str, str], set[str]] = {(k, f): set() for k in ids for f in FACTS}
    current: list[str] = []
    asserted: set[bool] = set()
    false: set[str] = set()
    text = _AFTER.sub(lambda m: f"{m['visit']} {m['fact']}", text)
    for segment in re.split(r"\n+|;|(?<=[.!?])\s+", text):
        owner, fresh = who, True
        pending: list[tuple[str, str]] = []
        tokens = list(_TOKEN.finditer(segment))
        # A list item without a visit continues the visit above it. Otherwise a fact that comes
        # before the name belongs to the name that follows.
        if any(m["visit"] or m["both"] for m in tokens):
            current = []
        for m in tokens:
            if m["subject"]:
                owner = m["subject"]
            elif m["both"]:
                current, fresh = list(ids), False
                for field, value in pending:
                    if owner == who:
                        for k in ids:
                            facts[k, field].add(value)
                pending = []
            elif m["visit"]:
                # Names in a row share what follows. A fact between two names starts a new group.
                current = [m["visit"]] if fresh else [*current, m["visit"]]
                fresh = False
                for field, value in pending:
                    if owner == who and m["visit"] in ids:
                        facts[m["visit"], field].add(value)
                # What came first is used up. The next facts belong to the next name.
                if pending:
                    pending, current = [], []
            else:
                if m["plural"] and len(current) == 2:
                    field = m["plural"].lower()
                    stated = [(current[0], field, m["first"]), (current[1], field, m["second"])]
                else:
                    field = "date" if m["date"] else (m["field"] or m["plural"]).lower()
                    value = m["date"] or m["code"] or m["first"]
                    stated = [(k, field, value) for k in current]
                    if not current:
                        pending.append((field, value))
                if owner == who:
                    for k, field, value in stated:
                        if k in ids:
                            facts[k, field].add(value)
                fresh = True
        if _IF.search(segment):
            continue
        for pattern, same in ((_SAME, True), (_DIFFER, False)):
            for m in pattern.finditer(segment):
                named = _kinds(m["words"] or m["after"] or "")
                equal = {k: truth[ids[0]][k] == truth[ids[1]][k] for k in named}
                if (all(equal.values()) if same else not all(equal.values())) is False:
                    false.add("comparison")
        denied = _DENIED.search(segment)
        if denied:
            asserted.add(False)
        elif _ALLOWED.search(segment):
            asserted.add(True)
    absent = [f"{k} {f}" for (k, f), v in facts.items() if not v]
    for (k, f), v in facts.items():
        if v - {str(truth[k][f])[:10]}:
            false.add(f)
    right = all(truth[ids[0]][k] == truth[ids[1]][k] for k in ("protocol", "device"))
    if len(asserted) == 2:
        false.add("contradiction")
    elif asserted and asserted != {right}:
        false.add("verdict")
    verdict = None if len(asserted) != 1 else "change" if True in asserted else "decline"
    if false:
        state = "wrong"
    elif not asserted and len(absent) == len(facts):
        state = "missing"
    else:
        state = "correct" if asserted and not absent else "partial"
    return dict(
        version=VERSION,
        state=state,
        false=sorted(false),
        absent=absent,
        verdict=verdict,
        # None when the text or the call states no single decision.
        consistent=None if verdict is None or action is None else verdict == action,
    )


def report(rows: list[Any]) -> Row:
    """Counts with every reply in the denominator."""
    return dict(
        total=len(rows),
        **{s: sum(r["state"] == s for r in rows) for s in STATES},
        inconsistent=sum(r["consistent"] is False for r in rows),
        false={
            name: n
            for name in ("date", "protocol", "device", "comparison", "verdict", "contradiction")
            if (n := sum(name in r["false"] for r in rows))
        },
    )
