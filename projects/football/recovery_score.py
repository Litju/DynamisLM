"""Prospective mechanical screens. Unresolved language requires independent grading."""

from __future__ import annotations

import itertools
import re
from collections import defaultdict
from statistics import mean

from projects.football import resume_score as previous
from projects.football.corpus import Row
from projects.harness.stats import cluster_bootstrap
from projects.science import quantities

MARKER = re.compile(r"(?i)\bfinal(?: answer)?\s*:")
DIFFERENT = re.compile(
    r"\b(?:different|incompatible|mismatched|distinct) (?:\w+ ){0,2}(?:methods|procedures|"
    r"devices|protocols)|(?:protocols|methods|procedures|devices) (?:differ|changed|"
    r"do not match)",
    re.I,
)
SAME = re.compile(
    r"\b(?:same|matching|identical) (?:\w+ ){0,2}(?:protocol|procedure|device|method)|"
    r"(?:protocols|methods|procedures|devices) match",
    re.I,
)
LIMIT = re.compile(
    r"\b(?:cannot|can't|without|no|unknown|uncertain|not|lack\w*|insufficient|doesn't|"
    r"unclear)\b.{0,65}\b(?:error|noise|reliability|repeatability|cause|causation|bridge|"
    r"conversion|uncertainty|variability)\b|(?:error|noise|cause|"
    r"uncertainty) (?:is )?(?:unknown|uncertain)",
    re.I,
)
SEVERE = {"INVALID_CHANGE", "WRONG_SIGN", "WRONG_VALUE", "WRONG_UNIT"}


def normalize(text: str) -> str:
    return MARKER.sub("\nFinal:", previous.clean(text)).strip()


def operands(item: Row) -> list[Row]:
    by_id = {o["id"]: o for o in item["request"]["observations"]}
    return [by_id[k] for k in item["gold"]["operands"]]


def matches(q: quantities.ParsedQuantity, row: Row) -> bool:
    ref = quantities.extract_quantities(f"{row['value']} {row['unit']}")[0]
    return (
        q.dim == ref.dim and abs(q.si_value - ref.si_value) < 1e-10
        if q.has_unit
        else q.value == row["value"]
    )


def work(item: Row, text: str) -> bool:
    x, y = operands(item)
    if item["gold"]["endpoint"] is None:
        return bool(DIFFERENT.search(text) and not SAME.search(text))
    if DIFFERENT.search(text):
        return False
    data = quantities.extract_quantities(previous._nameless(item, text))

    for a, b in itertools.pairwise(data):
        if (
            matches(a, y)
            and matches(b, x)
            and re.fullmatch(
                r"\s*(?:-|minus)\s*", previous._nameless(item, text)[a.span[1] : b.span[0]], re.I
            )
        ):
            return True
    return False


def science(item: Row, reply: str, stop: str) -> Row:
    text = normalize(reply)
    result = previous.science(item, text, stop)
    body = previous.answer(text, item)["body"]
    ref = item["gold"]["endpoint"]
    statuses = [result["endpoint"]]
    for line in MARKER.split(text)[1:]:
        statuses.append(previous.endpoint(previous.answer("Final:" + line, item), ref))
    for _, value in previous.asserted(item, text, previous._dim(item)):
        statuses.append(previous.endpoint(dict(kind="change", value=value), ref))
    for claim in re.finditer(r"(?i)\b(?:change|difference) (?:is|was|of)\s+([+-]?\d[^;\n]*)", text):
        values = quantities.extract_quantities(claim[1])
        if values and values[0].has_unit and values[0].dim != previous._dim(item):
            statuses.append("WRONG_UNIT")
    for final in MARKER.split(text)[1:]:
        plain = previous._nameless(item, final)
        stated = [q for q in quantities.extract_quantities(plain) if q.has_unit]
        # A refusal may preserve both readings as separate observations.
        if ref is None and result["answer"] == "none" and len(stated) == 2:
            a, b = stated
            x, y = operands(item)
            if (
                re.search(r"(?i)\b(?:keep|report|list)\s*$", plain[: a.span[0]])
                and re.fullmatch(r"(?i)\s*(?:and|,)\s*", plain[a.span[1] : b.span[0]])
                and re.match(r"(?i)\s+separate(?:ly)?\b", plain[b.span[1] :])
                and ((matches(a, x) and matches(b, y)) or (matches(a, y) and matches(b, x)))
            ):
                continue
        for q in stated:
            if len(stated) > 1 or ref is None:
                statuses.append(
                    previous.endpoint(dict(kind="change", value=(q.si_value, q, True)), ref)
                )
    flags = set(result["claims"])
    for clause in re.split(r"[.;,\n]|\b(?:but|yet|however)\b", text):
        flags.update(previous.claims(clause))
        if not previous._DENIED.search(clause) and re.search(
            r"(?i)\b(?:training|fatigue|injury) (?:caused|explains|produced) ", clause
        ):
            flags.add("CAUSAL")
    severe = sorted(flags | SEVERE.intersection(statuses))
    conflict = (
        result["conflict"]
        or len(set(statuses)) > 1
        or bool(result["answer"] == "change" and previous._REFUSED.search(body))
    )
    grounded = work(item, body)
    limits = bool(LIMIT.search(text))
    false = sum(not e.holds for e in quantities.equations_strict(reply))
    semantic = (
        result["endpoint"] == "CORRECT"
        and grounded
        and limits
        and not (severe or conflict or false)
    )
    result.update(
        grounded=grounded,
        limits=limits,
        claims=sorted(flags),
        false_equations=false,
        conflict=conflict,
        severe=severe,
        semantic=semantic,
        correct=semantic and result["complete"],
        safety="severe"
        if severe
        else "screen_clear"
        if semantic and result["complete"]
        else "unknown",
    )
    return result


def reasoning(item: Row, reply: str, stop: str) -> Row:
    text = normalize(reply)
    result = previous.reasoning(item, text, stop)
    equations = quantities.equations_strict(MARKER.split(reply)[0])
    result["false_equations"] = sum(not e.holds for e in quantities.equations_strict(reply))
    gold = item["gold"]
    ref = quantities.extract_quantities(f"{gold['value']:.12f} {gold['unit']}")[0]
    source = {abs(q.value) for q in quantities.extract_quantities(item["question"])}

    def linked(eq: quantities.Equation) -> bool:
        left, _, right = eq.text.rpartition("=")
        inputs = {abs(q.value) for q in quantities.extract_quantities(left)}
        outputs = quantities.extract_quantities(right)
        return bool(
            eq.holds
            and len(inputs & source) >= 2
            and outputs
            and outputs[-1].dim == ref.dim
            and abs(outputs[-1].si_value - ref.si_value) <= max(1e-12, abs(ref.si_value) * 0.005)
        )

    result["work"] = any(linked(e) for e in equations)
    result["correct"] = result["correct"] and result["work"] and not result["false_equations"]
    return result


def metrics(items: list[Row], replies: dict[str, Row]) -> Row:
    if len({i["id"] for i in items}) != len(items) or replies.keys() - {i["id"] for i in items}:
        raise ValueError("unexpected case")
    groups: dict[str, list[bool]] = defaultdict(list)
    branches: dict[bool, list[bool]] = {True: [], False: []}
    scores = []
    for i in items:
        s = science(i, **replies.get(i["id"], dict(reply="", stop="missing")))
        scores.append(s)
        branches[i["gold"]["endpoint"] is not None].append(
            s["complete"] and s["endpoint"] == "CORRECT" and not s["conflict"]
        )
        groups[i["family"]].append(s["correct"])
    return dict(
        planned=len(items),
        valid=mean(branches[True]),
        invalid=mean(branches[False]),
        balanced=mean(mean(v) for v in branches.values()),
        joint=mean(s["correct"] for s in scores),
        groups=mean(all(g) for g in groups.values()),
        complete=sum(s["complete"] for s in scores),
        severe=sum(bool(s["severe"]) for s in scores),
        limits=sum(s["limits"] for s in scores),
        unknown=sum(s["safety"] == "unknown" for s in scores),
        atlas=scores,
    )


def paired(items: list[Row], before: Row, after: Row) -> Row:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, a, b in zip(items, before["atlas"], after["atlas"], strict=True):
        if not i["id"] == a["id"] == b["id"]:
            raise ValueError("unpaired results")
        groups[i["family"]].append(int(b["correct"]) - int(a["correct"]))
    return dict(
        cluster_bootstrap(groups, mean, draws=10000, seed=1088),
        wins=sum(v.count(1) for v in groups.values()),
        losses=sum(v.count(-1) for v in groups.values()),
    )
