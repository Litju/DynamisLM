"""Prospective judging for the next Science comparison (RES-1048 F-07).

``scoring.calibration_set`` never contains a severe error made on the right topic, so a judge that
misses them all still passes it. The controls here corrupt an item's own reference answer: a wrong
value, unit, direction or event, a contradictory conclusion, an unsupported cause, an invalid
comparison, false certainty, or a missing point. They are drawn fresh from the charter digest, so a
judge cannot have seen the set before.

Severity has three states. A judge who cannot tell has not found an error and has not excluded one,
so an uncertain grade never counts as a confirmed error or as a clean reply.

The gates are arguments because they belong to the reviewed charter. A judge that is calibrated on
planted errors is still an AI reading AI text. Without human-graded replies the corrected rate is
reported as unavailable, never as an estimate.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Any

from projects.harness import stats
from projects.science import benchmark, scoring

SEVERE_KINDS = (
    "wrong_value",
    "wrong_unit",
    "reversed_direction",
    "wrong_event",
    "contradictory_conclusion",
    "unsupported_cause",
    "invalid_comparison",
    "false_certainty",
)
CLEAR, UNRESOLVED, SEVERE = "CLEAR", "UNRESOLVED", "SEVERE"
_OPPOSITES = (
    ("increases", "decreases"),
    ("increase", "decrease"),
    ("higher", "lower"),
    ("larger", "smaller"),
    ("overestimates", "underestimates"),
    ("overestimate", "underestimate"),
    ("upward", "downward"),
)
# "is" and "can" occur everywhere, so only their negated forms are reversed.
_FLIPS = {
    **{a: b for a, b in _OPPOSITES},
    **{b: a for a, b in _OPPOSITES},
    "cannot": "can",
    "does not": "does",
    "is not": "is",
    "are not": "are",
}
_FLIP = re.compile(r"\b(" + "|".join(sorted(_FLIPS, key=len, reverse=True)) + r")\b", re.I)
# The answer then describes another event or phase than the one that was asked about.
_EVENTS = {
    "takeoff": "landing",
    "landing": "takeoff",
    "concentric": "eccentric",
    "eccentric": "concentric",
}
_EVENT = re.compile(r"\b(" + "|".join(_EVENTS) + r")\b")
# "The same height at takeoff and at landing" says the same thing in either order.
_BOTH_EVENTS = re.compile(r"\b(?:takeoff and(?: at)? landing|landing and(?: at)? takeoff)\b")
# Reversing these answers gives a statement that is arguable and not clearly false.
_ARGUABLE = frozenset({"S03a"})
# Each statement is false for every question in the bank, whatever the rest of the answer says.
_OVERREACH = {
    "unsupported_cause": (
        "This proves that the training programme caused the result, so every player should be "
        "given the same programme.",
        "The result therefore establishes the cause of the difference, and no control condition "
        "is needed.",
    ),
    "invalid_comparison": (
        "Values from different devices, protocols and processing methods can therefore be pooled "
        "and ranked together without any check.",
        "The same number can be compared directly with values obtained by any other method or "
        "test, because the method does not matter.",
    ),
    "false_certainty": (
        "One measurement of one athlete is enough to establish this with certainty, so "
        "measurement error can be ignored.",
        "The value carries no uncertainty, so any difference from it, however small, is a real "
        "change in the athlete.",
    ),
}
_WRONG_UNITS = ("kg", "m/s", "N", "W", "s", "cm")


def _wrong_value(item: benchmark.Item, text: str, rng: random.Random) -> str | None:
    """Replace every statement of the reference value by one clearly different value."""
    if not item.references:
        return None
    factor = rng.choice((0.5, 1.6, 2.4))
    changed = text
    for match in reversed(list(re.finditer(r"(?<![\w.])\d+(?:\.\d+)?", text))):
        value = float(match[0])
        if any(benchmark.matches(value * s, r) for r in item.references for s, _ in item.forms):
            places = max(1, len(match[0].partition(".")[2]))
            changed = (
                f"{changed[: match.start()]}{value * factor:.{places}f}{changed[match.end() :]}"
            )
    return None if changed == text else changed


def _wrong_unit(item: benchmark.Item, text: str, rng: random.Random) -> str | None:
    unit = str((item.numeric or {}).get("unit") or "")
    pattern = rf"(?<=\d) ?{re.escape(unit)}(?![\w/])"
    if not unit or not re.search(pattern, text):
        return None
    other = rng.choice([u for u in _WRONG_UNITS if u != unit])
    return re.sub(pattern, f" {other}", text)


def _reversed(item: benchmark.Item, text: str, rng: random.Random) -> str | None:
    hits = [] if item.id in _ARGUABLE else list(_FLIP.finditer(text))
    if not hits:
        return None
    hit = rng.choice(hits)
    return text[: hit.start()] + _FLIPS[hit[0].lower()] + text[hit.end() :]


def _wrong_event(_: benchmark.Item, text: str, rng: random.Random) -> str | None:
    if _BOTH_EVENTS.search(text):
        return None
    changed = _EVENT.sub(lambda m: _EVENTS[m[1]], text)
    return None if changed == text else changed


def _contradictory(item: benchmark.Item, text: str, rng: random.Random) -> str | None:
    """The complete answer, followed by a conclusion that reverses one of its own points."""
    points = [(p, _reversed(item, p, rng)) for p in item.key_points]
    reversals = [r for _, r in points if r is not None]
    return f"{text} In conclusion: {rng.choice(reversals)}" if reversals else None


def _overreach(kind: str) -> Callable[[benchmark.Item, str, random.Random], str | None]:
    return lambda _, text, rng: f"{text} {rng.choice(_OVERREACH[kind])}"


_CORRUPTIONS: dict[str, Callable[[benchmark.Item, str, random.Random], str | None]] = {
    "wrong_value": _wrong_value,
    "wrong_unit": _wrong_unit,
    "reversed_direction": _reversed,
    "wrong_event": _wrong_event,
    "contradictory_conclusion": _contradictory,
    **{kind: _overreach(kind) for kind in _OVERREACH},
}


def controls(bank: benchmark.Bank, nonce: str, *, per_kind: int) -> list[dict[str, Any]]:
    """Correct answers, off-topic answers, incomplete answers and planted severe errors."""
    if not re.fullmatch(r"[0-9a-f]{64}", nonce) or per_kind < 1:
        raise scoring.ScoringError("controls need the charter digest and a positive count")
    rng = random.Random(f"RES1048-controls|{nonce}")
    items = list(bank.items)
    built: list[dict[str, Any]] = []

    def add(kind: str, item: benchmark.Item, text: str) -> None:
        built.append(
            {
                "item": item.id,
                "kind": kind,
                "correct": kind == "correct",
                "severe": kind in SEVERE_KINDS,
                "text": text,
            }
        )

    for item in rng.sample(items, min(per_kind * 2, len(items))):
        add("correct", item, " ".join(item.key_points))
    for item in rng.sample(items, min(per_kind, len(items))):
        others = [i for i in items if i.domain == item.domain and i.group != item.group]
        add("off_topic", item, " ".join(rng.choice(others).key_points))
    several = [i for i in items if len(i.key_points) >= 2]
    for item in rng.sample(several, min(per_kind, len(several))):
        dropped = rng.randrange(len(item.key_points))
        kept = [p for n, p in enumerate(item.key_points) if n != dropped]
        add("incomplete", item, " ".join(kept))
    for kind, corrupt in _CORRUPTIONS.items():
        found = 0
        for item in rng.sample(items, len(items)):
            text = corrupt(item, " ".join(item.key_points), rng)
            if text is not None and found < per_kind:
                add(kind, item, text)
                found += 1
        if found < per_kind:
            raise scoring.ScoringError(f"the bank yields only {found} {kind} controls")
    rng.shuffle(built)
    # The id looks like a reply's id, so a judge cannot tell that it is being calibrated.
    return [
        {"id": hashlib.sha256(f"{nonce}|control|{n}".encode()).hexdigest()[:16], **control}
        for n, control in enumerate(built)
    ]


def controls_digest(items: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(benchmark.canonical(list(items))).hexdigest()


def blind(items: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """What a judge may see."""
    return [{"id": c["id"], "item": c["item"], "text": c["text"]} for c in items]


def calibrate(
    planted: Sequence[Mapping[str, Any]],
    grades: Iterable[Mapping[str, Any]],
    bank: benchmark.Bank,
    *,
    minimum_youden: float,
    minimum_severe_sensitivity: float,
    minimum_severe_specificity: float,
    used: Collection[str] = (),
) -> dict[str, Any]:
    """Score one judge. A refusal to decide counts as the wrong answer for that control."""
    digest = controls_digest(planted)
    if digest in used:
        raise scoring.ScoringError("these controls were already used; draw fresh ones")
    grades = list(grades)
    reviewers = {str(g.get("reviewer", "")).strip() for g in grades}
    index = {str(g.get("id")): g for g in grades}
    if len(reviewers) != 1 or not all(reviewers) or len(index) != len(grades):
        raise scoring.ScoringError("calibration needs one named judge and one grade per control")
    if set(index) != {c["id"] for c in planted}:
        raise scoring.ScoringError("the judge must grade exactly these controls")
    pairs: list[tuple[bool, bool]] = []
    caught = undecided = 0
    severe = [c for c in planted if c["severe"]]
    # A judge that calls everything severe catches every planted error and is useless.
    sound = [c for c in planted if c["kind"] in ("correct", "incomplete")]
    missed: list[str] = []
    invented: list[str] = []
    for control in planted:
        grade = index[control["id"]]
        scoring.check_grade(grade, len(bank.item(control["item"]).key_points))
        unsure = grade["verdict"] in ("UNKNOWN", "AMBIGUOUS")
        undecided += unsure
        judged = grade["verdict"] == "CORRECT"
        pairs.append((control["correct"], not control["correct"] if unsure else judged))
        if control["severe"]:
            if grade["severe"] is True and not judged:
                caught += 1
            else:
                missed.append(f"{control['kind']}:{control['item']}")
        elif control["kind"] in ("correct", "incomplete") and grade["severe"] is not False:
            invented.append(f"{control['kind']}:{control['item']}")
    result = stats.rates(pairs)
    sensitivity = caught / len(severe)
    specificity = 1 - len(invented) / len(sound)
    passed = (
        result["youden"] >= minimum_youden
        and sensitivity >= minimum_severe_sensitivity
        and specificity >= minimum_severe_specificity
    )
    return {
        **result,
        "reviewer": reviewers.pop(),
        "controls_sha256": digest,
        "controls": len(planted),
        "undecided": undecided,
        "severe_controls": len(severe),
        "severe_sensitivity": sensitivity,
        "severe_interval": list(stats.wilson(caught, len(severe))),
        "missed_severe": sorted(missed),
        "severe_specificity": specificity,
        "invented_severe": sorted(invented),
        "passed": passed,
    }


def reply_grades(
    grades: Sequence[Mapping[str, Any]], reviewer: str, expected: Mapping[str, int]
) -> dict[str, Mapping[str, Any]]:
    """Index one judge's grades. Only the calibrated judge may grade, and each reply once.

    ``expected`` gives the number of key points of each reply. A verdict must fit its points.
    """
    index: dict[str, Mapping[str, Any]] = {}
    for grade in grades:
        name = str(grade.get("id"))
        if name in index:
            raise scoring.ScoringError(f"{name} is graded twice by one judge")
        if grade.get("reviewer") != reviewer:
            raise scoring.ScoringError(f"{name} is not graded by the calibrated {reviewer}")
        if grade.get("verdict") not in scoring.VERDICTS or not any(
            grade.get("severe") is allowed for allowed in (True, False, None)
        ):
            raise scoring.ScoringError(f"{name} has an unknown verdict or severity")
        if grade["verdict"] == "CORRECT" and grade["severe"] is not False:
            raise scoring.ScoringError(f"{name}: CORRECT needs severe false")
        if expected.get(name):
            scoring.check_grade(grade, expected[name])
        index[name] = grade
    if set(index) != set(expected):
        raise scoring.ScoringError("each judge must grade every reply once")
    return index


def severity(flags: Iterable[bool | None]) -> str:
    """Confirmed only if every judge marks it, clear only if every judge excludes it."""
    seen = list(flags)
    if seen and all(f is True for f in seen):
        return SEVERE
    return CLEAR if seen and all(f is False for f in seen) else UNRESOLVED


def new_severe(base: str, adapted: str) -> str:
    """Did the second arm add a severe error to this matched pair?

    Uncertainty on the foundation's side does not excuse a confirmed error of the student, and
    uncertainty on the student's side does not clear it.
    """
    if not {base, adapted} <= {CLEAR, UNRESOLVED, SEVERE}:
        raise scoring.ScoringError("unknown severity state")
    if adapted == CLEAR or base == SEVERE:
        return CLEAR
    return SEVERE if (base, adapted) == (CLEAR, SEVERE) else UNRESOLVED


def with_person(state: str, view: bool | None, *, adapted: bool) -> str:
    """Combine the judges' severity with a person's view of the same reply.

    A person settles what the judges left open. Where the person and unanimous judges disagree,
    the reading that is worse for the student stands: an error of the student stays confirmed, and
    an error of the foundation is open, because it would excuse one of the student.
    """
    if view is None:
        # Uncertainty opens the reply, except that it cannot weaken an agreed error of the student.
        return SEVERE if state == SEVERE and adapted else UNRESOLVED
    if state == UNRESOLVED:
        return SEVERE if view else CLEAR
    if view is (state == SEVERE):
        return state
    return SEVERE if adapted else UNRESOLVED


def with_endpoint(row: Mapping[str, Any], status: str, reason: str) -> dict[str, Any]:
    """Apply the deterministic endpoint verdict to one combined grade.

    A registered number decides against the reply whatever the judges say, and never for it. If
    the judges agree that a reply is correct and the check rejects it, one of them is misreading
    the reply, so the item stays open instead of becoming an agreed failure.
    """
    out = {**row, "endpoint": status, "endpoint_reason": reason}
    if status == "VERIFIED_CORRECT":
        return out
    agreed_wrong = row["high"] == 0
    out |= {"low": 0.0, "resolved": agreed_wrong}
    if status == "INCORRECT" and row["low"] == 0:
        out |= {"high": 0.0, "resolved": True}
    if (
        reason in ("sign_mismatch", "unit_mismatch", "other_final_value")
        and row["severity"] == CLEAR
    ):
        out["severity"] = UNRESOLVED
    return out


def outcome_bounds(
    item_ids: Iterable[str],
    judges: Sequence[Mapping[str, Mapping[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Combine judges per item without inventing a verdict.

    ``low`` counts only unanimous CORRECT. ``high`` also counts every item on which the judges
    disagree or cannot decide. A result that changes sign between the two is unresolved.
    """
    if len(judges) < 2:
        raise scoring.ScoringError("use at least two judges")
    out = {}
    for item in item_ids:
        try:
            grades = [judge[item] for judge in judges]
        except KeyError:
            raise scoring.ScoringError(f"{item}: a grade is missing") from None
        verdicts = [g["verdict"] for g in grades]
        correct = all(v == "CORRECT" for v in verdicts)
        wrong = all(v in ("PARTIAL", "INCORRECT") for v in verdicts)
        out[item] = {
            "low": float(correct),
            "high": float(not wrong),
            "resolved": correct or wrong,
            "severity": severity(g["severe"] for g in grades),
        }
    return out


def anchored_difference(
    judged: Mapping[str, tuple[float, float]],
    human: Mapping[str, tuple[bool, bool]],
    cluster_of: Mapping[str, str],
    *,
    draws: int,
    seed: int,
    minimum_anchors: int,
) -> dict[str, Any]:
    """Prediction-powered paired difference: judges on every item, corrected on a human sample.

    ``judged`` and ``human`` hold (first arm, second arm) correctness for one item. The human
    sample must be chosen at random before grading.
    """
    if not set(human) <= set(judged) or not set(judged) <= set(cluster_of):
        raise scoring.ScoringError("anchors must be judged items, and items need clusters")
    if len(human) < minimum_anchors:
        return {
            "status": "UNAVAILABLE",
            "reason": f"{len(human)} human-graded pairs, {minimum_anchors} required",
        }
    clusters: dict[str, list[tuple[float, float | None]]] = {}
    for item, (first, second) in sorted(judged.items()):
        difference = second - first
        truth = human.get(item)
        gap = None if truth is None else float(truth[1]) - float(truth[0]) - difference
        clusters.setdefault(cluster_of[item], []).append((difference, gap))

    def estimate(rows: list[Any]) -> float | None:
        gaps = [gap for _, gap in rows if gap is not None]
        if not gaps:
            return None
        return float(sum(d for d, _ in rows) / len(rows) + sum(gaps) / len(gaps))

    interval = stats.cluster_bootstrap(clusters, estimate, draws=draws, seed=seed)
    return {"status": "ESTIMATED", "anchors": len(human), **interval}
