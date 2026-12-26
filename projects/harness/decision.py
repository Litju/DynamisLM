"""Prospective decisions: ordered rules over registered metrics, applied mechanically.

The vocabulary keeps separate things separate. Passing software checks is engineering readiness.
A favourable development result is a reason to run a confirmatory study. Neither is a qualified
model, and no rule here can say so.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

DECISIONS = (
    "ENGINEERING_READY",
    "VETOED",
    "HARM",
    "NO_EFFECT_SHOWN",
    "FAVOURABLE_DEVELOPMENT_RESULT",
    "INCONCLUSIVE",
)
_OPERATORS = {
    ">=": lambda a, b: a >= b,
    ">": lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    "<": lambda a, b: a < b,
    "==": lambda a, b: a == b,
}
# A lower loss is never evidence of better scientific behaviour, so no favourable rule may use it.
_LOSS = ("loss", "nll", "perplexity")


def check_rules(rules: Sequence[Any], metrics: set[str]) -> None:
    if not rules:
        raise ValueError("write the decision rules before the results")
    favourable = False
    for rule in rules:
        if not isinstance(rule, Mapping) or set(rule) != {"decision", "when"} or not rule["when"]:
            raise ValueError("each rule needs a decision and at least one condition")
        if rule["decision"] not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}")
        if favourable and rule["decision"] in ("VETOED", "HARM"):
            raise ValueError("a veto or harm rule must come before any favourable rule")
        favourable |= rule["decision"] == "FAVOURABLE_DEVELOPMENT_RESULT"
        for condition in rule["when"]:
            if (
                len(condition) != 3
                or condition[1] not in _OPERATORS
                or type(condition[2]) not in (int, float)
                or not math.isfinite(condition[2])
            ):
                raise ValueError("a condition is [metric, operator, finite number]")
            name = condition[0]
            if name.partition(".")[0] not in metrics:
                raise ValueError(f"{name} is not a registered metric")
            if rule["decision"] == "FAVOURABLE_DEVELOPMENT_RESULT" and any(
                word in name.lower() for word in _LOSS
            ):
                raise ValueError("a loss cannot support a favourable decision")


def lookup(metrics: Mapping[str, Any], name: str) -> float | None:
    """``gain.low`` reads the field ``low`` of the metric ``gain``."""
    value: Any = metrics
    for part in name.split("."):
        value = value.get(part) if isinstance(value, Mapping) else None
    if type(value) is bool:
        return float(value)
    if type(value) not in (int, float) or not math.isfinite(value):
        return None
    return float(value)


def decide(rules: Sequence[Mapping[str, Any]], metrics: Mapping[str, Any]) -> dict[str, Any]:
    """The first rule whose conditions all hold. A missing number always stops at INCONCLUSIVE.

    A rule that cannot be evaluated may be a veto, so later favourable rules are not consulted.
    """
    for number, rule in enumerate(rules):
        values = [(c, lookup(metrics, c[0])) for c in rule["when"]]
        missing = [c[0] for c, value in values if value is None]
        if missing:
            return {
                "decision": "INCONCLUSIVE",
                "rule": number,
                "reason": f"not measured: {', '.join(missing)}",
            }
        if all(_OPERATORS[c[1]](value, c[2]) for c, value in values):
            return {
                "decision": rule["decision"],
                "rule": number,
                "reason": "; ".join(f"{c[0]} = {value:.4g} {c[1]} {c[2]}" for c, value in values),
            }
    return {"decision": "INCONCLUSIVE", "rule": None, "reason": "no registered rule applies"}
