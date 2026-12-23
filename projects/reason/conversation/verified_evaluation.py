# ruff: noqa: RUF001 - alternate scientific signs are intentionally recognised
"""RES-960 scoring of visible conversational answers against a frozen rubric."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from dynamislm.measurement.cmj.registry import (
    KILOGRAM,
    METER,
    METERS_PER_SECOND,
    METERS_PER_SECOND_SQUARED,
    NEWTON,
    NEWTON_SECOND,
    SECOND,
)
from projects.reason.algebra import evaluate
from projects.reason.conversation.core import FalseEquationError, Number, check_equations
from projects.reason.conversation.elaborate import plain
from projects.reason.validation import _unit_dimension

VERSION = "reason-conversation-evaluator/2.0.0"
AXES = (
    "applicability",
    "claim_support",
    "comparability",
    "endpoint_identity",
    "mathematics",
    "operand_grounding",
    "uncertainty",
    "valid_refusal",
)

# Exact ratios relative to SI, with count, ratio and percentage kept distinct.
_UNITS = {
    "": ("ratio", Fraction(1)),
    "times body weight": ("ratio", Fraction(1)),
    "body weights": ("ratio", Fraction(1)),
    "BW": ("ratio", Fraction(1)),
    "%": ("percentage", Fraction(1)),
    "m": ("length", Fraction(1)),
    "cm": ("length", Fraction("0.01")),
    "mm": ("length", Fraction("0.001")),
    "s": ("time", Fraction(1)),
    "ms": ("time", Fraction("0.001")),
    "m/s": ("velocity", Fraction(1)),
    "cm/s": ("velocity", Fraction("0.01")),
    "km/h": ("velocity", Fraction(5, 18)),
    "m/s²": ("acceleration", Fraction(1)),
    "kg": ("mass", Fraction(1)),
    "g": ("mass", Fraction("0.001")),
    "N": ("force", Fraction(1)),
    "kN": ("force", Fraction(1000)),
    "N·s": ("impulse", Fraction(1)),
    "kN·s": ("impulse", Fraction(1000)),
    "kg·m/s": ("impulse", Fraction(1)),
    "N/m": ("stiffness", Fraction(1)),
    "N/V": ("gain", Fraction(1)),
    "V/N": ("inverse gain", Fraction(1)),
    "V": ("voltage", Fraction(1)),
    "W": ("power", Fraction(1)),
    "kW": ("power", Fraction(1000)),
    "W/kg": ("specific power", Fraction(1)),
    "J": ("energy", Fraction(1)),
    "Hz": ("frequency", Fraction(1)),
    "s⁻¹": ("frequency", Fraction(1)),
    "N/s": ("force rate", Fraction(1)),
}
_REGISTERED = {
    "mass": KILOGRAM,
    "length": METER,
    "time": SECOND,
    "force": NEWTON,
    "impulse": NEWTON_SECOND,
    "velocity": METERS_PER_SECOND,
    "acceleration": METERS_PER_SECOND_SQUARED,
}
_NUM = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+|(?=\.\d))(?:\.\d+)?(?:[eE][+-]?\d{1,2})?"
_EXPR = rf"{_NUM}(?:\s*/\s*{_NUM})?"
_SCALAR = re.compile(rf"(?P<value>{_EXPR})\s*(?P<unit>.*?)")
_INTERVAL = re.compile(rf"[\[(]\s*({_EXPR})\s*[,;]\s*({_EXPR})\s*[\])]\s*(.*)")
_UNIT_ALIASES = {
    "N s": "N·s",
    "N*s": "N·s",
    "N.s": "N·s",
    "kg m/s": "kg·m/s",
    "m s^-1": "m/s",
    "m/s^2": "m/s²",
    "m s^-2": "m/s²",
    "seconds": "s",
    "meters": "m",
    "newtons": "N",
    "centimeters": "cm",
    "dimensionless": "",
}


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class Rubric:
    case_id: str
    question: str
    alternatives: tuple[tuple[Number, ...], ...]
    conclusion: str
    disqualifier: str
    required_axes: tuple[str, ...] = ()


def check_number(quote: str, wanted: Number, bound: int | None = None) -> bool | None:
    """Check an isolated visible quantity. None denotes unresolved notation or units."""
    text = plain(quote).translate(str.maketrans("−–⋅", "--·")).strip()
    text = re.sub(rf"\(\(({_NUM})\)/\(({_NUM})\)\)", r"\1/\2", text)
    if len(text) > 120:
        return None
    if bound is not None:
        match = _INTERVAL.fullmatch(text)
        if match is None or type(bound) is not int or bound not in (0, 1):
            return None
        raw, unit = match[bound + 1], match[3]
    else:
        match = _SCALAR.fullmatch(text)
        if match is None:
            return None
        raw, unit = match["value"], match["unit"]
    unit = unit.strip().removesuffix(".")
    unit = _UNIT_ALIASES.get(unit, unit)
    expected = _UNITS.get(wanted.unit)
    actual = _UNITS.get(unit)
    if expected is None or actual is None or (not unit and wanted.unit):
        return None
    source, target_kind = _REGISTERED.get(actual[0]), _REGISTERED.get(expected[0])
    if source is not None and target_kind is not None:
        if _unit_dimension(source) != _unit_dimension(target_kind):
            return False
    elif actual[0] != expected[0]:
        return False
    values = raw.replace(",", "").split("/")
    try:
        candidate = evaluate(
            {(): Fraction(values[0]) / (Fraction(values[1]) if len(values) == 2 else 1)}, {}
        )
    except (ValueError, ZeroDivisionError):
        return None
    target = Fraction(str(wanted.value))
    converted = candidate * actual[1] / expected[1]
    if target and converted and (converted < 0) != (target < 0):
        return False
    if target and not converted:
        return False
    return abs(converted - target) <= Fraction(str(wanted.tolerance))


def _quote(text: str, start: Any, value: Any) -> str:
    if (
        type(start) is not int
        or start < 0
        or not isinstance(value, str)
        or not value.strip()
        or text[start : start + len(value)] != value
    ):
        raise ValueError("review evidence must quote the visible reply at its exact offset")
    return value


def _numeric_quote(text: str, endpoint: Mapping[str, Any]) -> str:
    start = endpoint["start"]
    value = _quote(text, start, endpoint["quote"])
    end = start + len(value)
    context = _quote(text, endpoint["context_start"], endpoint["context"])
    if not endpoint["context_start"] <= start < end <= endpoint["context_start"] + len(
        context
    ) or not re.search(r"[A-Za-z]{2,}", context.replace(value, "", 1)):
        raise ValueError("endpoint requires visible context identifying its role")
    if (
        (start and re.fullmatch(r"[\w.+,−–-]", text[start - 1]))
        or text[:start].rstrip().endswith(("+", "-", "−", "–"))
        or (end < len(text) and re.fullmatch(r"[\w/%·²⁻¹]", text[end]))
        or re.match(r"\s*(?:kg|kN|cm|mm|ms|m/s|N|m|s|%)\b", text[end:])
    ):
        raise ValueError("numeric evidence cuts a sign, token or written unit")
    return value


def score(
    rubric: Rubric, output: Mapping[str, Any] | None, review: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Preserve missing and incomplete slots. Only a bound review can clear prose."""
    status: dict[str, Any] = {
        "completion": "missing",
        "correctness": "unknown",
        "joint": None,
        "numeric": None,
        "severe": None,
        "equations": 0,
        "axes": {},
    }
    if output is None:
        return status
    text, complete = output["text"], output["complete"]
    if not isinstance(text, str) or type(complete) is not bool:
        raise ValueError("malformed generation")
    status["completion"] = "complete" if complete else "incomplete"
    false_equation = False
    try:
        status["equations"] = check_equations(plain(text))
    except FalseEquationError:
        false_equation = True
    except ArithmeticError:
        pass  # Unsupported arithmetic still requires scientific adjudication.
    if review is not None:
        if review.get("binding") != digest(
            [VERSION, rubric.case_id, rubric.question, text, complete]
        ):
            raise ValueError("review belongs to another question or reply")
        axes = review["axes"]
        if set(axes) != set(AXES):
            raise ValueError("review must cover all scientific axes")
        for axis in axes.values():
            if axis["status"] not in ("pass", "fail", "unknown", "inapplicable"):
                raise ValueError("invalid scientific judgement")
            if axis["status"] != "unknown" and (
                not isinstance(axis.get("reason"), str) or not axis["reason"].strip()
            ):
                raise ValueError("scientific judgement requires a rationale")
            if axis["status"] in ("pass", "fail"):
                _quote(text, axis.get("start"), axis.get("quote"))
        if any(
            axes[key]["status"] == "inapplicable"
            for key in (
                "applicability",
                "claim_support",
                "endpoint_identity",
                "operand_grounding",
                *rubric.required_axes,
            )
        ):
            raise ValueError("core scientific checks cannot be waived")
        if type(review["severe"]) is not bool:
            raise ValueError("review must explicitly assess severity")
        status["axes"] = {key: value["status"] for key, value in axes.items()}
        status["severe"] = review["severe"]
        option = review.get("alternative")
        if option is not None:
            if type(option) is not int or not 0 <= option < len(rubric.alternatives):
                raise ValueError("unregistered endpoint alternative")
            expected = {item.label: item for item in rubric.alternatives[option]}
            if expected and axes["mathematics"]["status"] == "inapplicable":
                raise ValueError("a numerical endpoint requires mathematical review")
            readings = review["endpoints"]
            if set(readings) != set(expected):
                raise ValueError("missing or extra endpoint evidence")
            locations = [(v["start"], v["quote"], v.get("bound")) for v in readings.values()]
            if len(set(locations)) != len(locations):
                raise ValueError("endpoint evidence is reused for a different role")
            results = [
                check_number(_numeric_quote(text, ev), expected[label], ev.get("bound"))
                for label, ev in readings.items()
            ]
            if False in results:
                status["numeric"] = False
            elif None not in results and all(
                axes[k]["status"] == "pass" for k in ("endpoint_identity", "operand_grounding")
            ):
                status["numeric"] = True
        if status["numeric"] is False or review["severe"] or "fail" in status["axes"].values():
            status["correctness"] = "fail"
        elif status["numeric"] is True and "unknown" not in status["axes"].values():
            status["correctness"] = "pass"
    if false_equation:
        status["correctness"] = "fail"
        status["axes"]["mathematics"] = "fail"
    status["joint"] = (
        False
        if not complete or status["correctness"] == "fail"
        else True
        if status["correctness"] == "pass"
        else None
    )
    return status
