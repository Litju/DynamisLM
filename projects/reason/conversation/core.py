# ruff: noqa: RUF001 - scientific text uses the typographic minus and multiplication signs
"""Case records, exact draws and mechanical checks for native conversational Reason data."""

from __future__ import annotations

import ast
import hashlib
import operator
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import sqrt
from typing import Any

VERSION = "reason-conversation/1.0.0"
G = Fraction("9.81")


@dataclass(frozen=True, slots=True)
class Number:
    """A required result: value in ``unit`` with an absolute tolerance."""

    label: str
    value: float
    unit: str
    tolerance: float


@dataclass(frozen=True, slots=True)
class Item:
    """What one family writes for one variant."""

    prompt: str
    solution: str
    numbers: tuple[Number, ...]
    conclusion: str
    disqualifier: str


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    domain: int
    family: str
    pair: str
    variant: str
    item: Item

    def visible(self) -> dict[str, Any]:
        """The only record inference receives. It carries no reference material."""
        return {"id": self.id, "messages": [{"role": "user", "content": self.item.prompt}]}


class FalseEquationError(ValueError):
    """A printed equation does not hold at its displayed precision."""


class Draw:
    """Deterministic scenario draws. Both members of a pair replay the same stream."""

    def __init__(self, key: str) -> None:
        self._random = random.Random(hashlib.sha256(f"{VERSION}/{key}".encode()).digest())

    def step(self, low: str, high: str, step: str) -> Fraction:
        lo, hi, by = Fraction(low), Fraction(high), Fraction(step)
        return lo + by * self._random.randint(0, int((hi - lo) / by))

    def pick(self, options: Sequence[str]) -> str:
        return self._random.choice(options)

    def who(self) -> str:
        return self.pick(
            (
                "volleyball player",
                "sprinter",
                "basketball player",
                "rugby forward",
                "long jumper",
                "handball player",
                "football midfielder",
                "gymnast",
                "weightlifter",
                "tennis player",
            )
        )


Family = Callable[[Draw, bool], Item]


def fmt(value: Fraction | float, digits: int) -> str:
    text = f"{abs(float(value)):.{digits}f}"
    return ("−" if float(value) < 0 and float(text) != 0 else "") + text


def signed(value: Fraction | float, digits: int) -> str:
    text = fmt(value, digits)
    return text if text.startswith("−") else "+" + text


def number(
    label: str, value: Fraction | float, unit: str, tolerance: float | None = None
) -> Number:
    exact = float(value)
    return Number(
        label, exact, unit, max(0.01 * abs(exact), 1e-9) if tolerance is None else tolerance
    )


def make(family: str, domain: int, build: Family, key: str) -> tuple[Case, Case]:
    """One counterfactual pair from replayed draws.

    Draws whose displayed rounding makes a printed sum look false are redrawn. Tests bound how
    often that happens, so a wrong formula cannot hide behind the redraw.
    """
    for attempt in range(8):
        cases = _pair(family, domain, build, key, attempt)
        try:
            for case in cases:
                verify(case)
        except FalseEquationError:
            continue
        return cases
    raise ValueError(f"{family}/{key}: no draw satisfies its own arithmetic")


def _pair(family: str, domain: int, build: Family, key: str, attempt: int) -> tuple[Case, Case]:
    pair = f"{family}/{key}"

    def case(counterfactual: bool) -> Case:
        variant = "counterfactual" if counterfactual else "base"
        # Opaque ids: nothing in an id reveals the variant or the expected answer.
        digest = hashlib.sha256(f"{pair}/{variant}".encode()).hexdigest()[:12]
        return Case(
            digest, domain, family, pair, variant, build(Draw(f"{pair}#{attempt}"), counterfactual)
        )

    return case(False), case(True)


# --- Mechanical checks -----------------------------------------------------------------------

_UNITS = (
    r"(?:N/s|kg·m/s²|kg·m/s|N·s|N/kg|N/m|W/kg|m²/s²|m/s²|m/s|N/V|kN|kg|cm|mm|ms|Hz|N|W|J|V|m|s|%)"
)
_NUMBER = re.compile(r"(?<![\w.])[+-]?\d+(?:\.\d+)?")
_OPS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def normalize(text: str) -> str:
    for old, new in (("−", "-"), ("–", "-"), ("×", "*"), ("·s", "·s"), ("²", "^2"), ("≈", "=")):
        text = text.replace(old, new)
    return text


def _evaluate(expression: str) -> float | None:
    """Evaluate a purely arithmetic segment, or None when it is not one."""
    text = re.sub(rf"(?<=[\d)\s]){_UNITS}(?![\w²·/])", " ", expression)
    text = normalize(text).replace("^", "**").replace("√", "sqrt").strip(" .,;:")
    if not re.fullmatch(r"(?:sqrt|[\d.+\-*/()\s])+", text) or not re.search(r"\d", text):
        return None

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            return -visit(node.operand) if isinstance(node.op, ast.USub) else visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            return sqrt(visit(node.args[0]))
        raise ValueError("not arithmetic")

    try:
        return visit(ast.parse(text, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def check_equations(solution: str) -> int:
    """Recompute every adjacent pair of arithmetic segments. Returns how many were checked."""
    checked = 0
    for line in solution.splitlines():
        for clause in re.split(r"[;,:] |\. |\.$| and | so | which | to ", line):
            parts = re.split(r"[=≈]", clause)
            values = [_evaluate(part) for part in parts]
            for left, right, raw in zip(values, values[1:], parts[1:], strict=False):
                if left is None or right is None:
                    continue
                shown = re.findall(r"\d+(?:\.(\d+))?", raw)
                digits = min((len(item) for item in shown), default=0)
                if abs(left - right) > max(0.51 * 10**-digits, 0.006 * abs(right)):
                    raise FalseEquationError(
                        f"false equation in worked solution: {clause.strip()!r}"
                    )
                checked += 1
    return checked


_SCALE = {
    "m": {"m": 1.0, "cm": 0.01, "mm": 0.001},
    "s": {"s": 1.0, "ms": 0.001},
    "N": {"N": 1.0, "kN": 1000.0},
    "m/s": {"m/s": 1.0, "cm/s": 0.01, "km/h": 1 / 3.6},
}


def number_present(text: str, wanted: Number) -> bool:
    """A lenient screen: the value appears somewhere, in any supported equivalent unit."""
    scales = _SCALE.get(wanted.unit, {wanted.unit: 1.0}).values()
    found = [float(item) for item in _NUMBER.findall(normalize(text).replace(",", ""))]
    # Signs are often carried in words, so the reviewer adjudicates sign.
    return any(
        abs(abs(value) * scale - abs(wanted.value)) <= wanted.tolerance
        for value in found
        for scale in scales
    )


def verify(case: Case) -> int:
    """Fail closed unless a worked solution is arithmetically true and reaches its reference."""
    item = case.item
    for wanted in item.numbers:
        if not number_present(item.solution, wanted):
            raise ValueError(f"{case.pair}: solution lacks {wanted.label}={wanted.value}")
    lowered = item.prompt.lower()
    if any(word in lowered for word in ("counterfactual", "reference answer", "rubric", case.id)):
        raise ValueError(f"{case.pair}: reference material in the prompt")
    return check_equations(item.solution)


def shingles(text: str, size: int = 8) -> frozenset[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return frozenset(" ".join(words[i : i + size]) for i in range(len(words) - size + 1))
