"""Shared givens and helpers for pilot curriculum families."""

from __future__ import annotations

from fractions import Fraction

from dynamislm.longitudinal.statistics.registry import RES69_DIMENSIONLESS_UNIT
from dynamislm.measurement.cmj.registry import METER, METERS_PER_SECOND_SQUARED
from projects.reason.contracts import (
    Assumption,
    ClaimResponse,
    Expression,
    Input,
    Operator,
    Quantity,
    ReasonTask,
    Step,
)
from projects.reason.environments import (
    CALCULATION,
    Environment,
    _calculation,
    _find,
    _reference,
    _solution,
)
from projects.reason.scientific_policy import op

GRAVITY = Fraction("9.81")
G_INPUT = Input("gravity", Quantity(float(GRAVITY), METERS_PER_SECOND_SQUARED))
TWO = Input("two", Quantity(2, RES69_DIMENSIONLESS_UNIT))
UP = "Vertical quantities are signed with up positive."

__all__ = [
    "CALCULATION",
    "GRAVITY",
    "G_INPUT",
    "METER",
    "TWO",
    "UP",
    "Assumption",
    "ClaimResponse",
    "Environment",
    "Expression",
    "Input",
    "Operator",
    "Quantity",
    "ReasonTask",
    "Step",
    "_calculation",
    "_find",
    "_reference",
    "_solution",
    "height",
    "op",
    "q",
]


def q(value: Fraction | int, unit: object) -> Quantity:
    """Exact decimal quantity; values must be terminating decimals for exact float transport."""
    fraction = Fraction(value)
    denominator = fraction.denominator
    while denominator % 2 == 0:
        denominator //= 2
    while denominator % 5 == 0:
        denominator //= 5
    if denominator != 1:
        raise ValueError("pilot givens must be terminating decimals")
    return Quantity(float(fraction) if fraction.denominator != 1 else int(fraction), unit)  # type: ignore[arg-type]


def height(velocity: str | Expression) -> Expression:
    """Ballistic rise above take-off, v^2 / (2 g)."""
    return op(
        Operator.DIVIDE, op(Operator.SQUARE, velocity), op(Operator.MULTIPLY, "two", "gravity")
    )
