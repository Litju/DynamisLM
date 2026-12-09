"""Bounded exact Laurent arithmetic for C02 equations and computed operands."""

from __future__ import annotations

from collections.abc import Mapping, Set
from fractions import Fraction

from projects.reason.contracts import Expression, Operator

type Monomial = tuple[tuple[str, int], ...]
type Polynomial = dict[Monomial, Fraction]

MAX_TERMS = 64
MAX_DEGREE = 16
MAX_DEPTH = 16
MAX_NODES = 128
MAX_BITS = 512


def _bounded(number: Fraction) -> Fraction:
    if max(number.numerator.bit_length(), number.denominator.bit_length()) > MAX_BITS:
        raise ValueError("exact arithmetic budget exceeded")
    return number


def _multiply_terms(left: Monomial, right: Monomial) -> Monomial:
    powers = dict(left)
    for symbol, power in right:
        powers[symbol] = powers.get(symbol, 0) + power
    if sum(abs(power) for power in powers.values()) > MAX_DEGREE:
        raise ValueError("symbolic degree budget exceeded")
    return tuple(sorted((symbol, power) for symbol, power in powers.items() if power))


def _add(result: Polynomial, term: Monomial, amount: Fraction) -> None:
    value = _bounded(result.get(term, Fraction()) + amount)
    if value:
        result[term] = value
    else:
        result.pop(term, None)
    if len(result) > MAX_TERMS:
        raise ValueError("symbolic term budget exceeded")


def _combine(left: Polynomial, right: Polynomial, op: Operator) -> Polynomial:
    result = left.copy() if op in (Operator.ADD, Operator.SUBTRACT) else {}
    if op in (Operator.ADD, Operator.SUBTRACT):
        for term, coefficient in right.items():
            _add(result, term, coefficient if op is Operator.ADD else -coefficient)
    else:
        for left_term, a in left.items():
            for right_term, b in right.items():
                _add(result, _multiply_terms(left_term, right_term), _bounded(a * b))
    return result


def check_expression_size(term: Expression | str) -> None:
    stack = [(term, 0)]
    count = 0
    while stack:
        node, depth = stack.pop()
        count += 1
        if count > MAX_NODES or depth > MAX_DEPTH:
            raise ValueError("expression size budget exceeded")
        if isinstance(node, Expression):
            stack.extend((operand, depth + 1) for operand in node.operands)


def polynomial(
    term: Expression | str,
    symbols: Mapping[str, Polynomial],
    nonzero: Set[str],
) -> Polynomial:
    check_expression_size(term)

    def visit(node: Expression | str) -> Polynomial:
        if isinstance(node, str):
            if node not in symbols:
                raise ValueError("unbound algebra operand")
            return symbols[node]
        left = visit(node.operands[0])
        match node.operator:
            case Operator.NEGATE:
                return {key: -coefficient for key, coefficient in left.items()}
            case Operator.SQUARE:
                return _combine(left, left, Operator.MULTIPLY)
            case Operator.DIVIDE:
                denominator = visit(node.operands[1])
                if len(denominator) != 1:
                    raise ValueError("divisor must be a provably nonzero monomial")
                ((powers, value),) = denominator.items()
                if any(symbol not in nonzero for symbol, _ in powers):
                    raise ValueError("divisor can vanish in the declared domain")
                inverse = tuple((symbol, -power) for symbol, power in powers)
                return _combine(left, {inverse: _bounded(1 / value)}, Operator.MULTIPLY)
            case _:
                return _combine(left, visit(node.operands[1]), node.operator)

    return visit(term)


def evaluate(expression: Polynomial, values: Mapping[str, Fraction]) -> Fraction:
    result = Fraction()
    for powers, coefficient in expression.items():
        for symbol, power in powers:
            if symbol not in values:
                raise ValueError("symbol has no numerical binding")
            coefficient = _bounded(coefficient * _bounded(values[symbol] ** power))
        result = _bounded(result + coefficient)
    return result


def equation(
    left: Polynomial, right: Polynomial, nonzero: Set[str]
) -> tuple[tuple[Monomial, Fraction], ...]:
    residual = _combine(left, right, Operator.SUBTRACT)
    if not residual:
        return ()
    # Only factors known nonzero on the entire declared domain may be removed.
    shift = tuple(
        (name, -min(dict(term).get(name, 0) for term in residual)) for name in sorted(nonzero)
    )
    items = sorted(
        (_multiply_terms(term, shift), coefficient) for term, coefficient in residual.items()
    )
    scale = items[0][1]
    return tuple((term, _bounded(coefficient / scale)) for term, coefficient in items)
