# ruff: noqa: RUF001 - mathematical signs in visible answers
"""Opt-in, reference-free verification of visible native answers. No generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

from dynamislm.longitudinal.statistics.registry import RES69_DIMENSIONLESS_UNIT
from dynamislm.measurement.cmj.registry import (
    KILOGRAM,
    METERS_PER_SECOND,
    NEWTON,
    NEWTON_SECOND,
)
from projects.reason.algebra import Polynomial, evaluate, polynomial
from projects.reason.contracts import Expression, Input, Operator, Quantity, ReasonTask
from projects.reason.conversation.elaborate import plain
from projects.reason.experiment_ledger import publish, read_bytes
from projects.reason.inference_tools import ToolRequest, execute_tool

VERSION = "reason-native-response/1.0.0"
_DECIMAL = r"(?:0|[1-9][0-9]{0,7})(?:\.[0-9]{1,6})?"
_SIGNED = rf"[-+−]?{_DECIMAL}"
_OPERATIONS = {
    "+": Operator.ADD,
    "-": Operator.SUBTRACT,
    "×": Operator.MULTIPLY,
    "*": Operator.MULTIPLY,
    "/": Operator.DIVIDE,
}


def _value(literal: str) -> Fraction:
    return Fraction(literal.replace("−", "-"))


def _calculate(a: Fraction, op: str, b: Fraction) -> Fraction:
    tree = Expression(_OPERATIONS[op], ("left", "right"))
    symbols: dict[str, Polynomial] = {k: {((k, 1),): Fraction(1)} for k in ("left", "right")}
    return evaluate(
        polynomial(tree, symbols, frozenset({"right"} if b else ())), {"left": a, "right": b}
    )


def _rounded(value: Fraction, shown: str) -> bool:
    precision = len(shown.partition(".")[2])
    return (value * _value(shown) > 0 or value == _value(shown) == 0) and abs(
        value - _value(shown)
    ) <= Fraction(1, 2 * 10**precision)


# Standalone substitutions only. An assignment such as "drift at t = 10 = ..." is not one.
_TWO = rf"({_SIGNED}) ([-+×*/]) ({_SIGNED})"
_SCALAR = re.compile(rf"({_SIGNED})(?: (?:N|kg|m|cm|m/s|W|s))?\.?")
_INTERVAL = re.compile(
    rf"\[(?P<reading>{_DECIMAL}) × \(1 - (?P<error>{_DECIMAL})\), "
    r"(?P=reading) × \(1 \+ (?P=error)\)\] "
    rf"= \[({_SIGNED}), ({_SIGNED})\](?: N)?"
)
_PRODUCT = re.compile(rf"({_SIGNED}) × ({_SIGNED}) × ({_SIGNED})")
_SQUARED = re.compile(rf"([a-z](?:_0)?² = )(?:(?:({_DECIMAL}) - ))?2 × ({_DECIMAL}) × ({_DECIMAL})")


def arithmetic(text: str) -> list[dict[str, Any]]:
    """Local arithmetic evidence only. No inference of physical roles from nearby numbers."""
    readings: list[dict[str, Any]] = []
    previous: tuple[str, Fraction, int] | None = None
    offset = 0
    for raw in text.splitlines(keepends=True):
        start = offset
        offset += len(raw)
        if len(raw) > 1024:
            previous = None
            continue
        # Preserve stars as operators unless they are paired Markdown emphasis.
        visible = re.sub(r"(?<!\w)\*\*(\S(?:[^*\n]*?\S)?)\*\*(?!\w)", r"\1", raw)
        line = plain(visible.replace("*", "×")).strip()
        if not line:
            continue
        line = re.sub(r"\s*=\s*", " = ", line)
        line = re.sub(r"(?<=\d)\s*([+×*/−-])\s*(?=[+−-]?\d)", r" \1 ", line)
        line = line.replace("−", "-").replace("–", "-")

        def record(value: Fraction, shown: str, pos: int = start, end: int = offset) -> None:
            readings.append(
                dict(
                    start=pos,
                    quote=text[pos:end].rstrip(),
                    exact=str(value),
                    printed=shown,
                    consistent=_rounded(value, shown),
                )
            )

        if previous:
            lhs, product, pos = previous
            sub = re.fullmatch(re.escape(lhs) + rf"({_SIGNED})(?: = {_SIGNED})?", line)
            if sub and start - pos < 1024:
                record(product, sub[1], pos)
        previous = None
        square = _SQUARED.fullmatch(line)
        if square:
            lhs = square[1] + (square[2] + " - " if square[2] else "")
            previous = (lhs, _calculate(2 * _value(square[3]), "×", _value(square[4])), start)
        interval = _INTERVAL.search(line)
        if interval:
            for sign, shown in ((-1, interval[3]), (1, interval[4])):
                record(_calculate(_value(interval[1]), "×", 1 + sign * _value(interval[2])), shown)
                readings[-1].update(
                    reading=interval[1], ratio=interval[2], bound="lower" if sign < 0 else "upper"
                )
        parts = line.split(" = ")
        for left, right in pairwise(parts):
            scalar = _SCALAR.fullmatch(right)
            binary = re.fullmatch(_TWO, left)
            if binary and scalar:
                if binary[2] == "/" and not _value(binary[3]):
                    readings.append(
                        dict(
                            start=start,
                            quote=raw.rstrip(),
                            exact="undefined",
                            printed=scalar[1],
                            consistent=False,
                        )
                    )
                else:
                    record(_calculate(_value(binary[1]), binary[2], _value(binary[3])), scalar[1])
            triple = _PRODUCT.fullmatch(left)
            if triple:
                shown_product = re.fullmatch(_TWO, right)
                if scalar:
                    record(
                        _calculate(_value(triple[1]) * _value(triple[2]), "×", _value(triple[3])),
                        scalar[1],
                    )
                elif shown_product and shown_product[2] == "×":
                    # A chained equality that drops a factor is false even if later restored.
                    actual = _value(shown_product[1]) * _value(shown_product[3])
                    expected = _value(triple[1]) * _value(triple[2]) * _value(triple[3])
                    readings.append(
                        dict(
                            start=start,
                            quote=raw.rstrip(),
                            exact=str(expected),
                            printed=right,
                            consistent=actual == expected,
                        )
                    )
    return readings


# In longer prose bind just a displayed subexpression. No inference from an unlabelled final
# number, and no downstream edit without a closed account of all uses and conclusions.
_READINGS = re.compile(
    r"A (?:dynamometer|force sensor|force gauge) is "
    r"(?:specified to have an absolute error no greater than "
    rf"(?P<fixed>{_DECIMAL})% of each displayed reading|accurate to within "
    rf"(?P<approx>{_DECIMAL})% of the true torque-equivalent force, which here may be "
    r"taken as (?P=approx)% of each reading)\. A player (?:scores|records) "
    rf"(?P<first>{_DECIMAL}) N, "
    rf"then (?P<second>{_DECIMAL}) N(?: after a training block)?\. (?:Errors in the two tests "
    r"are unrelated\. What are the largest and smallest true changes that fit, "
    r"and is a gain demonstrated\?|Give the bounds on each true force\.)"
)


def _bind_bounds(question: str, checks: list[dict[str, Any]]) -> None:
    problem = _READINGS.fullmatch(question)
    if not problem:
        return
    ratio = _value(problem["fixed"] or problem["approx"]) / 100
    if not 0 < ratio < 1 or _value(problem["first"]) == _value(problem["second"]):
        return
    for check in checks:
        if "bound" not in check:
            continue
        raw = plain(check["quote"]).strip()
        trial = re.search(r"(?:^| )T_([12]) \\in " + _INTERVAL.pattern + r"\.?$", raw)
        if not trial or raw.count(r"\in") != 1 or raw.count("[") != 2:
            continue
        name = "first" if trial[1] == "1" else "second"
        reading = _value(problem[name])
        if not reading or reading != _value(check["reading"]) or ratio != _value(check["ratio"]):
            continue
        multiplier = 1 + ratio if check["bound"] == "upper" else 1 - ratio
        if any(Fraction(str(float(v))) != v for v in (reading, multiplier)):
            continue
        inputs = (
            Input(name, Quantity(float(reading), NEWTON)),
            Input("factor", Quantity(float(multiplier), RES69_DIMENSIONLESS_UNIT)),
        )
        task = ReasonTask(_sha(question), question, inputs, (name + "-" + check["bound"],))
        request = ToolRequest(
            dict(
                operation="calculate",
                input_ids=[name, "factor"],
                expression=dict(operator="multiply", operands=[name, "factor"]),
            )
        )
        receipt = execute_tool(task, request, arm="autonomous")
        if (
            isinstance(receipt.result, Quantity)
            and receipt.result.unit == NEWTON
            and receipt.result.magnitude == float(Fraction(check["exact"]))
        ):
            check.update(
                trial=name,
                subject="player",
                unit="N",
                tool=receipt.public_projection(),
                provenance=receipt.provenance_hash,
            )


_CONTEXT = r"(?P<subject>[A-Z][a-z]{1,25}), trial (?P<trial>[1-9][0-9]{0,3})"
_IMPULSE = re.compile(
    rf"{_CONTEXT}: mass (?P<mass>{_DECIMAL}) kg, "
    rf"net vertical impulse (?P<impulse>{_SIGNED}) N·s from rest\. "
    r"(?:Find|Calculate) the final vertical velocity \(upward positive\)\."
)
_BIAS = re.compile(
    rf"{_CONTEXT}: (?:the )?force sensor reads (?P<reading>{_SIGNED}) N "
    rf"with a known additive offset of (?P<offset>{_SIGNED}) N\. "
    r"(?:Find|Calculate) the corrected force\."
)
_RESULT = re.compile(
    rf"(?:For )?{_CONTEXT}, (?:the )?(?P<role>final vertical velocity|corrected force) "
    rf"(?:is|=) (?P<a>{_SIGNED}) (?P<ua>N·s|N|kg) (?P<op>[-−+×*/]) "
    rf"(?P<b>{_SIGNED}) (?P<ub>N|kg) = (?P<value>{_SIGNED}) (?P<unit>m/s|N)\.?"
    r"(?: The motion is (?P<direction>upward|downward)\.)?"
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def serialize(receipt: dict[str, Any]) -> bytes:
    return (
        json.dumps(receipt, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def verify(question: str, reply: str, *, complete: bool, repair: bool = False) -> dict[str, Any]:
    """Accept only the presented problem and visible reply. Flags cannot confer credit."""
    if (
        type(complete) is not bool
        or type(repair) is not bool
        or not isinstance(question, str)
        or not question.strip()
        or len(question) > 8192
        or not isinstance(reply, str)
        or len(reply) > 65536
    ):
        raise ValueError("invalid or oversized native evidence")
    result: dict[str, Any] = dict(
        version=VERSION,
        mode="repair" if repair else "verify",
        question_sha256=_sha(question),
        reply_sha256=_sha(reply),
        raw=reply,
        answer=reply,
        complete=complete,
        endpoint="unresolved",
        claim="unresolved",
        eligible=False,
        changed=False,
        arithmetic=arithmetic(reply),
    )

    def abstain(reason: str) -> dict[str, Any]:
        return result | {"reason": reason}

    if not complete or not reply.strip():
        return abstain("Incomplete delivery")
    _bind_bounds(question, result["arithmetic"])
    problem = _IMPULSE.fullmatch(question.strip())
    if problem:
        role, operator, unit = "final vertical velocity", "/", "m/s"
        bindings = (("impulse", "N·s", NEWTON_SECOND), ("mass", "kg", KILOGRAM))
        expected_unit = METERS_PER_SECOND
        if not _value(problem["mass"]):
            return abstain("Nonpositive mass")
    else:
        problem = _BIAS.fullmatch(question.strip())
        if not problem:
            if "time course was not recorded" in question:
                return abstain("Missing drift trajectory. No exact correction authorized")
            if any(not row["consistent"] for row in result["arithmetic"]):
                return abstain("Inconsistent substitution. Endpoint dependencies require review")
            return abstain("No supported, fully bound problem and premises")
        role, operator, unit = "corrected force", "-", "N"
        bindings = (("reading", "N", NEWTON), ("offset", "N", NEWTON))
        expected_unit = NEWTON
    answer = _RESULT.fullmatch(reply.strip())
    if not answer:
        return abstain("Need one explicit equation with subject, trial and no unchecked assertions")
    if (
        answer["role"] != role
        or answer["unit"] != unit
        or any(problem[key] != answer[key] for key in ("subject", "trial"))
    ):
        return abstain("Subject, trial, endpoint or unit mismatch")
    if answer["op"].replace("−", "-") != operator:
        return abstain("Unsupported method for this endpoint")
    inputs = []
    for slot, (name, symbol, ref) in zip(("a", "b"), bindings, strict=True):
        value = _value(problem[name])
        if answer["u" + slot] != symbol or _value(answer[slot]) != value:
            return abstain("Operand or unit differs from the problem")
        if Fraction(str(float(value))) != value:
            return abstain("Operand is not losslessly representable")
        inputs.append(Input(name, Quantity(float(value), ref)))
    task = ReasonTask(_sha(question), question, tuple(inputs), (role,))
    ids = [item.id for item in inputs]
    request = dict(
        operation="calculate",
        input_ids=ids,
        expression=dict(operator=_OPERATIONS[operator].value, operands=ids),
    )
    receipt = execute_tool(task, ToolRequest(request), arm="autonomous")
    if not isinstance(receipt.result, Quantity) or receipt.result.unit != expected_unit:
        return abstain("C06 rejected the expression or dimensions")
    exact = _calculate(_value(answer["a"]), operator, _value(answer["b"]))
    shown = answer["value"]
    result.update(
        subject=answer["subject"],
        trial=answer["trial"],
        role=role,
        operation=request,
        tool=receipt.public_projection(),
        provenance=receipt.provenance_hash,
        original=shown,
        exact=str(exact),
        unit=unit,
    )
    if _value(shown) * exact <= 0 and _value(shown) != exact:
        result["endpoint"] = "incorrect"
        return abstain("Sign or zero change requires review")
    if answer["direction"]:
        if (
            role != "final vertical velocity"
            or not exact
            or ((exact > 0) != (answer["direction"] == "upward"))
        ):
            result["claim"] = "incorrect"
            return abstain("Direction contradicted or inapplicable")
        result["claim"] = "verified"
    else:
        result["claim"] = "not requested"
    if _value(shown) == exact:
        result["endpoint"] = "verified"
        return abstain("Exact endpoint retained")
    if _rounded(exact, shown):
        return abstain("Within display rounding. Retained without exact certification")
    result["endpoint"] = "incorrect"
    corrected = f"{float(exact):.6f}".rstrip("0").rstrip(".")
    if not re.fullmatch(_SIGNED, corrected) or _value(corrected) != exact:
        return abstain("No exact supported decimal rendering")
    result.update(eligible=True, corrected=corrected, reason="Same grounded expression recomputed")
    if repair:
        start = len(reply) - len(reply.lstrip()) + answer.start("value")
        updated = reply[:start] + corrected + reply[start + len(shown) :]
        if verify(question, updated, complete=True)["endpoint"] != "verified":
            raise ValueError("corrected answer did not reverify")
        result.update(answer=updated, changed=True, endpoint="verified")
    return result


def replay(question: str, reply: str, *, complete: bool, repair: bool, raw: bytes) -> None:
    if serialize(verify(question, reply, complete=complete, repair=repair)) != raw:
        raise ValueError("native verification receipt differs")


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("question")
    parser.add_argument("reply")
    parser.add_argument("--repair", action="store_true")
    parser.add_argument(
        "--complete", action="store_true", help="attest native stop, not truncation"
    )
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--receipt", type=Path)
    target.add_argument("--replay", type=Path)


def respond(args: argparse.Namespace) -> None:
    row = verify(args.question, args.reply, complete=args.complete, repair=args.repair)
    if args.receipt:
        publish(args.receipt, serialize(row))
    if args.replay:
        replay(
            args.question,
            args.reply,
            complete=args.complete,
            repair=args.repair,
            raw=read_bytes(args.replay),
        )
    print(row["answer"])
    for check in row["arithmetic"]:
        if not check["consistent"]:
            print(
                f"Check the calculation at character {check['start']}. "
                f"Printed {check['printed']}, recomputed {check['exact']}."
            )
    print(f"Endpoint {row['endpoint']}. Claim {row['claim']}. {row['reason']}.")
    if row["changed"]:
        print(f"Replaced {row['original']} with {row['corrected']} {row['unit']}.")
