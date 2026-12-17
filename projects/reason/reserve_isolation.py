"""RES-947 custodian-side reserve isolation check for the C12 pilot curriculum.

The custodian of the RES-946 qualification reserve runs this tool in-process. It reuses the
RES-946 custody convention (``supervision.main``): a private seed file outside Git from which
``qualification_cases(seed)`` is generated in memory. Nothing is written to disk. Exactly one
canonical JSON object is printed to stdout. It holds only fixed check names, booleans, fixed
failure codes, public identifiers, and a keyed commitment to the reserve tasks.

Every check is fixed in code before any real use. ``CHECKS`` lists them; the RES-947 design
record documents each one. A check value is ``true`` (passed), ``false`` (violated) or
``null`` (not evaluated, for example after a custody failure or an internal error). The
result is PASS only when every check is ``true``. Exception text never reaches stdout or
stderr: it could quote reserve names or values.

Reserve commitment
------------------
The reserve's numeric content has low entropy: each sampled quantity takes one of a few
dozen values. An unkeyed digest of the reserve tasks, or of anything derived from them or
from the 64-bit seed, could be inverted by enumerating candidate reserves. So the commitment
is ``HMAC-SHA256(key, canonical JSON of the sorted canonical task hashes)``. The key is 256
random bits held by the custodian in a second private file. Without the key the HMAC is a
pseudorandom value: it reveals nothing about the seed or the tasks. With the key, the
custodian (or a separately approved auditor) can show later that the same reserve was
checked. No digest of the seed itself is emitted.

This evidence never certifies independent custody: ``independent_custody`` is always false.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import io
import json
import os
import re
import stat
import subprocess
import sys
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from math import isqrt
from pathlib import Path
from typing import Any

SCHEMA = "reason-c12-reserve-isolation/1.0.0"
REPOSITORY = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve()

# Named reserve near-neighbours (design record, "Reserve-adjacent exclusions").
NN1_FAMILY = "impulse-three-phase-takeoff"
NN2_FAMILY = "ballistics-apex-from-launch"
NN3_FAMILY = "impulse-four-segment-threshold"

CHECKS = (
    "custody_valid",
    "clean_checkout",
    "pilot_verified",
    "reserve_verified",
    "joint_isolation",
    "shape_c04_disjoint",
    "shape_canonical_disjoint",
    "subtree_disjoint",
    "canonical_step_disjoint",
    "reserved_names_disjoint",
    "numerical_givens_disjoint",
    "numerical_answers_disjoint",
    "nn1_three_phase_full_shape_disjoint",
    "nn1_three_phase_subtree_disjoint",
    "nn1_three_phase_from_rest_without_intermediate_velocity",
    "nn2_apex_full_shape_disjoint",
    "nn2_apex_subtree_disjoint",
    "nn2_apex_without_momentum_or_velocity_update",
    "nn3_threshold_full_shape_disjoint",
    "nn3_threshold_subtree_disjoint",
    "nn3_least_impulse_unexposed",
)
FAILURE_CODES = frozenset(
    {
        "usage",
        "custody-seed-inside-repository",
        "custody-seed-not-regular-file",
        "custody-seed-not-private",
        "custody-seed-invalid",
        "custody-key-inside-repository",
        "custody-key-not-regular-file",
        "custody-key-not-private",
        "custody-key-invalid",
        "identifier-error",
        "generation-error",
        "check-error",
    }
)
_MAX_CUSTODY_BYTES = 128


class FixedCodeError(Exception):
    """A fixed failure code; never carries free text."""

    def __init__(self, code: str) -> None:
        if code not in FAILURE_CODES:
            code = "generation-error"
        super().__init__(code)
        self.code = code


# --- Custody ----------------------------------------------------------------------------------


def _read_private(path: Path, label: str) -> str:
    """Read a regular, non-symlink, private file outside Git (RES-946 seed convention)."""
    from projects.reason.supervision import _outside_repository

    try:
        info = os.lstat(path)
    except OSError:
        raise FixedCodeError(f"custody-{label}-not-regular-file") from None
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise FixedCodeError(f"custody-{label}-not-regular-file")
    try:
        _outside_repository(path, REPOSITORY)
    except ValueError:
        raise FixedCodeError(f"custody-{label}-inside-repository") from None
    except (OSError, subprocess.SubprocessError):
        raise FixedCodeError("identifier-error") from None
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        raise FixedCodeError(f"custody-{label}-not-regular-file") from None
    with os.fdopen(descriptor, "rb") as stream:
        opened = os.fstat(stream.fileno())
        # Re-check the opened file itself, so a swap after lstat cannot pass.
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (
            info.st_dev,
            info.st_ino,
        ):
            raise FixedCodeError(f"custody-{label}-not-regular-file")
        if opened.st_mode & 0o077:
            raise FixedCodeError(f"custody-{label}-not-private")
        data = stream.read(_MAX_CUSTODY_BYTES + 1)
    if len(data) > _MAX_CUSTODY_BYTES:
        raise FixedCodeError(f"custody-{label}-invalid")
    try:
        return data.decode("ascii").strip()
    except UnicodeDecodeError:
        raise FixedCodeError(f"custody-{label}-invalid") from None


def read_seed(path: Path) -> int:
    text = _read_private(path, "seed")
    if re.fullmatch(r"[0-9]{1,20}", text) is None or int(text) >= 2**64:
        raise FixedCodeError("custody-seed-invalid")
    return int(text)


def read_key(path: Path) -> bytes:
    text = _read_private(path, "key")
    if re.fullmatch(r"[0-9a-f]{64}", text) is None:
        raise FixedCodeError("custody-key-invalid")
    return bytes.fromhex(text)


# --- Reserve generation (monkeypatched by mutant tests) ----------------------------------------


def generate_reserve(seed: int) -> tuple[Any, ...]:
    from projects.reason.supervision_structures import qualification_cases

    return qualification_cases(seed)


# --- Canonical derivation structure ----------------------------------------------------------


def _units(case: Any) -> dict[str, str]:
    from projects.reason.contracts import Quantity

    return {
        item.id: item.value.unit.identifier.stable_id
        if isinstance(item.value, Quantity)
        else type(item.value).__name__
        for item in case.task.inputs
    }


def _key(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def canonical_steps(case: Any, solution: Any) -> dict[str, list[object]]:
    """Per step: ``[result type, inlined term]``.

    Every reference to an earlier step is replaced by that step's own inlined term, so the
    split of a computation into steps does not matter. Inputs become their units, so names do
    not matter. Subtraction is addition of a negation; sums and products are flattened and
    their operands sorted, so operand order and grouping do not matter. Steps without an
    expression (findings) become an opaque node over their sorted inlined sources; finding
    text is excluded. Relation results append their canonical sides.
    """
    from projects.reason.contracts import Expression, Relation

    units = _units(case)
    by_id = {step.id: step for step in solution.steps}
    memo: dict[str, list[object]] = {}

    def term(value: object) -> list[object]:
        if isinstance(value, str):
            if value in by_id:
                return step_term(value)
            if value in units:
                return ["in", units[value]]
            return ["symbol"]
        if not isinstance(value, Expression):
            raise TypeError("unexpected expression node")
        operator = value.operator.value
        operands = [term(item) for item in value.operands]
        if operator == "subtract":
            operator, operands = "add", [operands[0], ["negate", operands[1]]]
        if operator in ("add", "multiply"):
            flat: list[list[object]] = []
            for item in operands:
                flat.extend(item[1:] if item[0] == operator else [item])  # type: ignore[arg-type]
            return [operator, *sorted(flat, key=_key)]
        return [operator, *operands]

    def step_term(step_id: str) -> list[object]:
        if step_id in memo:
            return memo[step_id]
        step = by_id[step_id]
        if step.expression is not None:
            out = term(step.expression)
        else:
            sources = sorted(
                (term(item) for item in (*step.input_ids, *step.dependencies)), key=_key
            )
            out = ["opaque", *sources]
        if isinstance(step.result, Relation):
            out = [
                "relation",
                step.result.comparison.value,
                out,
                term(step.result.left),
                term(step.result.right),
            ]
        memo[step_id] = out
        return out

    return {step.id: [type(step.result).__name__, step_term(step.id)] for step in solution.steps}


def canonical_shape(case: Any, solution: Any) -> str:
    """Whole-derivation shape: the sorted canonical endpoint steps; endpoint IDs excluded."""
    steps = canonical_steps(case, solution)
    return _key(sorted((steps[item.step_id] for item in solution.endpoints), key=_key))


def _operators(term: object) -> int:
    if not isinstance(term, list) or not term:
        return 0
    head = term[0]
    own = int(head in ("add", "multiply", "divide", "negate", "square"))
    if head == "add" or head == "multiply":
        own = len(term) - 2  # an n-ary flattened node stands for n - 1 binary operators
    return own + sum(_operators(item) for item in term[1:])


def _contains(term: object, pattern: object) -> bool:
    """``pattern`` occurs in ``term``; a flattened sum or product may hold it as a sub-multiset."""
    if not isinstance(term, list) or not isinstance(pattern, list):
        return False
    if term == pattern:
        return True
    if (
        term
        and pattern
        and term[0] == pattern[0]
        and term[0] in ("add", "multiply")
        and not Counter(_key(item) for item in pattern[1:])
        - Counter(_key(item) for item in term[1:])
    ):
        return True
    return any(_contains(item, pattern) for item in term[1:])


def _walk(term: object) -> Iterator[list[object]]:
    if isinstance(term, list):
        yield term
        for item in term[1:]:
            yield from _walk(item)


# --- Rendered text and numeric exposure -------------------------------------------------------

# A numeric literal is not glued to a letter, digit, underscore or point on either side, so
# digests and identifiers such as ``sha256:...b7a7...`` or ``c12`` are not numbers.
_NUMBER = re.compile(r"(?<![0-9A-Za-z_.])-?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?(?![0-9A-Za-z_])")


def _numbers(value: object) -> Iterator[str]:
    """Every numeric literal in a rendered JSON value or text, as its literal spelling."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int | float):
        yield repr(value)
    elif isinstance(value, str):
        yield from _NUMBER.findall(value)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _numbers(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _numbers(key)
            yield from _numbers(item)


def _parsed(text: str) -> object:
    try:
        return json.loads(text)
    except ValueError:
        return text


def rendered_texts(case: Any) -> Iterator[object]:
    """Every solver-visible or target rendering of a pilot case, plus its reference sidecar."""
    from dynamislm.serialization import canonical_data
    from projects.reason.inference_protocol import InferenceArm, build_prompt
    from projects.reason.representation import representation_texts
    from projects.reason.supervision import _json, _prompt

    yield _parsed(_json(_prompt(case.task)).decode())
    yield _parsed(build_prompt(case.task, InferenceArm.DIRECT))
    for arm in (InferenceArm.AUTONOMOUS, InferenceArm.ORACLE):
        yield _parsed(build_prompt(case.task, arm))
    for solution in case.worked_solutions:
        for answer, worked in representation_texts(solution).values():
            yield _parsed(answer)
            yield _parsed(worked)
    yield _parsed(_json(canonical_data(case.reference)).decode())


def exposes(rendered: Iterable[object], forbidden: Iterable[Fraction]) -> bool:
    """Any rendered literal equals a forbidden magnitude, signed or not, exactly, as its float
    spelling, or rounded to the literal's own precision when it has two or more decimals."""
    targets = [abs(value) for value in forbidden]
    floats = {abs(Fraction(repr(float(value)))) for value in targets}
    for value in rendered:
        for literal in _numbers(value):
            try:
                number = abs(Fraction(literal))
            except (ValueError, ZeroDivisionError):
                continue
            if number in floats or number in targets:
                return True
            mantissa = literal.lstrip("-").split("e")[0].split("E")[0]
            decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
            if decimals >= 2 and any(
                abs(number - target) <= Fraction(1, 2 * 10**decimals) for target in targets
            ):
                return True
    return False


# --- Checks -----------------------------------------------------------------------------------


class Context:
    """Generated material shared by the checks, built once."""

    def __init__(self, reserve: tuple[Any, ...], seed: int) -> None:
        from projects.reason.pilot_curriculum import family_cases, pilot_cases, pilot_families
        from projects.reason.supervision_structures import development_cases, training_cases

        self.seed = seed
        self.reserve = tuple(reserve)
        self.pilot = pilot_cases()
        self.pilot_train = pilot_cases("train")
        self.pilot_development = pilot_cases("development")
        self.c04_train = training_cases()
        self.c04_development = development_cases()
        self.families = {spec.name: spec for spec in pilot_families()}
        self.family_cases = {name: family_cases(spec) for name, spec in self.families.items()}


def _pairs(cases: Iterable[Any]) -> Iterator[tuple[Any, Any]]:
    for case in cases:
        for solution in case.worked_solutions:
            yield case, solution


def check_pilot_verified(ctx: Context) -> bool:
    from projects.reason.pilot_curriculum import verify_pilot_case

    for case, solution in _pairs(ctx.pilot):
        verify_pilot_case(case, solution)
    return bool(ctx.pilot)


def check_reserve_verified(ctx: Context) -> bool:
    from projects.reason.supervision_structures import VERSION, verify_case

    if not ctx.reserve:
        return False
    for case in ctx.reserve:
        if case.scenario.version != VERSION or case.scenario.seed != ctx.seed:
            return False
        if not case.worked_solutions:
            return False
        for solution in case.worked_solutions:
            try:
                verify_case(case, solution)
            except (ValueError, ArithmeticError):
                return False
    return True


def check_joint_isolation(ctx: Context) -> bool:
    """``audit_isolation`` over C04 and pilot train, C04 and pilot development, and the reserve,
    mirroring ``audit_pilot``'s joint public partitions with the reserve added."""
    from projects.reason.supervision import Partition, audit_isolation

    try:
        audit_isolation(
            (
                Partition("train", (*ctx.c04_train, *ctx.pilot_train)),
                Partition("development", (*ctx.c04_development, *ctx.pilot_development)),
                Partition("qualification", ctx.reserve),
            )
        )
    except ValueError:
        return False
    return True


def _c04_shapes(cases: Iterable[Any]) -> set[str]:
    from projects.reason.supervision import _shape

    return {_shape(solution) for _, solution in _pairs(cases)}


def _full_shape_disjoint(cases: Iterable[Any], reserve: Iterable[Any]) -> bool:
    cases, reserve = tuple(cases), tuple(reserve)
    if _c04_shapes(cases) & _c04_shapes(reserve):
        return False
    return not {canonical_shape(c, s) for c, s in _pairs(cases)} & {
        canonical_shape(c, s) for c, s in _pairs(reserve)
    }


def check_shape_c04_disjoint(ctx: Context) -> bool:
    """C04 ``_shape`` of every C04 and pilot solution differs from every reserve solution's."""
    return not _c04_shapes((*ctx.c04_train, *ctx.c04_development, *ctx.pilot)) & _c04_shapes(
        ctx.reserve
    )


def check_shape_canonical_disjoint(ctx: Context) -> bool:
    """Canonical whole-derivation shape of every pilot solution differs from the reserve's."""
    return not {canonical_shape(c, s) for c, s in _pairs(ctx.pilot)} & {
        canonical_shape(c, s) for c, s in _pairs(ctx.reserve)
    }


def _subtree_shapes_disjoint(cases: Iterable[Any], reserve: Iterable[Any]) -> bool:
    """No pilot step subtree (``subtree_shapes``: units for input names, positional step
    names) equals any reserve step subtree. Any shared subtree is a failure."""
    from projects.reason.pilot_curriculum import subtree_shapes

    shared: set[str] = set()
    for case, solution in _pairs(reserve):
        shared |= subtree_shapes(case, solution)
    return not any(subtree_shapes(c, s) & shared for c, s in _pairs(cases))


def _canonical_steps_disjoint(cases: Iterable[Any], reserve: Iterable[Any]) -> bool:
    """No canonical inlined pilot step equals a reserve step, and no reserve step whose
    canonical term has two or more operators occurs inside any pilot step's canonical term."""
    steps = [item for c, s in _pairs(reserve) for item in canonical_steps(c, s).values()]
    keys = {_key(item) for item in steps}
    composites = [item[1] for item in steps if _operators(item[1]) >= 2]
    for case, solution in _pairs(cases):
        for item in canonical_steps(case, solution).values():
            if _key(item) in keys or any(_contains(item[1], p) for p in composites):
                return False
    return True


def check_subtree_disjoint(ctx: Context) -> bool:
    return _subtree_shapes_disjoint(ctx.pilot, ctx.reserve)


def check_canonical_step_disjoint(ctx: Context) -> bool:
    return _canonical_steps_disjoint(ctx.pilot, ctx.reserve)


def check_reserved_names_disjoint(ctx: Context) -> bool:
    """No pilot family, archetype, cluster, intervention or normalized question template equals
    any reserve family, archetype, cluster or template, across kinds; and the reserve's family
    and archetype names are all in the pilot's ``RESERVED_NAMES`` deny list."""
    from projects.reason.pilot_curriculum import RESERVED_NAMES
    from projects.reason.supervision import _template

    def names(cases: Iterable[Any]) -> set[str]:
        out: set[str] = set()
        for case in cases:
            scenario = case.scenario
            out |= {scenario.family, scenario.archetype, scenario.cluster}
            out.add(_template(case.task.question))
            if scenario.intervention is not None:
                out.add(scenario.intervention)
        return out

    reserve = names(ctx.reserve)
    declared = {case.scenario.family for case in ctx.reserve} | {
        case.scenario.archetype for case in ctx.reserve
    }
    pilot = names(ctx.pilot) | {
        name for spec in ctx.families.values() for name in (spec.name, spec.archetype)
    }
    return declared <= RESERVED_NAMES and not pilot & reserve


def _givens(case: Any) -> tuple[object, ...]:
    from projects.reason.contracts import Quantity

    return tuple(
        sorted(
            (item.value.unit.identifier.stable_id, Fraction(str(item.value.magnitude)))
            for item in case.task.inputs
            if isinstance(item.value, Quantity)
        )
    )


def _answers(case: Any) -> tuple[object, ...]:
    from projects.reason.contracts import Quantity

    return tuple(
        sorted(
            (item.expected.unit.identifier.stable_id, Fraction(str(item.expected.magnitude)))
            for item in case.reference.endpoints
            if isinstance(item.expected, Quantity)
        )
    )


def check_numerical_givens_disjoint(ctx: Context) -> bool:
    """No pilot case's full quantitative givens (unit, exact value) multiset equals, contains or
    is contained in any reserve case's."""
    reserve = [Counter(_givens(case)) for case in ctx.reserve]
    for case in ctx.pilot:
        pilot = Counter(_givens(case))
        for other in reserve:
            if not pilot or not other or not (pilot - other) or not (other - pilot):
                return False
    return True


def check_numerical_answers_disjoint(ctx: Context) -> bool:
    """No pilot case's full quantitative answer tuple equals a reserve case's (audit_pilot rule)."""
    reserve = {_answers(case) for case in ctx.reserve if _answers(case)}
    return not any(_answers(case) in reserve for case in ctx.pilot if _answers(case))


def _family(ctx: Context, name: str) -> tuple[Any, ...]:
    cases = ctx.family_cases.get(name, ())
    if not cases:
        raise LookupError("named near-neighbour family is missing")
    return cases


def _unit(reference: Any) -> str:
    return str(reference.identifier.stable_id)


def _family_terms(cases: Iterable[Any]) -> Iterator[list[object]]:
    for case, solution in _pairs(cases):
        for item in canonical_steps(case, solution).values():
            yield from _walk(item[1])


def check_nn1_from_rest(ctx: Context) -> bool:
    """Three-phase impulse: the velocity is a single sum of impulses over mass, from rest.

    * No task states a velocity-unit given (no signed initial velocity exists).
    * No canonical sum has a quotient (a velocity increment) or a velocity input as an operand,
      so no step adds an increment to an intermediate velocity.
    * No velocity-unit step result is negative.
    * The negative intermediate velocities, the nonzero proper prefix sums of the signed
      impulse givens (in stated order) over mass, appear in no rendered prompt, target or
      reference, signed or unsigned, exactly, as floats or rounded.
    """
    from dynamislm.measurement.cmj.registry import KILOGRAM, METERS_PER_SECOND, NEWTON_SECOND
    from projects.reason.contracts import Quantity

    velocity, impulse, mass = (
        _unit(METERS_PER_SECOND),
        _unit(NEWTON_SECOND),
        _unit(KILOGRAM),
    )
    cases = _family(ctx, NN1_FAMILY)
    for case in cases:
        units = _units(case)
        if velocity in units.values():
            return False
        for _, solution in _pairs((case,)):
            for step in solution.steps:
                result = step.result
                if (
                    isinstance(result, Quantity)
                    and _unit(result.unit) == velocity
                    and Fraction(str(result.magnitude)) < 0
                ):
                    return False
        signed = [
            Fraction(str(item.value.magnitude))
            for item in case.task.inputs
            if isinstance(item.value, Quantity) and _unit(item.value.unit) == impulse
        ]
        masses = [
            Fraction(str(item.value.magnitude))
            for item in case.task.inputs
            if isinstance(item.value, Quantity) and _unit(item.value.unit) == mass
        ]
        if len(signed) < 2 or len(masses) != 1 or masses[0] <= 0:
            return False
        prefixes = [sum(signed[:end], Fraction(0)) for end in range(1, len(signed))]
        forbidden = [value / masses[0] for value in prefixes if value]
        if not any(value < 0 for value in forbidden):
            return False  # the reviewed structure must pass through a negative velocity
        if exposes(rendered_texts(case), forbidden):
            return False
    return not adds_velocity_increment(_family_terms(cases), velocity)


def adds_velocity_increment(terms: Iterable[list[object]], velocity: str) -> bool:
    """Some canonical sum has a quotient (a velocity increment such as ``J / m``), its
    negation, or a velocity input as an operand: the form ``v + J / m`` of a signed nonzero
    initial momentum, however the steps are split or named."""
    for node in terms:
        if node[0] != "add":
            continue
        for item in node[1:]:
            inner = item[1] if isinstance(item, list) and item[0] == "negate" else item
            if isinstance(inner, list) and (inner[0] == "divide" or inner == ["in", velocity]):
                return True
    return False


def check_nn2_apex(ctx: Context) -> bool:
    """Apex from launch velocity: kinematics only, no velocity update.

    * No input or step result of the family has an impulse, mass or force unit, so no
      momentum is ever formed.
    * No canonical sum has a velocity input, a quotient, or their negation as an operand
      (``adds_velocity_increment``): the family never forms ``v0 + a·t`` or ``v0 + J / m``,
      only ``t = v0 / g`` and the rise.
    """
    from dynamislm.measurement.cmj.registry import (
        KILOGRAM,
        METERS_PER_SECOND,
        NEWTON,
        NEWTON_SECOND,
    )
    from projects.reason.contracts import Quantity

    momentum = {_unit(NEWTON_SECOND), _unit(KILOGRAM), _unit(NEWTON)}
    velocity = _unit(METERS_PER_SECOND)
    cases = _family(ctx, NN2_FAMILY)
    for case, solution in _pairs(cases):
        if set(_units(case).values()) & momentum:
            return False
        for step in solution.steps:
            if isinstance(step.result, Quantity) and _unit(step.result.unit) in momentum:
                return False
    return not adds_velocity_increment(_family_terms(cases), velocity)


def least_required_impulse(threshold: Fraction, mass: Fraction, gravity: Fraction) -> int:
    """Independent of the generator: least positive integer N with N^2 >= 2 g h m^2."""
    target = 2 * gravity * threshold * mass**2
    if target <= 0:
        raise ValueError("non-positive least-impulse target")
    root = isqrt(target.numerator // target.denominator)
    while root * root < target:
        root += 1
    while root > 1 and (root - 1) ** 2 >= target:
        root -= 1
    return root


def check_nn3_least_impulse(ctx: Context) -> bool:
    """Threshold family: the internally computed least required impulse is never exposed.

    For every case, the least integer net impulse reaching the threshold is recomputed from
    the case's own givens and must equal the generator's internal value. Neither it, the
    corresponding least take-off velocity (least / mass), nor the gap to the stated net impulse
    (least - sum of segments) appears in any rendered prompt, target or reference, signed or
    unsigned, exactly, as floats or rounded.
    """
    from projects.reason.contracts import Quantity
    from projects.reason.pilot_families.d1_impulse import _least_impulse

    for case in _family(ctx, NN3_FAMILY):
        values = {
            item.id: Fraction(str(item.value.magnitude))
            for item in case.task.inputs
            if isinstance(item.value, Quantity)
        }
        segments = [
            Fraction(str(item.value.magnitude))
            for item in case.task.inputs
            if isinstance(item.value, Quantity)
            and item.id not in {"mass", "threshold", "gravity", "two"}
        ]
        mass, threshold, gravity = values["mass"], values["threshold"], values["gravity"]
        least = least_required_impulse(threshold, mass, gravity)
        if mass.denominator != 1 or least != _least_impulse(threshold, int(mass)):
            return False
        net = sum(segments, Fraction(0))
        if not 0 < net < least:
            return False
        if exposes(rendered_texts(case), (Fraction(least), least / mass, least - net)):
            return False
    return True


def _nn(name: str, kind: str) -> Callable[[Context], bool]:
    def run(ctx: Context) -> bool:
        cases = _family(ctx, name)
        if kind == "full":
            return _full_shape_disjoint(cases, ctx.reserve)
        return _subtree_shapes_disjoint(cases, ctx.reserve) and _canonical_steps_disjoint(
            cases, ctx.reserve
        )

    return run


CHECK_FUNCTIONS: dict[str, Callable[[Context], bool]] = {
    "pilot_verified": check_pilot_verified,
    "reserve_verified": check_reserve_verified,
    "joint_isolation": check_joint_isolation,
    "shape_c04_disjoint": check_shape_c04_disjoint,
    "shape_canonical_disjoint": check_shape_canonical_disjoint,
    "subtree_disjoint": check_subtree_disjoint,
    "canonical_step_disjoint": check_canonical_step_disjoint,
    "reserved_names_disjoint": check_reserved_names_disjoint,
    "numerical_givens_disjoint": check_numerical_givens_disjoint,
    "numerical_answers_disjoint": check_numerical_answers_disjoint,
    "nn1_three_phase_full_shape_disjoint": _nn(NN1_FAMILY, "full"),
    "nn1_three_phase_subtree_disjoint": _nn(NN1_FAMILY, "subtree"),
    "nn1_three_phase_from_rest_without_intermediate_velocity": check_nn1_from_rest,
    "nn2_apex_full_shape_disjoint": _nn(NN2_FAMILY, "full"),
    "nn2_apex_subtree_disjoint": _nn(NN2_FAMILY, "subtree"),
    "nn2_apex_without_momentum_or_velocity_update": check_nn2_apex,
    "nn3_threshold_full_shape_disjoint": _nn(NN3_FAMILY, "full"),
    "nn3_threshold_subtree_disjoint": _nn(NN3_FAMILY, "subtree"),
    "nn3_least_impulse_unexposed": check_nn3_least_impulse,
}


# --- Identifiers and evidence -----------------------------------------------------------------


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPOSITORY, check=True, capture_output=True, text=True
    ).stdout


def identifiers() -> dict[str, str]:
    from projects.reason.pilot_curriculum import PILOT_VERSION, pilot_registry
    from projects.reason.supervision import VERSION

    commit = _git("rev-parse", "HEAD").strip()
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise FixedCodeError("identifier-error")
    return {
        "repository_commit": commit,
        "pilot_curriculum_version": PILOT_VERSION,
        "pilot_registry_digest": pilot_registry().digest,
        "pilot_development_registry_digest": pilot_registry("development").digest,
        "c04_corpus_version": VERSION,
        "tool_source_sha256": "sha256:" + hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    }


def clean_checkout() -> bool:
    """Tracked files equal the recorded commit, so the commit identifies the code that ran."""
    return _git("status", "--porcelain", "--untracked-files=no") == ""


def commitment(reserve: Iterable[Any], key: bytes) -> str:
    from dynamislm.serialization import canonical_hash

    hashes = sorted(canonical_hash(case.task) for case in reserve)
    message = json.dumps(hashes, separators=(",", ":")).encode()
    return "hmac-sha256:" + hmac.new(key, message, hashlib.sha256).hexdigest()


def evaluate(seed_file: Path, key_file: Path) -> dict[str, object]:
    checks: dict[str, bool | None] = dict.fromkeys(CHECKS)
    evidence: dict[str, object] = {
        "schema": SCHEMA,
        "result": "FAIL",
        "failure_code": None,
        "checks": checks,
        "independent_custody": False,
        "identifiers": None,
        "reserve_commitment": None,
    }
    try:
        evidence["identifiers"] = identifiers()
        checks["clean_checkout"] = clean_checkout()
    except FixedCodeError as failure:
        evidence["failure_code"] = failure.code
        return evidence
    except Exception:
        evidence["failure_code"] = "identifier-error"
        return evidence
    try:
        seed = read_seed(seed_file)
        key = read_key(key_file)
    except FixedCodeError as failure:
        checks["custody_valid"] = False
        evidence["failure_code"] = failure.code
        return evidence
    except Exception:
        checks["custody_valid"] = False
        evidence["failure_code"] = "generation-error"
        return evidence
    checks["custody_valid"] = True
    try:
        reserve = tuple(generate_reserve(seed))
        ctx = Context(reserve, seed)
        evidence["reserve_commitment"] = commitment(reserve, key)
    except Exception:
        evidence["failure_code"] = "generation-error"
        return evidence
    for name, function in CHECK_FUNCTIONS.items():
        try:
            outcome = function(ctx)
        except Exception:
            evidence["failure_code"] = "check-error"
            continue
        if type(outcome) is not bool:
            evidence["failure_code"] = "check-error"
            continue
        checks[name] = outcome
    if evidence["failure_code"] is None and all(value is True for value in checks.values()):
        evidence["result"] = "PASS"
    return evidence


def canonical(evidence: dict[str, object]) -> str:
    return json.dumps(evidence, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:
        raise FixedCodeError("usage")

    def exit(self, status: int = 0, message: str | None = None) -> Any:
        raise FixedCodeError("usage")


def parser() -> argparse.ArgumentParser:
    out = _Parser(prog="reserve-isolation", add_help=False, description=__doc__)
    out.add_argument("--qualification-seed-file", type=Path, required=True)
    out.add_argument("--commitment-key-file", type=Path, required=True)
    return out


def main(argv: list[str] | None = None) -> int:
    """Print exactly one canonical JSON object; exit 0 only on PASS."""
    sink = io.StringIO()
    try:
        with (
            contextlib.redirect_stdout(sink),
            contextlib.redirect_stderr(sink),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            try:
                args = parser().parse_args(sys.argv[1:] if argv is None else argv)
            except FixedCodeError as failure:
                evidence: dict[str, object] = {
                    "schema": SCHEMA,
                    "result": "FAIL",
                    "failure_code": failure.code,
                    "checks": dict.fromkeys(CHECKS),
                    "independent_custody": False,
                    "identifiers": None,
                    "reserve_commitment": None,
                }
            else:
                evidence = evaluate(args.qualification_seed_file, args.commitment_key_file)
    except BaseException:
        evidence = {
            "schema": SCHEMA,
            "result": "FAIL",
            "failure_code": "generation-error",
            "checks": dict.fromkeys(CHECKS),
            "independent_custody": False,
            "identifiers": None,
            "reserve_commitment": None,
        }
    # Captured library output is discarded: it could quote reserve material.
    sys.stdout.write(canonical(evidence) + "\n")
    sys.stdout.flush()
    return 0 if evidence["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
