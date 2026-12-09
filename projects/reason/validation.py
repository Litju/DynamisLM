"""Validate Reason contract structure before consulting independent scientific authority."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from graphlib import CycleError, TopologicalSorter
from typing import Protocol

from dynamislm.claims.models import MeasurementClaimLevel, RelationshipClaimLevel
from dynamislm.longitudinal.statistics.registry import RES69_DIMENSIONLESS_UNIT
from dynamislm.measurement.cmj.registry import (
    KILOGRAM,
    METER,
    METERS_PER_SECOND,
    METERS_PER_SECOND_SQUARED,
    NEWTON,
    NEWTON_SECOND,
    SECOND,
)
from dynamislm.measurement.identity import RegistryReference, UnitReference
from dynamislm.measurement.observation import ScientificMeasurementObservation
from dynamislm.measurement.result import ResultStatus, ScalarValue
from dynamislm.refusal.models import RefusalClass, RefusalStatus
from dynamislm.serialization import canonical_hash
from projects.reason.contracts import (
    ClaimRequest,
    ClaimResponse,
    Expression,
    Input,
    Operator,
    Quantity,
    ReasonTask,
    ReferenceSet,
    Relation,
    Step,
    StepKind,
    StepResult,
    ValidationReceipt,
    WorkedSolution,
)

type Dimension = tuple[int, int, int]  # mass, length, time
type Symbol = ScientificMeasurementObservation | Quantity | UnitReference

# Coherent units for the initial CMJ and longitudinal contract. Conversions need a
# registered operation and its own authority check.
_DIMENSIONS: Mapping[UnitReference, Dimension] = {
    RES69_DIMENSIONLESS_UNIT: (0, 0, 0),
    KILOGRAM: (1, 0, 0),
    METER: (0, 1, 0),
    SECOND: (0, 0, 1),
    METERS_PER_SECOND: (0, 1, -1),
    METERS_PER_SECOND_SQUARED: (0, 1, -2),
    NEWTON: (1, 1, -2),
    NEWTON_SECOND: (1, 1, -1),
}


class ReasonAuthority(Protocol):
    """Trusted verifier supplied by the caller, outside the candidate solution.

    Check domain assumptions, numerical results and cited method/evidence scope in
    every step. Independently authorize each claim, including the text and any refusal.
    """

    @property
    def identity(self) -> RegistryReference: ...

    def check_step(self, task: ReasonTask, step: Step, dependencies: tuple[Step, ...]) -> bool: ...

    def equivalent(
        self,
        task: ReasonTask,
        step: Step,
        dependencies: tuple[Step, ...],
        expected: Relation,
    ) -> bool: ...

    def check_claim(
        self,
        task: ReasonTask,
        request: ClaimRequest,
        response: ClaimResponse,
        support: tuple[Input | Step, ...],
    ) -> bool: ...


class _Identified(Protocol):
    @property
    def id(self) -> str: ...


def _index[T: _Identified](items: tuple[T, ...], label: str) -> dict[str, T]:
    indexed = {item.id: item for item in items}
    if len(items) != len(indexed):
        raise ValueError(f"duplicate {label} ID")
    return indexed


def _bound(ids: tuple[str, ...], available: Collection[str], label: str) -> None:
    unknown = sorted(set(ids).difference(available))
    if unknown:
        raise ValueError(f"unknown {label}: {unknown}")


def _unit_dimension(unit: UnitReference | None) -> Dimension:
    if unit is None or unit not in _DIMENSIONS:
        raise ValueError("no dimension in the Reason V1 unit scope")
    return _DIMENSIONS[unit]


def _expression_dimension(
    term: Expression | str,
    symbols: Mapping[str, Symbol],
    *,
    numerical: bool,
    used: set[str],
) -> Dimension:
    if isinstance(term, str):
        if term not in symbols:
            raise ValueError(f"unbound expression reference: {term}")
        used.add(term)
        value = symbols[term]
        if isinstance(value, UnitReference):
            if numerical:
                raise ValueError(f"symbol has no numeric value: {term}")
            return _unit_dimension(value)
        if isinstance(value, ScientificMeasurementObservation):
            result = value.result
            if numerical and (
                result.status is not ResultStatus.VALID
                or not isinstance(result.value, ScalarValue)
                or type(result.value.value) not in (float, int)
            ):
                raise ValueError(f"observation has no valid numeric value: {term}")
            return _unit_dimension(result.unit)
        return _unit_dimension(value.unit)

    dimensions = tuple(
        _expression_dimension(operand, symbols, numerical=numerical, used=used)
        for operand in term.operands
    )
    mass, length, time = dimensions[0]
    match term.operator:
        case Operator.NEGATE:
            return mass, length, time
        case Operator.SQUARE:
            return 2 * mass, 2 * length, 2 * time
        case Operator.ADD | Operator.SUBTRACT:
            if dimensions[0] != dimensions[1]:
                raise ValueError("dimensions differ in addition or subtraction")
            return dimensions[0]
        case Operator.MULTIPLY:
            other_mass, other_length, other_time = dimensions[1]
            return mass + other_mass, length + other_length, time + other_time
        case Operator.DIVIDE:
            other_mass, other_length, other_time = dimensions[1]
            return mass - other_mass, length - other_length, time - other_time


def _check_relation(relation: Relation, symbols: Mapping[str, Symbol], used: set[str]) -> None:
    left = _expression_dimension(relation.left, symbols, numerical=False, used=used)
    right = _expression_dimension(relation.right, symbols, numerical=False, used=used)
    if left != right:
        raise ValueError("dimensions differ across symbolic relation")


def _step_symbols(
    step: Step, inputs: Mapping[str, Input], dependencies: tuple[Step, ...]
) -> dict[str, Symbol]:
    symbols = {name: inputs[name].value for name in step.input_ids}
    for dependency in dependencies:
        if isinstance(dependency.result, Quantity):
            symbols[dependency.id] = dependency.result
    return symbols


def _check_claim_shape(
    request: ClaimRequest,
    response: ClaimResponse,
    observation_ids: Collection[object],
    evidence_references: Collection[RegistryReference],
) -> None:
    level = response.supported_level
    if level is not None:
        ladder = (
            tuple(MeasurementClaimLevel)
            if isinstance(request.level, MeasurementClaimLevel)
            else tuple(RelationshipClaimLevel)
        )
        if type(level) is not type(request.level) or ladder.index(level) > ladder.index(
            request.level
        ):
            raise ValueError(f"unsupported claim elevation or axis substitution: {request.id}")

    refusal = response.refusal
    if level is request.level:
        if refusal is not None:
            raise ValueError(f"fully supported claim also has a refusal: {request.id}")
        return
    status = RefusalStatus.REFUSED if level is None else RefusalStatus.PARTIALLY_REFUSED
    if (
        refusal is None
        or refusal.blocked_claim != request.id
        or refusal.status is not status
        or not isinstance(refusal.refusal_class, RefusalClass)
        or not refusal.reason_codes
    ):
        raise ValueError(f"missing or inconsistent claim-specific refusal: {request.id}")
    if any(item not in observation_ids for item in refusal.observation_ids) or any(
        item not in evidence_references for item in refusal.evidence_references
    ):
        raise ValueError(f"unbound refusal reference: {request.id}")


def validate_solution(
    task: ReasonTask,
    solution: WorkedSolution,
    references: ReferenceSet,
    authority: ReasonAuthority,
    *,
    endpoint_policy: Callable[[str, Step, StepResult], bool] | None = None,
) -> ValidationReceipt:
    """Issue a receipt only after every step, endpoint and requested claim is checked."""
    task_hash = canonical_hash(task)
    if solution.task_hash != task_hash or references.task_hash != task_hash:
        raise ValueError("solution or independent references do not bind the exact task")

    inputs = _index(task.inputs, "input")
    assumptions = _index(task.assumptions, "assumption")
    evidence = _index(task.evidence, "evidence")
    claims = _index(task.claims, "requested claim")
    steps = _index(solution.steps, "step")
    endpoints = _index(solution.endpoints, "endpoint answer")
    gold = _index(references.endpoints, "independent endpoint")
    responses = _index(solution.claims, "claim response")
    if set(task.endpoint_ids) != endpoints.keys() or endpoints.keys() != gold.keys():
        raise ValueError("endpoint answers and independent references must cover exactly the task")
    if responses.keys() != claims.keys():
        raise ValueError("claim responses must preserve every requested claim exactly once")
    if inputs.keys() & steps.keys():
        raise ValueError("step ID shadows a visible input")

    observation_ids = [
        item.value.observation_id
        for item in task.inputs
        if isinstance(item.value, ScientificMeasurementObservation)
    ]
    if len(observation_ids) != len(set(observation_ids)):
        raise ValueError("duplicate observation binding")
    evidence_references = {item.source.reference for item in task.evidence}
    task_symbols = {name: item.value for name, item in inputs.items()}
    for assumption in assumptions.values():
        _bound(assumption.evidence_ids, evidence, "assumption evidence reference")
    for request in claims.values():
        _bound(request.input_ids, inputs, "claim input reference")
    for response in responses.values():
        _bound(response.support_ids, inputs.keys() | steps.keys(), "claim support reference")
        _check_claim_shape(claims[response.id], response, observation_ids, evidence_references)
    for answer in endpoints.values():
        _bound((answer.step_id,), steps, "endpoint step reference")

    for step in solution.steps:
        _bound(step.dependencies, steps, "step dependency")
        _bound(step.input_ids, inputs, "step input reference")
        _bound(step.assumption_ids, assumptions, "step assumption reference")
        _bound(step.evidence_ids, evidence, "step evidence reference")
        if step.operation is not None and step.operation not in task.operations:
            raise ValueError(f"unbound registered operation: {step.id}")
    try:
        order = tuple(
            TopologicalSorter({s.id: s.dependencies for s in solution.steps}).static_order()
        )
    except CycleError as exc:
        raise ValueError("cyclic step dependency") from exc

    ancestry = {name: {name} for name in inputs}
    for step_id in order:
        step = steps[step_id]
        dependencies = tuple(steps[item] for item in step.dependencies)
        symbols = _step_symbols(step, inputs, dependencies)
        used = set(step.input_ids) | set(step.dependencies)
        if isinstance(step.result, Relation):
            used = set(step.dependencies)
            _check_relation(step.result, symbols, used)
        if step.kind is StepKind.EQUIVALENCE and not any(
            isinstance(item.result, Relation) for item in dependencies
        ):
            raise ValueError(f"equivalence requires a prior relation: {step.id}")
        if isinstance(step.result, Quantity):
            target = _unit_dimension(step.result.unit)
            if step.expression is not None:
                # Unused bindings or prior results cannot supply numerical evidence.
                used = set()
                dimension = _expression_dimension(
                    step.expression, symbols, numerical=True, used=used
                )
                if target != dimension:
                    raise ValueError(f"computed result has inconsistent dimension: {step.id}")
        if authority.check_step(task, step, dependencies) is not True:
            raise ValueError(f"independent step verification failed: {step.id}")
        ancestry[step_id] = set().union(*(ancestry[name] for name in used))

    for endpoint_id, answer in endpoints.items():
        step = steps[answer.step_id]
        expected = gold[endpoint_id].expected
        if isinstance(expected, Relation):
            _check_relation(expected, task_symbols, set())
        if endpoint_policy is not None:
            if endpoint_policy(endpoint_id, step, expected) is not True:
                raise ValueError(f"independent endpoint validation failed: {endpoint_id}")
            continue
        if step.result == expected:
            continue
        if not (
            isinstance(step.result, Relation)
            and isinstance(expected, Relation)
            and authority.equivalent(
                task, step, tuple(steps[item] for item in step.dependencies), expected
            )
            is True
        ):
            raise ValueError(f"independent endpoint validation failed: {endpoint_id}")

    bound_support: dict[str, Input | Step] = {**inputs, **steps}
    for request in task.claims:
        response = responses[request.id]
        required = set(request.input_ids)
        if response.supported_level is not None and required:
            sources = tuple(ancestry[item] for item in response.support_ids)
            if any(not (source & required) for source in sources) or (
                response.supported_level is request.level and not required <= set().union(*sources)
            ):
                raise ValueError(f"claim support does not bind requested inputs: {request.id}")
        if (
            authority.check_claim(
                task, request, response, tuple(bound_support[item] for item in response.support_ids)
            )
            is not True
        ):
            raise ValueError(f"independent claim verification failed: {request.id}")

    return ValidationReceipt(
        task_hash,
        canonical_hash(solution),
        canonical_hash(references),
        authority.identity,
        order,
    )
