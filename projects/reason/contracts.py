"""Versioned Reason task, worked-solution, reference and receipt records."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from dynamislm.claims.models import (
    ClaimTarget,
    MeasurementClaimLevel,
    RelationshipClaimLevel,
    _require_hash,
)
from dynamislm.measurement.identity import (
    RegistryReference,
    UnitReference,
    _require_instance,
    _require_optional_instance,
    _require_text,
    _require_tuple_items,
)
from dynamislm.measurement.observation import ScientificMeasurementObservation
from dynamislm.provenance.models import EvidenceReference
from dynamislm.refusal.models import RefusalResult
from dynamislm.serialization import register_serializable_type

REASON_V1 = "dynamislm-reason/1.0.0"
type ClaimLevel = MeasurementClaimLevel | RelationshipClaimLevel


def _version(schema: str) -> None:
    if schema != REASON_V1:
        raise ValueError("unknown Reason contract version")


def _references(values: tuple[str, ...], label: str) -> None:
    _require_tuple_items(values, str, label)
    for value in values:
        _require_text(value, label)
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {label}")


class Operator(StrEnum):
    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"
    NEGATE = "negate"
    SQUARE = "square"


class Comparison(StrEnum):
    EQUAL = "equal"
    LESS_THAN = "less-than"
    LESS_OR_EQUAL = "less-or-equal"
    GREATER_THAN = "greater-than"
    GREATER_OR_EQUAL = "greater-or-equal"


class StepKind(StrEnum):
    DERIVATION = "derivation"
    EQUIVALENCE = "equivalence"
    COMPUTATION = "computation"
    INTERPRETATION = "interpretation"


@register_serializable_type
@dataclass(frozen=True, slots=True)
class Expression:
    """Finite expression tree. String leaves reference bound quantities or symbols."""

    operator: Operator
    operands: tuple[Expression | str, ...]

    def __post_init__(self) -> None:
        _require_instance(self.operator, Operator, "operator")
        if not isinstance(self.operands, tuple) or any(
            not isinstance(operand, Expression | str) for operand in self.operands
        ):
            raise ValueError("operands must be an immutable tuple of expressions or references")
        arity = 1 if self.operator in (Operator.NEGATE, Operator.SQUARE) else 2
        if len(self.operands) != arity:
            raise ValueError("wrong expression operator arity")
        for operand in self.operands:
            if isinstance(operand, str):
                _require_text(operand, "operand reference")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class Relation:
    comparison: Comparison
    left: Expression | str
    right: Expression | str

    def __post_init__(self) -> None:
        _require_instance(self.comparison, Comparison, "comparison")
        for side in (self.left, self.right):
            if not isinstance(side, Expression | str):
                raise ValueError("relation sides must be expressions or references")
            if isinstance(side, str):
                _require_text(side, "relation reference")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class Quantity:
    magnitude: int | float
    unit: UnitReference

    def __post_init__(self) -> None:
        if type(self.magnitude) not in (int, float) or (
            isinstance(self.magnitude, float) and not isfinite(self.magnitude)
        ):
            raise ValueError("quantity magnitude must be finite and numeric")
        _require_instance(self.unit, UnitReference, "unit")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class Finding:
    statement: str

    def __post_init__(self) -> None:
        _require_text(self.statement, "finding")


type StepResult = Quantity | Relation | Finding


@register_serializable_type
@dataclass(frozen=True, slots=True)
class Input:
    """Bind a visible ID without changing observation origin. A bare unit declares a symbol."""

    id: str
    value: ScientificMeasurementObservation | Quantity | UnitReference

    def __post_init__(self) -> None:
        _require_text(self.id, "input ID")
        if not isinstance(self.value, ScientificMeasurementObservation | Quantity | UnitReference):
            raise ValueError("input must bind an observation, quantity or symbolic unit")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class Evidence:
    id: str
    source: EvidenceReference

    def __post_init__(self) -> None:
        _require_text(self.id, "evidence ID")
        _require_instance(self.source, EvidenceReference, "evidence source")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class Assumption:
    """Case-owned premise. Evidence IDs are empty for explicitly stipulated premises."""

    id: str
    statement: str
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_text(self.id, "assumption ID")
        _require_text(self.statement, "assumption")
        _references(self.evidence_ids, "assumption evidence ID")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class ClaimRequest:
    id: str
    level: ClaimLevel
    target: ClaimTarget
    input_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text(self.id, "claim ID")
        if not isinstance(self.level, MeasurementClaimLevel | RelationshipClaimLevel):
            raise ValueError("unknown scientific claim level")
        _require_instance(self.target, ClaimTarget, "claim target")
        _references(self.input_ids, "claim input ID")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class ReasonTask:
    """Visible case. Independent reference answers are supplied separately."""

    id: str
    question: str
    inputs: tuple[Input, ...]
    endpoint_ids: tuple[str, ...]
    claims: tuple[ClaimRequest, ...] = ()
    assumptions: tuple[Assumption, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    operations: tuple[RegistryReference, ...] = ()
    schema: str = REASON_V1

    def __post_init__(self) -> None:
        _version(self.schema)
        _require_text(self.id, "task ID")
        _require_text(self.question, "question")
        _references(self.endpoint_ids, "endpoint ID")
        _require_tuple_items(self.inputs, Input, "inputs")
        _require_tuple_items(self.claims, ClaimRequest, "claims")
        _require_tuple_items(self.assumptions, Assumption, "assumptions")
        _require_tuple_items(self.evidence, Evidence, "evidence")
        _require_tuple_items(self.operations, RegistryReference, "operations")
        if any(item.identifier.object_type != "registered-operation" for item in self.operations):
            raise ValueError("operation allowlist requires registered-operation identities")
        _references(tuple(item.stable_id for item in self.operations), "registered operation ID")
        if not (self.endpoint_ids or self.claims):
            raise ValueError("task must request an endpoint or a claim")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class Step:
    id: str
    kind: StepKind
    result: StepResult
    input_ids: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    assumption_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    expression: Expression | str | None = None
    operation: RegistryReference | None = None

    def __post_init__(self) -> None:
        _require_text(self.id, "step ID")
        _require_instance(self.kind, StepKind, "step kind")
        _references(self.input_ids, "step input ID")
        _references(self.dependencies, "step dependency")
        _references(self.assumption_ids, "step assumption ID")
        _references(self.evidence_ids, "step evidence ID")
        _require_optional_instance(self.operation, RegistryReference, "operation")
        if self.expression is not None and not isinstance(self.expression, Expression | str):
            raise ValueError("expression must be an expression tree or reference")
        match self.kind:
            case StepKind.DERIVATION | StepKind.EQUIVALENCE:
                _require_instance(self.result, Relation, "symbolic result")
            case StepKind.COMPUTATION:
                _require_instance(self.result, Quantity, "computed result")
                if self.expression is None and self.operation is None:
                    raise ValueError("computation requires an expression or registered operation")
            case StepKind.INTERPRETATION:
                _require_instance(self.result, Finding, "interpretation result")
        if self.kind is not StepKind.COMPUTATION and (
            self.expression is not None or self.operation is not None
        ):
            raise ValueError("computation fields require a computation step")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class EndpointAnswer:
    id: str
    step_id: str

    def __post_init__(self) -> None:
        _require_text(self.id, "endpoint ID")
        _require_text(self.step_id, "endpoint step ID")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class ClaimResponse:
    id: str
    supported_level: ClaimLevel | None = None
    statement: str | None = None
    support_ids: tuple[str, ...] = ()
    refusal: RefusalResult | None = None

    def __post_init__(self) -> None:
        _require_text(self.id, "claim ID")
        _references(self.support_ids, "claim support ID")
        _require_optional_instance(self.refusal, RefusalResult, "refusal")
        if self.supported_level is None:
            if self.statement is not None or self.support_ids:
                raise ValueError("claim support requires a supported level")
        else:
            if not isinstance(self.supported_level, MeasurementClaimLevel | RelationshipClaimLevel):
                raise ValueError("unknown supported claim level")
            _require_text(self.statement, "supported claim statement")
            if not self.support_ids:
                raise ValueError("supported claim requires bound support")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class WorkedSolution:
    task_hash: str
    steps: tuple[Step, ...]
    endpoints: tuple[EndpointAnswer, ...]
    claims: tuple[ClaimResponse, ...] = ()
    schema: str = REASON_V1

    def __post_init__(self) -> None:
        _version(self.schema)
        _require_hash(self.task_hash, "solution task hash")
        _require_tuple_items(self.steps, Step, "steps")
        _require_tuple_items(self.endpoints, EndpointAnswer, "endpoint answers")
        _require_tuple_items(self.claims, ClaimResponse, "claim responses")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class EndpointReference:
    """Independent, task-specific expected result with versioned source provenance."""

    id: str
    expected: StepResult
    source: EvidenceReference

    def __post_init__(self) -> None:
        _require_text(self.id, "reference endpoint ID")
        if not isinstance(self.expected, Quantity | Relation | Finding):
            raise ValueError("unknown independent reference result")
        _require_instance(self.source, EvidenceReference, "reference source")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class ReferenceSet:
    task_hash: str
    endpoints: tuple[EndpointReference, ...]
    schema: str = REASON_V1

    def __post_init__(self) -> None:
        _version(self.schema)
        _require_hash(self.task_hash, "reference task hash")
        _require_tuple_items(self.endpoints, EndpointReference, "reference endpoints")


@register_serializable_type
@dataclass(frozen=True, slots=True)
class ValidationReceipt:
    """Binds successful validation to its exact inputs and authority version."""

    task_hash: str
    solution_hash: str
    reference_hash: str
    authority: RegistryReference
    verified_steps: tuple[str, ...]
    schema: str = REASON_V1

    def __post_init__(self) -> None:
        _version(self.schema)
        _require_hash(self.task_hash, "receipt task hash")
        _require_hash(self.solution_hash, "receipt solution hash")
        _require_hash(self.reference_hash, "receipt reference hash")
        _require_instance(self.authority, RegistryReference, "verification authority")
        _references(self.verified_steps, "verified step")
