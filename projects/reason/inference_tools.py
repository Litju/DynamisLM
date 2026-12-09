"""Bounded scalar calculation and registered scientific dispatch for Reason."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from dynamislm.analysis import (
    AnalysisAuthorization,
    AnalysisClass,
    authorize_analysis,
    validate_analysis_authorization,
)
from dynamislm.analysis.models import AnalysisAuthorizationRequest
from dynamislm.longitudinal.statistics import (
    StatisticalResult,
    calculate_absolute_change,
    validate_statistical_result,
)
from dynamislm.longitudinal.statistics.registry import (
    RES69_ABSOLUTE_CHANGE_ESTIMATOR,
    RES69_ABSOLUTE_CHANGE_OPERATION,
)
from dynamislm.measurement.identity import RegistryReference, ScientificIdentifier
from dynamislm.measurement.observation import ScientificMeasurementObservation
from dynamislm.measurement.result import ScalarValue
from dynamislm.serialization import canonical_hash
from projects.reason.algebra import MAX_BITS, Polynomial, evaluate, polynomial
from projects.reason.contracts import Expression, Operator, Quantity, ReasonTask
from projects.reason.validation import _DIMENSIONS, _expression_dimension

_UNIT_BY_DIMENSION = {dimension: unit for unit, dimension in _DIMENSIONS.items()}
TOOL_AUTHORITY = RegistryReference(
    ScientificIdentifier("reason-c06", "registered-tool", "bounded-scientific-execution", "1.0.0"),
    "C06 bounded scientific execution",
    reference_ids=("reason-c02/1.0.0",),
)


@dataclass(frozen=True, slots=True)
class ToolRequest:
    """Keep the untrusted payload intact so malformed calls still count as calls."""

    payload: object


@dataclass(frozen=True, slots=True)
class ToolReceipt:
    task_hash: str
    request_hash: str
    operation: str
    input_ids: tuple[str, ...]
    result: Quantity | StatisticalResult | None
    authority: RegistryReference
    source_arm: str
    status: str = "executed"
    reason: str | None = None
    turn: int = 1
    operands: tuple[tuple[str, int | float, str], ...] = ()
    authorization_hash: str | None = None
    estimator: RegistryReference | None = None

    @property
    def result_hash(self) -> str | None:
        return None if self.result is None else canonical_hash(self.result)

    @property
    def provenance_hash(self) -> str:
        return canonical_hash(
            (
                self.task_hash,
                self.request_hash,
                self.operation,
                self.input_ids,
                self.result_hash,
                self.authority,
                self.source_arm,
                self.status,
                self.reason,
                self.turn,
                self.operands,
                self.authorization_hash,
                self.estimator,
            )
        )

    def public_projection(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "source_arm": self.source_arm,
            "turn": self.turn,
            "status": self.status,
            "operands": [
                {"id": key, "value": value, "unit": unit} for key, value, unit in self.operands
            ],
            "result": _public_result(self.result),
            **({"reason": self.reason} if self.reason is not None else {}),
        }


def _public_result(result: object | None) -> object:
    if isinstance(result, Quantity):
        return {"value": result.magnitude, "unit": result.unit.display_label}
    if isinstance(result, StatisticalResult):
        estimate = result.estimates[0]
        return {"value": estimate.value, "unit": estimate.unit.display_label}
    return None


def catalog(
    task: ReasonTask,
    authorization_request: AnalysisAuthorizationRequest | None = None,
) -> tuple[str, ...]:
    """List supported operations for the types of inputs supplied to this task."""
    tools: tuple[str, ...] = (
        ("calculate",) if any(isinstance(item.value, Quantity) for item in task.inputs) else ()
    )
    if (
        RES69_ABSOLUTE_CHANGE_OPERATION in task.operations
        and authorization_request is not None
        and authorization_request.analysis_class is AnalysisClass.SCALAR_ABSOLUTE_CHANGE
        and authorization_request.support is not None
        and len(authorization_request.observations) == 2
        and all(
            any(item.value == observation for item in task.inputs)
            for observation in authorization_request.observations
        )
    ):
        tools += (RES69_ABSOLUTE_CHANGE_OPERATION.stable_id,)
    return tools


def _expression(value: object, budget: list[int], depth: int = 0) -> Expression | str:
    budget[0] += 1
    if budget[0] > 128 or depth > 16:
        raise ValueError("expression size budget exceeded")
    if isinstance(value, str):
        return value
    if not isinstance(value, dict) or set(value) not in (
        {"operator", "operands"},
        {"__type__", "operator", "operands"},
    ):
        raise ValueError("malformed expression node")
    if "__type__" in value and value["__type__"] != "projects.reason.contracts.Expression":
        raise ValueError("unexpected expression type")
    try:
        operator = Operator(value["operator"])
    except (TypeError, ValueError) as exc:
        raise ValueError("unknown expression operator") from exc
    operands = value["operands"]
    if not isinstance(operands, list):
        raise ValueError("expression operands must be a list")
    return Expression(operator, tuple(_expression(item, budget, depth + 1) for item in operands))


def execute_tool(
    task: ReasonTask,
    request: ToolRequest,
    *,
    arm: str,
    prior: tuple[ToolReceipt, ...] = (),
    allow_execution: bool = True,
    authorization_request: AnalysisAuthorizationRequest | None = None,
) -> ToolReceipt:
    # shortcut: prior results are not rebound; nest expressions until output references are needed.
    payload = request.payload
    task_hash = canonical_hash(task)
    try:
        request_hash = canonical_hash(payload)
    except (TypeError, ValueError, RecursionError):
        # Invalid values have no canonical byte representation.
        request_hash = canonical_hash("invalid-tool-request")
        if allow_execution:
            return _rejected(
                task_hash, request_hash, arm, "noncanonical tool request", len(prior) + 1
            )
    if not allow_execution:
        return ToolReceipt(
            task_hash,
            request_hash,
            "",
            (),
            None,
            TOOL_AUTHORITY,
            arm,
            "budget-denied",
            turn=len(prior) + 1,
        )
    if arm not in ("autonomous", "oracle"):
        return _rejected(
            task_hash, request_hash, arm, "tool unavailable in this arm", len(prior) + 1
        )
    if any(
        item.task_hash != task_hash or item.authority != TOOL_AUTHORITY or item.source_arm != arm
        for item in prior
    ):
        return _rejected(
            task_hash, request_hash, arm, "untrusted prior tool receipt", len(prior) + 1
        )
    if len({item.id for item in task.inputs}) != len(task.inputs):
        return _rejected(task_hash, request_hash, arm, "ambiguous task input IDs", len(prior) + 1)
    if not isinstance(payload, dict) or payload.get("operation") not in catalog(
        task, authorization_request
    ):
        return _rejected(
            task_hash,
            request_hash,
            arm,
            "task is not admitted by the reviewed tool catalog",
            len(prior) + 1,
        )
    try:
        operation = payload.get("operation") if isinstance(payload, dict) else None
        if operation == RES69_ABSOLUTE_CHANGE_OPERATION.stable_id:
            authorization = _authorize_change(task, authorization_request)
            return _absolute_change(
                task,
                payload,
                arm,
                task_hash,
                request_hash,
                authorization_request,
                authorization,
                len(prior) + 1,
            )
        return _calculate(task, payload, arm, task_hash, request_hash, len(prior) + 1)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, KeyError) as exc:
        return _rejected(task_hash, request_hash, arm, str(exc), len(prior) + 1)


def _rejected(task_hash: str, request_hash: str, arm: str, reason: str, turn: int) -> ToolReceipt:
    return ToolReceipt(
        task_hash, request_hash, "", (), None, TOOL_AUTHORITY, arm, "rejected", reason, turn
    )


def _calculate(
    task: ReasonTask, payload: object, arm: str, task_hash: str, request_hash: str, turn: int
) -> ToolReceipt:
    if not isinstance(payload, dict) or set(payload) != {"operation", "input_ids", "expression"}:
        raise ValueError("malformed tool request")
    operation, input_ids = payload["operation"], payload["input_ids"]
    expression = _expression(payload["expression"], [0])
    if operation != "calculate":
        raise ValueError("unregistered operation")
    if (
        not isinstance(input_ids, list)
        or not input_ids
        or any(type(item) is not str for item in input_ids)
    ):
        raise ValueError("invalid tool input IDs")
    if len(input_ids) != len(set(input_ids)):
        raise ValueError("duplicate tool input ID")
    inputs = {item.id: item.value for item in task.inputs}
    if any(item not in inputs for item in input_ids):
        raise ValueError("tool input is not bound by the task")
    symbols: dict[str, Polynomial] = {}
    values: dict[str, Fraction] = {}
    for name in input_ids:
        value = inputs[name]
        if isinstance(value, Quantity):
            symbols[name] = {((name, 1),): Fraction(1)}
            values[name] = Fraction(str(value.magnitude))
        else:
            raise ValueError("calculate inputs must be task-bound quantities")
    result = evaluate(
        polynomial(expression, symbols, frozenset(k for k, v in values.items() if v)), values
    )
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > MAX_BITS:
        raise ValueError("tool result budget exceeded")
    used: set[str] = set()
    dimension = _expression_dimension(expression, inputs, numerical=True, used=used)
    if not used or used != set(input_ids) or dimension not in _UNIT_BY_DIMENSION:
        raise ValueError("unsupported tool dimensions or inputs")
    unit = _UNIT_BY_DIMENSION[dimension]
    magnitude = _number(result)
    operands = tuple(
        (name, _number(values[name]), value.unit.display_label)
        for name in input_ids
        if isinstance((value := inputs[name]), Quantity)
    )
    return ToolReceipt(
        task_hash,
        request_hash,
        operation,
        tuple(input_ids),
        Quantity(magnitude, unit),
        TOOL_AUTHORITY,
        arm,
        turn=turn,
        operands=operands,
    )


def _number(value: Fraction) -> int | float:
    return value.numerator if value.denominator == 1 else float(value)


def _authorize_change(
    task: ReasonTask, request: AnalysisAuthorizationRequest | None
) -> AnalysisAuthorization:
    if request is None or request.analysis_class is not AnalysisClass.SCALAR_ABSOLUTE_CHANGE:
        raise ValueError("RES-70 support is missing or outside absolute-change scope")
    if request.support is None:
        raise ValueError("RES-70 statistical support is required")
    if RES69_ABSOLUTE_CHANGE_OPERATION not in task.operations:
        raise ValueError("RES-69 operation is not allowlisted by the task")
    result = authorize_analysis(request)
    if not isinstance(result, AnalysisAuthorization):
        raise ValueError("RES-70 scientific admission refused the operation")
    try:
        validate_analysis_authorization(result, request)
    except ValueError:
        raise ValueError("RES-70 authorization did not validate") from None
    if result.operation_reference != RES69_ABSOLUTE_CHANGE_OPERATION:
        raise ValueError("RES-70 selected an unexpected registered operation")
    if result.estimator_reference != RES69_ABSOLUTE_CHANGE_ESTIMATOR:
        raise ValueError("RES-70 selected an unexpected registered estimator")
    return result


def _absolute_change(
    task: ReasonTask,
    payload: object,
    arm: str,
    task_hash: str,
    request_hash: str,
    authorization_request: AnalysisAuthorizationRequest | None,
    authorization: AnalysisAuthorization,
    turn: int,
) -> ToolReceipt:
    if authorization_request is None or authorization_request.support is None:
        raise ValueError("RES-70 statistical support is required")
    if not isinstance(payload, dict) or set(payload) != {"operation", "input_ids"}:
        raise ValueError("malformed registered operation request")
    input_ids = payload["input_ids"]
    if (
        not isinstance(input_ids, list)
        or len(input_ids) != 2
        or any(type(item) is not str for item in input_ids)
    ):
        raise ValueError("absolute change requires two ordered task input IDs")
    inputs = {item.id: item.value for item in task.inputs}
    selected = tuple(inputs.get(key) for key in input_ids)
    if any(not isinstance(item, ScientificMeasurementObservation) for item in selected):
        raise ValueError("absolute change inputs must be bound scientific observations")
    observations = tuple(
        item for item in selected if isinstance(item, ScientificMeasurementObservation)
    )
    if observations != authorization_request.observations:
        raise ValueError("model-selected observations differ from authorized observation order")
    support = authorization_request.support
    assert support is not None
    entries = tuple(
        next(
            (
                entry
                for entry in support.included_entries
                if entry.source_observation_id == item.observation_id and entry.observation == item
            ),
            None,
        )
        for item in observations
    )
    if any(entry is None for entry in entries):
        raise ValueError("selected observations are outside the exact statistical support")
    baseline, followup = entries
    assert baseline is not None and followup is not None
    if baseline.observed_at >= followup.observed_at:
        raise ValueError("absolute change requires baseline to precede followup")
    result = calculate_absolute_change(support, baseline_entry=baseline, followup_entry=followup)
    if not isinstance(result, StatisticalResult):
        raise ValueError("RES-69 operation refused the admitted support")
    validate_statistical_result(result)
    if (
        result.operation != authorization.operation_reference
        or result.analysis_run.estimator != authorization.estimator_reference
        or result.analysis_run.support_hash != support.canonical_support_hash
        or result.operation != RES69_ABSOLUTE_CHANGE_OPERATION
    ):
        raise ValueError("RES-69 result does not bind the admitted operation and support")
    operands = tuple(
        _observation_operand(key, observation)
        for key, observation in zip(input_ids, observations, strict=True)
    )
    return ToolReceipt(
        task_hash,
        request_hash,
        result.operation.stable_id,
        tuple(input_ids),
        result,
        TOOL_AUTHORITY,
        arm,
        turn=turn,
        operands=operands,
        authorization_hash=canonical_hash(authorization),
        estimator=authorization.estimator_reference,
    )


def _observation_operand(
    input_id: str, observation: ScientificMeasurementObservation
) -> tuple[str, int | float, str]:
    value = observation.result.value
    if (
        not isinstance(value, ScalarValue)
        or type(value.value) not in (int, float)
        or observation.result.unit is None
    ):
        raise ValueError("authorized absolute change requires scalar observations with units")
    return input_id, float(value.value), observation.result.unit.display_label
