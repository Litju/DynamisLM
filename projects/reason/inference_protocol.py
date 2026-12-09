"""Model-facing Reason prompt arms and strict candidate decoding."""

from __future__ import annotations

import json
import math
from enum import StrEnum

from dynamislm.analysis.models import AnalysisAuthorizationRequest
from dynamislm.claims.models import MeasurementClaimLevel, RelationshipClaimLevel
from dynamislm.measurement.identity import (
    InstanceIdentifier,
    RegistryReference,
    ScientificIdentifier,
    UnitReference,
)
from dynamislm.measurement.observation import ScientificMeasurementObservation
from dynamislm.measurement.result import ScalarValue
from dynamislm.refusal.models import RefusalClass, RefusalReasonCode, RefusalResult, RefusalStatus
from dynamislm.serialization import (
    SERIALIZATION_VERSION,
    canonical_data,
    canonical_hash,
    from_canonical_json,
    type_identifier,
)
from projects.reason.contracts import (
    ClaimResponse,
    EndpointAnswer,
    Expression,
    Finding,
    Quantity,
    ReasonTask,
    Relation,
    Step,
    WorkedSolution,
)
from projects.reason.inference_tools import ToolReceipt, ToolRequest, catalog
from projects.reason.supervision import _json as _c04_json
from projects.reason.supervision import _prompt as _c04_prompt


class InferenceArm(StrEnum):
    DIRECT = "direct"
    AUTONOMOUS = "autonomous"
    ORACLE = "oracle"


def _json(value: object) -> str:
    return _c04_json(value).decode("utf-8")


def _task_projection(task: ReasonTask) -> dict[str, object]:
    projection = _c04_prompt(task)
    if any(isinstance(item.value, ScientificMeasurementObservation) for item in task.inputs):
        projection["inputs"] = [
            {
                "id": item.id,
                "observation_id": canonical_data(item.value.observation_id),
                "observation_hash": canonical_hash(item.value),
                **(
                    {"scalar_value": item.value.result.value.value}
                    if isinstance(item.value.result.value, ScalarValue)
                    else {}
                ),
                "unit": canonical_data(item.value.result.unit),
                "status": item.value.result.status.value,
                "classification_origin": item.value.result.classification.value_origin.value,
            }
            if isinstance(item.value, ScientificMeasurementObservation)
            else canonical_data(item.value)
            for item in task.inputs
        ]
        projection["operations"] = canonical_data(task.operations)
    return projection


def build_prompt(
    task: ReasonTask,
    arm: InferenceArm,
    history: tuple[ToolReceipt, ...] = (),
    *,
    authorization_request: AnalysisAuthorizationRequest | None = None,
) -> str:
    """Build a solver prompt from the visible task and caller-supplied public receipts."""
    if not isinstance(task, ReasonTask) or not isinstance(arm, InferenceArm):
        raise ValueError("invalid inference prompt arguments")
    projection = _task_projection(task)
    if arm is InferenceArm.DIRECT:
        if history:
            raise ValueError("direct prompts do not accept tool history")
        return _json(projection)
    if any(
        not isinstance(receipt, ToolReceipt)
        or receipt.task_hash != canonical_hash(task)
        or receipt.source_arm != arm.value
        for receipt in history
    ):
        raise ValueError("tool history must contain receipts for this task and arm")
    if arm is InferenceArm.AUTONOMOUS:
        public_history = [item.public_projection() for item in history]
        return _json(
            {
                "mode": arm.value,
                "task": projection,
                "response_format": {
                    "answer": {"endpoints": "endpoint result map", "claims": "claim result list"},
                    "steps": "typed C04 step array",
                    "endpoint_bindings": "endpoint to step ID map",
                    "claim_bindings": "claim to support step IDs map",
                },
                "tool": {
                    "envelope": {"tool": "request object"},
                    "operations": list(catalog(task, authorization_request)),
                    "calculate_request": {
                        "operation": "calculate",
                        "input_ids": ["visible input ID", "..."],
                        "expression": {
                            "operator": "add",
                            "operands": ["visible input ID", "visible input ID"],
                        },
                    },
                    "registered_request": {
                        "operation": "exact advertised stable ID",
                        "input_ids": ["visible input ID", "..."],
                    },
                },
                "history": public_history,
            }
        )
    public_history = [item.public_projection() for item in history]
    return _json(
        {
            "mode": arm.value,
            "task": projection,
            "trusted_prior": public_history,
            "response_format": {
                "answer": {"endpoints": "endpoint result map", "claims": "claim result list"},
                "steps": "typed C04 step array",
                "endpoint_bindings": "endpoint to step ID map",
                "claim_bindings": "claim to support step IDs map",
            },
        }
    )


def _strict_load(raw: str) -> object:
    if not isinstance(raw, str):
        raise ValueError("model response must be text")
    raw.encode("utf-8")

    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite JSON number")
        significand = value.lower().partition("e")[0]
        if number == 0 and any(digit in "123456789" for digit in significand):
            raise ValueError("JSON number underflows to zero")
        return number

    value = json.loads(
        raw,
        object_pairs_hook=pairs,
        parse_float=finite_float,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("non-finite JSON number")),
    )

    def strings(item: object) -> None:
        if isinstance(item, str):
            item.encode("utf-8")
        elif isinstance(item, list):
            for child in item:
                strings(child)
        elif isinstance(item, dict):
            for key, child in item.items():
                strings(key)
                strings(child)

    strings(value)
    return value


def parse_response(task: ReasonTask, arm: InferenceArm, raw: str) -> WorkedSolution | ToolRequest:
    """Decode one candidate or autonomous tool request; task identity is caller-bound."""
    try:
        return _parse_response(task, arm, raw)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("malformed model response") from exc


def _parse_response(task: ReasonTask, arm: InferenceArm, raw: str) -> WorkedSolution | ToolRequest:
    """Internal reconstruction after strict JSON decoding."""
    if not isinstance(task, ReasonTask) or not isinstance(arm, InferenceArm):
        raise ValueError("invalid inference response arguments")
    value = _strict_load(raw)
    if arm is InferenceArm.AUTONOMOUS and isinstance(value, dict) and "tool" in value:
        return ToolRequest(
            value["tool"] if set(value) == {"tool"} else {"__invalid_envelope__": value}
        )
    if not isinstance(value, dict) or set(value) != {
        "answer",
        "steps",
        "endpoint_bindings",
        "claim_bindings",
    }:
        raise ValueError("candidate must match the C04 worked-target shape")
    answer = value["answer"]
    endpoints = answer.get("endpoints") if isinstance(answer, dict) else None
    answer_claims = answer.get("claims") if isinstance(answer, dict) else None
    if (
        not isinstance(answer, dict)
        or set(answer) != {"endpoints", "claims"}
        or not isinstance(endpoints, dict)
        or not isinstance(answer_claims, list)
        or not isinstance(value["steps"], list)
        or not isinstance(value["endpoint_bindings"], dict)
        or not isinstance(value["claim_bindings"], dict)
    ):
        raise ValueError("malformed C04 worked target")
    if len(value["steps"]) > 64:
        raise ValueError("candidate step limit exceeded")
    allowed_types = {
        type_identifier(item)
        for item in (
            Step,
            Quantity,
            Expression,
            Relation,
            Finding,
            UnitReference,
            RegistryReference,
            ScientificIdentifier,
        )
    }

    def check_type_tags(item: object) -> None:
        if isinstance(item, dict):
            tag = item.get("__type__")
            if tag is not None and tag not in allowed_types:
                raise ValueError("unsupported model-provided type tag")
            for child in item.values():
                check_type_tags(child)
        elif isinstance(item, list):
            for child in item:
                check_type_tags(child)

    check_type_tags(value["steps"])
    if set(endpoints) != set(task.endpoint_ids) or set(value["endpoint_bindings"]) != set(
        task.endpoint_ids
    ):
        raise ValueError("candidate endpoint bindings do not match task")
    claim_ids = [item.get("id") for item in answer_claims if isinstance(item, dict)]
    if len(claim_ids) != len(answer_claims) or any(type(key) is not str for key in claim_ids):
        raise ValueError("malformed claim response")
    if len(claim_ids) != len(set(claim_ids)) or set(claim_ids) != {item.id for item in task.claims}:
        raise ValueError("duplicate or mismatched claim response")
    if set(value["claim_bindings"]) != set(claim_ids):
        raise ValueError("candidate claim bindings do not match task")
    if any(
        type(key) is not str or type(step_id) is not str
        for key, step_id in value["endpoint_bindings"].items()
    ):
        raise ValueError("malformed endpoint binding")
    if any(
        type(key) is not str
        or not isinstance(ids, list)
        or any(type(item) is not str for item in ids)
        for key, ids in value["claim_bindings"].items()
    ):
        raise ValueError("malformed claim binding")
    payload = {
        "__type__": type_identifier(WorkedSolution),
        "task_hash": canonical_hash(task),
        "steps": value["steps"],
        "endpoints": [
            {"__type__": type_identifier(EndpointAnswer), "id": endpoint, "step_id": step_id}
            for endpoint, step_id in value["endpoint_bindings"].items()
        ],
        "claims": [],
        "schema": task.schema,
    }
    envelope = {
        "serialization_version": SERIALIZATION_VERSION,
        "type": type_identifier(WorkedSolution),
        "payload": payload,
    }
    skeleton = from_canonical_json(_json(envelope), WorkedSolution)
    claim_responses = []
    for item in answer_claims:
        claim_id = item["id"]
        refusal_data = item["refusal"]
        refusal = None
        level = None
        if item["level"] is not None:
            level = next(
                (
                    candidate
                    for candidate in (*MeasurementClaimLevel, *RelationshipClaimLevel)
                    if candidate.value == item["level"]
                ),
                None,
            )
            if level is None:
                raise ValueError("unknown supported claim level")
        if refusal_data is not None:
            if not isinstance(refusal_data, dict) or set(refusal_data) != {
                "status",
                "class",
                "reasons",
                "missing",
                "safe",
            }:
                raise ValueError("malformed refusal projection")
            for field in ("reasons", "missing", "safe"):
                if not isinstance(refusal_data[field], list) or any(
                    type(text) is not str for text in refusal_data[field]
                ):
                    raise ValueError("malformed refusal text lists")
            refusal = RefusalResult(
                InstanceIdentifier("refusal", f"{task.id}/{claim_id}"),
                RefusalStatus(refusal_data["status"]),
                RefusalClass(refusal_data["class"]),
                claim_id,
                tuple(RefusalReasonCode(code) for code in refusal_data["reasons"]),
                tuple(refusal_data["missing"]),
                tuple(refusal_data["safe"]),
            )
        elif level is None:
            raise ValueError("claim must be supported or refused")
        claim_responses.append(
            ClaimResponse(
                claim_id,
                level,
                item["statement"],
                tuple(value["claim_bindings"][claim_id]),
                refusal,
            )
        )
    solution = WorkedSolution(
        skeleton.task_hash,
        skeleton.steps,
        skeleton.endpoints,
        tuple(claim_responses),
        skeleton.schema,
    )
    # This checks the duplicated endpoint and claim projections against the reconstructed candidate.
    from projects.reason.supervision import _targets

    if _json(_targets(solution)[1]) != _json(value):
        raise ValueError("C04 answer projection conflicts with reconstructed candidate")
    if len({step.id for step in solution.steps}) != len(solution.steps):
        raise ValueError("duplicate step ID")
    return solution
