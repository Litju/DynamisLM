from __future__ import annotations

from dataclasses import replace

import pytest

from dynamislm.external_load.metrics import (
    ExternalLoadComputationError,
    convert_external_load_value,
    duration_normalized_distance,
)
from dynamislm.external_load.registry import (
    EXTERNAL_LOAD_KILOMETER,
    EXTERNAL_LOAD_METER,
    EXTERNAL_LOAD_MINUTE,
    EXTERNAL_LOAD_REGISTRY_VERSION,
)
from dynamislm.qualification.contracts import ReferenceCaseStatus, ReferenceValue
from dynamislm.qualification.references import RES71_SEALED_REFERENCE_DIGEST
from dynamislm.serialization import canonical_json
from projects.reason.pilot import TASK_SCHEMA, development_tasks, verify_development_outcome
from projects.reason.verifier import ReferenceOutcome


def test_development_tasks_expose_inputs_without_reference_outcomes() -> None:
    tasks = development_tasks()
    assert tasks == development_tasks()
    assert [task["task_id"] for task in tasks] == ["dev-01", "dev-02", "dev-03"]
    assert all(task["schema"] == TASK_SCHEMA for task in tasks)
    assert all(task["synthetic"] is True for task in tasks)
    assert all(task["source_digest"] == RES71_SEALED_REFERENCE_DIGEST for task in tasks)
    assert all(
        set(task)
        == {"schema", "task_id", "question", "synthetic", "source_digest", "operation_id", "inputs"}
        for task in tasks
    )
    assert all(
        set(value) == {"name", "value", "unit"} for task in tasks for value in task["inputs"]
    )


def test_registered_conversion_and_adversarial_answers() -> None:
    task = development_tasks()[0]
    value = convert_external_load_value(1.0, EXTERNAL_LOAD_KILOMETER, EXTERNAL_LOAD_METER)
    outcome = ReferenceOutcome(
        status=ReferenceCaseStatus.VALUE,
        operation_id=task["operation_id"],
        values=(ReferenceValue("value", value, "m"),),
        provenance=(
            ("operation_id", task["operation_id"]),
            ("unit", "m"),
            ("method_registry_version", EXTERNAL_LOAD_REGISTRY_VERSION),
        ),
    )
    result = verify_development_outcome(task, outcome)
    assert result.verified and result.required_provenance_values_verified
    assert not verify_development_outcome(
        task, replace(outcome, values=(ReferenceValue("value", value, "km"),))
    ).verified
    assert not verify_development_outcome(
        task, replace(outcome, values=(ReferenceValue("value", 999.0, "m"),))
    ).verified
    assert not verify_development_outcome(
        task, replace(outcome, provenance=(("operation_id", "forged"),))
    ).verified
    with pytest.raises(ValueError, match="unknown development task"):
        verify_development_outcome({**task, "task_id": "dev-99"}, outcome)
    changed = {**task, "inputs": [*task["inputs"]]}
    changed["inputs"][0] = {**changed["inputs"][0], "value": 2.0}
    with pytest.raises(ValueError, match="differs from its sealed inputs"):
        verify_development_outcome(changed, outcome)
    changed["inputs"][0] = {**changed["inputs"][0], "value": True}
    with pytest.raises(ValueError, match="differs from its sealed inputs"):
        verify_development_outcome(changed, outcome)
    with pytest.raises(ValueError, match="differs from its sealed inputs"):
        verify_development_outcome({**task, "source_digest": "sha256:" + "0" * 64}, outcome)


def test_distance_rate_match_does_not_verify_unknown_source_provenance() -> None:
    task = development_tasks()[1]
    value = duration_normalized_distance(
        600.0, 10.0, distance_unit=EXTERNAL_LOAD_METER, duration_unit=EXTERNAL_LOAD_MINUTE
    )
    outcome = ReferenceOutcome(
        status=ReferenceCaseStatus.VALUE,
        operation_id=task["operation_id"],
        values=(ReferenceValue("relative_distance", value, "m/min"),),
        provenance=(
            ("operation_id", task["operation_id"]),
            ("source_observation_ids", "synthetic-unverified"),
            ("processing_run_id", "synthetic-unverified"),
        ),
    )
    result = verify_development_outcome(task, outcome)
    assert result.verified
    assert not result.required_provenance_values_verified
    assert set(result.provenance_presence_only_fields) == {
        "source_observation_ids",
        "processing_run_id",
    }


def test_nonfinite_input_is_refused_without_claiming_complete_provenance() -> None:
    task = development_tasks()[2]
    with pytest.raises(ExternalLoadComputationError, match="finite"):
        convert_external_load_value(float("nan"), EXTERNAL_LOAD_METER, EXTERNAL_LOAD_KILOMETER)
    outcome = ReferenceOutcome(
        status=ReferenceCaseStatus.REFUSAL,
        operation_id=task["operation_id"],
        refusal_class="COMPUTATION_NOT_REGISTERED",
        reason_codes=("NONFINITE_INPUT",),
        provenance=(
            ("blocked_claim", "synthetic-unverified"),
            ("reason_codes", canonical_json(("NONFINITE_INPUT",))),
            ("missing_information", "synthetic-unverified"),
        ),
    )
    result = verify_development_outcome(task, outcome)
    assert result.verified and not result.required_provenance_values_verified
    assert not verify_development_outcome(
        task,
        replace(outcome, status=ReferenceCaseStatus.VALUE, values=(ReferenceValue("value", 0),)),
    ).verified
