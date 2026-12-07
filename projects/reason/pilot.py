"""Small, public RES-71-derived development tasks; not a held-out evaluation."""

from __future__ import annotations

from typing import Any

from dynamislm.serialization import canonical_json
from projects.reason.verifier import (
    ReferenceOutcome,
    VerificationResult,
    generate_verifier_cases,
    verify_reference_outcome,
)

_CASES = (
    ("res71-external-unit-km-to-m", "Convert the given distance to the requested unit."),
    (
        "res71-external-relative-distance",
        "Calculate distance per unit of valid duration using the given values.",
    ),
    (
        "res71-nonfinite-unit-refusal",
        "Convert the given distance if the value is admissible; otherwise state the refusal.",
    ),
)
TASK_SCHEMA = "RES426_REASON_DEVELOPMENT_TASK_V1"


def development_tasks() -> tuple[dict[str, Any], ...]:
    """Expose only task inputs for three public synthetic reference cases."""
    generated = generate_verifier_cases(tuple(case_id for case_id, _ in _CASES))
    by_id = {item.case.case_id: item for item in generated}
    return tuple(
        {
            "schema": TASK_SCHEMA,
            "task_id": f"dev-{index:02d}",
            "question": question,
            "synthetic": True,
            "source_digest": by_id[case_id].source_digest,
            "operation_id": by_id[case_id].case.operation_id,
            "inputs": [
                {"name": value.name, "value": value.value, "unit": value.unit}
                for value in by_id[case_id].case.synthetic_input
            ],
        }
        for index, (case_id, question) in enumerate(_CASES, 1)
    )


def verify_development_outcome(
    task: dict[str, Any], outcome: ReferenceOutcome
) -> VerificationResult:
    """Check the exact public task and a typed outcome against the sealed reference."""
    if type(task) is not dict:
        raise TypeError("development task must be a dictionary")
    for expected, (case_id, _) in zip(development_tasks(), _CASES, strict=True):
        if task.get("task_id") == expected["task_id"]:
            if canonical_json(task) != canonical_json(expected):
                raise ValueError("development task differs from its sealed inputs")
            return verify_reference_outcome(generate_verifier_cases((case_id,))[0], outcome)
    raise ValueError("unknown development task")
