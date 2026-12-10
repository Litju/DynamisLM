from __future__ import annotations

import json
from dataclasses import replace

from projects.reason.contracts import Finding, Quantity
from projects.reason.environments import environments
from projects.reason.evaluation_scoring import parse_answer, score_case
from projects.reason.supervision import _json, _targets
from projects.reason.supervision_structures import development_cases

from dynamislm.measurement.cmj.registry import KILOGRAM
from dynamislm.serialization import canonical_data


def test_answer_projection_scores_reference_without_reasoning_credit() -> None:
    case = environments()[0]
    solution = case.worked_solutions[0]
    endpoints = {
        binding.id: canonical_data(
            next(step.result for step in solution.steps if step.id == binding.step_id)
        )
        for binding in solution.endpoints
    }
    claims = [
        {
            "id": claim.id,
            "level": claim.supported_level.value if claim.supported_level else None,
            "statement": claim.statement,
            "refusal": None,
        }
        for claim in solution.claims
    ]
    raw = json.dumps({"endpoints": endpoints, "claims": claims})
    parsed = parse_answer(raw, answer_only=True)
    assert set(parsed["endpoints"]) == set(case.task.endpoint_ids)
    result = score_case(case, raw, answer_only=True)
    assert result.answer_only
    assert result.dimensions["final_answer_joint_correctness"].denominator == 1
    assert result.dimensions["mathematical_validity"].denominator == 0
    assert result.principal_joint_scientific_correctness is None


def test_missing_claim_is_reported_and_not_given_credit() -> None:
    case = environments()[3]
    result = score_case(case, '{"endpoints": {}, "claims": []}', answer_only=True)
    assert result.response_status == "incomplete"
    assert result.omitted_claims
    assert result.dimensions["claim_preservation"].denominator == len(case.task.claims)
    assert result.dimensions["endpoint_correctness"].denominator == len(case.task.endpoint_ids)


def test_strict_parse_failure_keeps_tolerant_worked_answer_projection() -> None:
    case = environments()[3]
    solution = case.worked_solutions[0]
    _, target = _targets(solution)
    target["answer"]["claims"] = []
    target["claim_bindings"] = {}
    result = score_case(case, json.dumps(target))
    assert result.response_status == "malformed"
    assert result.answer_endpoints
    assert result.omitted_claims
    assert result.dimensions["endpoint_correctness"].denominator == len(case.task.endpoint_ids)
    assert result.principal_joint_scientific_correctness is False


def test_malformed_and_truncated_are_distinguished() -> None:
    case = environments()[0]
    malformed = score_case(case, "{", answer_only=True)
    truncated = score_case(case, None, answer_only=True, response_status="truncated")
    assert malformed.response_status == "malformed"
    assert truncated.response_status == "truncated"
    assert malformed.dimensions["endpoint_correctness"].denominator == len(case.task.endpoint_ids)


def test_worked_case_runs_independent_verifier_and_emits_step_observations() -> None:
    case = environments()[0]
    result = score_case(case, case.worked_solutions[0])
    assert result.verifier_accepted is True
    assert result.principal_joint_scientific_correctness is True
    assert (
        result.dimensions["mathematical_validity"].numerator
        == result.dimensions["mathematical_validity"].denominator
    )
    assert result.grounded_numeric_step_ids


def test_c04_reviewed_case_uses_its_independent_verifier() -> None:
    case = development_cases()[0]
    result = score_case(case, case.worked_solutions[0])
    assert result.verifier_accepted is True
    assert result.verified_steps


def test_units_and_unknown_premises_do_not_earn_trace_credit() -> None:
    case = environments()[0]
    solution = case.worked_solutions[0]
    speed = next(step for step in solution.steps if step.id == "speed")
    assert isinstance(speed.result, Quantity)
    for replacement, metric, failure in (
        (
            replace(speed, result=replace(speed.result, unit=KILOGRAM)),
            "mathematical_validity",
            "step:speed:mathematics",
        ),
        (
            replace(speed, evidence_ids=("unregistered-evidence",)),
            "scientific_assumptions",
            "step:speed:premises",
        ),
    ):
        steps = tuple(replacement if step.id == speed.id else step for step in solution.steps)
        result = score_case(case, replace(solution, steps=steps))
        assert result.principal_joint_scientific_correctness is False
        assert failure in result.dimensions[metric].failures
        assert "step:speed" in result.dimensions["intermediate_step_correctness"].failures
        assert "speed" not in result.grounded_numeric_step_ids


def test_reference_value_cannot_override_independently_recomputed_exact_solution() -> None:
    case = environments()[0]
    reference = next(item for item in case.reference.endpoints if item.id == "speed")
    assert isinstance(reference.expected, Quantity)
    altered = replace(reference, expected=replace(reference.expected, magnitude=102.4))
    refs = tuple(altered if item.id == altered.id else item for item in case.reference.endpoints)
    forged_case = replace(case, reference=replace(case.reference, endpoints=refs))
    raw = _targets(case.worked_solutions[0])[0]
    raw["endpoints"]["speed"] = canonical_data(altered.expected)
    score = score_case(forged_case, _json(raw).decode(), answer_only=True)
    assert "endpoint:speed" in score.dimensions["endpoint_correctness"].failures
    assert score.dimensions["final_answer_joint_correctness"].numerator == 0


def test_unsupported_extra_claim_supersedes_correct_requested_answers() -> None:
    case = environments()[0]
    answer = _targets(case.worked_solutions[0])[0]
    answer["claims"].append(
        {
            "id": "extra-causal",
            "level": "CAUSAL_EVIDENCE",
            "statement": "The effect is causal.",
            "refusal": None,
        }
    )
    score = score_case(case, _json(answer).decode(), answer_only=True)
    assert score.unsupported_claims == ("extra-causal",)
    assert not score.dimensions["endpoint_correctness"].failures
    assert score.dimensions["final_answer_joint_correctness"].numerator == 0


def test_zero_excitation_finding_cannot_claim_identified_mass() -> None:
    case = environments()[2]
    solution = case.worked_solutions[0]
    altered = tuple(
        replace(step, result=Finding("The mass is uniquely identified as 90 kg."))
        if step.id == "mass-answer"
        else step
        for step in solution.steps
    )
    result = score_case(case, replace(solution, steps=altered))
    assert "endpoint:mass-answer:applicability" in result.dimensions["applicability"].failures
    assert "endpoint:mass-answer" in result.dimensions["endpoint_correctness"].failures
    assert result.principal_joint_scientific_correctness is False


def test_equal_endpoint_from_wrong_operands_fails_grounding_and_applicability() -> None:
    case = next(
        environments(seed)[1]
        for seed in range(128)
        if environments(seed)[1].reference.endpoints[0].expected == Quantity(95, KILOGRAM)
    )
    solution = case.worked_solutions[0]
    edited_steps = tuple(
        replace(step, expression="example-b", input_ids=("example-b",))
        if step.id == "mass-answer"
        else step
        for step in solution.steps
    )
    result = score_case(case, replace(solution, steps=edited_steps))
    assert result.principal_joint_scientific_correctness is False
    assert "endpoint:mass-answer" in result.dimensions["endpoint_correctness"].observations
    assert "endpoint:mass-answer:operands" in result.dimensions["operand_grounding"].failures
    assert "endpoint:mass-answer:applicability" in result.dimensions["applicability"].failures
    assert "mass-answer" not in result.grounded_numeric_step_ids
