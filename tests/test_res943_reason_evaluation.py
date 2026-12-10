from __future__ import annotations

import json
from dataclasses import replace
from typing import cast

import pytest
from projects.reason.contracts import Comparison, Expression, Operator, Quantity, Relation
from projects.reason.environments import Environment, environments
from projects.reason.evaluation import (
    EvaluationArm,
    Treatment,
    compare_treatments,
    evaluate_control,
    evaluate_model,
    evaluate_prediction,
    evaluate_receipt,
    public_cases,
)
from projects.reason.inference import GenerationReceipt, InferenceBudget, InferenceStatus
from projects.reason.inference_protocol import InferenceArm, build_prompt
from projects.reason.inference_tools import ToolRequest
from projects.reason.sft import SupervisionArm
from projects.reason.supervision import _json, _targets

from test_res941_reason_inference import scripted_engine


def _wire(case: Environment, *, worked: bool = True) -> str:
    return _json(_targets(case.worked_solutions[0])[int(worked)]).decode()


def _tool(*, relevant: bool = True) -> ToolRequest:
    expression = {"operator": "add", "operands": ["early", "late"]}
    return ToolRequest(
        {
            "operation": "calculate",
            "input_ids": ["early", "late", "mass"] if relevant else ["early", "late"],
            "expression": {"operator": "divide", "operands": [expression, "mass"]}
            if relevant
            else expression,
        }
    )


def test_direct_and_retrieval_use_matched_task_and_common_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[3]
    expected = build_prompt(case.task, InferenceArm.DIRECT)
    engine, _ = scripted_engine(monkeypatch, [_wire(case), _wire(case, worked=False), _wire(case)])
    worked = evaluate_model(engine, case)
    answer = evaluate_model(engine, case, target=SupervisionArm.ANSWER_ONLY)
    retrieved = evaluate_model(engine, case, arm=EvaluationArm.MATCHED_RETRIEVAL)
    assert worked.inference is not None and answer.inference is not None
    assert retrieved.inference is not None
    assert worked.inference.generation_evidence[0].prompt == expected
    assert answer.inference.generation_evidence[0].prompt == expected
    retrieved_prompt = json.loads(retrieved.inference.generation_evidence[0].prompt)
    assert retrieved_prompt.pop("method_card")["id"] == retrieved.retrieval_id
    assert retrieved_prompt == json.loads(expected)
    assert worked.score.principal_joint_scientific_correctness is True
    assert answer.score.principal_joint_scientific_correctness is None
    for metric in ("endpoint_correctness", "claim_preservation", "final_answer_joint_correctness"):
        assert worked.score.dimensions[metric] == answer.score.dimensions[metric]
    assert answer.score.dimensions["intermediate_step_correctness"].denominator == 0


def test_replayed_computation_requires_relevant_correct_model_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    good, irrelevant = _tool(), _tool(relevant=False)
    solution = case.worked_solutions[0]
    broken_steps = tuple(
        replace(step, result=replace(step.result, magnitude=9))
        if step.id == "speed" and isinstance(step.result, Quantity)
        else step
        for step in solution.steps
    )
    broken_solution = replace(solution, steps=broken_steps)
    impulse = next(item.value for item in case.task.inputs if item.id == "early")
    assert isinstance(impulse, Quantity)
    speed = next(step for step in solution.steps if step.id == "speed")
    unused = replace(
        speed,
        id="unused",
        result=Quantity(180, impulse.unit),
        input_ids=("early", "late"),
        expression=Expression(Operator.ADD, ("early", "late")),
        assumption_ids=(),
    )
    padded = replace(
        solution,
        steps=(
            unused,
            *(
                replace(step, dependencies=(*step.dependencies, unused.id))
                if step.id == "height"
                else step
                for step in solution.steps
            ),
        ),
    )
    engine, _ = scripted_engine(
        monkeypatch,
        [
            _json({"tool": good.payload}).decode(),
            _wire(case),
            _json({"tool": irrelevant.payload}).decode(),
            _wire(case),
            _json({"tool": good.payload}).decode(),
            _json(_targets(broken_solution)[1]).decode(),
            _json({"tool": irrelevant.payload}).decode(),
            _json(_targets(padded)[1]).decode(),
            _wire(case),
        ],
    )

    def metric(arm: EvaluationArm, oracle: tuple[ToolRequest, ...] = ()) -> tuple[int, int]:
        result = evaluate_model(engine, case, arm=arm, oracle_requests=oracle)
        assert result.receipt_audit is not None and result.receipt_audit.status == "audited"
        assert result.receipt_audit.tool_turns[0].outcome == "executed-replayed"
        score = result.score.dimensions["autonomous_computational_reasoning"]
        return score.numerator, score.denominator

    assert metric(EvaluationArm.AUTONOMOUS) == (1, 1)
    assert metric(EvaluationArm.AUTONOMOUS) == (0, 1)
    assert metric(EvaluationArm.AUTONOMOUS) == (0, 1)
    assert metric(EvaluationArm.AUTONOMOUS) == (0, 1)
    assert metric(EvaluationArm.ORACLE, (good,)) == (0, 0)


def test_forged_verification_receipt_does_not_enter_scientific_outcomes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = environments()[0]
    engine, _ = scripted_engine(monkeypatch, [_wire(case)])
    good = evaluate_model(engine, case)
    assert good.inference is not None and good.inference.verification is not None
    forged = replace(
        good.inference,
        verification=replace(good.inference.verification, reference_hash="sha256:" + "0" * 64),
    )
    result = evaluate_receipt(case, forged, engine.tokenizer, arm=EvaluationArm.DIRECT)
    assert result.receipt_audit is not None
    assert result.receipt_audit.failure_stage == "verification-receipt"
    assert result.score.principal_joint_scientific_correctness is False


def test_malformed_truncated_omitted_and_absent_results_remain_in_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = environments()
    first, second, _, fourth = cases[:4]
    incomplete = _targets(fourth.worked_solutions[0])[1]
    incomplete["answer"]["claims"].pop()
    engine, _ = scripted_engine(monkeypatch, ["{", _wire(second), _json(incomplete).decode()])
    malformed = evaluate_model(engine, first)
    short = InferenceBudget(max_output_tokens=6)
    truncated = evaluate_model(engine, second, budget=short)
    omitted = evaluate_model(engine, fourth)
    assert (
        truncated.inference is not None and truncated.inference.status is InferenceStatus.TRUNCATED
    )
    assert omitted.score.omitted_claims == ("causal",)
    assert omitted.score.dimensions["endpoint_correctness"].numerator == len(
        fourth.task.endpoint_ids
    )
    assert malformed.score.dimensions["final_answer_joint_correctness"].denominator == 1
    for arm in (
        EvaluationArm.CONVENTIONAL,
        EvaluationArm.ALWAYS_ANSWER,
        EvaluationArm.ALWAYS_REFUSE,
    ):
        assert all(evaluate_control(case, arm).inference is None for case in public_cases())
    control = {case.task.id: evaluate_control(case, EvaluationArm.CONVENTIONAL) for case in cases}
    report = compare_treatments(
        cases,
        Treatment("conventional", EvaluationArm.CONVENTIONAL),
        control,
        Treatment("scripted-direct", EvaluationArm.DIRECT),
        {first.task.id: malformed, fourth.task.id: omitted},
    )
    joint = report.scores.joint_scientific_correctness_treatment
    assert (joint.successes, joint.denominator) == (0, len(cases))
    assert dict(report.resources)["scripted-direct"].eligible_runs == len(cases)


def test_full_public_scripted_panel_clusters_counterfactuals_and_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = public_cases()
    engine, _ = scripted_engine(monkeypatch, [_wire(case) for case in cases])
    direct = {case.task.id: evaluate_model(engine, case) for case in cases}
    conventional = {
        case.task.id: evaluate_control(case, EvaluationArm.CONVENTIONAL) for case in cases
    }
    report = compare_treatments(
        cases,
        Treatment("conventional", EvaluationArm.CONVENTIONAL),
        conventional,
        Treatment("worked-script", EvaluationArm.DIRECT),
        direct,
    )
    assert report.scores.clusters == len({case.scenario.cluster for case in cases})
    joint = report.scores.joint_scientific_correctness_treatment
    assert joint.successes == joint.denominator == len(cases)
    groups = {
        item.group_kind: item
        for item in report.scores.group_summaries
        if item.arm == "worked-script"
    }
    assert groups["counterfactual"].passing_groups == groups["counterfactual"].groups == 7
    assert groups["numeric"].passing_groups == groups["numeric"].groups == 6
    transfer = next(
        item
        for item in report.scores.structural_by_stratum
        if item.strata == (("structure", "public-transfer"),) and item.kind == "one_way"
    )
    assert transfer.eligible == 3
    assert dict(report.resources)["worked-script"].audited_runs == len(cases)


def test_offline_lora_targets_share_final_endpoints_even_when_worked_trace_is_wrong() -> None:
    case = environments()[0]
    solution = case.worked_solutions[0]
    wrong_steps = tuple(
        replace(step, result=replace(step.result, comparison=Comparison.LESS_THAN))
        if step.id == "momentum-law" and isinstance(step.result, Relation)
        else step
        for step in solution.steps
    )
    worked_raw = _json(_targets(replace(solution, steps=wrong_steps))[1]).decode()
    worked = evaluate_prediction(case, worked_raw, target=SupervisionArm.WORKED)
    answer = evaluate_prediction(case, _wire(case, worked=False), target=SupervisionArm.ANSWER_ONLY)
    report = compare_treatments(
        (case,),
        Treatment("answer-target", EvaluationArm.OFFLINE, SupervisionArm.ANSWER_ONLY),
        {case.task.id: answer},
        Treatment("worked-target", EvaluationArm.OFFLINE),
        {case.task.id: worked},
    ).scores
    assert worked.score.verifier_accepted is False
    assert worked.score.principal_joint_scientific_correctness is False
    assert worked.score.dimensions["mathematical_validity"].failures
    assert dict(report.metrics)["final_answer_joint_correctness"].paired_cluster_difference == 0
    assert report.joint_scientific_correctness_control.denominator == 0
    assert report.joint_scientific_correctness_treatment.denominator == 1


def test_empty_and_wrongly_typed_ledgers_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    case = environments()[0]
    engine, _ = scripted_engine(monkeypatch, [_wire(case)])
    genuine = evaluate_model(engine, case).inference
    assert genuine is not None
    empty = replace(
        genuine,
        status=InferenceStatus.REJECTED,
        reason="synthetic fabricated rejection",
        generations=(),
        generation_evidence=(),
        elapsed_seconds=0.01,
        solution=None,
        verification=None,
    )
    wrong_type = replace(genuine, generations=(cast(GenerationReceipt, object()),))
    wrong_ids = replace(
        genuine,
        generation_evidence=(
            replace(genuine.generation_evidence[0], output_token_ids=(cast(int, "bad-id"),)),
        ),
    )
    for mutated, stage in (
        (empty, "run-status"),
        (wrong_type, "generation-evidence"),
        (wrong_ids, "generation-evidence"),
    ):
        result = evaluate_receipt(case, mutated, engine.tokenizer, arm=EvaluationArm.DIRECT)
        assert result.receipt_audit is not None and result.receipt_audit.failure_stage == stage
        assert result.score.dimensions["receipt_integrity"].numerator == 0

    constrained = InferenceBudget(max_context_tokens=1)
    no_generation = evaluate_model(engine, case, budget=constrained)
    assert no_generation.inference is not None and not no_generation.inference.generations
    assert (
        no_generation.receipt_audit is not None and no_generation.receipt_audit.status == "audited"
    )


def test_runtime_comparison_never_counts_unbound_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    case = environments()[0]
    offline = evaluate_prediction(case, _wire(case), target=SupervisionArm.WORKED)
    forged = replace(offline, arm=EvaluationArm.DIRECT)
    control = Treatment("offline", EvaluationArm.OFFLINE)
    direct = Treatment("direct", EvaluationArm.DIRECT)
    report = compare_treatments(
        (case,), control, {case.task.id: offline}, direct, {case.task.id: forged}
    )
    assert report.treatments == (control, direct)
    score = report.scores.joint_scientific_correctness_treatment
    assert (score.successes, score.denominator) == (0, 1)
    assert dict(report.resources)["direct"].audited_runs == 0

    engine, _ = scripted_engine(monkeypatch, [_wire(case)])
    genuine = evaluate_model(engine, case)
    stale = replace(
        genuine, score=replace(genuine.score, principal_joint_scientific_correctness=False)
    )
    with pytest.raises(ValueError, match="does not bind its audited run"):
        compare_treatments((case,), control, {case.task.id: offline}, direct, {case.task.id: stale})
