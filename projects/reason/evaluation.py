"""C08 evaluation entry points for the public synthetic Reason environments."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from dynamislm.serialization import canonical_hash
from projects.reason.algebra import Polynomial, polynomial
from projects.reason.contracts import Quantity, ReasonTask, WorkedSolution
from projects.reason.environments import Environment, environments
from projects.reason.evaluation_controls import (
    always_answer,
    always_refuse,
    conventional_answer,
    method_card,
)
from projects.reason.evaluation_receipts import ReceiptAudit, audit_inference_receipt
from projects.reason.evaluation_scoring import (
    CaseScore,
    DimensionScore,
    parse_answer,
    polynomial_unit_signature,
    score_case,
)
from projects.reason.evaluation_statistics import EvaluationRow, EvaluationSummary, summarize_paired
from projects.reason.gguf_profile import PRIMARY_PROFILE, LocalGguf
from projects.reason.inference import (
    DEFAULT_BUDGET,
    GenerationEvidence,
    GenerationReceipt,
    InferenceBudget,
    InferenceStatus,
    RecordedInferenceResult,
    _run,
)
from projects.reason.inference_protocol import (
    InferenceArm,
    _strict_load,
    build_prompt,
    parse_response,
)
from projects.reason.inference_tools import ToolReceipt, ToolRequest, _expression
from projects.reason.sft import SupervisionArm
from projects.reason.supervision import _difficulty, _json
from projects.reason.supervision_structures import (
    VERSION,
    development_cases,
    require_public_case,
    training_cases,
    verify_case,
)
from projects.reason.verifier import _fraction

EVALUATION_VERSION = "reason-evaluation/1.0.0"
PUBLIC_NUMERIC_SEEDS = (943, 944)


class EvaluationArm(StrEnum):
    CONVENTIONAL = "conventional"
    ALWAYS_ANSWER = "always-answer"
    ALWAYS_REFUSE = "always-refuse"
    DIRECT = "direct"
    MATCHED_RETRIEVAL = "matched-retrieval"
    AUTONOMOUS = "autonomous"
    ORACLE = "oracle"
    OFFLINE = "offline-prediction"


_CONTROLS: dict[EvaluationArm, Callable[[Environment], str]] = {
    EvaluationArm.CONVENTIONAL: conventional_answer,
    EvaluationArm.ALWAYS_ANSWER: always_answer,
    EvaluationArm.ALWAYS_REFUSE: always_refuse,
}
_RUNTIME_ARMS = {
    EvaluationArm.DIRECT: InferenceArm.DIRECT,
    EvaluationArm.MATCHED_RETRIEVAL: InferenceArm.DIRECT,
    EvaluationArm.AUTONOMOUS: InferenceArm.AUTONOMOUS,
    EvaluationArm.ORACLE: InferenceArm.ORACLE,
}


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    case_hash: str
    arm: EvaluationArm
    target: SupervisionArm
    score: CaseScore
    receipt_audit: ReceiptAudit | None = None
    inference: RecordedInferenceResult | None = None
    retrieval_id: str | None = None
    declared_budget: InferenceBudget | None = None
    recorded_run_hash: str | None = None
    version: str = EVALUATION_VERSION


@dataclass(frozen=True, slots=True)
class Treatment:
    """Declaration fixed before producing a comparison arm's predictions."""

    label: str
    arm: EvaluationArm
    target: SupervisionArm = SupervisionArm.WORKED
    budget: InferenceBudget = DEFAULT_BUDGET

    def __post_init__(self) -> None:
        if (
            not isinstance(self.label, str)
            or not self.label.strip()
            or not isinstance(self.arm, EvaluationArm)
            or not isinstance(self.target, SupervisionArm)
            or not isinstance(self.budget, InferenceBudget)
        ):
            raise ValueError("invalid evaluation treatment")


@dataclass(frozen=True, slots=True)
class ResourceSummary:
    eligible_runs: int
    audited_runs: int
    generations: int
    tool_requests: int
    tool_executions: int
    prompt_tokens: int
    charged_output_tokens: int
    context_tokens: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class EvaluationComparison:
    treatments: tuple[Treatment, Treatment]
    panel_hash: str
    scores: EvaluationSummary
    resources: tuple[tuple[str, ResourceSummary], ...]


def public_cases() -> tuple[Environment, ...]:
    """Return the C02 anchors and variants plus the public C04 structures."""
    return (
        *training_cases(),
        *development_cases(),
        *(case for seed in PUBLIC_NUMERIC_SEEDS for case in environments(seed)),
    )


def _case_hash(case: Environment) -> str:
    return canonical_hash((case.scenario, case.task, case.reference, case.provenance))


def evaluate_control(case: Environment, arm: EvaluationArm) -> EvaluationResult:
    """Run a fixed control on the same public case used by model arms."""
    if not isinstance(arm, EvaluationArm) or arm not in _CONTROLS:
        raise ValueError("expected a conventional or fixed-response control")
    raw = _CONTROLS[arm](case)
    return EvaluationResult(
        _case_hash(case), arm, SupervisionArm.ANSWER_ONLY, score_case(case, raw, answer_only=True)
    )


def evaluate_prediction(
    case: Environment,
    raw: str | None,
    *,
    target: SupervisionArm,
    response_status: str = "complete",
) -> EvaluationResult:
    """Evaluate a supplied C04 output, with no inference or tool attribution."""
    require_public_case(case)
    if not isinstance(target, SupervisionArm):
        raise ValueError("expected a C04 target format")
    score = score_case(
        case, raw, answer_only=target is SupervisionArm.ANSWER_ONLY, response_status=response_status
    )
    return EvaluationResult(_case_hash(case), EvaluationArm.OFFLINE, target, score)


def _runtime_spec(
    case: Environment, arm: EvaluationArm, target: SupervisionArm
) -> tuple[
    InferenceArm,
    str | None,
    Callable[[ReasonTask, InferenceArm, tuple[ToolReceipt, ...]], str],
    Callable[[ReasonTask, InferenceArm, str], WorkedSolution | ToolRequest | None],
]:
    if (
        not isinstance(arm, EvaluationArm)
        or arm not in _RUNTIME_ARMS
        or not isinstance(target, SupervisionArm)
    ):
        raise ValueError("expected a model evaluation arm and C04 target format")
    card = method_card(case) if arm is EvaluationArm.MATCHED_RETRIEVAL else None
    if arm is EvaluationArm.MATCHED_RETRIEVAL and card is None:
        raise ValueError("no matched retrieval material for this case")

    def prompt(
        task: ReasonTask, runtime_arm: InferenceArm, history: tuple[ToolReceipt, ...]
    ) -> str:
        base = build_prompt(task, runtime_arm, history)
        if card is not None:
            projection = _strict_load(base)
            if not isinstance(projection, dict):
                raise ValueError("invalid Reason prompt projection")
            projection["method_card"] = {"id": card[0], "text": card[1]}
            return _json(projection).decode()
        if target is SupervisionArm.ANSWER_ONLY and runtime_arm is not InferenceArm.DIRECT:
            projection = _strict_load(base)
            if not isinstance(projection, dict):
                raise ValueError("invalid Reason prompt projection")
            projection["response_format"] = {
                "endpoints": "endpoint result map",
                "claims": "claim result list",
            }
            return _json(projection).decode()
        return base

    def parse(
        task: ReasonTask, runtime_arm: InferenceArm, raw: str
    ) -> WorkedSolution | ToolRequest | None:
        if target is SupervisionArm.WORKED:
            return parse_response(task, runtime_arm, raw)
        value = _strict_load(raw)
        if runtime_arm is InferenceArm.AUTONOMOUS and isinstance(value, dict) and "tool" in value:
            return parse_response(task, runtime_arm, raw)
        if not isinstance(value, dict) or set(value) != {"endpoints", "claims"}:
            raise ValueError("expected the C04 answer-only target")
        parse_answer(raw, answer_only=True)
        return None

    return _RUNTIME_ARMS[arm], card[0] if card else None, prompt, parse


def evaluate_model(
    engine: LocalGguf,
    case: Environment,
    *,
    arm: EvaluationArm = EvaluationArm.DIRECT,
    target: SupervisionArm = SupervisionArm.WORKED,
    budget: InferenceBudget = DEFAULT_BUDGET,
    oracle_requests: tuple[ToolRequest, ...] = (),
    before_generation: Callable[[int, str, tuple[int, ...], int], None] | None = None,
    after_generation: Callable[[GenerationReceipt, GenerationEvidence], None] | None = None,
) -> EvaluationResult:
    """Run one explicitly selected public case with the accepted inference runner."""
    require_public_case(case)
    runtime_arm, _, prompt, parse = _runtime_spec(case, arm, target)
    result = _run(
        engine,
        case.task,
        lambda solution: verify_case(case, solution),
        runtime_arm,
        budget,
        oracle_requests,
        record_evidence=True,
        prompt_builder=prompt,
        response_parser=parse,
        before_generation=before_generation,
        after_generation=after_generation,
    )
    assert isinstance(result, RecordedInferenceResult)
    return evaluate_receipt(
        case,
        result,
        engine.tokenizer,
        arm=arm,
        target=target,
        budget=budget,
        oracle_requests=oracle_requests,
    )


def evaluate_receipt(
    case: Environment,
    result: RecordedInferenceResult,
    tokenizer: Any,
    *,
    arm: EvaluationArm,
    target: SupervisionArm = SupervisionArm.WORKED,
    budget: InferenceBudget = DEFAULT_BUDGET,
    oracle_requests: tuple[ToolRequest, ...] = (),
) -> EvaluationResult:
    """Audit a recorded run against its declared treatment and score observable stages."""
    require_public_case(case)
    runtime_arm, card_id, prompt, parse = _runtime_spec(case, arm, target)
    audit = audit_inference_receipt(
        case.task,
        result,
        tokenizer,
        oracle_requests=oracle_requests,
        prompt_builder=prompt,
        response_parser=parse,
    )
    if result.arm is not runtime_arm or result.budget != budget:
        audit = replace(
            audit,
            status="rejected",
            failure_stage="run-identity",
            identity_hash=None,
            reason="inference receipt differs from the declared arm or budget",
        )
    elif audit.status == "audited" and not _verification_is_bound(case, result, parse):
        audit = replace(
            audit,
            status="rejected",
            failure_stage="verification-receipt",
            reason="terminal candidate or independent verification receipt differs on replay",
            identity_hash=None,
        )
    raw = None
    if audit.status == "audited":
        if (
            result.generations
            and result.generations[-1].finish_reason == "eos"
            and audit.candidate_outcomes[-1:] != ("control-token-candidate",)
            and result.status
            in {
                InferenceStatus.VERIFIED,
                InferenceStatus.REFUSAL,
                InferenceStatus.REJECTED,
                InferenceStatus.MALFORMED,
                InferenceStatus.ANSWER_ONLY,
            }
        ):
            raw = result.generation_evidence[-1].response_text
    status = (
        "truncated"
        if result.status is InferenceStatus.TRUNCATED
        else "malformed"
        if result.status is InferenceStatus.MALFORMED
        else "complete"
        if raw is not None
        else "incomplete"
    )
    score = score_case(
        case, raw, answer_only=target is SupervisionArm.ANSWER_ONLY, response_status=status
    )
    scored = dict(score.dimensions)
    scored["receipt_integrity"] = DimensionScore(int(audit.status == "audited"), 1)
    scored["autonomous_computational_reasoning"] = _autonomous_dimension(
        case, score, runtime_arm, audit
    )
    evaluated = EvaluationResult(
        _case_hash(case),
        arm,
        target,
        replace(score, dimensions=scored),
        audit,
        result,
        card_id,
        budget,
    )
    if audit.status == "audited":
        evaluated = replace(evaluated, recorded_run_hash=_record_hash(evaluated))
    return evaluated


def _record_hash(result: EvaluationResult) -> str:
    return canonical_hash(
        (
            result.case_hash,
            result.arm,
            result.target,
            result.score,
            result.receipt_audit,
            result.inference,
            result.retrieval_id,
            result.declared_budget,
            result.version,
        )
    )


def _verification_is_bound(
    case: Environment,
    result: RecordedInferenceResult,
    parse: Callable[[ReasonTask, InferenceArm, str], WorkedSolution | ToolRequest | None],
) -> bool:
    if result.status not in {
        InferenceStatus.VERIFIED,
        InferenceStatus.REFUSAL,
        InferenceStatus.REJECTED,
    }:
        return result.verification is None and (
            result.solution is None or result.status is InferenceStatus.BUDGET_EXHAUSTED
        )
    evidence = result.generation_evidence[-1] if result.generation_evidence else None
    if evidence is None or evidence.response_text is None:
        return (
            result.status is InferenceStatus.REJECTED
            and result.solution is None
            and result.verification is None
        )
    try:
        solution = parse(case.task, result.arm, evidence.response_text)
    except (ValueError, RecursionError):
        return False
    if not isinstance(solution, WorkedSolution) or solution != result.solution:
        return False
    try:
        receipt = verify_case(case, solution)
    except (ValueError, ArithmeticError, RecursionError):
        return result.status is InferenceStatus.REJECTED and result.verification is None
    status = (
        InferenceStatus.REFUSAL
        if any(claim.refusal is not None for claim in solution.claims)
        else InferenceStatus.VERIFIED
    )
    return result.status is status and result.verification == receipt


def _autonomous_dimension(
    case: Environment, score: CaseScore, runtime_arm: InferenceArm, audit: ReceiptAudit
) -> DimensionScore:
    if (
        runtime_arm is not InferenceArm.AUTONOMOUS
        or score.answer_only
        or not any(isinstance(endpoint.expected, Quantity) for endpoint in case.reference.endpoints)
    ):
        return DimensionScore(0, 0)
    return _score_tool_use(case, score, audit)


def _score_tool_use(case: Environment, score: CaseScore, audit: ReceiptAudit) -> DimensionScore:
    if audit.status != "audited" or not score.polynomial_unit_signatures:
        return DimensionScore(0, 1)
    values = {
        item.id: _fraction(item.value.magnitude)
        for item in case.task.inputs
        if isinstance(item.value, Quantity)
    }
    symbols: dict[str, Polynomial] = {key: {((key, 1),): _fraction(1)} for key in values}
    nonzero = frozenset(key for key, value in values.items() if value)
    matched = []
    for turn, receipt in zip(audit.tool_turns, audit.replayed_tools, strict=True):
        request = turn.request
        if (
            turn.outcome != "executed-replayed"
            or receipt.operation != "calculate"
            or request is None
            or not isinstance(request.payload, dict)
            or not isinstance(receipt.result, Quantity)
        ):
            continue
        expression = _expression(request.payload["expression"], [0])
        signature = polynomial_unit_signature(
            polynomial(expression, symbols, nonzero), receipt.result.unit
        )
        if signature in score.polynomial_unit_signatures.values():
            matched.append(f"tool-turn-{receipt.turn}")
    return DimensionScore(int(bool(matched)), 1, tuple(matched))


def evaluation_row(case: Environment, result: EvaluationResult, *, label: str) -> EvaluationRow:
    """Bind scores to reviewed metadata for cluster-aware comparisons."""
    require_public_case(case)
    if result.case_hash != _case_hash(case):
        raise ValueError("evaluation result does not bind the supplied case")
    score = result.score
    if result.arm in _RUNTIME_ARMS and (
        result.receipt_audit is None or result.receipt_audit.status != "audited"
    ):
        score = _runtime_failure(case, result.arm, result.target)
    elif result.receipt_audit is not None and result.receipt_audit.status == "audited":
        inference = result.inference
        if (
            inference is None
            or inference.arm is not _RUNTIME_ARMS.get(result.arm)
            or inference.task_hash != canonical_hash(case.task)
            or inference.profile_hash != PRIMARY_PROFILE.identity
            or result.declared_budget != inference.budget
            or result.recorded_run_hash != _record_hash(result)
        ):
            raise ValueError("evaluation score does not bind its audited run")
    scenario = case.scenario
    reviewed = (
        (*training_cases(), *development_cases())
        if scenario.version == VERSION
        else environments(scenario.seed)
    )
    reference_trace = next(item for item in reviewed if item.scenario == scenario).worked_solutions[
        0
    ]
    checked = verify_case(case, reference_trace)
    _, difficulty = _difficulty(reference_trace, checked.verified_steps)
    strata = (
        ("difficulty", difficulty),
        (
            "numerical",
            "unvaried"
            if scenario.version == VERSION
            else "anchor"
            if scenario.seed is None
            else "substitution",
        ),
        ("structure", "public-transfer" if scenario.version == VERSION else "c02"),
    )
    dimensions = dict(score.dimensions)
    dimensions.setdefault("autonomous_computational_reasoning", DimensionScore(0, 0))
    dimensions.setdefault("receipt_integrity", DimensionScore(0, 0))
    outcomes = {
        key: (item.numerator, item.denominator) if item.denominator else None
        for key, item in dimensions.items()
    }
    joint = score.principal_joint_scientific_correctness
    outcomes["joint_scientific_correctness"] = None if joint is None else (int(joint), 1)
    counterfactual_size = {"cmj-inverse": 2, "longitudinal": 3, "shared-calibration": 2}.get(
        scenario.family, 1
    )
    is_numeric_variant = scenario.version != VERSION and (
        scenario.seed is None or scenario.seed in PUBLIC_NUMERIC_SEEDS
    )
    numeric_ids = {
        item.id for item in case.reference.endpoints if isinstance(item.expected, Quantity)
    }
    endpoint_checks = set(score.dimensions["endpoint_correctness"].observations)
    final = score.dimensions["final_answer_joint_correctness"]
    transport = (
        result.inference.status.value
        if result.inference is not None and isinstance(result.inference.status, InferenceStatus)
        else None
    )
    status = (
        "invalid-receipt"
        if result.receipt_audit is not None and result.receipt_audit.status != "audited"
        else score.response_status
        if score.response_status != "complete"
        else transport or "complete"
    )
    return EvaluationRow(
        case_id=case.task.id,
        cluster_id=scenario.cluster,
        arm=label,
        strata=strata,
        counterfactual_group=f"{scenario.family}/{scenario.seed}",
        counterfactual_contract=scenario.family,
        expected_group_members=counterfactual_size,
        outcomes=tuple(sorted(outcomes.items())),
        outcome_status=status,
        completed=score.response_status == "complete",
        transport_status=transport,
        receipt_failure_stage=result.receipt_audit.failure_stage if result.receipt_audit else None,
        counterfactual_pass=bool(final.numerator)
        if counterfactual_size > 1 and score.response_status == "complete"
        else None,
        numeric_group=f"{scenario.family}/{scenario.archetype}"
        if is_numeric_variant and numeric_ids
        else "",
        expected_numeric_members=len(PUBLIC_NUMERIC_SEEDS) + 1
        if is_numeric_variant and numeric_ids
        else 0,
        numeric_pass=all(f"endpoint:{key}" in endpoint_checks for key in numeric_ids)
        if is_numeric_variant and numeric_ids and numeric_ids <= score.answer_endpoints.keys()
        else None,
    )


def compare_treatments(
    cases: tuple[Environment, ...],
    control: Treatment,
    control_results: Mapping[str, EvaluationResult],
    treatment: Treatment,
    treatment_results: Mapping[str, EvaluationResult],
) -> EvaluationComparison:
    """Score a predeclared paired panel, including absent predictions as failures."""
    ids = {case.task.id for case in cases}
    if len(ids) != len(cases) or (set(control_results) | set(treatment_results)) - ids:
        raise ValueError("comparison requires a unique case inventory and declared result IDs")
    if EvaluationArm.MATCHED_RETRIEVAL in {control.arm, treatment.arm} and (
        {control.arm, treatment.arm} != {EvaluationArm.DIRECT, EvaluationArm.MATCHED_RETRIEVAL}
        or control.target is not treatment.target
        or control.budget != treatment.budget
    ):
        raise ValueError(
            "matched retrieval requires a direct control with the same target and budget"
        )
    rows = []
    for arm, results in ((control, control_results), (treatment, treatment_results)):
        target = SupervisionArm.ANSWER_ONLY if arm.arm in _CONTROLS else arm.target
        for case in cases:
            result = results.get(case.task.id)
            if result is None:
                score = score_case(
                    case,
                    None,
                    answer_only=target is SupervisionArm.ANSWER_ONLY,
                    response_status="incomplete",
                )
                result = EvaluationResult(_case_hash(case), arm.arm, target, score)
            elif (
                result.arm is not arm.arm
                or result.target is not target
                or (result.declared_budget is not None and result.declared_budget != arm.budget)
            ):
                raise ValueError("result does not match the declared treatment")
            rows.append(evaluation_row(case, result, label=arm.label))
    return EvaluationComparison(
        (control, treatment),
        canonical_hash(tuple(sorted((case.task.id, _case_hash(case)) for case in cases))),
        summarize_paired(rows, control_arm=control.label, treatment_arm=treatment.label),
        (
            (control.label, _resources(control, control_results, len(cases))),
            (treatment.label, _resources(treatment, treatment_results, len(cases))),
        ),
    )


def _runtime_failure(case: Environment, arm: EvaluationArm, target: SupervisionArm) -> CaseScore:
    score = score_case(case, None, answer_only=target is SupervisionArm.ANSWER_ONLY)
    dimensions = dict(score.dimensions)
    dimensions["receipt_integrity"] = DimensionScore(0, 1)
    if (
        arm is EvaluationArm.AUTONOMOUS
        and target is SupervisionArm.WORKED
        and any(isinstance(item.expected, Quantity) for item in case.reference.endpoints)
    ):
        dimensions["autonomous_computational_reasoning"] = DimensionScore(0, 1)
    return replace(score, dimensions=dimensions)


def _resources(
    treatment: Treatment, results: Mapping[str, EvaluationResult], cases: int
) -> ResourceSummary:
    audited = [
        result.receipt_audit
        for result in results.values()
        if result.receipt_audit is not None and result.receipt_audit.status == "audited"
    ]
    return ResourceSummary(
        cases if treatment.arm in _RUNTIME_ARMS else 0,
        len(audited),
        sum(item.audited_generations for item in audited),
        sum(len(item.tool_turns) for item in audited),
        sum(turn.outcome == "executed-replayed" for item in audited for turn in item.tool_turns),
        sum(item.prompt_tokens for item in audited),
        sum(item.charged_output_tokens for item in audited),
        sum(item.context_tokens for item in audited),
        sum(item.elapsed_seconds for item in audited),
    )
