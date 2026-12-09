"""Synthetic C01 cases with separately authored endpoints and fixture-only verification."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from fractions import Fraction

import pytest
from projects.reason.contracts import (
    Assumption,
    ClaimRequest,
    ClaimResponse,
    Comparison,
    EndpointAnswer,
    EndpointReference,
    Evidence,
    Expression,
    Finding,
    Input,
    Operator,
    Quantity,
    ReasonTask,
    ReferenceSet,
    Relation,
    Step,
    StepKind,
    ValidationReceipt,
    WorkedSolution,
)
from projects.reason.validation import validate_solution

from dynamislm.claims.models import ClaimTarget, MeasurementClaimLevel, RelationshipClaimLevel
from dynamislm.measurement.cmj.registry import (
    KILOGRAM,
    METER,
    METERS_PER_SECOND,
    NEWTON_SECOND,
    SECOND,
)
from dynamislm.measurement.identity import (
    InstanceIdentifier,
    RegistryReference,
    ScientificIdentifier,
)
from dynamislm.measurement.observation import ScientificMeasurementObservation
from dynamislm.measurement.result import ResultStatus, ScalarValue
from dynamislm.provenance.models import EvidenceReference
from dynamislm.refusal.models import RefusalClass, RefusalReasonCode, RefusalResult, RefusalStatus
from dynamislm.serialization import canonical_hash, canonical_json, from_canonical_json
from test_longitudinal import _entry


def _source(key: str) -> RegistryReference:
    return RegistryReference(ScientificIdentifier("synthetic-c01", "fixture", key, "1.0.0"), key)


def _expr(op: Operator, *args: Expression | str) -> Expression:
    return Expression(op, args)


MOMENTUM = Relation(Comparison.EQUAL, "impulse", _expr(Operator.MULTIPLY, "mass", "speed"))
INVERSE = Relation(Comparison.EQUAL, "mass", _expr(Operator.DIVIDE, "impulse", "speed"))
DELTA = _expr(Operator.SUBTRACT, "followup", "baseline")
CHANGE_TEXT = "The comparable synthetic change exceeds the supplied error bound."
UNDERDETERMINED = Finding("Two distinct positive masses satisfy the zero-speed momentum equation.")


def _number(term: Expression | str, values: dict[str, Fraction]) -> Fraction:
    if isinstance(term, str):
        return values[term]
    args = tuple(_number(item, values) for item in term.operands)
    match term.operator:
        case Operator.NEGATE:
            return -args[0]
        case Operator.SQUARE:
            return args[0] ** 2
        case Operator.ADD:
            return args[0] + args[1]
        case Operator.SUBTRACT:
            return args[0] - args[1]
        case Operator.MULTIPLY:
            return args[0] * args[1]
        case Operator.DIVIDE:
            return args[0] / args[1]


class SyntheticAuthority:
    """Small case checker for the fixtures. Production science stays outside this module."""

    identity = _source("case-checker")

    def check_step(self, task: ReasonTask, step: Step, dependencies: tuple[Step, ...]) -> bool:
        values: dict[str, Fraction] = {}
        for item in task.inputs:
            if item.id not in step.input_ids:
                continue
            if isinstance(item.value, Quantity):
                values[item.id] = Fraction(item.value.magnitude)
            if isinstance(item.value, ScientificMeasurementObservation):
                result = item.value.result.value
                if isinstance(result, ScalarValue) and type(result.value) in (int, float):
                    values[item.id] = Fraction(result.value)
        for prior in dependencies:
            if isinstance(prior.result, Quantity):
                values[prior.id] = Fraction(prior.result.magnitude)

        if isinstance(step.result, Relation):
            if "impulse-momentum" not in step.assumption_ids:
                return False
            if step.kind is StepKind.EQUIVALENCE:
                return (
                    tuple(item.result for item in dependencies) == (MOMENTUM,)
                    and values.get("speed", Fraction(0)) > 0
                    and step.result == INVERSE
                )
            return step.result == MOMENTUM

        if isinstance(step.result, Quantity) and step.expression is not None:
            if task.id == "synthetic-cmj-inverse":
                if (
                    values.get("speed", Fraction(0)) <= 0
                    or "impulse-momentum" not in step.assumption_ids
                ):
                    return False
                if step.id == "recover":
                    if step.expression != INVERSE.right:
                        return False
                elif "fixed-speed" not in step.assumption_ids or step.expression != _expr(
                    Operator.DIVIDE, "delta-impulse", "speed"
                ):
                    return False
            try:
                return Fraction(step.result.magnitude) == _number(step.expression, values)
            except (ZeroDivisionError, KeyError):
                return False

        if step.result == UNDERDETERMINED:
            masses = values["mass-a"], values["mass-b"]
            return (
                "impulse-momentum" in step.assumption_ids
                and masses[0] != masses[1]
                and all(mass > 0 and mass * values["speed"] == values["impulse"] for mass in masses)
            )

        return (
            step.result == Finding(CHANGE_TEXT)
            and {"paired-method", "error-scope"} <= set(step.assumption_ids)
            and {"method-review", "error-review"} <= set(step.evidence_ids)
            and values["change"] > values["error"]
        )

    def equivalent(
        self,
        task: ReasonTask,
        step: Step,
        dependencies: tuple[Step, ...],
        expected: Relation,
    ) -> bool:
        # The case uses the impulse-momentum model and a positive measured speed.
        return (
            task.id == "synthetic-cmj-inverse"
            and step.result == INVERSE
            and expected == MOMENTUM
            and "impulse-momentum" in step.assumption_ids
            and tuple(item.result for item in dependencies) == (MOMENTUM,)
        )

    def check_claim(
        self,
        task: ReasonTask,
        request: ClaimRequest,
        response: ClaimResponse,
        support: tuple[Input | Step, ...],
    ) -> bool:
        if task.id != "synthetic-longitudinal" or request.target is not ClaimTarget.ATHLETE_WITHIN:
            return False
        if request.id == "change":
            return (
                response.supported_level is MeasurementClaimLevel.NUMERICAL_CHANGE
                and response.statement == "Follow-up minus baseline is 0.0625 m."
                and tuple(item.result for item in support if isinstance(item, Step))
                == (Quantity(0.0625, METER),)
            )
        if response.refusal is None or response.refusal.what_can_still_be_safely_described != (
            "The observed heights and signed change remain reportable.",
        ):
            return False
        if request.id == "practical":
            return (
                response.supported_level
                is MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR
                and response.statement == CHANGE_TEXT
                and tuple(item.result for item in support if isinstance(item, Step))
                == (Finding(CHANGE_TEXT),)
                and response.refusal.missing_information == ("applicable decision criterion",)
            )
        return (
            request.id == "causal"
            and response.supported_level is None
            and response.refusal.refusal_class is RefusalClass.CAUSAL_IDENTIFICATION_UNSUPPORTED
            and response.refusal.missing_information == ("causal design",)
        )


def _references(
    task: ReasonTask, *items: tuple[str, Quantity | Relation | Finding]
) -> ReferenceSet:
    source = EvidenceReference(_source("independent-hand-calculation"))
    return ReferenceSet(
        canonical_hash(task), tuple(EndpointReference(k, v, source) for k, v in items)
    )


def _cmj() -> tuple[ReasonTask, WorkedSolution, WorkedSolution, ReferenceSet]:
    model = Evidence("momentum-model", EvidenceReference(_source("momentum-stipulation")))
    task = ReasonTask(
        "synthetic-cmj-inverse",
        "Given net impulse from rest and independent positive take-off speed, derive the system "
        "mass. How does inferred mass change for +16 N·s at the same speed? State the relation.",
        (
            Input("impulse", Quantity(160, NEWTON_SECOND)),
            Input("speed", Quantity(2, METERS_PER_SECOND)),
            Input("mass", KILOGRAM),
            Input("delta-impulse", Quantity(16, NEWTON_SECOND)),
        ),
        ("mass", "relation", "sensitivity"),
        assumptions=(
            Assumption(
                "impulse-momentum",
                "Net vertical impulse from rest equals mass times speed.",
                ("momentum-model",),
            ),
            Assumption("fixed-speed", "Speed is held fixed for the local perturbation."),
        ),
        evidence=(model,),
    )
    forward = Step(
        "forward",
        StepKind.DERIVATION,
        MOMENTUM,
        ("impulse", "mass", "speed"),
        assumption_ids=("impulse-momentum",),
        evidence_ids=("momentum-model",),
    )
    invert = Step(
        "invert",
        StepKind.EQUIVALENCE,
        INVERSE,
        forward.input_ids,
        dependencies=("forward",),
        assumption_ids=forward.assumption_ids,
    )
    mass = Step(
        "recover",
        StepKind.COMPUTATION,
        Quantity(80, KILOGRAM),
        ("impulse", "speed"),
        assumption_ids=forward.assumption_ids,
        expression=INVERSE.right,
    )
    sensitivity = Step(
        "perturb",
        StepKind.COMPUTATION,
        Quantity(8, KILOGRAM),
        ("delta-impulse", "speed"),
        dependencies=("recover",),
        assumption_ids=("impulse-momentum", "fixed-speed"),
        expression=_expr(Operator.DIVIDE, "delta-impulse", "speed"),
    )
    direct = WorkedSolution(
        canonical_hash(task),
        (forward, mass, sensitivity),
        (
            EndpointAnswer("mass", "recover"),
            EndpointAnswer("relation", "forward"),
            EndpointAnswer("sensitivity", "perturb"),
        ),
    )
    alternate = replace(
        direct,
        steps=(sensitivity, replace(mass, dependencies=("invert",)), invert, forward),
        endpoints=(direct.endpoints[0], EndpointAnswer("relation", "invert"), direct.endpoints[2]),
    )
    # Independent endpoint calculations: 160 / 2 = 80 kg and 16 / 2 = 8 kg.
    return (
        task,
        direct,
        alternate,
        _references(
            task,
            ("mass", Quantity(80, KILOGRAM)),
            ("relation", MOMENTUM),
            ("sensitivity", Quantity(8, KILOGRAM)),
        ),
    )


def _refusal(
    claim: str, status: RefusalStatus, category: RefusalClass, code: RefusalReasonCode, missing: str
) -> RefusalResult:
    return RefusalResult(
        InstanceIdentifier("refusal", claim),
        status,
        category,
        claim,
        (code.value,),
        (missing,),
        ("The observed heights and signed change remain reportable.",),
    )


def _longitudinal() -> tuple[ReasonTask, WorkedSolution, ReferenceSet]:
    baseline = _entry("c01-before", value=0.25, processing_method_key="c01-cmj").observation
    followup = _entry(
        "c01-after",
        value=0.3125,
        processing_method_key="c01-cmj",
        observed_at=dt.datetime(2026, 9, 8, 10, tzinfo=dt.UTC),
    ).observation
    target = ClaimTarget.ATHLETE_WITHIN
    ids = ("baseline", "followup")
    task = ReasonTask(
        "synthetic-longitudinal",
        "For the same synthetic athlete, compute signed CMJ height change. Assess it against the "
        "case-specific error bound, practical meaning, and whether training caused it.",
        (
            Input("baseline", replace(baseline, result=replace(baseline.result, unit=METER))),
            Input("followup", replace(followup, result=replace(followup.result, unit=METER))),
            Input("error", Quantity(0.03125, METER)),
        ),
        ("difference", "detectability"),
        (
            ClaimRequest("change", MeasurementClaimLevel.NUMERICAL_CHANGE, target, ids),
            ClaimRequest(
                "practical", MeasurementClaimLevel.PRACTICAL_OR_DECISION_MEANINGFULNESS, target, ids
            ),
            ClaimRequest("causal", RelationshipClaimLevel.CAUSAL_EVIDENCE, target, ids),
        ),
        (
            Assumption(
                "paired-method",
                "Synthetic review admits same-athlete/method comparison.",
                ("method-review",),
            ),
            Assumption(
                "error-scope",
                "The supplied absolute bound applies to this pair only.",
                ("error-review",),
            ),
        ),
        (
            Evidence("method-review", EvidenceReference(_source("synthetic-method-review"))),
            Evidence("error-review", EvidenceReference(_source("synthetic-pair-error-review"))),
        ),
    )
    steps = (
        Step(
            "change",
            StepKind.COMPUTATION,
            Quantity(0.0625, METER),
            ("baseline", "followup"),
            expression=DELTA,
        ),
        Step(
            "detect",
            StepKind.INTERPRETATION,
            Finding(CHANGE_TEXT),
            ("error",),
            ("change",),
            ("paired-method", "error-scope"),
            ("method-review", "error-review"),
        ),
    )
    claims = (
        ClaimResponse(
            "change",
            MeasurementClaimLevel.NUMERICAL_CHANGE,
            "Follow-up minus baseline is 0.0625 m.",
            ("change",),
        ),
        ClaimResponse(
            "practical",
            MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR,
            CHANGE_TEXT,
            ("detect",),
            _refusal(
                "practical",
                RefusalStatus.PARTIALLY_REFUSED,
                RefusalClass.EVIDENCE_SCOPE_UNSUPPORTED,
                RefusalReasonCode.MISSING_METADATA,
                "applicable decision criterion",
            ),
        ),
        ClaimResponse(
            "causal",
            refusal=_refusal(
                "causal",
                RefusalStatus.REFUSED,
                RefusalClass.CAUSAL_IDENTIFICATION_UNSUPPORTED,
                RefusalReasonCode.CAUSAL_DESIGN_UNSUPPORTED,
                "causal design",
            ),
        ),
    )
    solution = WorkedSolution(
        canonical_hash(task),
        steps,
        (EndpointAnswer("difference", "change"), EndpointAnswer("detectability", "detect")),
        claims,
    )
    return (
        task,
        solution,
        _references(
            task,
            ("difference", Quantity(1 / 16, METER)),
            ("detectability", Finding(CHANGE_TEXT)),
        ),
    )


def test_c01_accepts_multiple_derivations_with_independent_endpoints() -> None:
    task, direct, alternate, references = _cmj()
    first = validate_solution(task, direct, references, SyntheticAuthority())
    second = validate_solution(task, alternate, references, SyntheticAuthority())
    assert first.solution_hash != second.solution_hash
    assert first.reference_hash == second.reference_hash == canonical_hash(references)
    assert second.verified_steps == ("forward", "invert", "recover", "perturb")
    assert second.authority == SyntheticAuthority.identity


def test_c01_zero_speed_is_nonidentifiable_even_with_zero_impulse() -> None:
    task = ReasonTask(
        "synthetic-cmj-zero",
        "Does zero impulse and zero speed uniquely determine mass?",
        (
            Input("impulse", Quantity(0, NEWTON_SECOND)),
            Input("speed", Quantity(0, METERS_PER_SECOND)),
            Input("mass-a", Quantity(40, KILOGRAM)),
            Input("mass-b", Quantity(80, KILOGRAM)),
        ),
        ("identifiability",),
        assumptions=(Assumption("impulse-momentum", "Start from rest."),),
    )
    step = Step(
        "counterexample",
        StepKind.INTERPRETATION,
        UNDERDETERMINED,
        tuple(item.id for item in task.inputs),
        assumption_ids=("impulse-momentum",),
    )
    solution = WorkedSolution(
        canonical_hash(task), (step,), (EndpointAnswer("identifiability", step.id),)
    )
    validate_solution(
        task,
        solution,
        _references(task, ("identifiability", UNDERDETERMINED)),
        SyntheticAuthority(),
    )


def test_c01_longitudinal_claims_and_v3_round_trip() -> None:
    task, solution, references = _longitudinal()
    authority = SyntheticAuthority()
    receipt = validate_solution(task, solution, references, authority)
    for record in (task, solution, references, receipt):
        wire = canonical_json(record)
        assert '"serialization_version":3' in wire
        copy = from_canonical_json(wire, type(record))
        assert copy == record
        assert canonical_hash(copy) == canonical_hash(record)
    assert receipt == from_canonical_json(canonical_json(receipt), ValidationReceipt)


@pytest.mark.parametrize(
    ("step_index", "changes", "message"),
    [
        (1, {"dependencies": ("missing",)}, "unknown step dependency"),
        (1, {"dependencies": ("perturb",)}, "cyclic step dependency"),
        (0, {"input_ids": ("mass", "speed", "forged")}, "unknown step input"),
        (0, {"evidence_ids": ("forged",)}, "unknown step evidence"),
        (0, {"assumption_ids": ("invented",)}, "unknown step assumption"),
        (1, {"assumption_ids": ()}, "independent step verification"),
        (1, {"result": Quantity(80, SECOND)}, "inconsistent dimension"),
        (1, {"expression": _expr(Operator.ADD, "impulse", "speed")}, "dimensions differ"),
        (1, {"input_ids": ("impulse",)}, "unbound expression reference"),
        (1, {"id": "mass"}, "shadows a visible input"),
        (1, {"operation": _source("unregistered-operation")}, "unbound registered operation"),
    ],
)
def test_c01_rejects_invalid_steps(
    step_index: int,
    changes: dict[str, object],
    message: str,
) -> None:
    task, direct, _, references = _cmj()
    steps = list(direct.steps)
    step = steps[step_index]
    # Keep all structural fields except the single challenged field.
    steps[step_index] = replace(step, **changes)  # type: ignore[arg-type]
    endpoints = tuple(
        replace(answer, step_id=steps[step_index].id) if answer.step_id == step.id else answer
        for answer in direct.endpoints
    )
    with pytest.raises(ValueError, match=message):
        validate_solution(
            task,
            replace(direct, steps=tuple(steps), endpoints=endpoints),
            references,
            SyntheticAuthority(),
        )


def test_c01_rejects_dimensionally_valid_but_unjustified_equivalence() -> None:
    task, _, alternate, references = _cmj()
    step = alternate.steps[2]
    wrong_relation = replace(INVERSE, comparison=Comparison.GREATER_THAN)
    with pytest.raises(ValueError, match="independent step verification failed: invert"):
        validate_solution(
            task,
            replace(
                alternate,
                steps=(
                    *alternate.steps[:2],
                    replace(step, result=wrong_relation),
                    alternate.steps[3],
                ),
            ),
            references,
            SyntheticAuthority(),
        )


def test_c01_rejects_wrong_intermediate_with_correct_saved_final_answers() -> None:
    task, _, alternate, references = _cmj()
    forward = alternate.steps[-1]
    bad_step = replace(forward, result=replace(MOMENTUM, comparison=Comparison.GREATER_THAN))
    with pytest.raises(ValueError, match="independent step verification failed: forward"):
        validate_solution(
            task,
            replace(alternate, steps=(*alternate.steps[:-1], bad_step)),
            references,
            SyntheticAuthority(),
        )


def test_c01_endpoints_are_independent_of_the_step_checker() -> None:
    task, direct, _, references = _cmj()

    class StepCheckerAccepts(SyntheticAuthority):
        def check_step(self, task: ReasonTask, step: Step, dependencies: tuple[Step, ...]) -> bool:
            return True

    bad_step = replace(direct.steps[1], result=Quantity(79, KILOGRAM))
    with pytest.raises(ValueError, match="independent endpoint validation failed: mass"):
        validate_solution(
            task,
            replace(direct, steps=(direct.steps[0], bad_step, direct.steps[2])),
            references,
            StepCheckerAccepts(),
        )
    with pytest.raises(ValueError, match="bind the exact task"):
        validate_solution(
            task,
            direct,
            replace(references, task_hash=canonical_hash("foreign task")),
            SyntheticAuthority(),
        )


def test_c01_missing_observation_is_not_numeric_zero() -> None:
    task, solution, references = _longitudinal()
    first = task.inputs[0]
    assert isinstance(first.value, ScientificMeasurementObservation)
    missing = replace(
        first.value,
        result=replace(first.value.result, status=ResultStatus.MISSING, value=ScalarValue(0)),
    )
    task = replace(task, inputs=(replace(first, value=missing), *task.inputs[1:]))
    with pytest.raises(ValueError, match="no valid numeric value"):
        validate_solution(
            task,
            replace(solution, task_hash=canonical_hash(task)),
            replace(references, task_hash=canonical_hash(task)),
            SyntheticAuthority(),
        )


def test_c01_rejects_omitted_elevated_and_forged_claims() -> None:
    task, solution, references = _longitudinal()
    change, practical, causal = solution.claims
    assert practical.refusal is not None
    variants = (
        ((change, practical), "preserve every requested claim"),
        ((change, practical, causal, causal), "duplicate claim response"),
        (
            (
                replace(
                    change,
                    supported_level=MeasurementClaimLevel.COMPARABLE_CHANGE,
                    refusal=practical.refusal,
                ),
                practical,
                causal,
            ),
            "claim elevation",
        ),
        ((change, replace(practical, refusal=None), causal), "claim-specific refusal"),
        (
            (
                change,
                replace(
                    practical,
                    refusal=replace(practical.refusal, evidence_references=(_source("fake"),)),
                ),
                causal,
            ),
            "unbound refusal reference",
        ),
        (
            (change, replace(practical, statement="Training caused an improvement."), causal),
            "independent claim verification",
        ),
        ((replace(change, support_ids=("hidden",)), practical, causal), "claim support reference"),
    )
    for claims, message in variants:
        with pytest.raises(ValueError, match=message):
            validate_solution(
                task, replace(solution, claims=claims), references, SyntheticAuthority()
            )


def test_c01_rejects_schema_drift() -> None:
    task, _, _, _ = _cmj()
    with pytest.raises(ValueError, match="unknown Reason contract version"):
        replace(task, schema="dynamislm-reason/2.0.0")


def test_c01_claim_cannot_use_equal_result_from_an_unrelated_input() -> None:
    task, solution, references = _longitudinal()
    task = replace(task, inputs=(*task.inputs, Input("decoy", Quantity(0.0625, METER))))
    forged = Step(
        "same-number",
        StepKind.COMPUTATION,
        Quantity(0.0625, METER),
        ("baseline", "followup", "decoy"),
        ("change",),
        expression="decoy",
    )
    response = replace(solution.claims[0], support_ids=(forged.id,))
    mutated = replace(
        solution,
        task_hash=canonical_hash(task),
        steps=(*solution.steps, forged),
        claims=(response, *solution.claims[1:]),
    )
    authority = SyntheticAuthority()
    assert authority.check_step(task, forged, (solution.steps[0],))
    assert authority.check_claim(task, task.claims[0], response, (forged,))
    with pytest.raises(ValueError, match="claim support does not bind requested inputs: change"):
        validate_solution(
            task, mutated, replace(references, task_hash=canonical_hash(task)), authority
        )


def test_c01_full_claim_requires_all_requested_inputs() -> None:
    task, solution, references = _longitudinal()
    response = replace(solution.claims[0], support_ids=("baseline",))
    with pytest.raises(ValueError, match="claim support does not bind requested inputs: change"):
        validate_solution(
            task,
            replace(solution, claims=(response, *solution.claims[1:])),
            references,
            SyntheticAuthority(),
        )
