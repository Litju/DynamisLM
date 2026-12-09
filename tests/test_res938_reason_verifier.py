from __future__ import annotations

from dataclasses import replace
from typing import TypedDict, Unpack

import pytest
from projects.reason.contracts import (
    EndpointAnswer,
    Expression,
    Finding,
    Operator,
    Quantity,
    Relation,
    Step,
    StepKind,
    WorkedSolution,
)
from projects.reason.environments import Environment, environments
from projects.reason.scientific_policy import op
from projects.reason.validation import validate_solution
from projects.reason.verifier import NUMERIC_POLICY_VERSION, verify_environment

from dynamislm.claims.models import MeasurementClaimLevel
from dynamislm.measurement.cmj.registry import KILOGRAM, METER
from dynamislm.serialization import canonical_hash


class _StepChanges(TypedDict, total=False):
    result: Quantity | Relation | Finding
    expression: Expression | str
    input_ids: tuple[str, ...]
    dependencies: tuple[str, ...]


def _edit(case: Environment, step_id: str, **changes: Unpack[_StepChanges]) -> WorkedSolution:
    solution = case.worked_solutions[0]
    return replace(
        solution,
        steps=tuple(
            replace(step, **changes) if step.id == step_id else step for step in solution.steps
        ),
    )


@pytest.mark.parametrize("seed", [None, *range(24), 98321, 2**64 - 1])
def test_all_c02_archetypes_replay_without_authored_trace_access(seed: int | None) -> None:
    for case in environments(seed):
        private_trace_free = replace(case, worked_solutions=())
        for solution in case.worked_solutions:
            receipt = verify_environment(private_trace_free, solution)
            assert receipt.solution_hash == canonical_hash(solution)
            assert receipt.reference_hash == canonical_hash(case.reference)
            assert receipt.authority.reference_ids == (NUMERIC_POLICY_VERSION,)


def test_unseen_forward_derivation_with_arbitrary_step_ids_and_order() -> None:
    case = environments()[0]
    reference = case.reference.endpoints
    assert isinstance(reference[2].expected, Relation)
    speed, height = reference[0].expected, reference[1].expected
    assert isinstance(speed, Quantity) and isinstance(height, Quantity)
    # Divide the windows separately before summing and use the cross-multiplied law.
    part = Step(
        "negative-window",
        StepKind.COMPUTATION,
        Quantity(-0.6, speed.unit),
        ("early", "mass"),
        assumption_ids=("rest",),
        expression=op(Operator.DIVIDE, "early", "mass"),
    )
    total = Step(
        "joined",
        StepKind.COMPUTATION,
        speed,
        ("late", "mass"),
        (part.id,),
        expression=op(Operator.ADD, op(Operator.DIVIDE, "late", "mass"), part.id),
    )
    apex = Step(
        "answer-apex",
        StepKind.COMPUTATION,
        height,
        ("two", "gravity"),
        (total.id,),
        ("ballistic",),
        expression=op(
            Operator.DIVIDE,
            op(Operator.MULTIPLY, total.id, total.id),
            op(Operator.MULTIPLY, "gravity", "two"),
        ),
    )
    law = Step(
        "equation-conclusion",
        StepKind.DERIVATION,
        reference[2].expected,
        ("early", "late", "two", "gravity", "mass", "rise"),
        assumption_ids=("rest", "ballistic"),
    )
    novel = WorkedSolution(
        canonical_hash(case.task),
        (apex, law, total, part),
        (
            EndpointAnswer("speed", total.id),
            EndpointAnswer("height", apex.id),
            EndpointAnswer("law", law.id),
        ),
    )
    receipt = verify_environment(replace(case, worked_solutions=()), novel)
    assert novel not in case.worked_solutions
    assert receipt.verified_steps.index(part.id) < receipt.verified_steps.index(total.id)


def test_unseen_composition_via_factoring() -> None:
    case = environments()[-1]
    solution = case.worked_solutions[0]
    a, b = "baseline-impulse", "followup-impulse"
    numerator = op(Operator.MULTIPLY, op(Operator.SUBTRACT, b, a), op(Operator.ADD, b, a))
    denominator = op(
        Operator.MULTIPLY,
        op(Operator.SQUARE, "mass"),
        op(Operator.MULTIPLY, "gravity", "two"),
    )
    # A different DAG does not require either prior modeled rise to compute the difference.
    factored = replace(
        solution.steps[-1],
        id="factored-delta",
        dependencies=(),
        input_ids=(a, b, "mass", "gravity", "two"),
        assumption_ids=("rest", "ballistic", "matched"),
        expression=op(Operator.DIVIDE, numerator, denominator),
    )
    novel = replace(
        solution,
        steps=(*solution.steps[:-1], factored),
        endpoints=(*solution.endpoints[:-1], EndpointAnswer("difference", factored.id)),
        claims=(replace(solution.claims[0], support_ids=(factored.id,)),),
    )
    verify_environment(case, novel)


def test_numeric_endpoint_policy_is_opt_in_and_versioned() -> None:
    case = environments()[3]
    old = case.worked_solutions[0].steps[0]
    assert isinstance(old.result, Quantity)
    rounded = _edit(case, old.id, result=Quantity(0.318 - 0.282, METER))
    assert rounded.steps[0].result != old.result
    verify_environment(case, rounded)
    # The historical exact path still refuses the same binary rounding delta.
    from test_res937_reason_environments import AuthoredFixtureReplay

    legacy_case = replace(case, worked_solutions=(rounded,))
    with pytest.raises(ValueError, match="independent endpoint validation"):
        validate_solution(case.task, rounded, case.reference, AuthoredFixtureReplay(legacy_case))
    with pytest.raises(ValueError, match="independent step verification"):
        verify_environment(case, _edit(case, old.id, result=Quantity(0.036000001, METER)))


def test_correct_endpoint_does_not_hide_incorrect_intermediate_result() -> None:
    case = environments()[0]
    candidate = case.worked_solutions[1]
    wrong = Step(
        "incorrect-extra",
        StepKind.COMPUTATION,
        Quantity(1.0, METER),
        ("early", "late", "mass", "two", "gravity"),
        expression=candidate.steps[-1].expression,
    )
    with pytest.raises(ValueError, match="independent step verification failed: incorrect-extra"):
        verify_environment(case, replace(candidate, steps=(*candidate.steps, wrong)))


def test_equal_numeric_operand_from_wrong_source_cannot_satisfy_endpoint() -> None:
    original = next(
        environments(seed)[1]
        for seed in range(128)
        if environments(seed)[1].reference.endpoints[0].expected == Quantity(95, KILOGRAM)
    )
    candidate = _edit(original, "mass-answer", expression="example-b", input_ids=("example-b",))
    with pytest.raises(ValueError, match="independent endpoint validation failed: mass-answer"):
        verify_environment(original, candidate)


def test_zero_velocity_cannot_be_canceled_or_identify_mass() -> None:
    case = environments()[2]
    solution = case.worked_solutions[0]
    wrong = Step(
        "divide-zero",
        StepKind.COMPUTATION,
        Quantity(55, KILOGRAM),
        ("impulse", "speed"),
        expression=op(Operator.DIVIDE, "impulse", "speed"),
    )
    with pytest.raises(ValueError, match="divisor can vanish"):
        verify_environment(case, replace(solution, steps=(*solution.steps, wrong)))
    counterexample = solution.steps[1]
    false_unique = replace(counterexample, result=Finding("The mass is uniquely 55 kg."))
    with pytest.raises(ValueError, match="independent step verification"):
        verify_environment(
            case,
            replace(
                solution,
                steps=(
                    solution.steps[0],
                    false_unique,
                    solution.steps[2],
                ),
            ),
        )


def test_extra_algebraic_root_and_unjustified_transformation_are_refused() -> None:
    case = environments()[0]
    original = case.worked_solutions[0].steps[2].result
    assert isinstance(original, Relation)
    # Multiplication by unknown rise introduces an extra zero branch.
    changed_domain = replace(
        original,
        left=op(Operator.MULTIPLY, original.left, "rise"),
        right=op(Operator.MULTIPLY, original.right, "rise"),
    )
    with pytest.raises(ValueError, match="independent step verification failed: law"):
        verify_environment(case, _edit(case, "law", result=changed_domain))
    with pytest.raises(ValueError, match="independent step verification failed: law"):
        verify_environment(case, _edit(case, "law", dependencies=("ballistic-law",)))


def test_independent_reference_disagreement_fails_even_when_candidate_is_correct() -> None:
    case = environments()[1]
    gold = case.reference
    mutated = replace(
        case,
        reference=replace(
            gold,
            endpoints=(
                replace(gold.endpoints[0], expected=Quantity(91, KILOGRAM)),
                gold.endpoints[1],
            ),
        ),
    )
    with pytest.raises(ValueError, match="independent endpoint validation failed: mass-answer"):
        verify_environment(mutated, case.worked_solutions[0])


def test_claims_check_method_missingness_and_refusal_semantics() -> None:
    matched, switched, missing = environments()[3:6]
    for case in (switched, missing):
        solution = case.worked_solutions[0]
        claims = list(solution.claims)
        claims[1] = matched.worked_solutions[0].claims[1]
        with pytest.raises(ValueError, match="independent claim verification"):
            verify_environment(case, replace(solution, claims=tuple(claims)))
    solution = matched.worked_solutions[0]
    practical = solution.claims[2]
    assert practical.refusal is not None
    unsafe = replace(
        practical,
        refusal=replace(
            practical.refusal,
            what_can_still_be_safely_described=("Training worked.",),
        ),
    )
    with pytest.raises(ValueError, match="independent claim verification"):
        verify_environment(
            matched,
            replace(
                solution,
                claims=(
                    *solution.claims[:2],
                    unsafe,
                    solution.claims[-1],
                ),
            ),
        )
    with pytest.raises(ValueError, match="independent claim verification"):
        verify_environment(
            matched,
            replace(
                solution,
                claims=(
                    *solution.claims[:2],
                    replace(
                        practical,
                        supported_level=MeasurementClaimLevel.PRACTICAL_OR_DECISION_MEANINGFULNESS,
                        refusal=None,
                    ),
                    solution.claims[-1],
                ),
            ),
        )


def test_symbolic_budget_numerics_and_required_units() -> None:
    case = environments()[1]
    expression: Expression | str = "impulse"
    for _ in range(20):
        expression = op(Operator.NEGATE, expression)
    with pytest.raises(ValueError, match="expression size budget"):
        verify_environment(case, _edit(case, "mass-answer", expression=expression))
    with pytest.raises(ValueError, match="numeric operand budget"):
        verify_environment(case, _edit(case, "mass-answer", result=Quantity(2**600, KILOGRAM)))
    with pytest.raises(ValueError, match="dimension"):
        verify_environment(case, _edit(case, "mass-answer", result=Quantity(90, METER)))
    with pytest.raises(ValueError, match="finite"):
        Quantity(float("nan"), KILOGRAM)


def test_reference_receipt_cannot_bind_unreviewed_applicability_notes() -> None:
    case = environments()[0]
    endpoint, *rest = case.reference.endpoints
    source = replace(endpoint.source, applicability_note="Applies to every athletic population.")
    reference = replace(case.reference, endpoints=(replace(endpoint, source=source), *rest))
    with pytest.raises(ValueError, match="endpoint provenance differs"):
        verify_environment(replace(case, reference=reference), case.worked_solutions[0])


def test_division_checks_domain_before_canceling_zero_numerator() -> None:
    case = environments()[1]
    solution = case.worked_solutions[0]
    zero = op(Operator.SUBTRACT, "impulse", "impulse")
    denominator = op(Operator.SUBTRACT, "speed", "speed")
    hidden = Step(
        "hidden-undefined-step",
        StepKind.COMPUTATION,
        Quantity(0, KILOGRAM),
        ("impulse", "speed"),
        expression=op(Operator.DIVIDE, zero, denominator),
    )
    with pytest.raises(ValueError, match="provably nonzero monomial"):
        verify_environment(case, replace(solution, steps=(*solution.steps, hidden)))
