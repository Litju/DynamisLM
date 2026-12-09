from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import pytest
from projects.reason.contracts import (
    ClaimRequest,
    ClaimResponse,
    Finding,
    Input,
    Quantity,
    ReasonTask,
    Relation,
    Step,
)
from projects.reason.environments import CALCULATION, Environment, environments
from projects.reason.validation import validate_solution

from dynamislm.claims.models import MeasurementClaimLevel
from dynamislm.comparability import ComparabilityState
from dynamislm.longitudinal.statistics import StatisticalResult, calculate_absolute_change
from dynamislm.measurement.cmj.jump_height import compare_cmj_jump_height_estimates
from dynamislm.measurement.identity import InstanceIdentifier
from dynamislm.refusal.models import RefusalReasonCode, RefusalStatus
from dynamislm.serialization import canonical_hash, canonical_json, from_canonical_json
from test_cmj_jump_height import _flight_fixture, _velocity_fixture
from test_longitudinal_statistics import _entries, _support
from test_res936_reason_contracts import _number


def _values(case: Environment) -> dict[str, float]:
    return {
        item.id: float(item.value.magnitude)
        for item in case.task.inputs
        if isinstance(item.value, Quantity)
    }


def _expected(case: Environment) -> dict[str, float]:
    return {
        item.id: float(item.expected.magnitude)
        for item in case.reference.endpoints
        if isinstance(item.expected, Quantity)
    }


class AuthoredFixtureReplay:
    """Use only in this structural test. It carries no independent scientific authority."""

    identity = CALCULATION

    def __init__(self, case: Environment) -> None:
        self.case = case

    def check_step(self, task: ReasonTask, step: Step, dependencies: tuple[Step, ...]) -> bool:
        if task != self.case.task or not any(
            step in authored.steps for authored in self.case.worked_solutions
        ):
            return False
        if isinstance(step.result, Quantity):
            assert step.expression is not None
            values = {key: Fraction(str(value)) for key, value in _values(self.case).items()}
            values.update(
                (item.id, Fraction(str(item.result.magnitude)))
                for item in dependencies
                if isinstance(item.result, Quantity)
            )
            return step.result.magnitude == pytest.approx(float(_number(step.expression, values)))
        return True

    def equivalent(
        self,
        task: ReasonTask,
        step: Step,
        dependencies: tuple[Step, ...],
        expected: Relation,
    ) -> bool:
        # The forward case's independent relation is the cross-multiplied form.
        return (
            task == self.case.task
            and self.case.scenario.family == "cmj-forward"
            and step.id == "law"
            and {item.id for item in dependencies} == {"ballistic-law", "momentum-law"}
            and expected == self.case.reference.endpoints[-1].expected
        )

    def check_claim(
        self,
        task: ReasonTask,
        request: ClaimRequest,
        response: ClaimResponse,
        support: tuple[Input | Step, ...],
    ) -> bool:
        return (
            task == self.case.task
            and response.id == request.id
            and tuple(item.id for item in support) == response.support_ids
            and any(response in authored.claims for authored in self.case.worked_solutions)
        )


@pytest.mark.parametrize("seed", [None, 0, 1, 98321, 2**64 - 1])
def test_all_cases_replay_through_c01_with_separate_references(seed: int | None) -> None:
    cases = environments(seed)
    assert len({case.task.id for case in cases}) == len(cases) == 7
    assert cases == environments(seed)
    for case in cases:
        assert case.scenario.seed == seed
        assert from_canonical_json(canonical_json(case), Environment) == case
        assert case.receipt.task_hash == canonical_hash(case.task)
        assert case.receipt.reference_hash == canonical_hash(case.reference)
        assert CALCULATION in case.receipt.provenance
        for solution, digest in zip(
            case.worked_solutions, case.receipt.solution_hashes, strict=True
        ):
            receipt = validate_solution(
                case.task, solution, case.reference, AuthoredFixtureReplay(case)
            )
            assert receipt.solution_hash == digest
        # Endpoint results and authored traces must stay outside the visible task payload.
        assert "independent-reference" not in canonical_json(case.task)


def test_authored_arithmetic_and_multiple_paths() -> None:
    forward, inverse, zero, longitudinal, _, _, composite = environments()
    assert _expected(forward) == {"speed": 2.4, "height": float(Fraction(32, 109))}
    assert _expected(inverse) == {"mass-answer": 90.0, "perturbation": 6.0}
    assert not _expected(zero)
    finding = zero.reference.endpoints[0].expected
    assert isinstance(finding, Finding)
    assert "55 kg and 95 kg" in finding.statement
    assert _expected(longitudinal) == {"difference": 0.036}
    assert _expected(composite) == {
        "baseline-rise": float(Fraction(200, 981)),
        "followup-rise": float(Fraction(225, 872)),
        "difference": float(Fraction(425, 7848)),
    }
    sequential, substituted = forward.worked_solutions
    assert sequential.steps[-1].expression != substituted.steps[-1].expression
    assert sequential.steps[-1].dependencies != substituted.steps[-1].dependencies
    assert sequential.steps[-1].result == substituted.steps[-1].result


@pytest.mark.parametrize("seed", [None, 1, 98321])
def test_counterfactuals_change_only_declared_factors(seed: int | None) -> None:
    _, inverse, zero, matched, shifted, missing, _ = environments(seed)
    assert inverse.scenario.cluster == zero.scenario.cluster
    assert inverse.scenario.archetype != zero.scenario.archetype
    assert replace(zero.task, id=inverse.task.id, inputs=inverse.task.inputs) == inverse.task
    assert {
        right.id
        for left, right in zip(inverse.task.inputs, zero.task.inputs, strict=True)
        if left != right
    } == {"impulse", "speed"}

    assert {case.scenario.cluster for case in (matched, shifted, missing)} == {
        "longitudinal-cmj-pair"
    }
    assert len({case.scenario.archetype for case in (matched, shifted, missing)}) == 3
    assert (
        replace(
            shifted.task,
            id=matched.task.id,
            assumptions=matched.task.assumptions,
            evidence=matched.task.evidence,
        )
        == matched.task
    )
    assert {
        right.id
        for left, right in zip(matched.task.assumptions, shifted.task.assumptions, strict=True)
        if left != right
    } == {"method"}
    assert {
        right.id
        for left, right in zip(matched.task.evidence, shifted.task.evidence, strict=True)
        if left != right
    } == {"method-evidence"}
    assert (
        replace(
            missing.task,
            id=matched.task.id,
            inputs=matched.task.inputs,
            assumptions=matched.task.assumptions,
            evidence=matched.task.evidence,
        )
        == matched.task
    )
    assert {
        right.id
        for left, right in zip(matched.task.inputs, missing.task.inputs, strict=True)
        if left != right
    } == {"followup-error"}
    assert {
        right.id
        for left, right in zip(matched.task.assumptions, missing.task.assumptions, strict=True)
        if left != right
    } == {"error-scope"}
    assert {
        right.id
        for left, right in zip(matched.task.evidence, missing.task.evidence, strict=True)
        if left != right
    } == {"error-evidence"}
    assert _expected(matched) == _expected(shifted) == _expected(missing)
    assert isinstance(matched.reference.endpoints[-1].expected, Finding)
    assert len({case.reference.endpoints[-1].expected for case in (matched, shifted, missing)}) == 3


def test_numerical_variation_is_not_structural_transfer() -> None:
    for anchor, variant in zip(environments(), environments(98321), strict=True):
        assert replace(variant.scenario, seed=None) == anchor.scenario
        assert anchor.task.question == variant.task.question
        assert anchor.task.endpoint_ids == variant.task.endpoint_ids
        assert anchor.task.claims == variant.task.claims
        assert [
            tuple((step.kind, step.dependencies, step.expression) for step in sol.steps)
            for sol in anchor.worked_solutions
        ] == [
            tuple((step.kind, step.dependencies, step.expression) for step in sol.steps)
            for sol in variant.worked_solutions
        ]
    assert _expected(environments()[0]) != _expected(environments(98321)[0])


def test_claim_scope_does_not_follow_arithmetic_or_numeric_equality() -> None:
    for case, expected_level, error_status in zip(
        environments()[3:6],
        (
            MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR,
            None,
            MeasurementClaimLevel.COMPARABLE_CHANGE,
        ),
        (None, RefusalStatus.REFUSED, RefusalStatus.PARTIALLY_REFUSED),
        strict=True,
    ):
        responses = {claim.id: claim for claim in case.worked_solutions[0].claims}
        error = responses["error"]
        assert error.supported_level is expected_level
        assert (error.refusal.status if error.refusal else None) is error_status
        for name in ("practical", "causal"):
            refusal = responses[name].refusal
            assert refusal is not None and refusal.blocked_claim == name
            assert refusal.what_can_still_be_safely_described
    mixed = environments()[4].worked_solutions[0].claims[0].refusal
    assert mixed is not None
    assert mixed.reason_codes == (RefusalReasonCode.ESTIMATOR_MISMATCH,)


def test_production_controls_reuse_registered_change_and_estimator_comparability() -> None:
    matched = environments()[3]
    values = _values(matched)
    entries = _entries((values["baseline"], values["followup"]), prefix="res937-engine")
    engine = calculate_absolute_change(_support(entries))
    assert isinstance(engine, StatisticalResult)
    estimate = engine.estimate("change")
    assert estimate.value == pytest.approx(_expected(matched)["difference"])
    expected = matched.reference.endpoints[0].expected
    assert isinstance(expected, Quantity)
    assert estimate.unit == expected.unit

    flight, _, _, _ = _flight_fixture("res937-flight", gravity_suffix="res937-g")
    velocity, _, _, _ = _velocity_fixture("res937-velocity", gravity_suffix="res937-g")
    assert flight.value_m == pytest.approx(velocity.value_m)
    result = compare_cmj_jump_height_estimates(
        velocity,
        flight,
        claim="are these estimator outputs interchangeable?",
        request_id=InstanceIdentifier("comparability-request", "res937-estimators"),
    )
    assert result.state is ComparabilityState.BRIDGE_VALIDATION_REQUIRED
    assert RefusalReasonCode.ESTIMATOR_MISMATCH in result.reason_codes


@pytest.mark.parametrize("seed", [-1, 2**64, True])
def test_seed_boundary_fails_closed(seed: int) -> None:
    with pytest.raises(ValueError, match="unsigned 64-bit"):
        environments(seed)


@pytest.mark.parametrize(("seed", "difference"), [(5, 0.020), (13, 0.018)])
def test_error_interval_touching_or_crossing_zero_cannot_establish_increase(
    seed: int, difference: float
) -> None:
    matched = environments(seed)[3]
    assert _expected(matched)["difference"] == difference
    expected = matched.reference.endpoints[-1].expected
    assert isinstance(expected, Finding)
    assert expected.statement == (
        "The difference interval includes zero. A positive change is not established."
    )
    assert matched.worked_solutions[0].claims[1].statement == expected.statement
