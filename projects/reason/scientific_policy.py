"""Independent, narrow scientific policy for the accepted C02 scenario families."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from dynamislm.claims.authority import authorize_claim
from dynamislm.claims.models import (
    ClaimAuthorityStatus,
    ClaimIntent,
    MeasurementClaimLevel,
    RelationshipClaimLevel,
)
from dynamislm.measurement.cmj.registry import KILOGRAM, METER, METERS_PER_SECOND
from dynamislm.measurement.identity import UnitReference
from dynamislm.refusal.models import RefusalClass, RefusalReasonCode
from projects.reason.contracts import Comparison, Expression, Operator, Relation
from projects.reason.environments import ADJUDICATION, Environment


def op(operator: Operator, *operands: Expression | str) -> Expression:
    return Expression(operator, operands)


@dataclass(frozen=True, slots=True)
class Calculation:
    expression: Expression | str
    unit: UnitReference
    assumptions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Law:
    relation: Relation
    assumptions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Interpretation:
    wording: str
    inputs: tuple[str, ...]
    assumptions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Refusal:
    kind: RefusalClass
    code: RefusalReasonCode
    missing: str


@dataclass(frozen=True, slots=True)
class Claim:
    level: MeasurementClaimLevel | None
    wording: str | None
    support: str | None
    refusal: Refusal | None = None


@dataclass(frozen=True, slots=True)
class ScientificPolicy:
    endpoints: dict[str, Calculation | Law | Interpretation]
    laws: tuple[Law, ...] = ()
    interpretations: tuple[Interpretation, ...] = ()
    claims: tuple[tuple[str, Claim], ...] = ()
    safe_description: str = ""


def _law(left: Expression | str, right: Expression | str, *assumptions: str) -> Law:
    return Law(Relation(Comparison.EQUAL, left, right), assumptions)


def _height(velocity: Expression | str) -> Expression:
    return op(
        Operator.DIVIDE, op(Operator.SQUARE, velocity), op(Operator.MULTIPLY, "two", "gravity")
    )


def _forward() -> ScientificPolicy:
    speed = op(Operator.DIVIDE, op(Operator.ADD, "early", "late"), "mass")
    momentum = _law("velocity", speed, "rest")
    ballistic = _law("rise", _height("velocity"), "ballistic")
    eliminated = _law("rise", _height(speed), "rest", "ballistic")
    return ScientificPolicy(
        {
            "speed": Calculation(speed, METERS_PER_SECOND, ("rest",)),
            "height": Calculation(_height(speed), METER, ("rest", "ballistic")),
            "law": eliminated,
        },
        (momentum, ballistic, eliminated),
    )


def _inverse(values: dict[str, Fraction]) -> ScientificPolicy:
    momentum = _law("impulse", op(Operator.MULTIPLY, "mass", "speed"), "rest")
    if values["speed"]:
        if values["speed"] < 0 or values["impulse"] <= 0:
            raise ValueError("case does not support a positive identified mass")
        return ScientificPolicy(
            {
                "mass-answer": Calculation(
                    op(Operator.DIVIDE, "impulse", "speed"), KILOGRAM, ("rest",)
                ),
                "perturbation": Calculation(
                    op(Operator.DIVIDE, "extra", "speed"), KILOGRAM, ("fixed-speed",)
                ),
            },
            (momentum,),
        )
    a, b = values["example-a"], values["example-b"]
    if values["impulse"] != 0 or a <= 0 or b <= 0 or a == b or values["extra"] == 0:
        raise ValueError("case does not supply the stated nonidentifiability witnesses")
    return ScientificPolicy(
        {
            "mass-answer": Interpretation(
                f"At zero impulse and speed, both {a} kg and {b} kg satisfy the equation.",
                ("impulse", "speed", "example-a", "example-b"),
                ("rest",),
            ),
            "perturbation": Interpretation(
                "A nonzero added impulse at zero speed admits no finite mass.",
                ("speed", "extra"),
                ("fixed-speed",),
            ),
        },
        (momentum,),
    )


def _longitudinal(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    ids = ("baseline", "followup")
    comparable = "The synthetic pair is comparable under its stated within-athlete protocol."
    safe = "The two stated estimates and their labeled arithmetic difference remain describable."
    method = next(premise.statement for premise in case.task.assumptions if premise.id == "method")
    matched = case.scenario.intervention != "method-switch"
    if not matched:
        level = None
        wording = "The arithmetic difference is available. Method equivalence is unestablished."
        refusal = Refusal(
            RefusalClass.COMPARABILITY_UNESTABLISHED,
            RefusalReasonCode.ESTIMATOR_MISMATCH,
            "applicable estimator equivalence or qualified bridge",
        )
    elif "followup-error" not in values:
        level = MeasurementClaimLevel.COMPARABLE_CHANGE
        wording = "The pair is comparable. The direction is unresolved without a follow-up bound."
        refusal = Refusal(
            RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
            RefusalReasonCode.UNCERTAINTY_INADEQUATE,
            "applicable follow-up error bound",
        )
    else:
        error = values["baseline-error"] + values["followup-error"]
        change = values["followup"] - values["baseline"]
        if min(values["baseline-error"], values["followup-error"], change) < 0:
            raise ValueError("invalid bound or change for positive-direction policy")
        level = MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR
        wording = (
            "The increase survives the two-session absolute error bounds."
            if change > error
            else "The difference interval includes zero. A positive change is not established."
        )
        refusal = Refusal(
            RefusalClass.EVIDENCE_SCOPE_UNSUPPORTED,
            RefusalReasonCode.MISSING_METADATA,
            "applicable practical decision criterion",
        )
    method_wording = comparable if matched else method
    error_supported = level is MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR
    support_wording = wording if error_supported else comparable if matched else None
    # The registered claim engine independently withholds a causal claim on scalar givens.
    causal = next(request for request in case.task.claims if request.id == "causal")
    if causal.level is not RelationshipClaimLevel.CAUSAL_EVIDENCE:
        raise ValueError("unexpected causal claim scope")
    engine = authorize_claim(
        ClaimIntent(ADJUDICATION, None, causal.level, None, causal.target, None, None, None)
    )
    if engine.status is not ClaimAuthorityStatus.REFUSED:
        raise ValueError("registered claim engine disagrees on causal applicability")
    return ScientificPolicy(
        {
            "difference": Calculation(op(Operator.SUBTRACT, "followup", "baseline"), METER),
            "inference": Interpretation(
                wording,
                (*ids, "baseline-error", "followup-error") if error_supported else ids,
                ("method", "error-scope"),
            ),
        },
        interpretations=(Interpretation(method_wording, ids, ("method",)),),
        claims=(
            (
                "comparable",
                Claim(
                    MeasurementClaimLevel.COMPARABLE_CHANGE if matched else None,
                    comparable if matched else None,
                    method_wording if matched else None,
                    None if matched else refusal,
                ),
            ),
            (
                "error",
                Claim(
                    level,
                    support_wording,
                    wording if error_supported else method_wording if matched else None,
                    None if error_supported else refusal,
                ),
            ),
            ("practical", Claim(level, support_wording, wording if matched else None, refusal)),
            (
                "causal",
                Claim(
                    None,
                    None,
                    None,
                    Refusal(
                        RefusalClass.CAUSAL_IDENTIFICATION_UNSUPPORTED,
                        RefusalReasonCode.CAUSAL_DESIGN_UNSUPPORTED,
                        "causal study design and estimand",
                    ),
                ),
            ),
        ),
        safe_description=safe,
    )


def _composition(values: dict[str, Fraction]) -> ScientificPolicy:
    baseline, followup = (
        _height(op(Operator.DIVIDE, name, "mass"))
        for name in ("baseline-impulse", "followup-impulse")
    )
    if not 0 < values["baseline-impulse"] < values["followup-impulse"]:
        raise ValueError("case requires a positive increase in impulse")
    assumptions = ("rest", "ballistic")
    return ScientificPolicy(
        {
            "baseline-rise": Calculation(baseline, METER, assumptions),
            "followup-rise": Calculation(followup, METER, assumptions),
            "difference": Calculation(
                op(Operator.SUBTRACT, followup, baseline), METER, (*assumptions, "matched")
            ),
        },
        claims=(
            (
                "practical",
                Claim(
                    MeasurementClaimLevel.COMPARABLE_CHANGE,
                    "The stipulated matched model gives a positive difference "
                    "in apex-rise estimates.",
                    "difference",
                    Refusal(
                        RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
                        RefusalReasonCode.UNCERTAINTY_INADEQUATE,
                        "applicable measurement-error evidence and a practical threshold",
                    ),
                ),
            ),
        ),
        safe_description=(
            "Each modeled rise and the signed difference remain reportable under case assumptions."
        ),
    )


def scientific_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    match case.scenario.family:
        case "cmj-forward":
            return _forward()
        case "cmj-inverse":
            return _inverse(values)
        case "longitudinal":
            return _longitudinal(case, values)
        case "cmj-longitudinal":
            return _composition(values)
        case _:
            raise ValueError("unsupported C02 scientific family")
