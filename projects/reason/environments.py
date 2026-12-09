"""Small synthetic Reason V1 scenarios and separately calculated reference material."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from typing import Literal

from dynamislm.claims.models import ClaimTarget, MeasurementClaimLevel, RelationshipClaimLevel
from dynamislm.longitudinal.statistics.registry import RES69_DIMENSIONLESS_UNIT
from dynamislm.measurement.cmj.registry import (
    KILOGRAM,
    METER,
    METERS_PER_SECOND,
    METERS_PER_SECOND_SQUARED,
    NEWTON_SECOND,
)
from dynamislm.measurement.identity import (
    InstanceIdentifier,
    RegistryReference,
    ScientificIdentifier,
)
from dynamislm.provenance.models import EvidenceReference
from dynamislm.refusal.models import RefusalClass, RefusalReasonCode, RefusalResult, RefusalStatus
from dynamislm.serialization import canonical_hash, register_serializable_type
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
    StepResult,
    WorkedSolution,
)

ENVIRONMENT_VERSION = "reason-c02/1.0.0"


def _ref(key: str, label: str, *sources: str) -> RegistryReference:
    return RegistryReference(
        ScientificIdentifier("reason-c02", "synthetic-environment", key, "1.0.0"),
        label,
        reference_ids=sources,
    )


IMPULSE = _ref(
    "vertical-impulse",
    "CMJ force-time and impulse-momentum",
    "https://doi.org/10.1119/1.1397460",
    "https://doi.org/10.1519/ssc.0000000000000375",
)
BALLISTIC = _ref(
    "takeoff-apex",
    "Ballistic centre-of-mass rise above take-off",
    "https://doi.org/10.1119/1.1397460",
    "docs/decisions/RES65-DR-001-cmj-football-metric-completion.md",
)
REPEATABILITY = _ref(
    "repeatability-scope",
    "Protocol-specific repeatability and agreement",
    "https://pubmed.ncbi.nlm.nih.gov/10907753/",
    "https://pubmed.ncbi.nlm.nih.gov/2868172/",
    "docs/decisions/RES69-DR-001-longitudinal-reliability-uncertainty.md",
)
ADJUDICATION = _ref("synthetic-adjudication", "Stipulated case facts and reviewed claim scope")
CALCULATION = _ref(
    "independent-reference",
    "Independent exact arithmetic and case adjudication",
    "projects/reason/README.md",
)


@register_serializable_type
@dataclass(frozen=True, slots=True)
class Scenario:
    """Cluster entire paired/template families together across all numerical variants."""

    family: str
    archetype: str
    cluster: str
    intervention: str | None
    seed: int | None
    version: str = ENVIRONMENT_VERSION


@register_serializable_type
@dataclass(frozen=True, slots=True)
class GenerationReceipt:
    scenario: Scenario
    task_hash: str
    reference_hash: str
    solution_hashes: tuple[str, ...]
    provenance: tuple[RegistryReference, ...]


@register_serializable_type
@dataclass(frozen=True, slots=True)
class Environment:
    scenario: Scenario
    task: ReasonTask
    reference: ReferenceSet
    worked_solutions: tuple[WorkedSolution, ...]
    provenance: tuple[RegistryReference, ...]

    @property
    def receipt(self) -> GenerationReceipt:
        return GenerationReceipt(
            self.scenario,
            canonical_hash(self.task),
            canonical_hash(self.reference),
            tuple(canonical_hash(solution) for solution in self.worked_solutions),
            self.provenance,
        )


def _sample(seed: int | None, label: str, anchor: int, low: int, high: int) -> int:
    if seed is None:
        return anchor
    digest = sha256(f"{ENVIRONMENT_VERSION}/{label}/{seed}".encode()).digest()
    return low + int.from_bytes(digest[:8], "big") % (high - low + 1)


def _id(scenario: Scenario) -> str:
    branch = scenario.intervention or "control"
    trial = "anchor" if scenario.seed is None else f"seed-{scenario.seed}"
    return f"synthetic-c02-{scenario.family}-{branch}-{trial}"


def _op(operator: Operator, *operands: Expression | str) -> Expression:
    return Expression(operator, operands)


def _relation(left: Expression | str, right: Expression | str) -> Relation:
    return Relation(Comparison.EQUAL, left, right)


def _calculation(
    name: str,
    result: Quantity,
    expression: Expression | str,
    inputs: tuple[str, ...],
    dependencies: tuple[str, ...] = (),
    assumptions: tuple[str, ...] = (),
) -> Step:
    return Step(
        name, StepKind.COMPUTATION, result, inputs, dependencies, assumptions, expression=expression
    )


def _find(
    name: str,
    text: str,
    inputs: tuple[str, ...],
    dependencies: tuple[str, ...] = (),
    assumptions: tuple[str, ...] = (),
    evidence: tuple[str, ...] = (),
) -> Step:
    return Step(
        name, StepKind.INTERPRETATION, Finding(text), inputs, dependencies, assumptions, evidence
    )


def _reference(task: ReasonTask, rationale: str, answers: dict[str, StepResult]) -> ReferenceSet:
    source = EvidenceReference(CALCULATION, rationale)
    return ReferenceSet(
        canonical_hash(task),
        tuple(EndpointReference(key, value, source) for key, value in answers.items()),
    )


def _solution(
    task: ReasonTask,
    steps: tuple[Step, ...],
    claims: tuple[ClaimResponse, ...] = (),
    bindings: tuple[EndpointAnswer, ...] | None = None,
) -> WorkedSolution:
    endpoints = (
        bindings
        if bindings is not None
        else tuple(EndpointAnswer(name, name) for name in task.endpoint_ids)
    )
    return WorkedSolution(canonical_hash(task), steps, endpoints, claims)


def _refusal(
    task: ReasonTask,
    claim: str,
    status: RefusalStatus,
    kind: RefusalClass,
    code: RefusalReasonCode,
    missing: str,
    safe: str,
) -> RefusalResult:
    return RefusalResult(
        InstanceIdentifier("refusal", f"{task.id}/{claim}"),
        status,
        kind,
        claim,
        (code.value,),
        (missing,),
        (safe,),
    )


_GRAVITY = Fraction("9.81")  # Stipulated local gravity for these hypothetical cases.
_GIVEN_GRAVITY = Input("gravity", Quantity(float(_GRAVITY), METERS_PER_SECOND_SQUARED))
_TWO = Input("two", Quantity(2, RES69_DIMENSIONLESS_UNIT))
_BALLISTIC = Assumption(
    "ballistic",
    "Gravity alone acts during ascent. Apex rise is measured from take-off.",
    ("ballistic-source",),
)
_REST = Assumption(
    "rest",
    "Net vertical impulses cover the stated interval from supported-system COM rest.",
    ("impulse-source",),
)
_MECHANICS_EVIDENCE = (
    Evidence("impulse-source", EvidenceReference(IMPULSE)),
    Evidence("ballistic-source", EvidenceReference(BALLISTIC)),
)


def _forward(seed: int | None) -> Environment:
    scenario = Scenario("cmj-forward", "compose-impulse-and-ballistics", "cmj-forward", None, seed)
    mass = _sample(seed, "forward/mass", 75, 68, 90)
    first = -_sample(seed, "forward/early", 45, 20, 60)
    second = _sample(seed, "forward/late", 225, 190, 250)
    task = ReasonTask(
        _id(scenario),
        "Two contiguous stance windows run from quiet rest to take-off. Their given impulses "
        "are net vertical impulses, upward positive. Determine the take-off speed, the apex "
        "rise above take-off, and a symbolic relation for rise in terms of net impulse.",
        (
            Input("early", Quantity(first, NEWTON_SECOND)),
            Input("late", Quantity(second, NEWTON_SECOND)),
            Input("mass", Quantity(mass, KILOGRAM)),
            _GIVEN_GRAVITY,
            _TWO,
            Input("velocity", METERS_PER_SECOND),
            Input("rise", METER),
        ),
        ("speed", "height", "law"),
        assumptions=(_REST, _BALLISTIC),
        evidence=_MECHANICS_EVIDENCE,
    )
    impulse = _op(Operator.ADD, "early", "late")
    velocity = _op(Operator.DIVIDE, impulse, "mass")
    denominator = _op(Operator.MULTIPLY, "two", "gravity")
    sequential = _op(Operator.DIVIDE, _op(Operator.SQUARE, "speed"), denominator)
    direct = _op(
        Operator.DIVIDE,
        _op(Operator.SQUARE, impulse),
        _op(Operator.MULTIPLY, denominator, _op(Operator.SQUARE, "mass")),
    )
    speed = float(Fraction(first + second, mass))
    rise = float(Fraction(first + second, mass) ** 2 / (2 * _GRAVITY))
    speed_step = _calculation(
        "speed",
        Quantity(speed, METERS_PER_SECOND),
        velocity,
        ("early", "late", "mass"),
        assumptions=("rest",),
    )
    law_inputs = ("rise", "velocity", "two", "gravity")
    law = Step(
        "ballistic-law",
        StepKind.DERIVATION,
        _relation("rise", _op(Operator.DIVIDE, _op(Operator.SQUARE, "velocity"), denominator)),
        law_inputs,
        assumption_ids=("ballistic",),
        evidence_ids=("ballistic-source",),
    )
    substituted = Step(
        "law",
        StepKind.EQUIVALENCE,
        _relation("rise", direct),
        ("rise", "early", "late", "mass", "two", "gravity"),
        ("ballistic-law", "momentum-law"),
        ("rest", "ballistic"),
    )
    momentum = Step(
        "momentum-law",
        StepKind.DERIVATION,
        _relation("velocity", velocity),
        ("velocity", "early", "late", "mass"),
        assumption_ids=("rest",),
        evidence_ids=("impulse-source",),
    )
    height = _calculation(
        "height",
        Quantity(rise, METER),
        sequential,
        ("two", "gravity"),
        ("speed", "ballistic-law"),
        ("rest", "ballistic"),
    )
    alternative = _calculation(
        "height",
        Quantity(rise, METER),
        direct,
        ("early", "late", "mass", "two", "gravity"),
        ("law",),
        ("rest", "ballistic"),
    )
    # Independent cross-multiplied calculation using integer hundredths of gravity.
    net = first + second
    reference = _reference(
        task,
        "J is the signed sum. Solve m*v=J and 2*g*m²*h=J² exactly.",
        {
            "speed": Quantity(float(Fraction(net, mass)), METERS_PER_SECOND),
            "height": Quantity(float(Fraction(50 * net**2, 981 * mass**2)), METER),
            "law": _relation(
                _op(
                    Operator.MULTIPLY,
                    _op(Operator.MULTIPLY, denominator, _op(Operator.SQUARE, "mass")),
                    "rise",
                ),
                _op(Operator.SQUARE, impulse),
            ),
        },
    )
    common = (momentum, law, substituted, speed_step)
    return Environment(
        scenario,
        task,
        reference,
        (_solution(task, (*common, height)), _solution(task, (*common, alternative))),
        (IMPULSE, BALLISTIC, CALCULATION),
    )


def _inverse(seed: int | None, *, zero: bool) -> Environment:
    scenario = Scenario(
        "cmj-inverse",
        "counterexample-nonidentifiable" if zero else "invert-and-perturb",
        "cmj-inverse",
        "zero-excitation" if zero else None,
        seed,
    )
    mass = _sample(seed, "inverse/mass", 90, 65, 95)
    control_speed = _sample(seed, "inverse/speed", 2, 2, 3)
    speed = 0 if zero else control_speed
    impulse = 0 if zero else mass * speed
    perturbation = _sample(seed, "inverse/perturbation", 6, 4, 9)
    delta = control_speed * perturbation
    task = ReasonTask(
        _id(scenario),
        "Use the same from-rest impulse-momentum model for the supplied net impulse and "
        "independently specified upward-positive final velocity. Is mass uniquely determined? "
        "If it is, give mass and its change for the supplied additional impulse at fixed "
        "speed. If it is not, provide a counterexample and say whether that change is defined.",
        (
            Input("impulse", Quantity(impulse, NEWTON_SECOND)),
            Input("speed", Quantity(speed, METERS_PER_SECOND)),
            Input("mass", KILOGRAM),
            Input("extra", Quantity(delta, NEWTON_SECOND)),
            Input("example-a", Quantity(55, KILOGRAM)),
            Input("example-b", Quantity(95, KILOGRAM)),
        ),
        ("mass-answer", "perturbation"),
        assumptions=(
            _REST,
            Assumption("fixed-speed", "Hold final speed fixed for the perturbation."),
        ),
        evidence=_MECHANICS_EVIDENCE[:1],
    )
    equation = Step(
        "momentum",
        StepKind.DERIVATION,
        _relation("impulse", _op(Operator.MULTIPLY, "mass", "speed")),
        ("impulse", "mass", "speed"),
        assumption_ids=("rest",),
        evidence_ids=("impulse-source",),
    )
    steps: tuple[Step, ...]
    if zero:
        statement = "At zero impulse and speed, both 55 kg and 95 kg satisfy the equation."
        perturb = "A nonzero added impulse at zero speed admits no finite mass."
        steps = (
            _find(
                "mass-answer",
                statement,
                ("impulse", "speed", "example-a", "example-b"),
                ("momentum",),
                ("rest",),
            ),
            _find("perturbation", perturb, ("speed", "extra"), ("mass-answer",), ("fixed-speed",)),
        )
        expected: dict[str, StepResult] = {
            "mass-answer": Finding(statement),
            "perturbation": Finding(perturb),
        }
        rationale = "Zero equals both 55*0 and 95*0. Nonzero impulse cannot equal finite mass*0."
    else:
        ratio = _op(Operator.DIVIDE, "impulse", "speed")
        solve = Step(
            "invert",
            StepKind.EQUIVALENCE,
            _relation("mass", ratio),
            ("mass", "impulse", "speed"),
            ("momentum",),
            ("rest",),
        )
        steps = (
            solve,
            _calculation(
                "mass-answer",
                Quantity(mass, KILOGRAM),
                ratio,
                ("impulse", "speed"),
                ("invert",),
                ("rest",),
            ),
            _calculation(
                "perturbation",
                Quantity(perturbation, KILOGRAM),
                _op(Operator.DIVIDE, "extra", "speed"),
                ("extra", "speed"),
                ("mass-answer",),
                ("fixed-speed",),
            ),
        )
        expected = {
            "mass-answer": Quantity(float(Fraction(impulse, speed)), KILOGRAM),
            "perturbation": Quantity(
                float(Fraction(impulse + delta, speed) - Fraction(impulse, speed)), KILOGRAM
            ),
        }
        rationale = "Divide the original and perturbed equations by the nonzero specified speed."
    return Environment(
        scenario,
        task,
        _reference(task, rationale, expected),
        (_solution(task, (equation, *steps)),),
        (IMPULSE, CALCULATION),
    )


type _LongitudinalBranch = Literal["matched", "method-switch", "missing-error"]


def _longitudinal(seed: int | None, *, branch: _LongitudinalBranch) -> Environment:
    archetype = {
        "matched": "bounded-change",
        "method-switch": "withhold-comparability",
        "missing-error": "withhold-detectability",
    }[branch]
    scenario = Scenario(
        "longitudinal",
        archetype,
        "longitudinal-cmj-pair",
        None if branch == "matched" else branch,
        seed,
    )
    baseline_mm = _sample(seed, "longitudinal/baseline-mm", 282, 260, 325)
    delta_mm = _sample(seed, "longitudinal/delta-mm", 36, 18, 45)
    followup_mm = baseline_mm + delta_mm
    error_mm = 20
    ids = ("baseline", "followup")
    shifted = branch == "method-switch"
    error_missing = branch == "missing-error"
    method_fact = (
        "Baseline uses take-off velocity; follow-up uses flight time with unknown "
        "take-off/landing posture. No equivalence or bridge has been established."
        if shifted
        else "Both estimates use the same supported-system take-off-velocity protocol "
        "and method. The case stipulates their comparability for this athlete."
    )
    error_fact = (
        "The follow-up repeatability bound is unavailable. No substitute is stipulated."
        if error_missing
        else "The case stipulates a ±0.010 m absolute error bound per session "
        "for the matched protocol only."
    )
    error_inputs = (
        Input("baseline-error", Quantity(0.01, METER)),
        Input("followup-error", METER if error_missing else Quantity(0.01, METER)),
    )
    target = ClaimTarget.ATHLETE_WITHIN
    task = ReasonTask(
        _id(scenario),
        "For one hypothetical athlete, report follow-up minus baseline for the two recorded "
        "height estimates. Decide whether these values are comparable, whether the direction "
        "is robust to the supplied error bounds, and whether practical importance or a "
        "causal training effect is established.",
        (
            Input("baseline", Quantity(baseline_mm / 1000, METER)),
            Input("followup", Quantity(followup_mm / 1000, METER)),
            *error_inputs,
        ),
        ("difference", "inference"),
        (
            ClaimRequest("comparable", MeasurementClaimLevel.COMPARABLE_CHANGE, target, ids),
            ClaimRequest(
                "error", MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR, target, ids
            ),
            ClaimRequest(
                "practical", MeasurementClaimLevel.PRACTICAL_OR_DECISION_MEANINGFULNESS, target, ids
            ),
            ClaimRequest("causal", RelationshipClaimLevel.CAUSAL_EVIDENCE, target, ids),
        ),
        assumptions=(
            Assumption("method", method_fact, ("method-evidence",)),
            Assumption("error-scope", error_fact, ("error-evidence",)),
        ),
        evidence=(
            Evidence("method-evidence", EvidenceReference(ADJUDICATION, method_fact)),
            Evidence("error-evidence", EvidenceReference(ADJUDICATION, error_fact)),
        ),
    )
    delta = delta_mm / 1000
    # Independent interval arithmetic is in integer millimetres. Exact equality includes zero.
    reference_delta = Fraction(followup_mm, 1000) - Fraction(baseline_mm, 1000)
    comparable = "The synthetic pair is comparable under its stated within-athlete protocol."
    if shifted:
        finding = "The arithmetic difference is available. Method equivalence is unestablished."
        rationale = (
            "Subtract the displayed numbers, then stop at arithmetic due to method mismatch."
        )
        level = None
        kind = RefusalClass.COMPARABILITY_UNESTABLISHED
        code = RefusalReasonCode.ESTIMATOR_MISMATCH
        missing = "applicable estimator equivalence or qualified bridge"
    elif error_missing:
        finding = "The pair is comparable. The direction is unresolved without a follow-up bound."
        rationale = "The missing follow-up bound prevents construction of a difference interval."
        level = MeasurementClaimLevel.COMPARABLE_CHANGE
        kind = RefusalClass.UNCERTAINTY_LIMITS_CLAIM
        code = RefusalReasonCode.UNCERTAINTY_INADEQUATE
        missing = "applicable follow-up error bound"
    else:
        finding = (
            "The increase survives the two-session absolute error bounds."
            if delta_mm > error_mm
            else "The difference interval includes zero. A positive change is not established."
        )
        rationale = (
            f"Difference interval [{delta_mm - error_mm}, {delta_mm + error_mm}] mm. "
            "Worst-case bounds add without assuming independent errors."
        )
        level = MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR
        kind = RefusalClass.EVIDENCE_SCOPE_UNSUPPORTED
        code = RefusalReasonCode.MISSING_METADATA
        missing = "applicable practical decision criterion"
    difference = _calculation(
        "difference",
        Quantity(delta, METER),
        _op(Operator.SUBTRACT, "followup", "baseline"),
        ids,
    )
    comparisons = _find(
        "method-decision",
        method_fact if shifted else comparable,
        ids,
        ("difference",),
        ("method",),
        ("method-evidence",),
    )
    bounds = (
        ()
        if shifted or error_missing
        else (
            _calculation(
                "pair-bound",
                Quantity(0.02, METER),
                _op(Operator.ADD, "baseline-error", "followup-error"),
                ("baseline-error", "followup-error"),
                assumptions=("error-scope",),
            ),
        )
    )
    inference = _find(
        "inference",
        finding,
        ids,
        ("method-decision", *(item.id for item in bounds)),
        ("method", "error-scope"),
        ("method-evidence", "error-evidence"),
    )
    safe = "The two stated estimates and their labeled arithmetic difference remain describable."
    if shifted:
        comparable_response = ClaimResponse(
            "comparable",
            refusal=_refusal(
                task,
                "comparable",
                RefusalStatus.REFUSED,
                kind,
                code,
                missing,
                safe,
            ),
        )
    else:
        comparable_response = ClaimResponse(
            "comparable",
            MeasurementClaimLevel.COMPARABLE_CHANGE,
            comparable,
            ("method-decision",),
        )
    if level is MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR:
        uncertainty_response = ClaimResponse("error", level, finding, ("inference",))
    else:
        uncertainty_response = ClaimResponse(
            "error",
            level,
            comparable if level is not None else None,
            ("method-decision",) if level is not None else (),
            _refusal(
                task,
                "error",
                RefusalStatus.PARTIALLY_REFUSED if level else RefusalStatus.REFUSED,
                kind,
                code,
                missing,
                safe,
            ),
        )
    practical = ClaimResponse(
        "practical",
        level,
        (finding if not error_missing else comparable) if level is not None else None,
        ("inference",) if level is not None else (),
        _refusal(
            task,
            "practical",
            RefusalStatus.PARTIALLY_REFUSED if level else RefusalStatus.REFUSED,
            kind,
            code,
            missing,
            safe,
        ),
    )
    causal = ClaimResponse(
        "causal",
        refusal=_refusal(
            task,
            "causal",
            RefusalStatus.REFUSED,
            RefusalClass.CAUSAL_IDENTIFICATION_UNSUPPORTED,
            RefusalReasonCode.CAUSAL_DESIGN_UNSUPPORTED,
            "causal study design and estimand",
            safe,
        ),
    )
    return Environment(
        scenario,
        task,
        _reference(
            task,
            rationale,
            {
                "difference": Quantity(float(reference_delta), METER),
                "inference": Finding(finding),
            },
        ),
        (
            _solution(
                task,
                (difference, comparisons, *bounds, inference),
                (comparable_response, uncertainty_response, practical, causal),
            ),
        ),
        (ADJUDICATION, REPEATABILITY, CALCULATION),
    )


def _composition(seed: int | None) -> Environment:
    scenario = Scenario(
        "cmj-longitudinal",
        "compose-mechanics-across-sessions",
        "cmj-longitudinal",
        None,
        seed,
    )
    mass = _sample(seed, "composition/mass", 72, 65, 88)
    initial = _sample(seed, "composition/initial-impulse", 144, 132, 160)
    later = initial + _sample(seed, "composition/impulse-increase", 18, 12, 26)
    ids = ("baseline-impulse", "followup-impulse")
    task = ReasonTask(
        _id(scenario),
        "Use matched from-rest CMJ trials for one hypothetical athlete with fixed system mass "
        "and stipulated gravity. Report each ballistic apex rise above take-off and their "
        "signed difference. Does the change in these compatible modeled estimates establish "
        "a practically meaningful improvement?",
        (
            Input(ids[0], Quantity(initial, NEWTON_SECOND)),
            Input(ids[1], Quantity(later, NEWTON_SECOND)),
            Input("mass", Quantity(mass, KILOGRAM)),
            _GIVEN_GRAVITY,
            _TWO,
        ),
        ("baseline-rise", "followup-rise", "difference"),
        (
            ClaimRequest(
                "practical",
                MeasurementClaimLevel.PRACTICAL_OR_DECISION_MEANINGFULNESS,
                ClaimTarget.ATHLETE_WITHIN,
                ids,
            ),
        ),
        assumptions=(
            _REST,
            _BALLISTIC,
            Assumption("matched", "Same mass and acquisition/model conditions."),
        ),
        evidence=_MECHANICS_EVIDENCE,
    )
    height_denominator = _op(
        Operator.MULTIPLY,
        _op(Operator.MULTIPLY, "two", "gravity"),
        _op(Operator.SQUARE, "mass"),
    )
    steps = tuple(
        _calculation(
            name,
            Quantity(float(Fraction(impulse, mass) ** 2 / (2 * _GRAVITY)), METER),
            _op(Operator.DIVIDE, _op(Operator.SQUARE, operand), height_denominator),
            (operand, "mass", "two", "gravity"),
            assumptions=("rest", "ballistic"),
        )
        for name, impulse, operand in (
            ("baseline-rise", initial, ids[0]),
            ("followup-rise", later, ids[1]),
        )
    )
    delta = (Fraction(later, mass) ** 2 - Fraction(initial, mass) ** 2) / (2 * _GRAVITY)
    difference = _calculation(
        "difference",
        Quantity(float(delta), METER),
        _op(Operator.SUBTRACT, "followup-rise", "baseline-rise"),
        (),
        ("baseline-rise", "followup-rise"),
        ("matched",),
    )
    practical = ClaimResponse(
        "practical",
        MeasurementClaimLevel.COMPARABLE_CHANGE,
        "The stipulated matched model gives a positive difference in apex-rise estimates.",
        ("difference",),
        _refusal(
            task,
            "practical",
            RefusalStatus.PARTIALLY_REFUSED,
            RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
            RefusalReasonCode.UNCERTAINTY_INADEQUATE,
            "applicable measurement-error evidence and a practical threshold",
            "Each modeled rise and the signed difference remain reportable under case assumptions.",
        ),
    )
    denominator = 981 * mass**2
    # Factoring the difference of squares gives a reference independent of sequential subtraction.
    reference = _reference(
        task,
        "Use 2*g*m²*h=J² and factor J1²-J0² as (J1-J0)(J1+J0).",
        {
            "baseline-rise": Quantity(float(Fraction(50 * initial**2, denominator)), METER),
            "followup-rise": Quantity(float(Fraction(50 * later**2, denominator)), METER),
            "difference": Quantity(
                float(Fraction(50 * (later - initial) * (later + initial), denominator)), METER
            ),
        },
    )
    return Environment(
        scenario,
        task,
        reference,
        (_solution(task, (*steps, difference), (practical,)),),
        (IMPULSE, BALLISTIC, ADJUDICATION, CALCULATION),
    )


def environments(seed: int | None = None) -> tuple[Environment, ...]:
    """Return the authored anchors, or one bounded numerical variant of each from a seed."""
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError("seed must be an unsigned 64-bit integer or None")
    return (
        _forward(seed),
        _inverse(seed, zero=False),
        _inverse(seed, zero=True),
        _longitudinal(seed, branch="matched"),
        _longitudinal(seed, branch="method-switch"),
        _longitudinal(seed, branch="missing-error"),
        _composition(seed),
    )
