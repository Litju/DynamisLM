"""Domain 4: shared and independent additive calibration offsets.

Bounds apply only to directly measured quantities (contact time, peak force, radar speed);
no family bounds a mechanics-derived quantity. Every decision is exact interval arithmetic
over the visible readings and the stated offset model. Each policy reads the offset model
from the visible assumption text and fails closed on any other statement.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from itertools import product

from dynamislm.claims.models import ClaimTarget, MeasurementClaimLevel
from dynamislm.measurement.cmj.registry import METERS_PER_SECOND, NEWTON, SECOND
from dynamislm.measurement.identity import UnitReference
from dynamislm.refusal.models import RefusalClass, RefusalReasonCode, RefusalStatus
from projects.reason.contracts import (
    ClaimRequest,
    Expression,
    Finding,
    Operator,
    Quantity,
    Step,
    StepResult,
)
from projects.reason.environments import REPEATABILITY, _refusal
from projects.reason.pilot_curriculum import Draw, FamilySpec, Lineage, Variant
from projects.reason.pilot_families._common import (
    CALCULATION,
    Assumption,
    ClaimResponse,
    Environment,
    Input,
    ReasonTask,
    _calculation,
    _find,
    _reference,
    _solution,
    op,
    q,
)
from projects.reason.scientific_policy import (
    Calculation,
    Claim,
    Interpretation,
    Refusal,
    ScientificPolicy,
)

# Claims are requested at practical meaningfulness. No practical-change threshold is ever
# given, so that level is always refused; the supported level below it is the decision.
_PRACTICAL = MeasurementClaimLevel.PRACTICAL_OR_DECISION_MEANINGFULNESS
_ERROR_LEVEL = MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR
_COMPARABLE_LEVEL = MeasurementClaimLevel.COMPARABLE_CHANGE
_NUMERIC_LEVEL = MeasurementClaimLevel.NUMERICAL_CHANGE
# The verifier binds exactly one reason code and one missing item per refusal. Where the
# shared ``scope`` premise states the readings are comparable apart from bounded offsets
# (mat latency, plate offsets), a not-established state is supported at COMPARABLE_CHANGE and
# refused above it with UNCERTAINTY_INADEQUATE. Where one device has no offset bound (lapsed
# radar certificate), the comparability bridge fails and support stops at NUMERICAL_CHANGE.
# The single missing item names both blockers: the offset bound and the practical threshold.
_NO_THRESHOLD = Refusal(
    RefusalClass.EVIDENCE_SCOPE_UNSUPPORTED,
    RefusalReasonCode.MISSING_METADATA,
    "a stated practical-change threshold",
)


def _offset_model(case: Environment, models: dict[str, str]) -> str:
    """Name of the stated offset model; any other statement is outside the reviewed scope."""
    statement = next(
        (item.statement for item in case.task.assumptions if item.id == "offset"), None
    )
    names = [name for name, text in models.items() if text == statement]
    if len(names) != 1:
        raise ValueError("offset model is outside the reviewed structure")
    return names[0]


def _corners(
    before: Fraction,
    after: Fraction,
    before_offsets: Iterable[Fraction],
    after_offsets: Iterable[Fraction],
) -> list[Fraction]:
    """True change (after - o_after) - (before - o_before) at every offset corner."""
    return [
        (after - late) - (before - early)
        for early, late in product(tuple(before_offsets), tuple(after_offsets))
    ]


def _environment(
    spec: FamilySpec,
    variant: Variant,
    task: ReasonTask,
    steps: tuple[Step, ...],
    claim: ClaimResponse,
    rationale: str,
    answers: dict[str, StepResult],
) -> Environment:
    return Environment(
        spec.scenario(variant),
        task,
        _reference(task, rationale, answers),
        (_solution(task, steps, (claim,)),),
        (REPEATABILITY, CALCULATION),
    )


def _partial(
    task: ReasonTask,
    claim: str,
    level: MeasurementClaimLevel,
    statement: str,
    support: str,
    refusal: Refusal,
    safe: str,
) -> ClaimResponse:
    """Claim supported at ``level`` and refused above it."""
    return ClaimResponse(
        claim,
        level,
        statement,
        (support,),
        _refusal(
            task,
            claim,
            RefusalStatus.PARTIALLY_REFUSED,
            refusal.kind,
            refusal.code,
            refusal.missing,
            safe,
        ),
    )


def _mm(value: int, unit: UnitReference) -> Quantity:
    return q(Fraction(value, 1000), unit)


# --- Training: one shared mat latency cancels; independent latencies do not ----------------

_CONTACT = ("contact-before", "contact-after")
_LATENCY_MODELS = {
    "shared": (
        "Both contact times carry one common additive timing offset, at most the stated "
        "latency bound in size."
    ),
    "independent": (
        "Each contact time carries its own independent additive timing offset, each at most "
        "the stated latency bound in size."
    ),
}
_LATENCY_SCOPE = Assumption(
    "scope",
    "Both sessions use the same contact mat, protocol and processing; apart from the additive "
    "timing offset in the stated offset model, the readings are comparable and otherwise exact.",
)
_LATENCY_QUESTIONS = (
    "A hypothetical athlete's drop-jump ground contact time is read from a contact mat before "
    "and after a training block. Report the recorded change and the upper bound on the true "
    "change under the stated offset model. Then give the strongest supported claim about the "
    "change; no practical-change threshold is given.",
    "Two synthetic contact-time readings, one per session, are compared for a single "
    "athlete. The assumptions describe the mat's additive timing offset. Give follow-up "
    "minus baseline and the largest true change compatible with the offsets. Decide how far "
    "a claim that contact time decreased can go, without any practical threshold.",
)
_LATENCY_SUPPORTED = (
    "Within the offset-only error model, contact time decreased: the shared offset cancels."
)
_LATENCY_NUMERIC = (
    "The comparable contact times differ, but independent offsets leave the direction unresolved."
)
_LATENCY_REFUSAL = Refusal(
    RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
    RefusalReasonCode.UNCERTAINTY_INADEQUATE,
    "offset bounds narrower than the recorded decrease, and a stated practical-change threshold",
)
_LATENCY_SAFE = "The two recorded contact times and their raw difference remain describable."
_RAW_CONTACT = op(Operator.SUBTRACT, "contact-after", "contact-before")


def _latency_upper(model: str) -> Expression:
    if model == "shared":
        return _RAW_CONTACT
    return op(Operator.ADD, _RAW_CONTACT, op(Operator.ADD, "latency-bound", "latency-bound"))


def _latency(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    before = draw.int("contact-before-ms", 200, 260)
    decrease = draw.int("decrease-ms", 8, 14)
    bound = draw.int("latency-bound-ms", 8, 12)  # 2 * bound >= 16 > decrease
    model = "independent" if variant.counterfactual else "shared"
    task = ReasonTask(
        spec.case_id(variant),
        _LATENCY_QUESTIONS[variant.lineage.template],
        (
            Input("contact-before", _mm(before, SECOND)),
            Input("contact-after", _mm(before - decrease, SECOND)),
            Input("latency-bound", _mm(bound, SECOND)),
        ),
        ("difference", "upper"),
        (ClaimRequest("practical", _PRACTICAL, ClaimTarget.ATHLETE_WITHIN, _CONTACT),),
        (_LATENCY_SCOPE, Assumption("offset", _LATENCY_MODELS[model])),
    )
    raw = Fraction(-decrease, 1000)
    upper = raw if model == "shared" else raw + Fraction(2 * bound, 1000)
    difference = _calculation("difference", Quantity(float(raw), SECOND), _RAW_CONTACT, _CONTACT)
    upper_inputs = ("latency-bound",) if model == "independent" else ()
    upper_step = _calculation(
        "upper",
        Quantity(float(upper), SECOND),
        "difference"
        if model == "shared"
        else op(Operator.ADD, "difference", op(Operator.ADD, "latency-bound", "latency-bound")),
        upper_inputs,
        ("difference",),
        ("scope", "offset"),
    )
    claim = (
        _partial(
            task,
            "practical",
            _ERROR_LEVEL,
            _LATENCY_SUPPORTED,
            "upper",
            _NO_THRESHOLD,
            _LATENCY_SAFE,
        )
        if upper < 0
        else _partial(
            task,
            "practical",
            _COMPARABLE_LEVEL,
            _LATENCY_NUMERIC,
            "difference",
            _LATENCY_REFUSAL,
            _LATENCY_SAFE,
        )
    )
    # Independent route: enumerate offset corners. A shared offset moves both readings alike.
    t0, t1, b = Fraction(before, 1000), Fraction(before - decrease, 1000), Fraction(bound, 1000)
    if model == "shared":
        corners = [(t1 - o) - (t0 - o) for o in (-b, b)]
    else:
        corners = _corners(t0, t1, (-b, b), (-b, b))
    return _environment(
        spec,
        variant,
        task,
        (difference, upper_step),
        claim,
        "Enumerate the offset corners of the stated model; the largest corner bounds true change.",
        {
            "difference": Quantity(float(t1 - t0), SECOND),
            "upper": Quantity(float(max(corners)), SECOND),
        },
    )


def _latency_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    raw = values["contact-after"] - values["contact-before"]
    if min(values["contact-before"], values["contact-after"], values["latency-bound"]) <= 0:
        raise ValueError("contact times and latency bound must be positive")
    if raw >= 0:
        raise ValueError("the reviewed structure concerns a recorded decrease")
    model = _offset_model(case, _LATENCY_MODELS)
    upper = raw if model == "shared" else raw + 2 * values["latency-bound"]
    established = upper < 0  # An upper bound of exactly zero does not establish a decrease.
    return ScientificPolicy(
        {
            "difference": Calculation(_RAW_CONTACT, SECOND),
            "upper": Calculation(_latency_upper(model), SECOND, ("scope", "offset")),
        },
        claims=(
            (
                "practical",
                Claim(_ERROR_LEVEL, _LATENCY_SUPPORTED, "upper", _NO_THRESHOLD)
                if established
                else Claim(_COMPARABLE_LEVEL, _LATENCY_NUMERIC, "difference", _LATENCY_REFUSAL),
            ),
        ),
        safe_description=_LATENCY_SAFE,
    )


LATENCY = FamilySpec(
    name="calibration-shared-mat-latency",
    domain=4,
    split="train",
    archetype="shared-timing-offset-cancels-in-session-difference",
    intervention="latency-offsets-independent",
    primitives=frozenset(
        {
            "shared-offset-cancellation",
            "independent-offset-bounds",
            "bound-on-measured-quantity",
            "between-session-difference",
        }
    ),
    lineages=(
        Lineage("calibration-latency-a", 410_000, 0),
        Lineage("calibration-latency-b", 420_000, 1),
    ),
    build=_latency,
    policy=_latency_policy,
    counterfactual="The same readings carry independent, not shared, latency offsets.",
)

# --- Training: per-plate versus relative (side-by-side) zero-offset bound ------------------

_FORCE = ("force-before", "force-after")
_PLATE_MODELS = {
    "per-plate": (
        "Each plate's additive zero offset is independently bounded in size by the stated "
        "offset bound."
    ),
    "relative": (
        "A side-by-side check bounds the difference between the two plates' additive zero "
        "offsets by the stated offset bound."
    ),
}
_PLATE_SCOPE = Assumption(
    "scope",
    "Both plates run the same protocol and processing under a certified offset model; apart "
    "from the additive zero offsets it bounds, the peak-force readings are comparable.",
)
_PLATE_QUESTIONS = (
    "Isometric mid-thigh pull peak force for one hypothetical athlete was recorded on force "
    "plate A at baseline and plate B at follow-up. Using the stated offset bound, report the "
    "difference and the worst-case lower bound on the true change. Then give the strongest "
    "supported claim about the change; no practical-change threshold is given.",
    "Two synthetic peak-force readings come from two different force plates, one per "
    "session. One offset bound is given; the assumptions say what it bounds. Give follow-up "
    "minus baseline and the smallest true change consistent with it. Decide how far a claim "
    "that peak force increased can go, without any practical threshold.",
)
_PLATE_SUPPORTED = "Peak force increased by more than the plate offsets can account for."
_PLATE_NUMERIC = "The comparable peak forces differ, but the plate offsets could produce the gap."
_PLATE_REFUSAL = Refusal(
    RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
    RefusalReasonCode.UNCERTAINTY_INADEQUATE,
    "a relative plate-offset bound below the recorded increase, and a practical-change threshold",
)
_PLATE_SAFE = "The two recorded peak forces and their raw difference remain describable."
_RAW_FORCE = op(Operator.SUBTRACT, "force-after", "force-before")


def _plate_lower(model: str) -> Expression:
    if model == "relative":
        return op(Operator.SUBTRACT, _RAW_FORCE, "offset-bound")
    return op(Operator.SUBTRACT, _RAW_FORCE, op(Operator.ADD, "offset-bound", "offset-bound"))


def _plate(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    before = draw.int("force-before", 1800, 2600)
    bound = draw.int("offset-bound", 20, 30)
    increase = draw.int("increase", bound + 4, 2 * bound - 4)  # bound < increase < 2 * bound
    model = "relative" if variant.counterfactual else "per-plate"
    task = ReasonTask(
        spec.case_id(variant),
        _PLATE_QUESTIONS[variant.lineage.template],
        (
            Input("force-before", q(before, NEWTON)),
            Input("force-after", q(before + increase, NEWTON)),
            Input("offset-bound", q(bound, NEWTON)),
        ),
        ("difference", "lower"),
        (ClaimRequest("practical", _PRACTICAL, ClaimTarget.ATHLETE_WITHIN, _FORCE),),
        (_PLATE_SCOPE, Assumption("offset", _PLATE_MODELS[model])),
    )
    width = bound if model == "relative" else 2 * bound
    lower = increase - width
    difference = _calculation("difference", Quantity(increase, NEWTON), _RAW_FORCE, _FORCE)
    lower_step = _calculation(
        "lower",
        Quantity(lower, NEWTON),
        op(Operator.SUBTRACT, "difference", "offset-bound")
        if model == "relative"
        else op(Operator.SUBTRACT, "difference", op(Operator.ADD, "offset-bound", "offset-bound")),
        ("offset-bound",),
        ("difference",),
        ("scope", "offset"),
    )
    claim = (
        _partial(
            task, "practical", _ERROR_LEVEL, _PLATE_SUPPORTED, "lower", _NO_THRESHOLD, _PLATE_SAFE
        )
        if lower > 0
        else _partial(
            task,
            "practical",
            _COMPARABLE_LEVEL,
            _PLATE_NUMERIC,
            "difference",
            _PLATE_REFUSAL,
            _PLATE_SAFE,
        )
    )
    # Independent route: corners of the offset region. Only o_B - o_A enters the change, so
    # the relative model has corners o_B - o_A = +/- bound with o_A fixed at zero.
    f0, f1, b = Fraction(before), Fraction(before + increase), Fraction(bound)
    if model == "relative":
        corners = _corners(f0, f1, (Fraction(0),), (-b, b))
    else:
        corners = _corners(f0, f1, (-b, b), (-b, b))
    return _environment(
        spec,
        variant,
        task,
        (difference, lower_step),
        claim,
        "Enumerate offset corners of the stated bound; the smallest corner bounds true change.",
        {
            "difference": Quantity(float(f1 - f0), NEWTON),
            "lower": Quantity(float(min(corners)), NEWTON),
        },
    )


def _plate_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    raw = values["force-after"] - values["force-before"]
    if min(values["force-before"], values["offset-bound"]) <= 0 or raw <= 0:
        raise ValueError(
            "the reviewed structure concerns a recorded increase with a positive bound"
        )
    model = _offset_model(case, _PLATE_MODELS)
    width = values["offset-bound"] * (1 if model == "relative" else 2)
    established = raw - width > 0  # A lower bound of exactly zero does not establish change.
    return ScientificPolicy(
        {
            "difference": Calculation(_RAW_FORCE, NEWTON),
            "lower": Calculation(_plate_lower(model), NEWTON, ("scope", "offset")),
        },
        claims=(
            (
                "practical",
                Claim(_ERROR_LEVEL, _PLATE_SUPPORTED, "lower", _NO_THRESHOLD)
                if established
                else Claim(_COMPARABLE_LEVEL, _PLATE_NUMERIC, "difference", _PLATE_REFUSAL),
            ),
        ),
        safe_description=_PLATE_SAFE,
    )


PLATE = FamilySpec(
    name="calibration-plate-offset-scope",
    domain=4,
    split="train",
    archetype="per-device-versus-relative-offset-bound",
    intervention="relative-offset-certified",
    primitives=frozenset(
        {
            "independent-offset-bounds",
            "interval-lower-bound",
            "bound-on-measured-quantity",
            "between-session-difference",
        }
    ),
    lineages=(
        Lineage("calibration-plate-a", 430_000, 0),
        Lineage("calibration-plate-b", 440_000, 1),
    ),
    build=_plate,
    policy=_plate_policy,
    counterfactual="The same bound applies to the relative plate offset, not to each plate.",
)

# --- Development: an unknown offset bound withholds the lower bound and the claim ----------

_SPEED = ("speed-first", "speed-second")
_RADAR_MODELS = {
    "certified": (
        "Both radar units hold current certificates bounding each unit's independent additive "
        "offset by the stated certificate bound."
    ),
    "lapsed": (
        "Only the first-session radar unit holds a current certificate with the stated bound; "
        "the second unit's certificate lapsed and its offset bound is unknown."
    ),
}
_RADAR_SCOPE = Assumption(
    "scope", "Additive radar offsets are the only error source considered for these speeds."
)
_RADAR_QUESTIONS = (
    "A hypothetical sprinter's peak running speed is read by radar units in two sessions. "
    "Report the speed difference and the worst-case lower bound on the true change from the "
    "certificate bound. Then give the strongest supported claim about the change; no "
    "practical-change threshold is given.",
    "Two synthetic radar readings of maximal sprint speed are compared across sessions. Each "
    "radar unit may carry an additive offset, and certification status is stated in the "
    "assumptions. Give second minus first and its lower bound if identified. Decide how far a "
    "claim that speed increased can go, without any practical threshold.",
)
_RADAR_SUPPORTED = "Sprint speed increased by more than both certified radar offsets combined."
_RADAR_NUMERIC = (
    "The radar readings differ numerically; with the second unit's offset unbounded, they are "
    "not bridged as comparable."
)
_RADAR_UNBOUNDED = "No lower bound is identified: the second radar unit's offset is unbounded."
_RADAR_REFUSAL = Refusal(
    RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
    RefusalReasonCode.UNCERTAINTY_INADEQUATE,
    "a current second-unit radar offset bound, and a stated practical-change threshold",
)
_RADAR_SAFE = "The two radar readings and their raw difference remain describable."
_RAW_SPEED = op(Operator.SUBTRACT, "speed-second", "speed-first")
_RADAR_LOWER = op(
    Operator.SUBTRACT, _RAW_SPEED, op(Operator.ADD, "certificate-bound", "certificate-bound")
)


def _radar(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    first = draw.int("speed-first-cm", 800, 920)
    # Disjoint from every training m/s change range (estimator switch draws 6-24), so no
    # development answer can repeat a training answer by construction.
    increase = draw.int("increase-cm", 25, 40)
    bound = draw.int("certificate-bound-cm", 4, 8)  # 2 * bound <= 16 < increase
    model = "lapsed" if variant.counterfactual else "certified"
    task = ReasonTask(
        spec.case_id(variant),
        _RADAR_QUESTIONS[variant.lineage.template],
        (
            Input("speed-first", q(Fraction(first, 100), METERS_PER_SECOND)),
            Input("speed-second", q(Fraction(first + increase, 100), METERS_PER_SECOND)),
            Input("certificate-bound", q(Fraction(bound, 100), METERS_PER_SECOND)),
        ),
        ("change", "lower"),
        (ClaimRequest("practical", _PRACTICAL, ClaimTarget.ATHLETE_WITHIN, _SPEED),),
        (_RADAR_SCOPE, Assumption("offset", _RADAR_MODELS[model])),
    )
    raw = Fraction(increase, 100)
    change = _calculation("change", Quantity(float(raw), METERS_PER_SECOND), _RAW_SPEED, _SPEED)
    v0, v1, b = Fraction(first, 100), Fraction(first + increase, 100), Fraction(bound, 100)
    lower_reference: Quantity | Finding
    if model == "lapsed":
        lower_step = _find("lower", _RADAR_UNBOUNDED, (), ("change",), ("scope", "offset"))
        lower_reference = Finding(_RADAR_UNBOUNDED)
        claim = _partial(
            task, "practical", _NUMERIC_LEVEL, _RADAR_NUMERIC, "change", _RADAR_REFUSAL, _RADAR_SAFE
        )
    else:
        lower = raw - 2 * b
        lower_step = _calculation(
            "lower",
            Quantity(float(lower), METERS_PER_SECOND),
            op(
                Operator.SUBTRACT,
                "change",
                op(Operator.ADD, "certificate-bound", "certificate-bound"),
            ),
            ("certificate-bound",),
            ("change",),
            ("scope", "offset"),
        )
        # Independent route: smallest true change over the four certified offset corners.
        lower_reference = Quantity(
            float(min(_corners(v0, v1, (-b, b), (-b, b)))), METERS_PER_SECOND
        )
        claim = _partial(
            task, "practical", _ERROR_LEVEL, _RADAR_SUPPORTED, "lower", _NO_THRESHOLD, _RADAR_SAFE
        )
    return _environment(
        spec,
        variant,
        task,
        (change, lower_step),
        claim,
        "Enumerate certified offset corners; an uncertified offset leaves no finite corner.",
        {"change": Quantity(float(v1 - v0), METERS_PER_SECOND), "lower": lower_reference},
    )


def _radar_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    raw = values["speed-second"] - values["speed-first"]
    if min(values["speed-first"], values["certificate-bound"]) <= 0 or raw <= 0:
        raise ValueError(
            "the reviewed structure concerns a recorded increase with a positive bound"
        )
    model = _offset_model(case, _RADAR_MODELS)
    lower: Calculation | Interpretation
    if model == "lapsed":
        lower = Interpretation(_RADAR_UNBOUNDED, (), ("scope", "offset"))
        claim = Claim(_NUMERIC_LEVEL, _RADAR_NUMERIC, "change", _RADAR_REFUSAL)
    else:
        lower = Calculation(_RADAR_LOWER, METERS_PER_SECOND, ("scope", "offset"))
        established = raw - 2 * values["certificate-bound"] > 0
        if not established:
            raise ValueError("certified offsets must leave a positive lower bound in this family")
        claim = Claim(_ERROR_LEVEL, _RADAR_SUPPORTED, "lower", _NO_THRESHOLD)
    return ScientificPolicy(
        {"change": Calculation(_RAW_SPEED, METERS_PER_SECOND), "lower": lower},
        claims=(("practical", claim),),
        safe_description=_RADAR_SAFE,
    )


RADAR = FamilySpec(
    name="calibration-radar-lapsed-certificate",
    domain=4,
    split="development",
    archetype="unknown-offset-bound-withholds-direction",
    intervention="second-unit-bound-unknown",
    primitives=frozenset(
        {"independent-offset-bounds", "bound-on-measured-quantity", "missing-quantity-refusal"}
    ),
    lineages=(
        Lineage("calibration-radar-a", 450_000, 0),
        Lineage("calibration-radar-b", 460_000, 1),
    ),
    build=_radar,
    policy=_radar_policy,
    counterfactual="The second radar unit's certificate lapsed; its offset bound is unknown.",
)

FAMILIES = (LATENCY, PLATE, RADAR)
