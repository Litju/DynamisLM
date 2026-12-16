"""Held-out compositional development families (design record section 4).

Each family composes primitives that are trained separately, joined at one junction that
no training family contains:

* ``bound-on-derived-quantity``: a certified absolute bound on a raw impulse reading is
  propagated exactly (Fractions) through the from-rest momentum relation ``v = J / m`` to a
  between-session change in derived velocity, and detectability is decided on that derived
  change. Body mass is stipulated exact, so the propagation is linear: a bound ``b`` on an
  impulse is a bound ``b / m`` on its velocity.
* ``identifiability-in-comparability``: a comparable-change decision that depends on
  whether the derived quantity is identified in both sessions.

Only the junction is untrained as a declared primitive. Mechanically (``subtree_shapes``),
CX2's only derivation subtree absent from training is its root comparison over trained
children. CX1 has two: the junction's propagated lower bound and a velocity difference
between two derived velocities, which no training family contains in unit-abstracted form.
Claims about CX1 are therefore about a new composition that includes that sub-derivation.
"""

from __future__ import annotations

from fractions import Fraction

from dynamislm.claims.models import ClaimTarget, MeasurementClaimLevel
from dynamislm.measurement.cmj.registry import KILOGRAM, METERS_PER_SECOND, NEWTON_SECOND
from dynamislm.refusal.models import RefusalClass, RefusalReasonCode, RefusalStatus
from projects.reason.contracts import ClaimRequest, Expression, Finding, StepResult
from projects.reason.environments import ADJUDICATION, IMPULSE, REPEATABILITY, _refusal
from projects.reason.pilot_curriculum import Draw, FamilySpec, Lineage, Variant
from projects.reason.pilot_families._common import (
    CALCULATION,
    Assumption,
    ClaimResponse,
    Environment,
    Input,
    Operator,
    Quantity,
    ReasonTask,
    Step,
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

_WITHIN = ClaimTarget.ATHLETE_WITHIN
_DETECTED = MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR
_NUMERICAL = MeasurementClaimLevel.NUMERICAL_CHANGE
_COMPARABLE = MeasurementClaimLevel.COMPARABLE_CHANGE


def _names(case: Environment, options: tuple[tuple[str, ...], ...]) -> tuple[str, ...]:
    visible = {item.id for item in case.task.inputs}
    found = [names for names in options if set(names) <= visible]
    if len(found) != 1:
        raise ValueError("inputs do not match one reviewed naming")
    return found[0]


def _velocity(impulse: str, mass: str) -> Expression:
    return op(Operator.DIVIDE, impulse, mass)


# --- CX1: calibration-bounded detectability of a derived velocity change ------------------

_FROM_REST = Assumption(
    "from-rest",
    "Each push starts from a motionless stance; velocity at the end of the push is net "
    "impulse divided by body mass, up positive.",
)
_EXACT_MASS = Assumption(
    "exact-mass", "Body mass is stipulated exact and identical in both sessions."
)
_INDEPENDENT = Assumption(
    "offset-model",
    "Each session's impulse reading has its own calibration error, of any sign, up to the "
    "certified bound; the two errors are unrelated.",
)
_SHARED = Assumption(
    "offset-model",
    "Both impulse readings carry one and the same additive calibration error, up to the "
    "certified bound, because one unchanged plate and calibration served both sessions.",
)
_DERIVED_NAMES = (
    ("impulse-week-1", "impulse-week-5", "jumper-mass", "impulse-certified-bound"),
    ("pre-camp-impulse", "post-camp-impulse", "athlete-body-mass", "plate-impulse-bound"),
)
_DERIVED_QUESTIONS = (
    "A hypothetical athlete's squat-jump net impulse is read on a force plate in week 1 and "
    "week 5; the plate certifies an absolute bound on each impulse reading. Derive the "
    "end-of-push velocity in each week, their difference, and the worst-case lower bound on "
    "the velocity change. Is a velocity increase established beyond calibration error?",
    "For one synthetic athlete, pre-camp and post-camp push-off impulses and body mass are "
    "given, with a certified bound on the plate's impulse reading. Propagate that bound into "
    "the derived velocity change and decide whether the velocity gain is detectable.",
)
_DERIVED_DETECTED = (
    "The derived velocity change stays above zero at the calibration bound: the increase "
    "is detected."
)
_DERIVED_NUMERICAL = "The derived velocity is numerically higher in the second session."
_DERIVED_MISSING = "a propagated lower bound on the velocity change strictly above zero"
_DERIVED_SAFE = "Both readings, both derived velocities and their difference remain reportable."


def _derived(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    first_id, second_id, mass_id, bound_id = _DERIVED_NAMES[variant.lineage.template]
    if variant.lineage.template == 0:
        mass = Fraction(draw.int("mass", 60, 90))
    else:
        mass = Fraction(draw.int("mass-half-kg", 120, 180), 2)
    first_ds = draw.int("first-impulse-ds", 1500, 2000)
    gain_ds = draw.int("gain-ds", 20, 80)
    # Independent errors could cancel the whole gain: 2 b exceeds the impulse gain strictly.
    bound_ds = gain_ds // 2 + draw.int("bound-excess-ds", 5, 20)
    first, second = Fraction(first_ds, 10), Fraction(first_ds + gain_ds, 10)
    bound = Fraction(bound_ds, 10)
    shared = variant.counterfactual
    task = ReasonTask(
        spec.case_id(variant),
        _DERIVED_QUESTIONS[variant.lineage.template],
        (
            Input(first_id, q(first, NEWTON_SECOND)),
            Input(second_id, q(second, NEWTON_SECOND)),
            Input(mass_id, q(mass, KILOGRAM)),
            Input(bound_id, q(bound, NEWTON_SECOND)),
        ),
        ("first-velocity", "second-velocity", "velocity-change", "lower"),
        (ClaimRequest("detect", _DETECTED, _WITHIN, (first_id, second_id)),),
        (_FROM_REST, _EXACT_MASS, _SHARED if shared else _INDEPENDENT),
    )
    v1, v2 = first / mass, second / mass
    steps: list[Step] = [
        _calculation(
            "first-velocity",
            Quantity(float(v1), METERS_PER_SECOND),
            _velocity(first_id, mass_id),
            (first_id, mass_id),
            assumptions=("from-rest",),
        ),
        _calculation(
            "second-velocity",
            Quantity(float(v2), METERS_PER_SECOND),
            _velocity(second_id, mass_id),
            (second_id, mass_id),
            assumptions=("from-rest",),
        ),
        _calculation(
            "velocity-change",
            Quantity(float(v2 - v1), METERS_PER_SECOND),
            op(Operator.SUBTRACT, "second-velocity", "first-velocity"),
            (),
            ("first-velocity", "second-velocity"),
            ("exact-mass",),
        ),
    ]
    if shared:
        # The common additive error cancels in the difference before division by mass.
        lower = v2 - v1
        steps.append(
            _calculation(
                "lower",
                Quantity(float(lower), METERS_PER_SECOND),
                "velocity-change",
                (),
                ("velocity-change",),
                ("offset-model",),
            )
        )
    else:
        lower = v2 - v1 - 2 * bound / mass
        steps.append(
            _calculation(
                "lower",
                Quantity(float(lower), METERS_PER_SECOND),
                op(
                    Operator.SUBTRACT,
                    "velocity-change",
                    op(Operator.DIVIDE, op(Operator.ADD, bound_id, bound_id), mass_id),
                ),
                (bound_id, mass_id),
                ("velocity-change",),
                ("offset-model",),
            )
        )
    if lower > 0:
        claim = ClaimResponse("detect", _DETECTED, _DERIVED_DETECTED, ("lower",))
    else:
        claim = ClaimResponse(
            "detect",
            _NUMERICAL,
            _DERIVED_NUMERICAL,
            ("velocity-change",),
            _refusal(
                task,
                "detect",
                RefusalStatus.PARTIALLY_REFUSED,
                RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
                RefusalReasonCode.UNCERTAINTY_INADEQUATE,
                _DERIVED_MISSING,
                _DERIVED_SAFE,
            ),
        )
    # Independent route: perturb the raw readings by explicit worst-case errors, then derive.
    if shared:
        offset = -bound  # any common offset gives the same difference
        low_second, high_first = second + offset, first + offset
    else:
        low_second, high_first = second - bound, first + bound
    reference = _reference(
        task,
        "Derive velocities from error-perturbed readings: (J2 - e2)/m - (J1 + e1)/m.",
        {
            "first-velocity": Quantity(float(first_ds / (10 * mass)), METERS_PER_SECOND),
            "second-velocity": Quantity(
                float((first_ds + gain_ds) / (10 * mass)), METERS_PER_SECOND
            ),
            "velocity-change": Quantity(float(gain_ds / (10 * mass)), METERS_PER_SECOND),
            "lower": Quantity(float(low_second / mass - high_first / mass), METERS_PER_SECOND),
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, tuple(steps), (claim,)),),
        (IMPULSE, REPEATABILITY, CALCULATION),
    )


def _derived_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    first_id, second_id, mass_id, bound_id = _names(case, _DERIVED_NAMES)
    stated = {item.id: item.statement for item in case.task.assumptions}
    if set(stated) != {"from-rest", "exact-mass", "offset-model"}:
        raise ValueError("case lacks the reviewed rest, mass and offset-model premises")
    first, second, mass, bound = (values[key] for key in (first_id, second_id, mass_id, bound_id))
    if min(first, mass, bound) <= 0 or second <= first:
        raise ValueError("givens fall outside the reviewed positive-increase structure")
    change = op(Operator.SUBTRACT, _velocity(second_id, mass_id), _velocity(first_id, mass_id))
    if stated["offset-model"] == _SHARED.statement:
        lower_expression: Expression = change
        lower = (second - first) / mass
    elif stated["offset-model"] == _INDEPENDENT.statement:
        lower_expression = op(
            Operator.SUBTRACT,
            change,
            op(Operator.DIVIDE, op(Operator.ADD, bound_id, bound_id), mass_id),
        )
        lower = (second - first - 2 * bound) / mass
    else:
        raise ValueError("unreviewed offset model")
    # Exact boundary: a propagated lower bound of exactly zero does not establish change.
    claim = (
        Claim(_DETECTED, _DERIVED_DETECTED, "lower")
        if lower > 0
        else Claim(
            _NUMERICAL,
            _DERIVED_NUMERICAL,
            "velocity-change",
            Refusal(
                RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
                RefusalReasonCode.UNCERTAINTY_INADEQUATE,
                _DERIVED_MISSING,
            ),
        )
    )
    return ScientificPolicy(
        {
            "first-velocity": Calculation(
                _velocity(first_id, mass_id), METERS_PER_SECOND, ("from-rest",)
            ),
            "second-velocity": Calculation(
                _velocity(second_id, mass_id), METERS_PER_SECOND, ("from-rest",)
            ),
            "velocity-change": Calculation(change, METERS_PER_SECOND, ("from-rest", "exact-mass")),
            "lower": Calculation(
                lower_expression, METERS_PER_SECOND, ("from-rest", "exact-mass", "offset-model")
            ),
        },
        claims=(("detect", claim),),
        safe_description=_DERIVED_SAFE,
    )


DERIVED_BOUND = FamilySpec(
    name="compositional-derived-velocity-bound",
    domain=5,
    split="development",
    archetype="impulse-bound-propagated-to-velocity-change",
    intervention="calibration-error-shared-across-sessions",
    primitives=frozenset(
        {
            "momentum-from-rest",
            "between-session-difference",
            "interval-lower-bound",
            "detectability-decision",
            "shared-offset-cancellation",
            "independent-offset-bounds",
            "bound-on-derived-quantity",
        }
    ),
    lineages=(
        Lineage("cx-derived-bound-weeks-a", 910_000, 0),
        Lineage("cx-derived-bound-camp-b", 920_000, 1),
    ),
    build=_derived,
    policy=_derived_policy,
    counterfactual=(
        "With identical readings, mass and bound, state that one common calibration error "
        "affects both readings; it cancels in the derived change and the increase is detected."
    ),
    junction="bound-on-derived-quantity",
)

# --- CX2: comparability requires the derived velocity to be identified in both sessions ---
# The system is constant: the athlete wears the same weighted vest, with the same plates, in
# both sessions. Only whether the loaded (athlete in vest) mass is recorded for session two
# differs, so identifiability of the session-two system mass alone decides comparability.
# The loaded mass is one weighed quantity, so velocity divides by a single given.

_PUSH = Assumption(
    "from-rest",
    "Each trial starts motionless; end-of-push velocity is net impulse on athlete plus vest "
    "divided by their loaded mass, up positive.",
)
_SETUP = Assumption(
    "same-protocol",
    "Plate, processing, jump instructions and the vest with its plate loading are identical "
    "in both sessions; the moving system is the athlete wearing that vest.",
)
_SECOND_UNWEIGHED = (
    "The athlete was weighed wearing the vest before session one, giving the loaded mass; "
    "no weighing was made before session two, and body mass can differ between sessions.",
    "The loaded mass (athlete in vest) is logged for the earlier trial only; the later "
    "trial's loaded mass was not recorded, and body mass can change between trials.",
)
_BOTH_WEIGHED = (
    "The athlete was weighed wearing the vest before each session; both weighings equal "
    "the given loaded mass.",
    "The loaded mass (athlete in vest) is logged for both trials, and both logs record the "
    "given value.",
)
_COMPARE_NAMES = (
    ("session-one-impulse", "session-two-impulse", "loaded-mass"),
    ("earlier-impulse", "later-impulse", "logged-loaded-mass"),
)
_COMPARE_QUESTIONS = (
    "A hypothetical athlete performs weighted-vest jumps in two sessions; net push-off "
    "impulse and a loaded (athlete in vest) mass are given. Give the end-of-push velocity for each "
    "session where it is determined, then decide whether the two velocities form a "
    "comparable within-athlete change.",
    "Two vest-loaded jump trials of one synthetic athlete report net impulse from a still "
    "start, with a logged loaded mass of the athlete in the vest. For each trial, is the "
    "end-of-push velocity identified? Can the earlier and later velocities be compared as a "
    "change?",
)
_SECOND_UNIDENTIFIED = (
    "The second-session velocity is not identified: that session's loaded mass is unrecorded."
)
_NOT_COMPARABLE = (
    "One velocity is not identified, so the sessions do not define a comparable velocity change."
)
_COMPARABLE_FINDING = (
    "Both velocities are identified for the same vest-loaded system, so the pair is comparable."
)
_COMPARABLE_CLAIM = "The two vest-loaded velocities form a comparable within-athlete change."
_COMPARE_MISSING = "the recorded loaded mass for the second session"
_COMPARE_SAFE = "Both impulses and the first-session velocity remain reportable."
# Refusal: COMPARABILITY_UNESTABLISHED (trained in domain 7) with MISSING_METADATA (trained
# in domains 4 and 8). The combination is new: comparability is unestablished because a
# required system-mass record is missing, not because methods or protocols differ, so no
# estimator or protocol mismatch code applies.
_COMPARE_REFUSAL = Refusal(
    RefusalClass.COMPARABILITY_UNESTABLISHED,
    RefusalReasonCode.MISSING_METADATA,
    _COMPARE_MISSING,
)


def _system_velocity(impulse: str, loaded: str) -> Expression:
    return op(Operator.DIVIDE, impulse, loaded)


def _compare(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    template = variant.lineage.template
    first_id, second_id, mass_id = _COMPARE_NAMES[template]
    if template == 0:
        mass = Fraction(draw.int("mass", 62, 92))
    else:
        mass = Fraction(draw.int("mass-half-kg", 116, 176), 2)
    vest = Fraction(draw.int("vest-half-kg", 10, 30), 2)
    first_mm = draw.int("first-velocity-mm-s", 1500, 2100)
    second_mm = first_mm + draw.int("velocity-gain-mm-s", 50, 250)
    system = mass + vest
    first, second = system * Fraction(first_mm, 1000), system * Fraction(second_mm, 1000)
    identified = variant.counterfactual
    record = Assumption(
        "vest-record", (_BOTH_WEIGHED if identified else _SECOND_UNWEIGHED)[template]
    )
    ids = (first_id, second_id)
    task = ReasonTask(
        spec.case_id(variant),
        _COMPARE_QUESTIONS[template],
        (
            Input(first_id, q(first, NEWTON_SECOND)),
            Input(second_id, q(second, NEWTON_SECOND)),
            Input(mass_id, q(system, KILOGRAM)),
        ),
        ("first-velocity", "second-velocity", "comparison"),
        (ClaimRequest("comparable", _COMPARABLE, _WITHIN, ids),),
        (_PUSH, _SETUP, record),
    )
    first_step = _calculation(
        "first-velocity",
        Quantity(float(first / system), METERS_PER_SECOND),
        _system_velocity(first_id, mass_id),
        (first_id, mass_id),
        assumptions=("from-rest", "vest-record"),
    )
    second_expected: StepResult
    if identified:
        second_step = _calculation(
            "second-velocity",
            Quantity(float(second / system), METERS_PER_SECOND),
            _system_velocity(second_id, mass_id),
            (second_id, mass_id),
            assumptions=("from-rest", "vest-record"),
        )
        second_expected = Quantity(float(Fraction(second_mm, 1000)), METERS_PER_SECOND)
        comparison = _COMPARABLE_FINDING
        claim = ClaimResponse("comparable", _COMPARABLE, _COMPARABLE_CLAIM, ("comparison",))
    else:
        second_step = _find(
            "second-velocity", _SECOND_UNIDENTIFIED, (second_id,), (), ("vest-record",)
        )
        second_expected = Finding(_SECOND_UNIDENTIFIED)
        comparison = _NOT_COMPARABLE
        claim = ClaimResponse(
            "comparable",
            refusal=_refusal(
                task,
                "comparable",
                RefusalStatus.REFUSED,
                _COMPARE_REFUSAL.kind,
                _COMPARE_REFUSAL.code,
                _COMPARE_MISSING,
                _COMPARE_SAFE,
            ),
        )
    comparison_step = _find(
        "comparison",
        comparison,
        ids,
        ("first-velocity", "second-velocity"),
        ("same-protocol", "vest-record"),
    )
    reference = _reference(
        task,
        "Generating velocities; an unrecorded loaded mass leaves session two unknown.",
        {
            "first-velocity": Quantity(float(Fraction(first_mm, 1000)), METERS_PER_SECOND),
            "second-velocity": second_expected,
            "comparison": Finding(comparison),
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (first_step, second_step, comparison_step), (claim,)),),
        (IMPULSE, ADJUDICATION, CALCULATION),
    )


def _compare_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    first_id, second_id, mass_id = _names(case, _COMPARE_NAMES)
    stated = {item.id: item.statement for item in case.task.assumptions}
    if set(stated) != {"from-rest", "same-protocol", "vest-record"}:
        raise ValueError("case lacks the reviewed rest, protocol and vest-record premises")
    if min(values[key] for key in (first_id, second_id, mass_id)) <= 0:
        raise ValueError("givens fall outside the reviewed positive structure")
    ids = (first_id, second_id)
    second: Calculation | Interpretation
    if stated["vest-record"] in _BOTH_WEIGHED:
        second = Calculation(
            _system_velocity(second_id, mass_id),
            METERS_PER_SECOND,
            ("from-rest", "vest-record"),
        )
        comparison = _COMPARABLE_FINDING
        claim = Claim(_COMPARABLE, _COMPARABLE_CLAIM, _COMPARABLE_FINDING)
    elif stated["vest-record"] in _SECOND_UNWEIGHED:
        second = Interpretation(_SECOND_UNIDENTIFIED, (second_id,), ("vest-record",))
        comparison = _NOT_COMPARABLE
        claim = Claim(None, None, None, _COMPARE_REFUSAL)
    else:
        raise ValueError("unreviewed vest-record statement")
    return ScientificPolicy(
        {
            "first-velocity": Calculation(
                _system_velocity(first_id, mass_id),
                METERS_PER_SECOND,
                ("from-rest", "vest-record"),
            ),
            "second-velocity": second,
            "comparison": Interpretation(comparison, ids, ("same-protocol", "vest-record")),
        },
        claims=(("comparable", claim),),
        safe_description=_COMPARE_SAFE,
    )


IDENTIFIED_COMPARISON = FamilySpec(
    name="compositional-identified-comparison",
    domain=7,
    split="development",
    archetype="comparability-requires-recorded-load-mass",
    intervention="load-mass-recorded-both-sessions",
    primitives=frozenset(
        {
            "momentum-from-rest",
            "missing-quantity-refusal",
            "identifiability-in-comparability",
        }
    ),
    lineages=(
        Lineage("cx-identified-comparison-ball-a", 930_000, 0),
        Lineage("cx-identified-comparison-vest-b", 940_000, 1),
    ),
    build=_compare,
    policy=_compare_policy,
    counterfactual=(
        "With identical impulses and loaded mass, state that the athlete was weighed in the "
        "same vest before both sessions; both velocities are identified and comparable."
    ),
    junction="identifiability-in-comparability",
)


FAMILIES = (DERIVED_BOUND, IDENTIFIED_COMPARISON)
