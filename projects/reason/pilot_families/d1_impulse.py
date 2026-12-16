"""Domain 1: signed multi-segment impulse and momentum."""

from __future__ import annotations

from fractions import Fraction
from math import isqrt

from dynamislm.measurement.cmj.registry import (
    KILOGRAM,
    METER,
    METERS_PER_SECOND,
    NEWTON_SECOND,
    SECOND,
)
from projects.reason.contracts import Expression, Finding, Operator, Quantity, Step
from projects.reason.environments import BALLISTIC, IMPULSE
from projects.reason.pilot_curriculum import Draw, FamilySpec, Lineage, Variant
from projects.reason.pilot_families._common import (
    G_INPUT,
    GRAVITY,
    TWO,
    UP,
    Assumption,
    Environment,
    Input,
    ReasonTask,
    _calculation,
    _find,
    _reference,
    _solution,
    height,
    op,
    q,
)
from projects.reason.scientific_policy import Calculation, Interpretation, ScientificPolicy

# --- Three-phase impulse to take-off; the counterfactual withholds the take-off event -------

_REST = Assumption(
    "rest", "The athlete stands quietly before the window: vertical velocity is zero."
)
_TAKEOFF = Assumption(
    "window", "The window ends at take-off: ground contact ends at its last sample."
)
_OPEN_END = Assumption(
    "window", "The window ends at a fixed analysis time; contact at that time is not reported."
)
_BALLISTIC = Assumption("ballistic", "After take-off only uniform gravity acts on the athlete.")
_SIGNS = Assumption("signs", UP)
_PHASES = ("unweighting", "braking", "propulsion")
_THREE_PHASE_QUESTIONS = (
    "A countermovement jump is analysed in three phases. The net vertical impulse of each "
    "phase is given with its sign. Find the vertical velocity at the end of the window and "
    "the ballistic rise above take-off.",
    "Force-plate processing reports body-weight-corrected impulse for the unweighting, "
    "braking and propulsion phases of one jump. Using momentum, report end-of-window "
    "vertical velocity, then the rise of the centre of mass above take-off.",
)
_UNIDENTIFIED_RISE = (
    "Rise above take-off is not identified: the window end is not reported as take-off."
)


def _statement(case: Environment, key: str) -> str:
    """Text of the single stated assumption ``key``; policies key on wording, not on IDs."""
    matches = [item.statement for item in case.task.assumptions if item.id == key]
    if len(matches) != 1:
        raise ValueError(f"exactly one {key} statement is required")
    return matches[0]


def _net(*terms: str) -> Expression | str:
    total: Expression | str = terms[0]
    for term in terms[1:]:
        total = op(Operator.ADD, total, term)
    return total


def _three_phase(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    # Standard CMJ phases: braking ends at zero centre-of-mass velocity, so the braking
    # impulse exactly cancels the unweighting impulse.
    unweighting = draw.int("unweighting", 30, 60)
    impulses = (-unweighting, unweighting, draw.int("propulsion", 110, 170))
    mass = draw.int("mass", 60, 90)
    end = _OPEN_END if variant.counterfactual else _TAKEOFF
    task = ReasonTask(
        spec.case_id(variant),
        _THREE_PHASE_QUESTIONS[variant.lineage.template],
        (
            *(
                Input(name, q(value, NEWTON_SECOND))
                for name, value in zip(_PHASES, impulses, strict=True)
            ),
            Input("mass", q(mass, KILOGRAM)),
            G_INPUT,
            TWO,
        ),
        ("velocity", "rise"),
        assumptions=(_REST, end, _BALLISTIC, _SIGNS),
    )
    net = Fraction(sum(impulses))
    velocity = net / mass
    net_step = _calculation(
        "net", Quantity(float(net), NEWTON_SECOND), _net(*_PHASES), _PHASES, assumptions=("signs",)
    )
    velocity_step = _calculation(
        "velocity",
        Quantity(float(velocity), METERS_PER_SECOND),
        op(Operator.DIVIDE, "net", "mass"),
        ("mass",),
        ("net",),
        ("rest",),
    )
    if variant.counterfactual:
        rise_step = _find("rise", _UNIDENTIFIED_RISE, (), (), ("window",))
        rise_reference: object = Finding(_UNIDENTIFIED_RISE)
    else:
        rise_step = _calculation(
            "rise",
            Quantity(float(velocity**2 / (2 * GRAVITY)), METER),
            height("velocity"),
            ("two", "gravity"),
            ("velocity",),
            ("window", "ballistic"),
        )
        # Independent route: per-phase velocity changes, then energy per unit weight.
        per_phase = sum((Fraction(item) / mass for item in impulses), Fraction(0))
        rise_reference = Quantity(float(mass * per_phase**2 / (2 * mass * GRAVITY)), METER)
    per_phase_velocity = sum((Fraction(item) / mass for item in impulses), Fraction(0))
    reference = _reference(
        task,
        "Sum the per-phase velocity changes J_i/m from rest; rise is v^2/(2g) only at take-off.",
        {
            "velocity": Quantity(float(per_phase_velocity), METERS_PER_SECOND),
            "rise": rise_reference,  # type: ignore[dict-item]
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (net_step, velocity_step, rise_step)),),
        (IMPULSE, BALLISTIC),
    )


def _three_phase_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    if values["unweighting"] >= 0 or values["propulsion"] <= 0:
        raise ValueError("phase impulse signs differ from the reviewed structure")
    if values["braking"] != -values["unweighting"]:
        raise ValueError("braking must end at zero velocity: braking = -unweighting impulse")
    speed = op(Operator.DIVIDE, _net(*_PHASES), "mass")
    window = _statement(case, "window")
    rise: Calculation | Interpretation
    if window == _TAKEOFF.statement:
        rise = Calculation(height(speed), METER, ("rest", "window", "ballistic"))
    elif window == _OPEN_END.statement:
        rise = Interpretation(_UNIDENTIFIED_RISE, (), ("window",))
    else:
        raise ValueError("window statement is outside the reviewed structure")
    return ScientificPolicy(
        {"velocity": Calculation(speed, METERS_PER_SECOND, ("rest", "signs")), "rise": rise}
    )


THREE_PHASE = FamilySpec(
    name="impulse-three-phase-takeoff",
    domain=1,
    split="train",
    archetype="signed-phase-impulse-to-stated-takeoff",
    intervention="takeoff-not-reported",
    primitives=frozenset(
        {"signed-impulse-sum", "momentum-from-rest", "ballistic-rise", "takeoff-event"}
    ),
    lineages=(
        Lineage("impulse-three-phase-a", 110_000, 0),
        Lineage("impulse-three-phase-b", 120_000, 1),
    ),
    build=_three_phase,
    policy=_three_phase_policy,
    counterfactual="Withhold that the window ends at take-off; rise becomes unidentified.",
)


# --- Total-force impulse beside body weight; the counterfactual reports the same number as net -

_WEIGHT = Assumption(
    "weight", "Body weight equals mass times the stated gravity and acts throughout the window."
)
_TOTAL_OPERAND = Assumption(
    "impulse-operand",
    "The exported impulse integrates total vertical ground reaction force; body weight is "
    "not removed.",
)
_NET_OPERAND = Assumption(
    "impulse-operand",
    "The exported impulse was integrated after subtracting body weight; it is the net impulse.",
)
_OPERAND_QUESTIONS = (
    "A hypothetical athlete starts from quiet standing on a force plate. One vertical impulse "
    "value is exported for a short analysis window of stated duration. Using the processing "
    "note, find the net vertical impulse over the window and the vertical velocity of the "
    "centre of mass at its end.",
    "Synthetic force-plate record: a single impulse number, the window length, body mass and "
    "gravity are listed for a movement that begins at rest. Identify from the export note "
    "which operand the number is, then report the body-weight-corrected impulse and the "
    "end-of-window velocity.",
)


def _operand(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    mass = draw.int("mass", 60, 90)
    duration = draw.fraction("duration", 15, 25, 100)
    weight_impulse = mass * GRAVITY * duration
    # Total impulse between half and nine tenths of the body-weight impulse: the net impulse
    # read as total is always negative, the same number read as net is always positive.
    low = -((-weight_impulse) // 2)
    high = (weight_impulse * 9 / 10).__floor__()
    impulse = draw.int("impulse", int(low), int(high))
    operand = _NET_OPERAND if variant.counterfactual else _TOTAL_OPERAND
    task = ReasonTask(
        spec.case_id(variant),
        _OPERAND_QUESTIONS[variant.lineage.template],
        (
            Input("impulse", q(impulse, NEWTON_SECOND)),
            Input("duration", q(duration, SECOND)),
            Input("mass", q(mass, KILOGRAM)),
            G_INPUT,
        ),
        ("net-impulse", "velocity"),
        assumptions=(_REST, _WEIGHT, operand, _SIGNS),
    )
    if variant.counterfactual:
        net = Fraction(impulse)
        steps: tuple[Step, ...] = (
            _calculation(
                "net-impulse",
                Quantity(float(net), NEWTON_SECOND),
                "impulse",
                ("impulse",),
                assumptions=("impulse-operand", "signs"),
            ),
        )
        velocity_reference = Fraction(impulse, mass)
    else:
        net = impulse - weight_impulse
        steps = (
            _calculation(
                "weight-impulse",
                Quantity(float(weight_impulse), NEWTON_SECOND),
                op(Operator.MULTIPLY, op(Operator.MULTIPLY, "mass", "gravity"), "duration"),
                ("mass", "gravity", "duration"),
                assumptions=("weight",),
            ),
            _calculation(
                "net-impulse",
                Quantity(float(net), NEWTON_SECOND),
                op(Operator.SUBTRACT, "impulse", "weight-impulse"),
                ("impulse",),
                ("weight-impulse",),
                ("impulse-operand", "signs"),
            ),
        )
        # Independent route: mean acceleration from the total force minus g, times duration.
        velocity_reference = Fraction(impulse, mass) - GRAVITY * duration
    velocity_step = _calculation(
        "velocity",
        Quantity(float(net / mass), METERS_PER_SECOND),
        op(Operator.DIVIDE, "net-impulse", "mass"),
        ("mass",),
        ("net-impulse",),
        ("rest",),
    )
    reference = _reference(
        task,
        "Velocity change per unit mass from the stated operand; net impulse is mass times it.",
        {
            "net-impulse": Quantity(float(mass * velocity_reference), NEWTON_SECOND),
            "velocity": Quantity(float(velocity_reference), METERS_PER_SECOND),
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (*steps, velocity_step)),),
        (IMPULSE,),
    )


def _operand_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    if min(values["impulse"], values["duration"], values["mass"], values["gravity"]) <= 0:
        raise ValueError("operand givens are outside the reviewed positive structure")
    operand = _statement(case, "impulse-operand")
    if operand == _TOTAL_OPERAND.statement:
        weight = op(Operator.MULTIPLY, op(Operator.MULTIPLY, "mass", "gravity"), "duration")
        net: Expression | str = op(Operator.SUBTRACT, "impulse", weight)
        premises: tuple[str, ...] = ("weight", "impulse-operand", "signs")
    elif operand == _NET_OPERAND.statement:
        net = "impulse"
        premises = ("impulse-operand", "signs")
    else:
        raise ValueError("impulse operand statement is outside the reviewed structure")
    return ScientificPolicy(
        {
            "net-impulse": Calculation(net, NEWTON_SECOND, premises),
            "velocity": Calculation(
                op(Operator.DIVIDE, net, "mass"),
                METERS_PER_SECOND,
                (*premises, "rest"),
            ),
        }
    )


TOTAL_OPERAND = FamilySpec(
    name="impulse-total-force-operand",
    domain=1,
    split="train",
    archetype="total-force-impulse-to-net-from-rest",
    intervention="impulse-reported-as-net",
    primitives=frozenset({"total-to-net-impulse", "momentum-from-rest", "signed-impulse-sum"}),
    lineages=(
        Lineage("impulse-total-operand-a", 130_000, 0),
        Lineage("impulse-total-operand-b", 140_000, 1),
    ),
    build=_operand,
    policy=_operand_policy,
    counterfactual="The same number is reported as body-weight-corrected net impulse.",
)


# --- Development: four signed segments to take-off, rise against a stated height criterion; the
# counterfactual references the criterion to quiet standing with identical numbers -----------

_SEGMENTS = ("unloading", "deceleration", "upward-drive", "final-push")
_REACHES = "The modelled apex rise meets or exceeds the stated threshold height."
_SHORT = "The modelled apex rise is lower than the stated threshold height."
_CRITERION_UNIDENTIFIED = (
    "Whether the apex clears the standing-referenced criterion is not identified: the "
    "standing-to-take-off rise is unreported."
)
_CRITERION_TAKEOFF = Assumption(
    "criterion-reference",
    "The threshold height is measured upward from the take-off centre-of-mass height.",
)
_CRITERION_STANDING = Assumption(
    "criterion-reference",
    "The threshold height is measured upward from the quiet-standing centre-of-mass height; the "
    "centre-of-mass displacement from quiet standing to take-off is not reported.",
)
_THRESHOLD_QUESTIONS = (
    "A hypothetical jumper begins from quiet standing. Net vertical impulses of four "
    "consecutive contact segments up to take-off are listed with signs. Compute take-off "
    "velocity and apex rise, then state whether the rise reaches the threshold height.",
    "Synthetic screening task: four signed body-weight-corrected impulse segments end at the "
    "reported take-off. Decide whether the ballistic rise of the centre of mass attains the "
    "listed criterion height, after reporting the take-off velocity and that rise.",
)


def _segment_sum(*terms: str) -> Expression | str:
    total: Expression | str = terms[0]
    for term in terms[1:]:
        total = op(Operator.ADD, total, term)
    return total


def _least_impulse(threshold: Fraction, mass: int) -> int:
    """Smallest positive integer net impulse N with (N / m)^2 >= 2 g h (exact, no root)."""
    target = 2 * GRAVITY * threshold * mass**2
    candidate = isqrt(target.numerator // target.denominator)
    while candidate**2 < target:
        candidate += 1
    while candidate > 1 and (candidate - 1) ** 2 >= target:
        candidate -= 1
    return candidate


def _threshold(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    mass = draw.int("mass", 60, 90)
    threshold = draw.fraction("threshold", 24, 36, 100)
    # Deceleration ends at zero centre-of-mass velocity, so it cancels the unloading impulse.
    unloading = draw.int("unloading", 35, 60)
    early = (-unloading, unloading, draw.int("upward-drive", 40, 70))
    least = _least_impulse(threshold, mass)
    # Rise above take-off always falls short of the threshold. Referenced to take-off this
    # decides the criterion; referenced to quiet standing the unreported standing-to-take-off
    # displacement could close the gap, so the decision is not identified.
    net = least - 1 - draw.int("shortfall", 6, 20)
    final = net - sum(early)
    if final <= 0 or net <= 0:
        raise ValueError("threshold draw left the reviewed positive structure")
    impulses = (*early, final)
    reference_height = _CRITERION_STANDING if variant.counterfactual else _CRITERION_TAKEOFF
    task = ReasonTask(
        spec.case_id(variant),
        _THRESHOLD_QUESTIONS[variant.lineage.template],
        (
            *(
                Input(name, q(value, NEWTON_SECOND))
                for name, value in zip(_SEGMENTS, impulses, strict=True)
            ),
            Input("mass", q(mass, KILOGRAM)),
            Input("threshold", q(threshold, METER)),
            G_INPUT,
            TWO,
        ),
        ("takeoff-velocity", "apex-rise", "criterion"),
        assumptions=(_REST, _TAKEOFF, _BALLISTIC, _SIGNS, reference_height),
    )
    velocity = Fraction(net, mass)
    rise = velocity**2 / (2 * GRAVITY)
    verdict = _REACHES if rise >= threshold else _SHORT
    if variant.counterfactual:
        verdict = _CRITERION_UNIDENTIFIED
    steps = (
        _calculation(
            "segment-sum",
            Quantity(net, NEWTON_SECOND),
            _segment_sum(*_SEGMENTS),
            _SEGMENTS,
            assumptions=("signs",),
        ),
        _calculation(
            "takeoff-velocity",
            Quantity(float(velocity), METERS_PER_SECOND),
            op(Operator.DIVIDE, "segment-sum", "mass"),
            ("mass",),
            ("segment-sum",),
            ("rest", "window"),
        ),
        _calculation(
            "apex-rise",
            Quantity(float(rise), METER),
            height("takeoff-velocity"),
            ("two", "gravity"),
            ("takeoff-velocity",),
            ("ballistic",),
        ),
        _find("criterion", verdict, ("threshold",), ("apex-rise",), ("criterion-reference",)),
    )
    # Independent route: compare squared impulse with 2 g h m^2 in exact integers/fractions.
    squared = Fraction(sum(impulses)) ** 2
    reference = _reference(
        task,
        "Sum J_i/m from rest; compare (sum J)^2 with 2 g h m^2 when the threshold is referenced "
        "to take-off; a standing-referenced threshold with a shortfall is not decided.",
        {
            "takeoff-velocity": Quantity(
                float(sum((Fraction(item, mass) for item in impulses), Fraction(0))),
                METERS_PER_SECOND,
            ),
            "apex-rise": Quantity(float(squared / (2 * GRAVITY * mass**2)), METER),
            "criterion": Finding(
                _CRITERION_UNIDENTIFIED
                if variant.counterfactual
                else _REACHES
                if squared >= 2 * GRAVITY * threshold * mass**2
                else _SHORT
            ),
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, steps),),
        (IMPULSE, BALLISTIC),
    )


def _threshold_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    impulses = [values[name] for name in _SEGMENTS]
    if impulses[0] >= 0 or any(item <= 0 for item in impulses[1:]):
        raise ValueError("segment signs differ from the reviewed structure")
    if impulses[1] != -impulses[0]:
        raise ValueError("deceleration must end at zero velocity: it cancels the unloading")
    if values["mass"] <= 0 or values["threshold"] <= 0 or sum(impulses) <= 0:
        raise ValueError("threshold givens are outside the reviewed structure")
    if (_statement(case, "rest"), _statement(case, "window"), _statement(case, "ballistic")) != (
        _REST.statement,
        _TAKEOFF.statement,
        _BALLISTIC.statement,
    ):
        raise ValueError("take-off from rest must be stated for a rise decision")
    reference = _statement(case, "criterion-reference")
    speed = op(Operator.DIVIDE, _segment_sum(*_SEGMENTS), "mass")
    rise = sum(impulses, Fraction(0)) ** 2 / (2 * values["gravity"] * values["mass"] ** 2)
    premises = ("rest", "window", "ballistic", "signs")
    if reference == _CRITERION_STANDING.statement:
        if rise >= values["threshold"]:
            # Outside the reviewed scope: the standing-to-take-off displacement sign is unstated.
            raise ValueError("standing-referenced criterion is reviewed only for a shortfall")
        verdict = _CRITERION_UNIDENTIFIED
    elif reference == _CRITERION_TAKEOFF.statement:
        verdict = _REACHES if rise >= values["threshold"] else _SHORT
    else:
        raise ValueError("criterion reference statement is outside the reviewed structure")
    return ScientificPolicy(
        {
            "takeoff-velocity": Calculation(speed, METERS_PER_SECOND, ("rest", "window", "signs")),
            "apex-rise": Calculation(height(speed), METER, premises),
            # The verdict needs every source of the modelled rise (segments, mass, two,
            # gravity), the threshold and all rise premises plus the criterion reference.
            "criterion": Interpretation(
                verdict,
                ("threshold", "mass", "two", "gravity", *_SEGMENTS),
                (*premises, "criterion-reference"),
            ),
        }
    )


THRESHOLD = FamilySpec(
    name="impulse-four-segment-threshold",
    domain=1,
    split="development",
    archetype="signed-segment-rise-against-height-criterion",
    intervention="threshold-referenced-to-standing",
    primitives=frozenset(
        {
            "signed-impulse-sum",
            "momentum-from-rest",
            "takeoff-event",
            "ballistic-rise",
            "height-criterion",
            "missing-quantity-refusal",
        }
    ),
    lineages=(
        Lineage("impulse-threshold-a", 150_000, 0),
        Lineage("impulse-threshold-b", 160_000, 1),
    ),
    build=_threshold,
    policy=_threshold_policy,
    counterfactual="Reference the threshold to quiet-standing height with the standing-to-take-off "
    "displacement unreported; identical numbers, the criterion decision becomes unidentified.",
)

FAMILIES = (THREE_PHASE, TOTAL_OPERAND, THRESHOLD)
