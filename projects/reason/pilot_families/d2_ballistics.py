"""Domain 2: forward and inverse ballistic mechanics without square roots."""

from __future__ import annotations

from fractions import Fraction

from dynamislm.measurement.cmj.registry import (
    METER,
    METERS_PER_SECOND,
    METERS_PER_SECOND_SQUARED,
    SECOND,
)
from projects.reason.contracts import Finding, Operator, Quantity
from projects.reason.environments import BALLISTIC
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

_SIGNS = Assumption("signs", UP)


def _statement(case: Environment, key: str) -> str:
    """Text of the single stated assumption ``key``; policies key on wording, not on IDs."""
    matches = [item.statement for item in case.task.assumptions if item.id == key]
    if len(matches) != 1:
        raise ValueError(f"exactly one {key} statement is required")
    return matches[0]


# --- Flight-time estimator; the counterfactual reports a different landing posture ----------

_FREE_FLIGHT = Assumption(
    "free-flight", "Between take-off and landing only uniform gravity at the stated value acts."
)
_SAME_POSTURE = Assumption(
    "posture",
    "The athlete lands in the take-off posture: centre-of-mass height is equal at both events.",
)
_POSTURE_DIFFERS = Assumption(
    "posture",
    "The athlete lands with flexed hips and knees, unlike the extended take-off posture; the "
    "centre-of-mass height difference between the two events is not reported.",
)
_FLIGHT_QUESTIONS = (
    "A hypothetical athlete's vertical jump is timed on a contact mat. From the reported "
    "flight time, estimate the vertical take-off velocity and the rise of the centre of mass "
    "above its take-off height.",
    "Synthetic flight-time record: the interval from the last take-off contact sample to the "
    "first landing contact sample is listed. Report the take-off speed and jump height that "
    "uniform-gravity flight implies, if the record supports them.",
)
_FLIGHT_VELOCITY_UNIDENTIFIED = (
    "Take-off velocity is not identified: the flight-time estimator needs equal take-off "
    "and landing heights."
)
_FLIGHT_RISE_UNIDENTIFIED = (
    "Rise is not identified from flight time: the landing posture offset is unreported."
)


def _flight(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    flight = draw.fraction("flight", 400, 640, 1000)
    posture = _POSTURE_DIFFERS if variant.counterfactual else _SAME_POSTURE
    task = ReasonTask(
        spec.case_id(variant),
        _FLIGHT_QUESTIONS[variant.lineage.template],
        (Input("flight", q(flight, SECOND)), G_INPUT, TWO),
        ("takeoff-velocity", "rise"),
        assumptions=(_FREE_FLIGHT, posture, _SIGNS),
    )
    if variant.counterfactual:
        steps = (
            _find(
                "takeoff-velocity",
                _FLIGHT_VELOCITY_UNIDENTIFIED,
                ("flight",),
                (),
                ("posture",),
            ),
            _find("rise", _FLIGHT_RISE_UNIDENTIFIED, ("flight",), (), ("posture",)),
        )
        answers: dict[str, object] = {
            "takeoff-velocity": Finding(_FLIGHT_VELOCITY_UNIDENTIFIED),
            "rise": Finding(_FLIGHT_RISE_UNIDENTIFIED),
        }
    else:
        velocity = GRAVITY * flight / 2
        steps = (
            _calculation(
                "takeoff-velocity",
                Quantity(float(velocity), METERS_PER_SECOND),
                op(Operator.DIVIDE, op(Operator.MULTIPLY, "gravity", "flight"), "two"),
                ("gravity", "flight", "two"),
                assumptions=("free-flight", "posture", "signs"),
            ),
            _calculation(
                "rise",
                Quantity(float(velocity**2 / (2 * GRAVITY)), METER),
                height("takeoff-velocity"),
                ("two", "gravity"),
                ("takeoff-velocity",),
                ("free-flight",),
            ),
        )
        # Independent route: h = g T^2 / 8 directly, then v = 4 h / T (mean ascent speed).
        rise = GRAVITY * flight**2 / 8
        answers = {
            "takeoff-velocity": Quantity(float(4 * rise / flight), METERS_PER_SECOND),
            "rise": Quantity(float(rise), METER),
        }
    reference = _reference(
        task,
        "With equal take-off and landing heights, h = g T^2 / 8 and v = 4 h / T; otherwise "
        "neither endpoint is identified.",
        answers,  # type: ignore[arg-type]
    )
    return Environment(
        spec.scenario(variant), task, reference, (_solution(task, steps),), (BALLISTIC,)
    )


def _flight_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    if values["flight"] <= 0 or values["gravity"] <= 0:
        raise ValueError("flight time and gravity must be positive")
    posture = _statement(case, "posture")
    if posture not in (_SAME_POSTURE.statement, _POSTURE_DIFFERS.statement):
        raise ValueError("landing-posture statement is outside the reviewed structure")
    if posture == _POSTURE_DIFFERS.statement:
        return ScientificPolicy(
            {
                "takeoff-velocity": Interpretation(
                    _FLIGHT_VELOCITY_UNIDENTIFIED, ("flight",), ("posture",)
                ),
                "rise": Interpretation(_FLIGHT_RISE_UNIDENTIFIED, ("flight",), ("posture",)),
            }
        )
    speed = op(Operator.DIVIDE, op(Operator.MULTIPLY, "gravity", "flight"), "two")
    premises = ("free-flight", "posture", "signs")
    return ScientificPolicy(
        {
            "takeoff-velocity": Calculation(speed, METERS_PER_SECOND, premises),
            "rise": Calculation(height(speed), METER, premises),
        }
    )


FLIGHT_TIME = FamilySpec(
    name="ballistics-flight-time-posture",
    domain=2,
    split="train",
    archetype="flight-time-estimator-equal-heights",
    intervention="landing-posture-differs",
    primitives=frozenset({"flight-time-estimator", "landing-posture", "ballistic-rise"}),
    lineages=(Lineage("flight-time-a", 210_000, 0), Lineage("flight-time-b", 220_000, 1)),
    build=_flight,
    policy=_flight_policy,
    counterfactual="Report a flexed landing posture with no centre-of-mass offset; endpoints "
    "become unidentified.",
)


# --- Take-off velocity to apex time and rise; the counterfactual states that the flight
# acceleration differs from the listed nominal gravity and is unreported ----------------------

_GRAVITY_ONLY = Assumption(
    "flight-condition",
    "After take-off only uniform gravity at the stated value acts on the athlete.",
)
_UNREPORTED_ACCELERATION = Assumption(
    "flight-condition",
    "During flight a body-weight-support harness pulls upward on the athlete; the listed "
    "gravity is the nominal local value, and the resulting downward acceleration is not reported.",
)
_APEX = Assumption("apex", "At the apex the vertical velocity of the centre of mass is zero.")
_APEX_QUESTIONS = (
    "A hypothetical athlete leaves the ground with the stated upward take-off velocity. Find "
    "the time from take-off to the apex and the rise of the centre of mass above take-off.",
    "Synthetic jump record: the vertical take-off velocity and the flight conditions are "
    "listed. Report how long the ascent lasts and how high the centre of mass climbs above "
    "its take-off height.",
)
_APEX_TIME_UNIDENTIFIED = (
    "Apex time is not identified: the harness-modified flight acceleration is not reported."
)
_APEX_RISE_UNIDENTIFIED = (
    "Apex rise is not identified: nominal gravity does not give the harnessed flight acceleration."
)


def _apex(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    launch = draw.fraction("launch", 180, 300, 100)
    flight_condition = _UNREPORTED_ACCELERATION if variant.counterfactual else _GRAVITY_ONLY
    # Gravity is listed in both variants; only the flight-condition statement differs.
    task = ReasonTask(
        spec.case_id(variant),
        _APEX_QUESTIONS[variant.lineage.template],
        (Input("launch", q(launch, METERS_PER_SECOND)), TWO, G_INPUT),
        ("apex-time", "apex-rise"),
        assumptions=(flight_condition, _APEX, _SIGNS),
    )
    if variant.counterfactual:
        premise = ("flight-condition",)
        steps = (
            _find("apex-time", _APEX_TIME_UNIDENTIFIED, ("launch",), (), premise),
            _find("apex-rise", _APEX_RISE_UNIDENTIFIED, ("launch",), (), premise),
        )
        answers: dict[str, object] = {
            "apex-time": Finding(_APEX_TIME_UNIDENTIFIED),
            "apex-rise": Finding(_APEX_RISE_UNIDENTIFIED),
        }
    else:
        apex_time = launch / GRAVITY
        steps = (
            _calculation(
                "apex-time",
                Quantity(float(apex_time), SECOND),
                op(Operator.DIVIDE, "launch", "gravity"),
                ("launch", "gravity"),
                assumptions=("flight-condition", "apex", "signs"),
            ),
            # Mean ascent velocity v/2 over the ascent time.
            _calculation(
                "apex-rise",
                Quantity(float(launch * apex_time / 2), METER),
                op(Operator.DIVIDE, op(Operator.MULTIPLY, "launch", "apex-time"), "two"),
                ("launch", "two"),
                ("apex-time",),
            ),
        )
        # Independent route: energy per unit mass, v^2 / (2 g), and t = 2 h / v.
        rise = launch**2 / (2 * GRAVITY)
        answers = {
            "apex-time": Quantity(float(2 * rise / launch), SECOND),
            "apex-rise": Quantity(float(rise), METER),
        }
    reference = _reference(
        task,
        "Under gravity alone, h = v^2 / (2 g) and t = 2 h / v; with an unreported harness-"
        "modified acceleration neither is identified.",
        answers,  # type: ignore[arg-type]
    )
    return Environment(
        spec.scenario(variant), task, reference, (_solution(task, steps),), (BALLISTIC,)
    )


def _apex_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    if values["launch"] <= 0 or values["gravity"] <= 0:
        raise ValueError("take-off velocity and gravity must be positive")
    condition = _statement(case, "flight-condition")
    if condition == _GRAVITY_ONLY.statement:
        premises = ("flight-condition", "apex", "signs")
        return ScientificPolicy(
            {
                "apex-time": Calculation(
                    op(Operator.DIVIDE, "launch", "gravity"), SECOND, premises
                ),
                "apex-rise": Calculation(height("launch"), METER, premises),
            }
        )
    if condition == _UNREPORTED_ACCELERATION.statement:
        premise = ("flight-condition",)
        return ScientificPolicy(
            {
                "apex-time": Interpretation(_APEX_TIME_UNIDENTIFIED, ("launch",), premise),
                "apex-rise": Interpretation(_APEX_RISE_UNIDENTIFIED, ("launch",), premise),
            }
        )
    raise ValueError("flight-condition statement is outside the reviewed structure")


APEX = FamilySpec(
    name="ballistics-apex-from-launch",
    domain=2,
    split="train",
    archetype="launch-velocity-to-apex-time-and-rise",
    intervention="flight-acceleration-unreported",
    primitives=frozenset({"apex-time", "ballistic-rise", "gravity-required"}),
    lineages=(Lineage("apex-launch-a", 230_000, 0), Lineage("apex-launch-b", 240_000, 1)),
    build=_apex,
    policy=_apex_policy,
    counterfactual="State a harness-modified flight acceleration that is not reported (nominal "
    "gravity still listed); apex time and rise become unidentified.",
)


# --- Development: inverse from ascent rise and ascent time, no gravity given ---------------

_UNIFORM_ASCENT = Assumption(
    "uniform-ascent",
    "Between take-off and apex the vertical acceleration is uniform; its value is not assumed.",
)
_ASCENT_WINDOW = Assumption(
    "ascent-window",
    "The reported time runs from take-off to the apex, where vertical velocity is zero.",
)
_RISE_FROM_TAKEOFF = Assumption(
    "rise-reference",
    "The reported rise is measured from the centre-of-mass height at take-off to the apex.",
)
_RISE_FROM_STANDING = Assumption(
    "rise-reference",
    "The reported rise is measured from the quiet-standing centre-of-mass height; the height "
    "gained during push-off before take-off is not reported.",
)
_ASCENT_QUESTIONS = (
    "Motion capture of a hypothetical jumper reports the centre-of-mass rise and the time "
    "from take-off to apex. Without assuming a value for gravity, infer the vertical take-off "
    "velocity and the vertical acceleration during the ascent.",
    "Synthetic ascent record: an apex height gain and an ascent duration are listed with "
    "their reference events. Recover the launch velocity and the uniform flight acceleration "
    "from these two numbers alone, if they determine them.",
)
_LAUNCH_UNIDENTIFIED = (
    "Take-off velocity is not identified: the reported rise includes unreported push-off height."
)
_ACCELERATION_UNIDENTIFIED = (
    "Ascent acceleration is not identified: the rise above take-off height is unknown."
)


def _ascent(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    ascent_ms = draw.int("ascent-time", 220, 320)
    ascent_time = Fraction(ascent_ms, 1000)
    # Rise near g t^2 / 2 in whole millimetres, so the implied acceleration stays near -g.
    nominal = round(GRAVITY * ascent_time**2 / 2 * 1000)
    rise = Fraction(nominal + draw.int("rise-offset", -5, 5), 1000)
    reference_height = _RISE_FROM_STANDING if variant.counterfactual else _RISE_FROM_TAKEOFF
    task = ReasonTask(
        spec.case_id(variant),
        _ASCENT_QUESTIONS[variant.lineage.template],
        (
            Input("ascent-rise", q(rise, METER)),
            Input("ascent-time", q(ascent_time, SECOND)),
            TWO,
        ),
        ("launch-velocity", "vertical-acceleration"),
        assumptions=(_UNIFORM_ASCENT, _ASCENT_WINDOW, reference_height, _SIGNS),
    )
    givens = ("ascent-rise", "ascent-time")
    if variant.counterfactual:
        steps = (
            _find("launch-velocity", _LAUNCH_UNIDENTIFIED, givens, (), ("rise-reference",)),
            _find(
                "vertical-acceleration",
                _ACCELERATION_UNIDENTIFIED,
                givens,
                (),
                ("rise-reference",),
            ),
        )
        answers: dict[str, object] = {
            "launch-velocity": Finding(_LAUNCH_UNIDENTIFIED),
            "vertical-acceleration": Finding(_ACCELERATION_UNIDENTIFIED),
        }
    else:
        launch = 2 * rise / ascent_time
        steps = (
            _calculation(
                "launch-velocity",
                Quantity(float(launch), METERS_PER_SECOND),
                op(Operator.DIVIDE, op(Operator.MULTIPLY, "two", "ascent-rise"), "ascent-time"),
                ("two", "ascent-rise", "ascent-time"),
                assumptions=("uniform-ascent", "ascent-window", "rise-reference", "signs"),
            ),
            _calculation(
                "vertical-acceleration",
                Quantity(float(-launch / ascent_time), METERS_PER_SECOND_SQUARED),
                op(Operator.NEGATE, op(Operator.DIVIDE, "launch-velocity", "ascent-time")),
                ("ascent-time",),
                ("launch-velocity",),
                ("uniform-ascent", "ascent-window", "signs"),
            ),
        )
        # Independent route: h = -a t^2 / 2 gives a first, then v = -a t.
        acceleration = -2 * rise / ascent_time**2
        answers = {
            "launch-velocity": Quantity(float(-acceleration * ascent_time), METERS_PER_SECOND),
            "vertical-acceleration": Quantity(float(acceleration), METERS_PER_SECOND_SQUARED),
        }
    reference = _reference(
        task,
        "Uniform deceleration to rest at apex: a = -2 h / t^2 and v = -a t when h is measured "
        "from take-off; an unreported push-off height leaves both unidentified.",
        answers,  # type: ignore[arg-type]
    )
    return Environment(
        spec.scenario(variant), task, reference, (_solution(task, steps),), (BALLISTIC,)
    )


def _ascent_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    if values["ascent-rise"] <= 0 or values["ascent-time"] <= 0 or "gravity" in values:
        raise ValueError("ascent givens are outside the reviewed structure")
    if (_statement(case, "uniform-ascent"), _statement(case, "ascent-window")) != (
        _UNIFORM_ASCENT.statement,
        _ASCENT_WINDOW.statement,
    ):
        raise ValueError("ascent premises are outside the reviewed structure")
    reference = _statement(case, "rise-reference")
    if reference not in (_RISE_FROM_TAKEOFF.statement, _RISE_FROM_STANDING.statement):
        raise ValueError("rise reference statement is outside the reviewed structure")
    givens = ("ascent-rise", "ascent-time")
    if reference == _RISE_FROM_STANDING.statement:
        return ScientificPolicy(
            {
                "launch-velocity": Interpretation(
                    _LAUNCH_UNIDENTIFIED, givens, ("rise-reference",)
                ),
                "vertical-acceleration": Interpretation(
                    _ACCELERATION_UNIDENTIFIED, givens, ("rise-reference",)
                ),
            }
        )
    launch = op(Operator.DIVIDE, op(Operator.MULTIPLY, "two", "ascent-rise"), "ascent-time")
    premises = ("uniform-ascent", "ascent-window", "rise-reference", "signs")
    return ScientificPolicy(
        {
            "launch-velocity": Calculation(launch, METERS_PER_SECOND, premises),
            "vertical-acceleration": Calculation(
                op(Operator.NEGATE, op(Operator.DIVIDE, launch, "ascent-time")),
                METERS_PER_SECOND_SQUARED,
                premises,
            ),
        }
    )


ASCENT = FamilySpec(
    name="ballistics-ascent-inverse",
    domain=2,
    split="development",
    archetype="ascent-rise-and-time-to-launch-and-acceleration",
    intervention="rise-reported-from-standing",
    primitives=frozenset({"apex-time", "ballistic-rise", "takeoff-event"}),
    lineages=(Lineage("ascent-inverse-a", 250_000, 0), Lineage("ascent-inverse-b", 260_000, 1)),
    build=_ascent,
    policy=_ascent_policy,
    counterfactual="Report the rise from quiet-standing height; launch velocity and acceleration "
    "become unidentified.",
)

FAMILIES: tuple[FamilySpec, ...] = (FLIGHT_TIME, APEX, ASCENT)
