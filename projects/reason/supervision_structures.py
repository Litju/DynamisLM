"""Reviewed C04 structural extension. C02 generation and C03 identity stay versioned."""

from __future__ import annotations

from fractions import Fraction

from dynamislm.claims.models import ClaimTarget, MeasurementClaimLevel
from dynamislm.longitudinal.statistics.registry import RES69_DIMENSIONLESS_UNIT
from dynamislm.measurement.cmj.registry import (
    KILOGRAM,
    METER,
    METERS_PER_SECOND,
    METERS_PER_SECOND_SQUARED,
    NEWTON,
    NEWTON_SECOND,
    SECOND,
)
from dynamislm.measurement.identity import RegistryReference, ScientificIdentifier
from dynamislm.serialization import canonical_hash
from projects.reason.contracts import (
    Assumption,
    ClaimRequest,
    ClaimResponse,
    Expression,
    Finding,
    Input,
    Operator,
    Quantity,
    ReasonTask,
    Step,
    StepKind,
    StepResult,
    ValidationReceipt,
    WorkedSolution,
)
from projects.reason.environments import (
    BALLISTIC,
    IMPULSE,
    REPEATABILITY,
    Environment,
    Scenario,
    _calculation,
    _find,
    _reference,
    _sample,
    _solution,
    environments,
)
from projects.reason.scientific_policy import (
    Calculation,
    Claim,
    Interpretation,
    ScientificPolicy,
    _law,
    op,
)
from projects.reason.verifier import (
    NUMERIC_POLICY_VERSION,
    _require_reviewed_case,
    _reviewed_environment,
    _verify,
    verify_environment,
)

VERSION = "reason-c04-structures/1.0.0"
# Pilot curriculum cases are generated publicly by projects.reason.pilot_curriculum.
_PILOT_VERSION = "reason-c12-pilot/1.0.0"
VERIFIER = RegistryReference(
    ScientificIdentifier("reason-c04", "verifier", "structural-extension", "1.0.0"),
    "C04 structural verifier",
    reference_ids=(NUMERIC_POLICY_VERSION,),
)
_GRAVITY = Fraction("9.81")
_G = Input("gravity", Quantity(float(_GRAVITY), METERS_PER_SECOND_SQUARED))
_TWO = Input("two", Quantity(2, RES69_DIMENSIONLESS_UNIT))
_APEX = Assumption("ascent", "Uniform gravity and an apex after release.")
_MODELED = Assumption("kinematics", "Vertical constant-acceleration model for the stated flight.")
_RAMP = Assumption("ramp", "Net vertical force varies linearly over the full stated interval.")
_MOMENTUM = Assumption("momentum", "Impulse equals mass times signed velocity change.")
_OFFSET = Assumption("shared-offset", "Both readings carry the same additive calibration offset.")
_ERROR = Assumption("residuals", "The two residual absolute error bounds apply to this pair.")
_SHIFT = Assumption("shift", "The interval starts with the given signed vertical velocity.")
_LEVEL = MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR
_PAIR = ("baseline", "followup")


def _scenario(family: str, archetype: str, seed: int | None, branch: str | None = None) -> Scenario:
    return Scenario(family, archetype, family, branch, seed, VERSION)


def _case_id(scenario: Scenario) -> str:
    return f"synthetic-c04-{scenario.family}-{scenario.seed}-{scenario.intervention or 'base'}"


def _paired(seed: int | None, *, wide: bool) -> Environment:
    scenario = _scenario(
        "shared-calibration",
        "shared-offset-and-residual-bounds",
        seed,
        "wide-residual" if wide else None,
    )
    before = _sample(seed, "c04-offset/before-mm", 289, 250, 320)
    delta = _sample(seed, "c04-offset/change-mm", 25, 22, 29)
    e0, e1 = 6, 31 if wide else 7
    inputs = (
        Input("baseline", Quantity(before / 1000, METER)),
        Input("followup", Quantity((before + delta) / 1000, METER)),
        Input("r0", Quantity(e0 / 1000, METER)),
        Input("r1", Quantity(e1 / 1000, METER)),
        Input("offset", METER),
        Input("delta-center", METER),
    )
    task = ReasonTask(
        _case_id(scenario),
        "Two same-protocol readings for one hypothetical athlete share an unknown additive "
        "calibration offset. Derive the modeled difference of corrected centers. Give the "
        "worst-case lower bound on true change under the stated residual errors. Does it "
        "establish an increase?",
        inputs,
        ("center", "lower", "law"),
        (ClaimRequest("error", _LEVEL, ClaimTarget.ATHLETE_WITHIN, _PAIR),),
        (_OFFSET, _ERROR),
    )
    center = op(Operator.SUBTRACT, "followup", "baseline")
    corrected = op(
        Operator.SUBTRACT,
        op(Operator.SUBTRACT, "followup", "offset"),
        op(Operator.SUBTRACT, "baseline", "offset"),
    )
    steps = (
        Step(
            "law",
            StepKind.DERIVATION,
            _law("delta-center", corrected).relation,
            ("delta-center", "offset", *_PAIR),
            assumption_ids=(_OFFSET.id,),
        ),
        _calculation(
            "center", Quantity(delta / 1000, METER), center, _PAIR, assumptions=(_OFFSET.id,)
        ),
        _calculation(
            "lower",
            Quantity((delta - e0 - e1) / 1000, METER),
            op(Operator.SUBTRACT, "center", op(Operator.ADD, "r0", "r1")),
            ("r0", "r1"),
            ("center",),
            (_ERROR.id,),
        ),
    )
    statement = _direction(Fraction(delta - e0 - e1, 1000))
    refs: dict[str, StepResult] = {
        "center": Quantity(float(Fraction(before + delta, 1000) - Fraction(before, 1000)), METER),
        "lower": Quantity(
            float(Fraction(before + delta - e1, 1000) - Fraction(before + e0, 1000)), METER
        ),
        "law": _law("delta-center", center).relation,
    }
    reference = _reference(
        task,
        "The common offset cancels. Subtract the largest baseline from smallest follow-up.",
        refs,
    )
    return Environment(
        scenario,
        task,
        reference,
        (_solution(task, steps, (ClaimResponse("error", _LEVEL, statement, ("lower",)),)),),
        (REPEATABILITY,),
    )


def _direction(lower: Fraction) -> str:
    if lower > 0:
        return "The residual bounds establish positive change after the common offset cancels."
    return "The residual bounds do not establish positive change after the offset cancels."


def _asymmetric() -> Environment:
    scenario = _scenario("asymmetric-flight", "invert-displacement-before-apex", None)
    t, elevation = Fraction(3, 5), Fraction(-1, 10)
    velocity = (elevation + _GRAVITY * t**2 / 2) / t
    rise = velocity**2 / (2 * _GRAVITY)
    task = ReasonTask(
        _case_id(scenario),
        "A uniform-gravity flight lasts 0.60 s. The landing COM is 0.10 m below the take-off "
        "COM. Determine upward velocity at take-off and the apex rise relative to take-off.",
        (
            Input("elapsed", Quantity(float(t), SECOND)),
            Input("offset", Quantity(float(elevation), METER)),
            _G,
            _TWO,
        ),
        ("velocity", "apex"),
        assumptions=(_MODELED, _APEX),
    )
    inputs = ("elapsed", "offset", "gravity", "two")
    velocity_steps = (
        _calculation(
            "velocity",
            Quantity(float(velocity), METERS_PER_SECOND),
            _flight_speed(),
            inputs,
            assumptions=(_MODELED.id,),
        ),
        _calculation(
            "velocity",
            Quantity(float(velocity), METERS_PER_SECOND),
            op(
                Operator.ADD,
                op(Operator.DIVIDE, "offset", "elapsed"),
                op(Operator.DIVIDE, op(Operator.MULTIPLY, "elapsed", "gravity"), "two"),
            ),
            inputs,
            assumptions=(_MODELED.id,),
        ),
    )
    apex = _calculation(
        "apex",
        Quantity(float(rise), METER),
        _height("velocity"),
        ("gravity", "two"),
        ("velocity",),
        (_APEX.id,),
    )
    # Independently integrate backward from the net displacement per unit time.
    midpoint_velocity = elevation / t
    independently_solved = midpoint_velocity + t * _GRAVITY / 2
    ref = _reference(
        task,
        "For linear velocity the interval mean equals the midpoint velocity.",
        {
            "velocity": Quantity(float(independently_solved), METERS_PER_SECOND),
            "apex": Quantity(
                float(independently_solved * (independently_solved / _GRAVITY) / 2), METER
            ),
        },
    )
    return Environment(
        scenario,
        task,
        ref,
        tuple(_solution(task, (step, apex)) for step in velocity_steps),
        (BALLISTIC,),
    )


def _flight_speed() -> Expression:
    return op(
        Operator.DIVIDE,
        op(
            Operator.ADD,
            "offset",
            op(
                Operator.DIVIDE,
                op(Operator.MULTIPLY, "gravity", op(Operator.SQUARE, "elapsed")),
                "two",
            ),
        ),
        "elapsed",
    )


def _height(velocity: str | Expression) -> Expression:
    return op(
        Operator.DIVIDE, op(Operator.SQUARE, velocity), op(Operator.MULTIPLY, "two", "gravity")
    )


def _force_ramp(seed: int) -> Environment:
    scenario = _scenario("force-ramp", "inverse-terminal-force-from-target", seed)
    mass = _sample(seed, "c04-ramp/mass", 78, 69, 86)
    elapsed = Fraction(_sample(seed, "c04-ramp/elapsed-cs", 25, 22, 31), 100)
    start = -_sample(seed, "c04-ramp/start-n", 40, 25, 49)
    velocity = Fraction(_sample(seed, "c04-ramp/velocity-dm", 22, 20, 27), 10)
    task = ReasonTask(
        _case_id(scenario),
        "Starting from rest, find the net impulse and terminal net vertical force needed "
        "to reach the specified upward velocity. The interval's net force is linear and "
        "the initial net force is given. Treat up as positive.",
        (
            Input("mass", Quantity(mass, KILOGRAM)),
            Input("elapsed", Quantity(float(elapsed), SECOND)),
            Input("initial-force", Quantity(start, NEWTON)),
            Input("target", Quantity(float(velocity), METERS_PER_SECOND)),
            _TWO,
        ),
        ("impulse", "terminal"),
        assumptions=(_RAMP, _MOMENTUM),
    )
    impulse = mass * velocity
    terminal = 2 * impulse / elapsed - start
    steps = (
        _calculation(
            "impulse",
            Quantity(float(impulse), NEWTON_SECOND),
            op(Operator.MULTIPLY, "mass", "target"),
            ("mass", "target"),
            assumptions=(_MOMENTUM.id,),
        ),
        _calculation(
            "terminal",
            Quantity(float(terminal), NEWTON),
            _terminal("impulse"),
            ("two", "elapsed", "initial-force"),
            ("impulse",),
            (_RAMP.id,),
        ),
    )
    # Separate rectangular-and-triangular area calculation.
    triangular_area = impulse - start * elapsed
    end = start + triangular_area / (elapsed / 2)
    ref = _reference(
        task,
        "An initial-force rectangle plus a triangular ramp must supply target momentum.",
        {
            "impulse": Quantity(float(mass * velocity), NEWTON_SECOND),
            "terminal": Quantity(float(end), NEWTON),
        },
    )
    return Environment(scenario, task, ref, (_solution(task, steps),), (IMPULSE,))


def _terminal(impulse: str | Expression) -> Expression:
    return op(
        Operator.SUBTRACT,
        op(Operator.DIVIDE, op(Operator.MULTIPLY, "two", impulse), "elapsed"),
        "initial-force",
    )


def _reversal(seed: int) -> Environment:
    scenario = _scenario("velocity-reversal", "signed-nonzero-initial-momentum", seed)
    mass = _sample(seed, "c04-reversal/mass", 74, 64, 86)
    incoming = Fraction(-_sample(seed, "c04-reversal/initial-dm", 8, 6, 10), 10)
    impulse = Fraction(_sample(seed, "c04-reversal/impulse", 58, 48, 78))
    final = incoming + impulse / mass
    task = ReasonTask(
        _case_id(scenario),
        "At the start of a monitored interval the system is already moving downward. Given "
        "its signed initial velocity and the net vertical impulse, calculate its signed "
        "terminal velocity and decide whether it is moving upward at the endpoint. "
        "Assume constant system mass and up-positive signs.",
        (
            Input("initial", Quantity(float(incoming), METERS_PER_SECOND)),
            Input("mass", Quantity(mass, KILOGRAM)),
            Input("impulse", Quantity(float(impulse), NEWTON_SECOND)),
        ),
        ("velocity", "direction"),
        assumptions=(_SHIFT, _MOMENTUM),
    )
    steps = (
        _calculation(
            "velocity",
            Quantity(float(final), METERS_PER_SECOND),
            _signed_velocity(),
            ("initial", "mass", "impulse"),
            assumptions=(_SHIFT.id, _MOMENTUM.id),
        ),
        _find("direction", _movement(final), (), ("velocity",)),
    )
    # Compare total signed momentum with zero independently of the velocity-addition trace.
    momentum = mass * incoming + impulse
    ref = _reference(
        task,
        "Combine signed initial momentum and the net impulse.",
        {
            "velocity": Quantity(float(momentum / mass), METERS_PER_SECOND),
            "direction": Finding(_movement(momentum)),
        },
    )
    return Environment(scenario, task, ref, (_solution(task, steps),), (IMPULSE,))


def _signed_velocity() -> Expression:
    return op(Operator.ADD, "initial", op(Operator.DIVIDE, "impulse", "mass"))


def _movement(value: Fraction) -> str:
    if value > 0:
        return "The endpoint velocity is upward."
    if value == 0:
        return "The endpoint vertical velocity is zero."
    return "The endpoint velocity is downward."


def development_cases() -> tuple[Environment, ...]:
    return _paired(None, wide=False), _paired(None, wide=True)


def training_cases() -> tuple[Environment, ...]:
    return (*environments(), _asymmetric())


def qualification_cases(seed: int) -> tuple[Environment, ...]:
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("qualification seed must be an unsigned 64-bit integer")
    return _force_ramp(seed), _reversal(seed)


def _policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    family = case.scenario.family
    if family == "asymmetric-flight":
        # v = mean displacement rate + half the velocity lost over the flight.
        velocity = values["offset"] / values["elapsed"] + values["elapsed"] * values["gravity"] / 2
        if not 0 < velocity < values["gravity"] * values["elapsed"]:
            raise ValueError("apex must lie inside the stipulated flight")
        return ScientificPolicy(
            {
                "velocity": Calculation(_flight_speed(), METERS_PER_SECOND, (_MODELED.id,)),
                "apex": Calculation(_height(_flight_speed()), METER, (_MODELED.id, _APEX.id)),
            }
        )
    if family == "shared-calibration":
        center = op(Operator.SUBTRACT, "followup", "baseline")
        lower = op(Operator.SUBTRACT, center, op(Operator.ADD, "r0", "r1"))
        value = values["followup"] - values["baseline"] - values["r0"] - values["r1"]
        law = _law("delta-center", center, _OFFSET.id)
        return ScientificPolicy(
            {
                "center": Calculation(center, METER, (_OFFSET.id,)),
                "lower": Calculation(lower, METER, (_OFFSET.id, _ERROR.id)),
                "law": law,
            },
            laws=(law,),
            claims=(("error", Claim(_LEVEL, _direction(value), "lower")),),
        )
    if family == "force-ramp":
        impulse = op(Operator.MULTIPLY, "target", "mass")
        return ScientificPolicy(
            {
                "impulse": Calculation(impulse, NEWTON_SECOND, (_MOMENTUM.id,)),
                "terminal": Calculation(_terminal(impulse), NEWTON, (_MOMENTUM.id, _RAMP.id)),
            }
        )
    if family == "velocity-reversal":
        sign = values["mass"] * values["initial"] + values["impulse"]
        return ScientificPolicy(
            {
                "velocity": Calculation(
                    _signed_velocity(), METERS_PER_SECOND, (_SHIFT.id, _MOMENTUM.id)
                ),
                "direction": Interpretation(
                    _movement(sign), ("initial", "mass", "impulse"), (_SHIFT.id, _MOMENTUM.id)
                ),
            }
        )
    raise ValueError("unrecognized extension family")


def verify_case(case: Environment, solution: WorkedSolution) -> ValidationReceipt:
    if case.scenario.version == _PILOT_VERSION:
        from projects.reason.pilot_curriculum import verify_pilot_case

        return verify_pilot_case(case, solution)
    if case.scenario.version != VERSION:
        return verify_environment(case, solution)
    return _verify(case, solution, _reviewed_structure(case), _policy, VERIFIER)


def _reviewed_structure(case: Environment) -> Environment | None:
    seed = case.scenario.seed
    choices = (_asymmetric(), *development_cases()) if seed is None else qualification_cases(seed)
    return next((item for item in choices if item.scenario == case.scenario), None)


def require_public_case(case: Environment) -> None:
    """Bind a solver task to the public C02/C04 sources without opening reserve cases."""
    if case.scenario.version == _PILOT_VERSION:
        from projects.reason.pilot_curriculum import reviewed_case

        reviewed = reviewed_case(case)
    elif case.scenario.version == VERSION:
        if case.scenario.seed is not None:
            raise ValueError("Reason inference requires a public engineering case")
        reviewed = _reviewed_structure(case)
    else:
        reviewed = _reviewed_environment(case)
    _require_reviewed_case(case, reviewed)
    if case.reference.task_hash != canonical_hash(case.task) or len(
        case.reference.endpoints
    ) != len(case.task.endpoint_ids):
        raise ValueError("independent references do not bind the exact public task")
