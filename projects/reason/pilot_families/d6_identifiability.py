"""Domain 6: identifiability and insufficient information.

Each family decides only whether an endpoint is identified by the stated givens and laws; no
family decides comparability. Non-identification is shown either by two explicit witnesses
that satisfy the same law with the same givens, or by naming the missing quantity. Witness
values are visible givens; the policy checks that they are distinct and positive and that
the finding cites both of them.
"""

from __future__ import annotations

from fractions import Fraction

from dynamislm.measurement.cmj.registry import (
    KILOGRAM,
    METERS_PER_SECOND,
    METERS_PER_SECOND_SQUARED,
    NEWTON,
    NEWTON_SECOND,
    SECOND,
)
from projects.reason.contracts import Finding, StepResult
from projects.reason.environments import ADJUDICATION, IMPULSE
from projects.reason.pilot_curriculum import Draw, FamilySpec, Lineage, Variant
from projects.reason.pilot_families._common import (
    CALCULATION,
    Assumption,
    Environment,
    Input,
    Operator,
    Quantity,
    ReasonTask,
    _calculation,
    _find,
    _reference,
    _solution,
    op,
    q,
)
from projects.reason.scientific_policy import Calculation, Interpretation, ScientificPolicy


def _single(case: Environment, options: tuple[tuple[str, ...], ...]) -> tuple[str, ...]:
    visible = {item.id for item in case.task.inputs}
    found = [names for names in options if set(names) <= visible]
    if len(found) != 1:
        raise ValueError("inputs do not match one reviewed naming")
    return found[0]


# --- Family 1: zero net force leaves the window duration unidentified ----------------------

_MEAN = Assumption(
    "mean-force",
    "The force value is the time-averaged net force over exactly the window of the impulse, "
    "so impulse = mean net force x duration.",
)
_EXCITATION_NAMES = (
    ("window-impulse", "mean-net-force", "duration-a", "duration-b"),
    ("sled-impulse", "sled-net-force", "candidate-1", "candidate-2"),
)
_EXCITATION_SIGNS = (
    Assumption("signs", "Vertical quantities are signed with up positive."),
    Assumption("signs", "Horizontal quantities are signed with the push direction positive."),
)
_EXCITATION_QUESTIONS = (
    "A force plate reports the net vertical impulse and the mean net vertical force over one "
    "analysis window of a hypothetical athlete. Is the window duration determined by these "
    "two values? If so give it; if not, show two candidate durations that both fit.",
    "For a synthetic athlete pushing an instrumented sled, the net horizontal impulse on the "
    "sled and the mean net horizontal force over the same push are given. Decide whether the "
    "push lasted a uniquely determined time, using the listed candidates if it did not.",
)


_UNIDENTIFIED_DURATION = (
    "Zero mean net force gives zero impulse for any duration: both listed candidate "
    "durations fit, so the duration is not identified."
)


def _excitation(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    impulse_id, force_id, a_id, b_id = _EXCITATION_NAMES[variant.lineage.template]
    short = draw.int("candidate-short-ds", 5, 15)
    a, b = Fraction(short, 10), Fraction(short + draw.int("candidate-gap-ds", 5, 20), 10)
    duration_ms = draw.int("duration-ms", 150, 400)
    force_value = draw.int("net-force", 200, 600)
    # Zero excitation in the base case; the counterfactual applies a nonzero net force.
    force = Fraction(force_value) if variant.counterfactual else Fraction(0)
    impulse = force * Fraction(duration_ms, 1000)
    task = ReasonTask(
        spec.case_id(variant),
        _EXCITATION_QUESTIONS[variant.lineage.template],
        (
            Input(impulse_id, q(impulse, NEWTON_SECOND)),
            Input(force_id, q(force, NEWTON)),
            Input(a_id, q(a, SECOND)),
            Input(b_id, q(b, SECOND)),
        ),
        ("duration",),
        assumptions=(_MEAN, _EXCITATION_SIGNS[variant.lineage.template]),
    )
    expected: StepResult
    if force:
        step = _calculation(
            "duration",
            Quantity(float(impulse / force), SECOND),
            op(Operator.DIVIDE, impulse_id, force_id),
            (impulse_id, force_id),
            assumptions=("mean-force",),
        )
        # Independent route: the generating duration, not a division of the givens.
        expected = Quantity(float(Fraction(duration_ms, 1000)), SECOND)
        rationale = "Nonzero mean force: the generating duration is the unique solution."
    else:
        if force * a != impulse or force * b != impulse:
            raise AssertionError("witnesses must satisfy the law")
        text = _UNIDENTIFIED_DURATION
        step = _find("duration", text, (impulse_id, force_id, a_id, b_id), (), ("mean-force",))
        expected = Finding(text)
        rationale = "0 = 0 x a = 0 x b for two distinct candidate durations."
    return Environment(
        spec.scenario(variant),
        task,
        _reference(task, rationale, {"duration": expected}),
        (_solution(task, (step,)),),
        (IMPULSE, CALCULATION),
    )


def _excitation_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    impulse_id, force_id, a_id, b_id = _single(case, _EXCITATION_NAMES)
    if {item.id for item in case.task.assumptions} != {"mean-force", "signs"}:
        raise ValueError("case lacks the reviewed mean-force premise")
    impulse, force, a, b = (values[key] for key in (impulse_id, force_id, a_id, b_id))
    if a <= 0 or b <= 0 or a == b:
        raise ValueError("case does not supply two distinct positive candidate durations")
    duration: Calculation | Interpretation
    if force == 0 and impulse == 0:
        duration = Interpretation(
            _UNIDENTIFIED_DURATION, (impulse_id, force_id, a_id, b_id), ("mean-force",)
        )
    elif force > 0 and impulse > 0:
        duration = Calculation(op(Operator.DIVIDE, impulse_id, force_id), SECOND, ("mean-force",))
    else:
        raise ValueError("impulse and mean force are outside the reviewed structure")
    return ScientificPolicy({"duration": duration})


EXCITATION = FamilySpec(
    name="zero-net-force-duration",
    domain=6,
    split="train",
    archetype="zero-excitation-duration-witnesses",
    intervention="nonzero-mean-net-force",
    primitives=frozenset({"identifiability-witness"}),
    lineages=(
        Lineage("d6-excitation-plate-a", 610_000, 0),
        Lineage("d6-excitation-sled-b", 620_000, 1),
    ),
    build=_excitation,
    policy=_excitation_policy,
    counterfactual=(
        "Apply a nonzero mean net force over the window; impulse = force x duration then "
        "identifies the duration uniquely."
    ),
)

# --- Family 2: the moving system's mass is missing when an unreported load is carried -----

_REST = Assumption("rest", "The athlete is motionless at the start of the window.")
_SYSTEM = Assumption(
    "system",
    "The impulse is the net vertical impulse on everything that moves with the athlete.",
)
_LOADED = (
    Assumption(
        "load",
        "The athlete holds two dumbbells throughout; their mass is not reported.",
    ),
    Assumption(
        "load",
        "The athlete wears a weighted vest of unreported mass during the jump.",
    ),
)
_UNLOADED = (
    Assumption("load", "The athlete holds nothing; the body is the whole moving system."),
    Assumption("load", "The athlete wears no vest or other load; only the body moves."),
)
_MASS_NAMES = (("push-impulse", "body-mass"), ("net-impulse", "athlete-mass"))
_MASS_QUESTIONS = (
    "A hypothetical athlete performs a squat jump from a still start. The net vertical "
    "impulse of the push and a scale body mass are given. Find the vertical velocity at the "
    "end of the push, or state why it cannot be determined.",
    "For one synthetic athlete, a jump trial reports the net vertical impulse from a "
    "motionless start and the athlete's weighed mass. Is the end-of-window vertical velocity "
    "identified? Give it if so.",
)
_MASS_MISSING = (
    "End-of-push velocity is not identified: the mass of the whole moving system, including "
    "the unreported load, is missing."
)


def _system_mass(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    impulse_id, mass_id = _MASS_NAMES[variant.lineage.template]
    if variant.lineage.template == 0:
        mass = Fraction(draw.int("body-mass", 60, 90))
    else:
        mass = Fraction(draw.int("body-mass-half-kg", 120, 180), 2)
    speed = Fraction(draw.int("velocity-cm-s", 150, 260), 100)
    impulse = mass * speed
    load = (_UNLOADED if variant.counterfactual else _LOADED)[variant.lineage.template]
    task = ReasonTask(
        spec.case_id(variant),
        _MASS_QUESTIONS[variant.lineage.template],
        (Input(impulse_id, q(impulse, NEWTON_SECOND)), Input(mass_id, q(mass, KILOGRAM))),
        ("velocity",),
        assumptions=(_REST, _SYSTEM, load),
    )
    expected: StepResult
    if variant.counterfactual:
        step = _calculation(
            "velocity",
            Quantity(float(impulse / mass), METERS_PER_SECOND),
            op(Operator.DIVIDE, impulse_id, mass_id),
            (impulse_id, mass_id),
            assumptions=("rest", "system", "load"),
        )
        # Independent route: the generating velocity.
        expected = Quantity(float(speed), METERS_PER_SECOND)
        rationale = "Body mass is the system mass; from rest the velocity is the generating value."
    else:
        step = _find("velocity", _MASS_MISSING, (impulse_id, mass_id), (), ("system", "load"))
        expected = Finding(_MASS_MISSING)
        rationale = "Impulse fixes system momentum; the unreported load leaves system mass unknown."
    return Environment(
        spec.scenario(variant),
        task,
        _reference(task, rationale, {"velocity": expected}),
        (_solution(task, (step,)),),
        (IMPULSE, ADJUDICATION, CALCULATION),
    )


def _system_mass_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    impulse_id, mass_id = _single(case, _MASS_NAMES)
    stated = {item.id: item.statement for item in case.task.assumptions}
    if set(stated) != {"rest", "system", "load"}:
        raise ValueError("case lacks the reviewed rest, system and load premises")
    if values[impulse_id] <= 0 or values[mass_id] <= 0:
        raise ValueError("reviewed structure needs positive impulse and mass")
    velocity: Calculation | Interpretation
    if stated["load"] in {item.statement for item in _UNLOADED}:
        velocity = Calculation(
            op(Operator.DIVIDE, impulse_id, mass_id), METERS_PER_SECOND, ("rest", "system", "load")
        )
    elif stated["load"] in {item.statement for item in _LOADED}:
        velocity = Interpretation(_MASS_MISSING, (impulse_id,), ("system", "load"))
    else:
        raise ValueError("unreviewed load statement")
    return ScientificPolicy({"velocity": velocity})


SYSTEM_MASS = FamilySpec(
    name="unreported-load-system-mass",
    domain=6,
    split="train",
    archetype="missing-system-mass-blocks-velocity",
    intervention="no-external-load",
    primitives=frozenset({"missing-quantity-refusal", "momentum-from-rest"}),
    lineages=(
        Lineage("d6-system-mass-dumbbell-a", 630_000, 0),
        Lineage("d6-system-mass-vest-b", 640_000, 1),
    ),
    build=_system_mass,
    policy=_system_mass_policy,
    counterfactual=(
        "With identical impulse and body mass, state that no external load is carried; the "
        "body mass is then the system mass and the velocity is identified."
    ),
)

# --- Development: two unknowns and one law (net force = mass x acceleration) ---------------

_NEWTON = Assumption(
    "newton",
    "Net force equals the moving mass times its acceleration over the stated window.",
)
_SEPARATE = Assumption(
    "acceleration-window",
    "The acceleration value comes from a separate trial; the acceleration in the force "
    "window is not reported.",
)
_SAME_WINDOW = Assumption(
    "acceleration-window",
    "The acceleration value is the centre-of-mass acceleration in the same window as the "
    "net force.",
)
_LAW_NAMES = (
    ("net-force", "acceleration", "mass-a", "mass-b"),
    ("tow-force", "sled-acceleration", "sled-mass-a", "sled-mass-b"),
)
_LAW_QUESTIONS = (
    "For a hypothetical athlete on a force plate, the mean net vertical force over one window "
    "and an acceleration value are reported. Is the athlete's mass identified? Give it, or "
    "use the two listed masses to show why not.",
    "A synthetic athlete tows a sled; the mean net horizontal force on the sled over one pull "
    "and a sled acceleration are listed, with two candidate sled masses. Decide whether the "
    "sled mass is determined and report it if so.",
)


_TWO_UNKNOWNS = (
    "With the window acceleration unknown, both listed candidate masses satisfy "
    "force = mass x acceleration; mass is not identified."
)


def _one_law(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    force_id, accel_id, a_id, b_id = _LAW_NAMES[variant.lineage.template]
    if variant.lineage.template == 0:
        mass = Fraction(draw.int("mass", 60, 95))
        accel = Fraction(draw.int("acceleration-dm", 15, 40), 10)
        a = Fraction(draw.int("witness-a", 40, 55))
    else:
        mass = Fraction(draw.int("sled-mass", 40, 80))
        accel = Fraction(draw.int("acceleration-dm", 5, 20), 10)
        a = Fraction(draw.int("witness-a", 20, 35))
    b = a + draw.int("witness-gap", 50, 70)
    force = mass * accel
    window = _SAME_WINDOW if variant.counterfactual else _SEPARATE
    task = ReasonTask(
        spec.case_id(variant),
        _LAW_QUESTIONS[variant.lineage.template],
        (
            Input(force_id, q(force, NEWTON)),
            Input(accel_id, q(accel, METERS_PER_SECOND_SQUARED)),
            Input(a_id, q(a, KILOGRAM)),
            Input(b_id, q(b, KILOGRAM)),
        ),
        ("mass",),
        assumptions=(_NEWTON, window),
    )
    expected: StepResult
    if variant.counterfactual:
        step = _calculation(
            "mass",
            Quantity(float(force / accel), KILOGRAM),
            op(Operator.DIVIDE, force_id, accel_id),
            (force_id, accel_id),
            assumptions=("newton", "acceleration-window"),
        )
        expected = Quantity(float(mass), KILOGRAM)  # independent: the generating mass
        rationale = "Same-window acceleration: the generating mass is the unique solution."
    else:
        text = _TWO_UNKNOWNS
        step = _find("mass", text, (force_id, a_id, b_id), (), ("newton", "acceleration-window"))
        expected = Finding(text)
        rationale = "F = a_kg x (F/a_kg) = b_kg x (F/b_kg): one law cannot fix two unknowns."
    return Environment(
        spec.scenario(variant),
        task,
        _reference(task, rationale, {"mass": expected}),
        (_solution(task, (step,)),),
        (ADJUDICATION, CALCULATION),
    )


def _one_law_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    force_id, accel_id, a_id, b_id = _single(case, _LAW_NAMES)
    stated = {item.id: item.statement for item in case.task.assumptions}
    if set(stated) != {"newton", "acceleration-window"}:
        raise ValueError("case lacks the reviewed law and window premises")
    force, accel, a, b = (values[key] for key in (force_id, accel_id, a_id, b_id))
    if force <= 0 or accel <= 0 or a <= 0 or b <= 0 or a == b:
        raise ValueError("givens are outside the reviewed positive structure")
    mass: Calculation | Interpretation
    if stated["acceleration-window"] == _SAME_WINDOW.statement:
        mass = Calculation(
            op(Operator.DIVIDE, force_id, accel_id), KILOGRAM, ("newton", "acceleration-window")
        )
    elif stated["acceleration-window"] == _SEPARATE.statement:
        mass = Interpretation(
            _TWO_UNKNOWNS, (force_id, a_id, b_id), ("newton", "acceleration-window")
        )
    else:
        raise ValueError("unreviewed acceleration-window statement")
    return ScientificPolicy({"mass": mass})


ONE_LAW = FamilySpec(
    name="force-acceleration-two-unknowns",
    domain=6,
    split="development",
    archetype="one-law-two-unknowns-window-mismatch",
    intervention="acceleration-from-same-window",
    primitives=frozenset({"identifiability-witness", "missing-quantity-refusal"}),
    lineages=(
        Lineage("d6-one-law-plate-a", 650_000, 0),
        Lineage("d6-one-law-sled-b", 660_000, 1),
    ),
    build=_one_law,
    policy=_one_law_policy,
    counterfactual=(
        "With identical givens, state that the acceleration is from the same window as the "
        "force; the second relation is then supplied and mass is identified."
    ),
)

FAMILIES = (EXCITATION, SYSTEM_MASS, ONE_LAW)
