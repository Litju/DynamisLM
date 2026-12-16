"""Domain 3: dimensional analysis and physical consistency.

Every dimensional decision is mechanical. The policy derives the dimension of the stated
relation with the validator's own ``_expression_dimension`` over the visible input units and
chooses the endpoint meaning and finding wording from that dimension only. The validator
separately rejects any computed step whose expression dimension differs from its unit.
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction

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
from dynamislm.measurement.identity import UnitReference
from projects.reason.contracts import Expression, Finding, Operator, Quantity
from projects.reason.environments import BALLISTIC, IMPULSE
from projects.reason.pilot_curriculum import Draw, FamilySpec, Lineage, Variant
from projects.reason.pilot_families._common import (
    CALCULATION,
    G_INPUT,
    GRAVITY,
    TWO,
    Assumption,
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
from projects.reason.scientific_policy import Calculation, Interpretation, ScientificPolicy
from projects.reason.validation import _DIMENSIONS, _expression_dimension

type Dimension = tuple[int, int, int]

_LENGTH: Dimension = (0, 1, 0)
_IMPULSE_DIMENSION: Dimension = (1, 1, -1)
# Exactly the Reason V1 compact units; a dimension outside this table has no unit here.
_UNIT_NAMES: Mapping[UnitReference, str] = {
    RES69_DIMENSIONLESS_UNIT: "a pure number",
    KILOGRAM: "kilograms",
    METER: "metres",
    SECOND: "seconds",
    METERS_PER_SECOND: "metres per second",
    METERS_PER_SECOND_SQUARED: "metres per second squared",
    NEWTON: "newtons",
    NEWTON_SECOND: "newton-seconds",
}


def _dimension(expression: Expression | str, inputs: tuple[Input, ...]) -> Dimension:
    """Dimension (mass, length, time) of a stated expression over the visible input units."""
    symbols = {item.id: item.value for item in inputs}
    return _expression_dimension(expression, symbols, numerical=False, used=set())


def _unit_for(dimension: Dimension) -> UnitReference | None:
    matches = [unit for unit, value in _DIMENSIONS.items() if value == dimension]
    return matches[0] if len(matches) == 1 else None


def _render_dimension(dimension: Dimension) -> str:
    mass, length, time = dimension
    return f"M^{mass} L^{length} T^{time}"


def _render(term: Expression | str) -> str:
    """Plain-text rendering of a stated expression; the statement text is derived from it."""
    if isinstance(term, str):
        return term
    parts = [_render(item) for item in term.operands]
    wrapped = [part if " " not in part else f"({part})" for part in parts]
    match term.operator:
        case Operator.SQUARE:
            return f"{wrapped[0]}^2"
        case Operator.NEGATE:
            return f"-{wrapped[0]}"
        case Operator.ADD:
            return f"{parts[0]} + {parts[1]}"
        case Operator.SUBTRACT:
            return f"{parts[0]} - {wrapped[1]}"
        case Operator.MULTIPLY:
            return f"{wrapped[0]} * {wrapped[1]}"
        case Operator.DIVIDE:
            return f"{wrapped[0]} / {wrapped[1]}"
    raise ValueError("unsupported operator")


def _stated(case: Environment, catalogue: tuple[Expression, ...], prefix: str) -> Expression:
    """The stated relation: the assumption text must render one reviewed candidate exactly."""
    statement = next(
        (item.statement for item in case.task.assumptions if item.id == "relation"), None
    )
    matches = [item for item in catalogue if statement == prefix + _render(item) + "."]
    if len(matches) != 1:
        raise ValueError("stated relation is outside the reviewed candidates")
    return matches[0]


def _values(task: ReasonTask) -> dict[str, Fraction]:
    return {
        item.id: Fraction(str(item.value.magnitude))
        for item in task.inputs
        if isinstance(item.value, Quantity)
    }


# Candidate relations built from net impulse, mass and gravity.
_RISE = op(
    Operator.DIVIDE,
    op(Operator.SQUARE, "impulse"),
    op(Operator.MULTIPLY, op(Operator.MULTIPLY, "two", "gravity"), op(Operator.SQUARE, "mass")),
)
_RISE_LINEAR_MASS = op(
    Operator.DIVIDE,
    op(Operator.SQUARE, "impulse"),
    op(Operator.MULTIPLY, op(Operator.MULTIPLY, "two", "gravity"), "mass"),
)
_ASCENT_TIME = op(Operator.DIVIDE, "impulse", op(Operator.MULTIPLY, "mass", "gravity"))
_SOURCES = ("impulse", "mass", "gravity")


def _impulse_inputs(draw: Draw) -> tuple[Input, ...]:
    return (
        Input("impulse", q(draw.int("impulse", 150, 260), NEWTON_SECOND)),
        Input("mass", q(draw.int("mass", 55, 95), KILOGRAM)),
        G_INPUT,
        TWO,
    )


def _require_positive(values: dict[str, Fraction], *names: str) -> None:
    if any(values[name] <= 0 for name in names):
        raise ValueError("givens differ in sign from the reviewed structure")


# --- Training: select by dimension; the counterfactual states m instead of m^2 -------------

_SELECT_PREFIX = "The report computes rise above take-off as rise = "
_REST = Assumption(
    "rest", "Net vertical impulse is accumulated from quiet standing (zero velocity) to take-off."
)
_FLIGHT = Assumption("flight", "After take-off only uniform gravity acts until the apex.")
_SELECT_QUESTIONS = (
    "A hypothetical volleyball player's jump report gives net vertical impulse from quiet "
    "standing to take-off, body mass and gravity, and states the relation it uses for rise "
    "above take-off. Check the dimension of the stated relation. If it is a length, report "
    "the rise it gives; otherwise reject it and report no rise.",
    "Before trusting a spreadsheet formula for jump rise, an analyst audits its dimensions. "
    "Net take-off impulse accumulated from rest, mass and gravity are listed for one "
    "synthetic jumper. Give a verdict on the stated rise relation and, only if it reduces "
    "to metres, the rise it predicts.",
)
_SELECT_VALID = "The stated relation has the dimension of length, as a rise must."
_SELECT_WITHHELD = "No rise is reported: the stated relation fails the length check."


def _select_invalid(dimension: Dimension) -> str:
    return (
        f"The stated relation has dimension {_render_dimension(dimension)}, not length; "
        "it is rejected."
    )


def _select(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    inputs = _impulse_inputs(draw)
    stated = _RISE_LINEAR_MASS if variant.counterfactual else _RISE
    relation = Assumption("relation", _SELECT_PREFIX + _render(stated) + ".")
    task = ReasonTask(
        spec.case_id(variant),
        _SELECT_QUESTIONS[variant.lineage.template],
        inputs,
        ("verdict", "rise"),
        assumptions=(_REST, _FLIGHT, relation),
    )
    values = _values(task)
    dimension = _dimension(stated, inputs)
    rise_reference: Finding | Quantity
    if variant.counterfactual:
        verdict_text = _select_invalid(dimension)
        rise_step = _find("rise", _SELECT_WITHHELD, (), ("verdict",), ("relation",))
        rise_reference = Finding(_SELECT_WITHHELD)
    else:
        verdict_text = _SELECT_VALID
        impulse, mass = values["impulse"], values["mass"]
        rise_step = _calculation(
            "rise",
            Quantity(float(impulse**2 / (2 * GRAVITY * mass**2)), METER),
            _RISE,
            ("impulse", "mass", "two", "gravity"),
            ("verdict",),
            ("rest", "flight", "relation"),
        )
        # Independent route: take-off speed from momentum, then v * v / (2 g).
        speed = impulse / mass
        rise_reference = Quantity(float(speed * speed / (2 * GRAVITY)), METER)
    verdict_step = _find("verdict", verdict_text, _SOURCES, (), ("relation",))
    reference = _reference(
        task,
        "Reduce the stated relation to base dimensions; only a length may be evaluated as rise.",
        {"verdict": Finding(verdict_text), "rise": rise_reference},
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (verdict_step, rise_step)),),
        (IMPULSE, BALLISTIC, CALCULATION),
    )


def _select_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    _require_positive(values, "impulse", "mass", "gravity", "two")
    stated = _stated(case, (_RISE, _RISE_LINEAR_MASS), _SELECT_PREFIX)
    dimension = _dimension(stated, case.task.inputs)
    valid = dimension == _LENGTH
    verdict = Interpretation(
        _SELECT_VALID if valid else _select_invalid(dimension), _SOURCES, ("relation",)
    )
    rise: Calculation | Interpretation = (
        Calculation(stated, METER, ("rest", "flight", "relation"))
        if valid
        else Interpretation(_SELECT_WITHHELD, (), ("relation",))
    )
    return ScientificPolicy({"verdict": verdict, "rise": rise})


SELECT = FamilySpec(
    name="dimension-select-rise-relation",
    domain=3,
    split="train",
    archetype="stated-rise-relation-length-check",
    intervention="mass-power-misstated",
    primitives=frozenset({"dimensional-selection", "momentum-from-rest", "ballistic-rise"}),
    lineages=(
        Lineage("dimension-select-a", 310_000, 0),
        Lineage("dimension-select-b", 320_000, 1),
    ),
    build=_select,
    policy=_select_policy,
    counterfactual="The stated relation divides by m instead of m^2; it is not a length.",
)

# --- Training: diagnose a stated formula by evaluating it in its own unit ------------------

_DIAGNOSE_PREFIX = "The handout's height formula is height = "
_DIAGNOSE_QUESTIONS = (
    "A synthetic coaching handout gives a formula it calls jump height, built from net "
    "take-off impulse, body mass and gravity. Evaluate the stated formula for the given "
    "values in its own unit, then diagnose whether that unit can be a height.",
    "Diagnose a stated height formula by its units. For one hypothetical sprinter's "
    "vertical jump, net impulse, mass and gravity are listed. Compute what the formula "
    "returns, in the unit it actually has, and state whether that unit is a length.",
)


def _diagnosis(unit: UnitReference) -> str:
    if unit == METER:
        return (
            "The stated formula evaluates in metres: dimensionally consistent with a height, "
            "which does not by itself make it correct."
        )
    return f"The stated formula evaluates in {_UNIT_NAMES[unit]}, so it cannot be a height."


def _diagnose(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    inputs = _impulse_inputs(draw)
    stated = _RISE if variant.counterfactual else _ASCENT_TIME
    task = ReasonTask(
        spec.case_id(variant),
        _DIAGNOSE_QUESTIONS[variant.lineage.template],
        inputs,
        ("candidate", "diagnosis"),
        assumptions=(Assumption("relation", _DIAGNOSE_PREFIX + _render(stated) + "."),),
    )
    values = _values(task)
    impulse, mass = values["impulse"], values["mass"]
    if variant.counterfactual:
        unit, value = METER, impulse**2 / (2 * GRAVITY * mass**2)
        # Independent route: (J / m)^2 halved, then divided by g.
        independent = (impulse / mass) ** 2 / 2 / GRAVITY
        sources: tuple[str, ...] = ("impulse", "mass", "gravity", "two")
    else:
        unit, value = SECOND, impulse / (mass * GRAVITY)
        # Independent route: take-off speed J / m, then divided by g.
        independent = impulse / mass / GRAVITY
        sources = _SOURCES
    candidate = _calculation(
        "candidate", Quantity(float(value), unit), stated, sources, assumptions=("relation",)
    )
    statement = _diagnosis(unit)
    diagnosis = _find("diagnosis", statement, (), ("candidate",), ("relation",))
    reference = _reference(
        task,
        "Evaluate the formula through take-off speed J/m; its unit follows from its dimension.",
        {"candidate": Quantity(float(independent), unit), "diagnosis": Finding(statement)},
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (candidate, diagnosis)),),
        (IMPULSE, CALCULATION),
    )


def _diagnose_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    _require_positive(values, "impulse", "mass", "gravity", "two")
    stated = _stated(case, (_RISE, _ASCENT_TIME), _DIAGNOSE_PREFIX)
    unit = _unit_for(_dimension(stated, case.task.inputs))
    if unit is None:
        raise ValueError("stated formula has no Reason V1 unit")
    return ScientificPolicy(
        {
            "candidate": Calculation(stated, unit, ("relation",)),
            "diagnosis": Interpretation(_diagnosis(unit), _SOURCES, ("relation",)),
        }
    )


DIAGNOSE = FamilySpec(
    name="dimension-diagnose-height-formula",
    domain=3,
    split="train",
    archetype="stated-formula-unit-diagnosis",
    intervention="formula-corrected-to-length",
    primitives=frozenset({"dimensional-diagnosis"}),
    lineages=(
        Lineage("dimension-diagnose-a", 330_000, 0),
        Lineage("dimension-diagnose-b", 340_000, 1),
    ),
    build=_diagnose,
    policy=_diagnose_policy,
    counterfactual="The stated formula J/(m g), in seconds, is replaced by J^2/(2 g m^2).",
)

# --- Development: reject a dimensionally inhomogeneous sum of phase terms ------------------

_SUM_PREFIX = "The record sums the phases as total = "
_PHASE = Assumption(
    "phases",
    "The two phases are contiguous; the late mean net force acts over its whole duration.",
)
_SUM_QUESTIONS = (
    "A hypothetical jump record lists the net impulse of an early phase, plus the mean net "
    "vertical force and duration of the following phase. The record states how it sums the "
    "two phases. Check that every term of the stated sum has one dimension; report the "
    "combined net impulse only if it does.",
    "An analyst's sheet merges two contiguous phases of one synthetic jump into a single net "
    "impulse with the stated sum. Inputs are an early-phase net impulse and a late-phase mean "
    "net force with its duration. Decide whether the sum is dimensionally homogeneous and, "
    "if so, give the total.",
)
_COHERENT = op(Operator.ADD, "early", op(Operator.MULTIPLY, "force", "duration"))
_MIXED = op(Operator.ADD, "early", "force")
_SUM_HOMOGENEOUS = "Every term of the stated sum is in newton-seconds; the sum is homogeneous."
_SUM_WITHHELD = "No combined impulse is reported: the stated sum is not homogeneous."
_PHASE_INPUTS = ("early", "force", "duration")


def _sum_check(stated: Expression, inputs: tuple[Input, ...]) -> str:
    """Mechanical homogeneity decision for a stated two-term sum."""
    try:
        dimension = _dimension(stated, inputs)
    except ValueError:
        if stated.operator is not Operator.ADD:
            raise ValueError("stated sum is outside the reviewed structure") from None
        first, second = (_unit_for(_dimension(term, inputs)) for term in stated.operands)
        if first is None or second is None:
            raise ValueError("stated sum terms have no Reason V1 unit") from None
        return (
            f"The stated sum adds {_UNIT_NAMES[first]} to {_UNIT_NAMES[second]}; "
            "it is not dimensionally homogeneous."
        )
    if dimension != _IMPULSE_DIMENSION:
        raise ValueError("stated sum is homogeneous but not an impulse")
    return _SUM_HOMOGENEOUS


def _phase_sum(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    early = -draw.int("early", 30, 60)
    force = draw.int("force", 300, 600)
    duration = Fraction(draw.int("duration-ms", 300, 450), 1000)
    inputs = (
        Input("early", q(early, NEWTON_SECOND)),
        Input("force", q(force, NEWTON)),
        Input("duration", q(duration, SECOND)),
    )
    stated = _MIXED if variant.counterfactual else _COHERENT
    task = ReasonTask(
        spec.case_id(variant),
        _SUM_QUESTIONS[variant.lineage.template],
        inputs,
        ("homogeneity", "total"),
        assumptions=(_PHASE, Assumption("relation", _SUM_PREFIX + _render(stated) + ".")),
    )
    statement = _sum_check(stated, inputs)
    check = _find("homogeneity", statement, _PHASE_INPUTS, (), ("relation",))
    total_reference: Finding | Quantity
    if variant.counterfactual:
        total_step = _find("total", _SUM_WITHHELD, (), ("homogeneity",), ("relation",))
        total_reference = Finding(_SUM_WITHHELD)
    else:
        total = early + force * duration
        total_step = _calculation(
            "total",
            Quantity(float(total), NEWTON_SECOND),
            _COHERENT,
            _PHASE_INPUTS,
            ("homogeneity",),
            ("phases", "relation"),
        )
        # Independent route: early impulse per unit late duration plus mean force, rescaled.
        total_reference = Quantity(
            float((Fraction(early) / duration + force) * duration), NEWTON_SECOND
        )
    reference = _reference(
        task,
        "Add only terms of one dimension; the late-phase impulse is mean force times duration.",
        {"homogeneity": Finding(statement), "total": total_reference},
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (check, total_step)),),
        (IMPULSE, CALCULATION),
    )


def _phase_sum_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    if values["early"] >= 0 or values["force"] <= 0 or values["duration"] <= 0:
        raise ValueError("phase givens differ in sign from the reviewed structure")
    if values["early"] + values["force"] * values["duration"] <= 0:
        raise ValueError("combined impulse must be positive in the reviewed structure")
    stated = _stated(case, (_COHERENT, _MIXED), _SUM_PREFIX)
    statement = _sum_check(stated, case.task.inputs)
    total: Calculation | Interpretation = (
        Calculation(stated, NEWTON_SECOND, ("phases", "relation"))
        if statement == _SUM_HOMOGENEOUS
        else Interpretation(_SUM_WITHHELD, (), ("relation",))
    )
    return ScientificPolicy(
        {"homogeneity": Interpretation(statement, _PHASE_INPUTS, ("relation",)), "total": total}
    )


PHASE_SUM = FamilySpec(
    name="dimension-phase-sum-homogeneity",
    domain=3,
    split="development",
    archetype="stated-phase-sum-homogeneity-check",
    intervention="force-added-to-impulse",
    primitives=frozenset({"unit-coherence", "signed-impulse-sum"}),
    lineages=(
        Lineage("dimension-phase-sum-a", 350_000, 0),
        Lineage("dimension-phase-sum-b", 360_000, 1),
    ),
    build=_phase_sum,
    policy=_phase_sum_policy,
    counterfactual="The stated sum adds the late mean force, not force times duration.",
)

FAMILIES = (SELECT, DIAGNOSE, PHASE_SUM)
