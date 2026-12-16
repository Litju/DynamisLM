"""Domain 5: absolute error propagation and detectability of directly measured change.

Every bound in this module is applied to a directly measured reading (a force-plate or
dynamometer force, a tape-measured distance, a scale mass or a timing-gate time), never to a
mechanics-derived quantity. Worst-case absolute bounds add: the true change lies in
``[change - (e0 + e1), change + (e0 + e1)]``. Detection requires the whole interval to lie
strictly on one side of zero; a bound exactly at zero does not establish change.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from dynamislm.claims.models import ClaimTarget, MeasurementClaimLevel
from dynamislm.measurement.cmj.registry import KILOGRAM, METER, NEWTON, SECOND
from dynamislm.measurement.identity import UnitReference
from dynamislm.refusal.models import RefusalClass, RefusalReasonCode, RefusalStatus
from projects.reason.contracts import ClaimRequest, Expression, Finding, Step, StepResult
from projects.reason.environments import ADJUDICATION, REPEATABILITY, _refusal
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

_DETECTED = MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR
# Same instrument and protocol are stated, so an unresolved change is partially supported
# at COMPARABLE_CHANGE (shared pilot convention) and refused above it.
_COMPARABLE = MeasurementClaimLevel.COMPARABLE_CHANGE
_PRACTICAL = MeasurementClaimLevel.PRACTICAL_OR_DECISION_MEANINGFULNESS
_SAFE = "Both readings, their signed difference and the stated error bounds remain reportable."


@dataclass(frozen=True, slots=True)
class _Names:
    """Lineage-owned input identifiers for one session pair and its two error values."""

    first: str
    second: str
    first_error: str
    second_error: str
    unit: UnitReference

    @property
    def pair(self) -> tuple[str, str]:
        return (self.first, self.second)

    @property
    def errors(self) -> tuple[str, str]:
        return (self.first_error, self.second_error)


def _names_for(case: Environment, options: tuple[_Names, ...]) -> _Names:
    visible = {item.id for item in case.task.inputs}
    found = [
        names
        for names in options
        if {names.first, names.second, names.first_error, names.second_error} <= visible
    ]
    if len(found) != 1:
        raise ValueError("inputs do not match one reviewed session-pair naming")
    return found[0]


def _difference(names: _Names) -> Expression:
    return op(Operator.SUBTRACT, names.second, names.first)


def _widening(names: _Names) -> Expression:
    return op(Operator.ADD, names.first_error, names.second_error)


def _change_step(names: _Names, value: Fraction, assumption: str) -> Step:
    return _calculation(
        "change",
        Quantity(float(value), names.unit),
        _difference(names),
        names.pair,
        assumptions=(assumption,),
    )


def _checked(values: dict[str, Fraction], names: _Names) -> tuple[Fraction, Fraction]:
    """Return (second - first, e0 + e1) after checking the reviewed positivity scope."""
    errors = (values[names.first_error], values[names.second_error])
    if min(errors) <= 0 or min(values[names.first], values[names.second]) <= 0:
        raise ValueError("readings and error values must be positive")
    return values[names.second] - values[names.first], errors[0] + errors[1]


# --- Family 1: worst-case lower bound on an increase; residual widened to an exact zero ----

_DIRECT = Assumption(
    "direct",
    "Both values are direct readings of one hypothetical athlete, taken with the same "
    "instrument and protocol in two sessions.",
)
_WORST = Assumption(
    "worst-case",
    "Each stated error is an absolute worst-case bound on that session's reading.",
)
_INCREASE_NAMES = (
    _Names("first-peak", "second-peak", "first-peak-bound", "second-peak-bound", NEWTON),
    _Names("week-0-distance", "week-8-distance", "week-0-error", "week-8-error", METER),
)
_INCREASE_QUESTIONS = (
    "A hypothetical athlete performs an isometric pull on a force plate in two sessions. The "
    "peak force is read directly in each session, with an absolute bound on its error. Give "
    "the second-minus-first change, its worst-case lower bound, and decide whether an "
    "increase beyond measurement error is established.",
    "Standing broad-jump distance for one synthetic athlete is tape-measured before and after "
    "an eight-week block. Each distance has a stated worst-case error. Report the "
    "between-session difference and the smallest change consistent with both errors. Is the "
    "gain larger than the measurement error?",
)
_INCREASE_DETECTED = (
    "The lower bound is above zero: the increase exceeds the combined measurement error."
)
_INCREASE_PARTIAL = (
    "The same-instrument increase is a comparable change, not resolved beyond measurement error."
)
_INCREASE_MISSING = "a worst-case lower bound strictly above zero"


def _increase(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    names = _INCREASE_NAMES[variant.lineage.template]
    if names.unit == NEWTON:
        scale = 1
        first = draw.int("first", 1800, 2600)
        gain = draw.int("gain", 60, 140)
        e0, e1 = draw.int("first-error", 8, 20), draw.int("second-error", 8, 20)
    else:
        scale = 100  # centimetres
        first = draw.int("first", 210, 260)
        gain = draw.int("gain", 8, 20)
        e0, e1 = draw.int("first-error", 1, 3), draw.int("second-error", 1, 3)
    if variant.counterfactual:
        # Widen only the second bound, deterministically, to the exact-zero boundary.
        e1 = gain - e0
    values = {
        names.first: Fraction(first, scale),
        names.second: Fraction(first + gain, scale),
        names.first_error: Fraction(e0, scale),
        names.second_error: Fraction(e1, scale),
    }
    task = ReasonTask(
        spec.case_id(variant),
        _INCREASE_QUESTIONS[variant.lineage.template],
        tuple(Input(key, q(value, names.unit)) for key, value in values.items()),
        ("change", "lower"),
        (ClaimRequest("detect", _DETECTED, ClaimTarget.ATHLETE_WITHIN, names.pair),),
        (_DIRECT, _WORST),
    )
    change = Fraction(gain, scale)
    lower = change - Fraction(e0 + e1, scale)
    lower_step = _calculation(
        "lower",
        Quantity(float(lower), names.unit),
        op(Operator.SUBTRACT, "change", _widening(names)),
        names.errors,
        ("change",),
        ("worst-case",),
    )
    if lower > 0:
        claim = ClaimResponse("detect", _DETECTED, _INCREASE_DETECTED, ("lower",))
    else:
        claim = ClaimResponse(
            "detect",
            _COMPARABLE,
            _INCREASE_PARTIAL,
            ("change",),
            _refusal(
                task,
                "detect",
                RefusalStatus.PARTIALLY_REFUSED,
                RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
                RefusalReasonCode.UNCERTAINTY_INADEQUATE,
                _INCREASE_MISSING,
                _SAFE,
            ),
        )
    # Independent route: smallest possible second reading minus largest possible first.
    second_low = values[names.second] - values[names.second_error]
    first_high = values[names.first] + values[names.first_error]
    reference = _reference(
        task,
        "Interval endpoints: (second - its bound) - (first + its bound); zero is not above zero.",
        {
            "change": Quantity(float(values[names.second] - values[names.first]), names.unit),
            "lower": Quantity(float(second_low - first_high), names.unit),
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (_change_step(names, change, "direct"), lower_step), (claim,)),),
        (REPEATABILITY, CALCULATION),
    )


def _increase_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    names = _names_for(case, _INCREASE_NAMES)
    if {item.id for item in case.task.assumptions} != {"direct", "worst-case"}:
        raise ValueError("case lacks the reviewed direct-reading and worst-case premises")
    change, widening = _checked(values, names)
    if change <= 0:
        raise ValueError("reviewed structure is an increase between sessions")
    # Exact boundary: a lower bound of exactly zero does not establish an increase.
    claim = (
        Claim(_DETECTED, _INCREASE_DETECTED, "lower")
        if change - widening > 0
        else Claim(
            _COMPARABLE,
            _INCREASE_PARTIAL,
            "change",
            Refusal(
                RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
                RefusalReasonCode.UNCERTAINTY_INADEQUATE,
                _INCREASE_MISSING,
            ),
        )
    )
    return ScientificPolicy(
        {
            "change": Calculation(_difference(names), names.unit, ("direct",)),
            "lower": Calculation(
                op(Operator.SUBTRACT, _difference(names), _widening(names)),
                names.unit,
                ("direct", "worst-case"),
            ),
        },
        claims=(("detect", claim),),
        safe_description=_SAFE,
    )


INCREASE = FamilySpec(
    name="detect-increase-residual-bound",
    domain=5,
    split="train",
    archetype="worst-case-lower-bound-on-measured-increase",
    intervention="second-bound-widened-to-zero-lower-bound",
    primitives=frozenset(
        {
            "between-session-difference",
            "bound-on-measured-quantity",
            "interval-lower-bound",
            "detectability-decision",
        }
    ),
    lineages=(
        Lineage("d5-increase-force-a", 510_000, 0),
        Lineage("d5-increase-distance-b", 520_000, 1),
    ),
    build=_increase,
    policy=_increase_policy,
    counterfactual=(
        "Widen only the second session's bound until the worst-case lower bound is exactly "
        "zero; zero does not establish an increase."
    ),
)

# --- Family 2: decrease direction; the stated errors are typical errors, not bounds -------

_SAME = Assumption(
    "same-instrument",
    "The two values are direct readings from one instrument under one protocol.",
)
_BOUNDS = Assumption(
    "error-model",
    "The two stated errors are absolute worst-case bounds on the individual readings.",
)
_TYPICAL = Assumption(
    "error-model",
    "The two stated errors are typical errors (one standard deviation of repeated readings), "
    "not worst-case bounds; no coverage level or distribution is stated.",
)
_DECREASE_NAMES = (
    _Names("scale-mass-1", "scale-mass-2", "scale-error-1", "scale-error-2", KILOGRAM),
    _Names("gate-time-pre", "gate-time-post", "gate-error-pre", "gate-error-post", SECOND),
)
_DECREASE_QUESTIONS = (
    "A calibrated scale gives a hypothetical athlete's body mass at two weigh-ins, each with a "
    "stated error. Compute second minus first and the largest change compatible with the "
    "errors. Does the evidence establish a loss of mass beyond measurement error?",
    "Timing gates record a synthetic athlete's 20 m sprint time before and after a block, "
    "each reading with a stated error. Give post minus pre, then the worst-case upper bound "
    "on that change if one follows. Is a faster time established beyond the error?",
)
_DECREASE_DETECTED = (
    "The upper bound is below zero: the decrease exceeds the combined measurement error."
)
_DECREASE_PARTIAL = (
    "The same-instrument decrease is a comparable change, not resolved beyond measurement error."
)
_NO_WORST_CASE = (
    "Typical errors are not worst-case bounds; no worst-case upper bound on the change follows."
)
_DECREASE_MISSING = "worst-case absolute error bounds for both readings"


def _decrease(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    names = _DECREASE_NAMES[variant.lineage.template]
    if names.unit == KILOGRAM:
        scale = 10
        first = draw.int("first", 700, 950)
        loss = draw.int("loss", 15, 40)
        e0, e1 = draw.int("first-error", 2, 5), draw.int("second-error", 2, 5)
    else:
        scale = 100
        first = draw.int("first", 320, 360)
        loss = draw.int("loss", 8, 20)
        e0, e1 = draw.int("first-error", 1, 3), draw.int("second-error", 1, 3)
    values = {
        names.first: Fraction(first, scale),
        names.second: Fraction(first - loss, scale),
        names.first_error: Fraction(e0, scale),
        names.second_error: Fraction(e1, scale),
    }
    task = ReasonTask(
        spec.case_id(variant),
        _DECREASE_QUESTIONS[variant.lineage.template],
        tuple(Input(key, q(value, names.unit)) for key, value in values.items()),
        ("change", "upper"),
        (ClaimRequest("decrease", _DETECTED, ClaimTarget.ATHLETE_WITHIN, names.pair),),
        (_SAME, _TYPICAL if variant.counterfactual else _BOUNDS),
    )
    change = -Fraction(loss, scale)
    upper_reference: StepResult
    if variant.counterfactual:
        upper_step = _find("upper", _NO_WORST_CASE, names.errors, (), ("error-model",))
        upper_reference = Finding(_NO_WORST_CASE)
        claim = ClaimResponse(
            "decrease",
            _COMPARABLE,
            _DECREASE_PARTIAL,
            ("change",),
            _refusal(
                task,
                "decrease",
                RefusalStatus.PARTIALLY_REFUSED,
                RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
                RefusalReasonCode.UNCERTAINTY_INADEQUATE,
                _DECREASE_MISSING,
                _SAFE,
            ),
        )
    else:
        upper_step = _calculation(
            "upper",
            Quantity(float(change + Fraction(e0 + e1, scale)), names.unit),
            op(Operator.ADD, "change", _widening(names)),
            names.errors,
            ("change",),
            ("error-model",),
        )
        # Independent route: largest possible second reading minus smallest possible first.
        upper_reference = Quantity(
            float(
                (values[names.second] + values[names.second_error])
                - (values[names.first] - values[names.first_error])
            ),
            names.unit,
        )
        claim = ClaimResponse("decrease", _DETECTED, _DECREASE_DETECTED, ("upper",))
    reference = _reference(
        task,
        "Worst-case endpoint (second + bound) - (first - bound); none exists for typical errors.",
        {
            "change": Quantity(float(values[names.second] - values[names.first]), names.unit),
            "upper": upper_reference,
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (_change_step(names, change, "same-instrument"), upper_step), (claim,)),),
        (REPEATABILITY, ADJUDICATION, CALCULATION),
    )


def _decrease_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    names = _names_for(case, _DECREASE_NAMES)
    stated = {item.id: item.statement for item in case.task.assumptions}
    if set(stated) != {"same-instrument", "error-model"}:
        raise ValueError("case lacks the reviewed instrument and error-model premises")
    change, widening = _checked(values, names)
    if change >= 0:
        raise ValueError("reviewed structure is a decrease between sessions")
    partial = Claim(
        _COMPARABLE,
        _DECREASE_PARTIAL,
        "change",
        Refusal(
            RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
            RefusalReasonCode.UNCERTAINTY_INADEQUATE,
            _DECREASE_MISSING,
        ),
    )
    upper: Calculation | Interpretation
    if stated["error-model"] == _BOUNDS.statement:
        upper = Calculation(
            op(Operator.ADD, _difference(names), _widening(names)),
            names.unit,
            ("same-instrument", "error-model"),
        )
        # Exact boundary: an upper bound of exactly zero does not establish a decrease.
        claim = Claim(_DETECTED, _DECREASE_DETECTED, "upper") if change + widening < 0 else partial
    elif stated["error-model"] == _TYPICAL.statement:
        upper = Interpretation(_NO_WORST_CASE, names.errors, ("error-model",))
        claim = partial
    else:
        raise ValueError("unreviewed error model")
    return ScientificPolicy(
        {
            "change": Calculation(_difference(names), names.unit, ("same-instrument",)),
            "upper": upper,
        },
        claims=(("decrease", claim),),
        safe_description=_SAFE,
    )


DECREASE = FamilySpec(
    name="detect-decrease-error-model",
    domain=5,
    split="train",
    archetype="worst-case-upper-bound-on-measured-decrease",
    intervention="errors-are-typical-not-worst-case",
    primitives=frozenset(
        {"between-session-difference", "bound-on-measured-quantity", "detectability-decision"}
    ),
    lineages=(
        Lineage("d5-decrease-mass-a", 530_000, 0),
        Lineage("d5-decrease-sprint-b", 540_000, 1),
    ),
    build=_decrease,
    policy=_decrease_policy,
    counterfactual=(
        "With identical readings and error values, state that the errors are typical errors "
        "rather than worst-case bounds; no worst-case interval and no detection follow."
    ),
)

# --- Development: detected change that does not reach a practical threshold ---------------

_PROTOCOL = Assumption(
    "protocol",
    "Both values are direct readings taken with one instrument under one testing protocol.",
)
_ABSOLUTE = Assumption(
    "absolute-bounds",
    "Each stated error bounds the absolute error of that session's reading in the worst case.",
)
_CRITERION = Assumption(
    "criterion",
    "Practical importance requires the worst-case lower bound on the change to reach the "
    "smallest worthwhile change.",
)
_APPLIES = Assumption(
    "threshold-scope",
    "The smallest worthwhile change was predeclared for this athlete on this exact test.",
)
_ELSEWHERE = Assumption(
    "threshold-scope",
    "The smallest worthwhile change was predeclared for a different test, not this one; no "
    "criterion is stated for this test.",
)
_THRESHOLD_NAMES = (
    (_Names("grip-before", "grip-after", "grip-before-error", "grip-after-error", NEWTON), "swc"),
    (
        _Names("throw-before", "throw-after", "throw-before-error", "throw-after-error", METER),
        "worthwhile-change",
    ),
)
_THRESHOLD_QUESTIONS = (
    "A hand dynamometer reads a hypothetical athlete's grip force before and after a block, "
    "with an absolute error for each reading and a smallest worthwhile change. Find the "
    "change, its worst-case lower bound and how far that bound falls short of the smallest "
    "worthwhile change. Decide detectability and practical importance.",
    "Seated medicine-ball throw distance for one synthetic athlete is tape-measured in two "
    "sessions, each with a worst-case error; a smallest worthwhile change is also given. "
    "Report the difference, the lowest change consistent with the errors and the remaining "
    "gap to the worthwhile change. Is the change detected, and is it practically important?",
)
_THRESHOLD_DETECTED = "The worst-case lower bound is above zero: the change is detected."
_GAP_UNAVAILABLE = (
    "No practical criterion applies to this test, so no gap to a threshold is defined."
)
_SHORT_MISSING = "a worst-case lower bound at or above the smallest worthwhile change"
_SCOPE_MISSING = "a smallest worthwhile change established for this test"


def _threshold(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    names, swc = _THRESHOLD_NAMES[variant.lineage.template]
    if names.unit == NEWTON:
        scale = 1
        first = draw.int("first", 380, 520)
        gain = draw.int("gain", 40, 70)
        e0, e1 = draw.int("first-error", 5, 10), draw.int("second-error", 5, 10)
        short = draw.int("threshold-above-change", 1, 10)
    else:
        scale = 100
        first = draw.int("first", 450, 600)
        gain = draw.int("gain", 25, 45)
        e0, e1 = draw.int("first-error", 4, 8), draw.int("second-error", 4, 8)
        short = draw.int("threshold-above-change", 1, 8)
    # The threshold lies above the observed change but inside its worst-case interval.
    values = {
        names.first: Fraction(first, scale),
        names.second: Fraction(first + gain, scale),
        names.first_error: Fraction(e0, scale),
        names.second_error: Fraction(e1, scale),
        swc: Fraction(gain + short, scale),
    }
    task = ReasonTask(
        spec.case_id(variant),
        _THRESHOLD_QUESTIONS[variant.lineage.template],
        tuple(Input(key, q(value, names.unit)) for key, value in values.items()),
        ("change", "lower", "gap"),
        (
            ClaimRequest("detect", _DETECTED, ClaimTarget.ATHLETE_WITHIN, names.pair),
            ClaimRequest("practical", _PRACTICAL, ClaimTarget.ATHLETE_WITHIN, names.pair),
        ),
        (_PROTOCOL, _ABSOLUTE, _CRITERION, _ELSEWHERE if variant.counterfactual else _APPLIES),
    )
    change = Fraction(gain, scale)
    lower = change - Fraction(e0 + e1, scale)
    lower_step = _calculation(
        "lower",
        Quantity(float(lower), names.unit),
        op(Operator.SUBTRACT, "change", _widening(names)),
        names.errors,
        ("change",),
        ("absolute-bounds",),
    )
    gap_reference: StepResult
    if variant.counterfactual:
        gap_step = _find("gap", _GAP_UNAVAILABLE, (swc,), (), ("threshold-scope",))
        gap_reference = Finding(_GAP_UNAVAILABLE)
        kind, code, missing = (
            RefusalClass.EVIDENCE_SCOPE_UNSUPPORTED,
            RefusalReasonCode.MISSING_METADATA,
            _SCOPE_MISSING,
        )
    else:
        gap_step = _calculation(
            "gap",
            Quantity(float(values[swc] - lower), names.unit),
            op(Operator.SUBTRACT, swc, "lower"),
            (swc,),
            ("lower",),
            ("criterion", "threshold-scope"),
        )
        # Independent route in integer units: threshold minus the lowest interval endpoint.
        gap_reference = Quantity(
            float(Fraction((gain + short) - ((first + gain - e1) - (first + e0)), scale)),
            names.unit,
        )
        kind, code, missing = (
            RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
            RefusalReasonCode.UNCERTAINTY_INADEQUATE,
            _SHORT_MISSING,
        )
    detect = ClaimResponse("detect", _DETECTED, _THRESHOLD_DETECTED, ("lower",))
    practical = ClaimResponse(
        "practical",
        _DETECTED,
        _THRESHOLD_DETECTED,
        ("lower",),
        _refusal(task, "practical", RefusalStatus.PARTIALLY_REFUSED, kind, code, missing, _SAFE),
    )
    reference = _reference(
        task,
        "Integer-unit interval: lowest change (second - bound) - (first + bound); gap to SWC.",
        {
            "change": Quantity(float(Fraction((first + gain) - first, scale)), names.unit),
            "lower": Quantity(
                float(Fraction((first + gain - e1) - (first + e0), scale)), names.unit
            ),
            "gap": gap_reference,
        },
    )
    steps = (_change_step(names, change, "protocol"), lower_step, gap_step)
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, steps, (detect, practical)),),
        (REPEATABILITY, ADJUDICATION, CALCULATION),
    )


def _threshold_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    visible = {item.id for item in case.task.inputs}
    matched = [(names, swc) for names, swc in _THRESHOLD_NAMES if swc in visible]
    if len(matched) != 1:
        raise ValueError("inputs do not match one reviewed threshold naming")
    names, swc = matched[0]
    _names_for(case, (names,))
    stated = {item.id: item.statement for item in case.task.assumptions}
    if set(stated) != {"protocol", "absolute-bounds", "criterion", "threshold-scope"}:
        raise ValueError("case lacks the reviewed premises")
    change, widening = _checked(values, names)
    lower = change - widening
    if change <= 0 or lower <= 0:
        raise ValueError("reviewed structure is a detected increase")
    if values[swc] <= lower:
        raise ValueError("practical support is outside this reviewed structure")
    lower_expression = op(Operator.SUBTRACT, _difference(names), _widening(names))
    gap: Calculation | Interpretation
    if stated["threshold-scope"] == _APPLIES.statement:
        gap = Calculation(
            op(Operator.SUBTRACT, swc, lower_expression),
            names.unit,
            ("protocol", "absolute-bounds", "criterion", "threshold-scope"),
        )
        refusal = Refusal(
            RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
            RefusalReasonCode.UNCERTAINTY_INADEQUATE,
            _SHORT_MISSING,
        )
    elif stated["threshold-scope"] == _ELSEWHERE.statement:
        gap = Interpretation(_GAP_UNAVAILABLE, (swc,), ("threshold-scope",))
        refusal = Refusal(
            RefusalClass.EVIDENCE_SCOPE_UNSUPPORTED,
            RefusalReasonCode.MISSING_METADATA,
            _SCOPE_MISSING,
        )
    else:
        raise ValueError("unreviewed threshold scope")
    return ScientificPolicy(
        {
            "change": Calculation(_difference(names), names.unit, ("protocol",)),
            "lower": Calculation(lower_expression, names.unit, ("protocol", "absolute-bounds")),
            "gap": gap,
        },
        claims=(
            ("detect", Claim(_DETECTED, _THRESHOLD_DETECTED, "lower")),
            ("practical", Claim(_DETECTED, _THRESHOLD_DETECTED, "lower", refusal)),
        ),
        safe_description=_SAFE,
    )


THRESHOLD = FamilySpec(
    name="detected-change-practical-threshold",
    domain=5,
    split="development",
    archetype="detected-measured-change-against-worthwhile-threshold",
    intervention="threshold-set-for-another-test",
    primitives=frozenset(
        {
            "between-session-difference",
            "bound-on-measured-quantity",
            "interval-lower-bound",
            "detectability-decision",
            "practical-threshold",
        }
    ),
    lineages=(
        Lineage("d5-threshold-grip-a", 550_000, 0),
        Lineage("d5-threshold-throw-b", 560_000, 1),
    ),
    build=_threshold,
    policy=_threshold_policy,
    counterfactual=(
        "With identical readings, bounds and threshold, state that the threshold was set for "
        "a different test; practical importance is refused for missing scope, not uncertainty."
    ),
)

FAMILIES = (INCREASE, DECREASE, THRESHOLD)
