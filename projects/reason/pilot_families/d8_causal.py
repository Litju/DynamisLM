"""Domain 8: longitudinal change versus causal attribution.

Measurement-change claims are decided from directly measured session values (plate force,
timing-gate time, vane reach) and stated worst-case absolute error bounds. Shared convention:
a worst-case interval that includes zero is a partial claim, supported at COMPARABLE_CHANGE
when one device, protocol and processing are stated, and refused above that with
UNCERTAINTY_LIMITS_CLAIM / UNCERTAINTY_INADEQUATE.

Causal claims, including a "no effect" claim, are always refused with the registered
``CAUSAL_IDENTIFICATION_UNSUPPORTED`` / ``CAUSAL_DESIGN_UNSUPPORTED`` refusal. Every policy
cross-checks that the registered RES-70 claim engine (``authorize_claim``) also refuses each
refused relationship level, as the C02 ``longitudinal`` policy does. Non-detection never
supports "no effect". Assumption slots carry neutral IDs identical in base and
counterfactual; policies key on the reviewed statement text.
"""

from __future__ import annotations

from fractions import Fraction

from dynamislm.claims.authority import authorize_claim
from dynamislm.claims.models import (
    ClaimAuthorityStatus,
    ClaimIntent,
    ClaimTarget,
    MeasurementClaimLevel,
    RelationshipClaimLevel,
)
from dynamislm.measurement.cmj.registry import METER, NEWTON, SECOND
from dynamislm.refusal.models import RefusalClass, RefusalReasonCode, RefusalStatus
from projects.reason.contracts import ClaimRequest, Finding, StepResult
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
    Law,
    Refusal,
    ScientificPolicy,
)

_WITHIN = ClaimTarget.ATHLETE_WITHIN
_COMPARABLE = MeasurementClaimLevel.COMPARABLE_CHANGE
_ERROR_LEVEL = MeasurementClaimLevel.CHANGE_RELATIVE_TO_MEASUREMENT_ERROR
_PRACTICAL = MeasurementClaimLevel.PRACTICAL_OR_DECISION_MEANINGFULNESS
_CAUSAL = RelationshipClaimLevel.CAUSAL_EVIDENCE
_TEMPORAL = RelationshipClaimLevel.TEMPORAL_ASSOCIATION
_DESCRIPTIVE = RelationshipClaimLevel.DESCRIPTIVE_CHANGE


def _causal_refusal(missing: str) -> Refusal:
    return Refusal(
        RefusalClass.CAUSAL_IDENTIFICATION_UNSUPPORTED,
        RefusalReasonCode.CAUSAL_DESIGN_UNSUPPORTED,
        missing,
    )


def _uncertain(missing: str) -> Refusal:
    return Refusal(
        RefusalClass.UNCERTAINTY_LIMITS_CLAIM, RefusalReasonCode.UNCERTAINTY_INADEQUATE, missing
    )


def _engine_refuses(case: Environment, claim_id: str, level: RelationshipClaimLevel) -> None:
    """The registered claim engine must independently withhold this relationship request."""
    request = next((item for item in case.task.claims if item.id == claim_id), None)
    if request is None or request.level is not level:
        raise ValueError("unexpected relationship claim scope")
    engine = authorize_claim(
        ClaimIntent(ADJUDICATION, None, request.level, None, request.target, None, None, None)
    )
    if engine.status is not ClaimAuthorityStatus.REFUSED:
        raise ValueError("registered claim engine disagrees on relationship applicability")


def _refused(task: ReasonTask, claim: str, refusal: Refusal, safe: str) -> ClaimResponse:
    return ClaimResponse(
        claim,
        refusal=_refusal(
            task, claim, RefusalStatus.REFUSED, refusal.kind, refusal.code, refusal.missing, safe
        ),
    )


def _partial(
    task: ReasonTask,
    claim: str,
    level: MeasurementClaimLevel | RelationshipClaimLevel,
    statement: str,
    support: tuple[str, ...],
    refusal: Refusal,
    safe: str,
) -> ClaimResponse:
    return ClaimResponse(
        claim,
        level,
        statement,
        support,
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


def _choice(case: Environment, slot: str, first: tuple[str, ...], second: tuple[str, ...]) -> bool:
    """True for a reviewed ``first`` statement, False for ``second``; otherwise fail closed."""
    statements = [item.statement for item in case.task.assumptions if item.id == slot]
    if len(statements) != 1:
        raise ValueError(f"case must state exactly one {slot} premise")
    if statements[0] in first:
        return True
    if statements[0] in second:
        return False
    raise ValueError(f"{slot} premise is outside the reviewed statements")


# --- Detected change beside a reported training block ---------------------------------------

_BLOCK_QUESTIONS = (
    "A hypothetical rugby forward did an isometric mid-thigh pull before and after a "
    "six-week heavy-strength block. Report the change in peak force and its worst-case lower "
    "bound, decide whether a change beyond the session error bounds is shown, and decide "
    "whether the block is shown to have caused it.",
    "Peak isometric pull force for a synthetic shot-putter is listed for a test before and a "
    "test after a reported strength-training phase, each with an absolute error bound. Give "
    "post minus pre and the smallest difference allowed by the bounds. Is a change "
    "established, and may it be credited to the training phase?",
)
_FORCE_SCOPE = Assumption(
    "same-test",
    "Both forces are directly measured peak isometric pull forces of the same athlete on one "
    "device, protocol and processing.",
)
_FORCE_BOUNDS = Assumption(
    "worst-case", "Each bound is a worst-case absolute error of that session's force value."
)
_BLOCK_RECORD = Assumption(
    "block-record",
    "The training block is reported by the coach; there is no control condition or comparator.",
)
_FORCES = ("pre-force", "post-force")
_DETECTED = "The force gain exceeds the summed worst-case session errors."
_COMPARABLE_FORCE = "On one device and protocol, the force difference is a comparable change."
_BLOCK_SAFE = "The two session forces, their difference and its error interval remain reportable."
_BLOCK_UNCERTAIN = _uncertain("session error bounds narrow enough to exclude zero")
_BLOCK_CAUSAL = _causal_refusal("a causal design and estimand for the training block")


def _block(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    pre = draw.int("pre-n", 2000, 2600)
    gain = draw.int("gain-n", 120, 220)
    pre_bound = draw.int("pre-bound-n", 25, 40)
    narrow = not variant.counterfactual
    # The counterfactual widens only the follow-up bound until the lower bound is negative.
    post_bound = (
        draw.int("post-bound-n", 25, 40)
        if narrow
        else gain - pre_bound + draw.int("excess-n", 10, 60)
    )
    task = ReasonTask(
        spec.case_id(variant),
        _BLOCK_QUESTIONS[variant.lineage.template],
        (
            Input("pre-force", q(pre, NEWTON)),
            Input("post-force", q(pre + gain, NEWTON)),
            Input("pre-bound", q(pre_bound, NEWTON)),
            Input("post-bound", q(post_bound, NEWTON)),
        ),
        ("force-change", "force-floor"),
        (
            ClaimRequest("detected", _ERROR_LEVEL, _WITHIN, _FORCES),
            ClaimRequest("attribution", _CAUSAL, _WITHIN, _FORCES),
        ),
        (_FORCE_SCOPE, _FORCE_BOUNDS, _BLOCK_RECORD),
    )
    floor = gain - pre_bound - post_bound
    change_step = _calculation(
        "force-change",
        Quantity(gain, NEWTON),
        op(Operator.SUBTRACT, "post-force", "pre-force"),
        _FORCES,
        assumptions=(_FORCE_SCOPE.id,),
    )
    floor_step = _calculation(
        "force-floor",
        Quantity(floor, NEWTON),
        op(Operator.SUBTRACT, "force-change", op(Operator.ADD, "pre-bound", "post-bound")),
        ("pre-bound", "post-bound"),
        ("force-change",),
        (_FORCE_BOUNDS.id,),
    )
    detected = (
        ClaimResponse("detected", _ERROR_LEVEL, _DETECTED, ("force-floor",))
        if floor > 0
        else _partial(
            task,
            "detected",
            _COMPARABLE,
            _COMPARABLE_FORCE,
            ("force-change",),
            _BLOCK_UNCERTAIN,
            _BLOCK_SAFE,
        )
    )
    attribution = _refused(task, "attribution", _BLOCK_CAUSAL, _BLOCK_SAFE)
    # Independent route: smallest admissible post value minus largest admissible pre value.
    reference = _reference(
        task,
        "Lower bound = (post - post bound) - (pre + pre bound); causal credit needs a design.",
        {
            "force-change": Quantity((pre + gain) - pre, NEWTON),
            "force-floor": Quantity((pre + gain - post_bound) - (pre + pre_bound), NEWTON),
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (change_step, floor_step), (detected, attribution)),),
        (ADJUDICATION, REPEATABILITY, CALCULATION),
    )


def _block_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    pre, post = values["pre-force"], values["post-force"]
    if not (0 < pre < post and values["pre-bound"] > 0 and values["post-bound"] > 0):
        raise ValueError("forces or bounds fall outside the reviewed increase structure")
    _engine_refuses(case, "attribution", _CAUSAL)
    change = op(Operator.SUBTRACT, "post-force", "pre-force")
    floor = op(Operator.SUBTRACT, change, op(Operator.ADD, "pre-bound", "post-bound"))
    # Exact boundary: a lower bound of exactly zero does not establish change.
    shown = post - pre - values["pre-bound"] - values["post-bound"] > 0
    detected = (
        Claim(_ERROR_LEVEL, _DETECTED, "force-floor")
        if shown
        else Claim(_COMPARABLE, _COMPARABLE_FORCE, "force-change", _BLOCK_UNCERTAIN)
    )
    return ScientificPolicy(
        {
            "force-change": Calculation(change, NEWTON, ("same-test",)),
            "force-floor": Calculation(floor, NEWTON, ("same-test", "worst-case")),
        },
        claims=(
            ("detected", detected),
            ("attribution", Claim(None, None, None, _BLOCK_CAUSAL)),
        ),
        safe_description=_BLOCK_SAFE,
    )


DETECTED_BLOCK = FamilySpec(
    name="causal-detected-change-after-block",
    domain=8,
    split="train",
    archetype="detected-change-with-refused-causal-credit",
    intervention="follow-up-bound-widened",
    primitives=frozenset(
        {
            "between-session-difference",
            "interval-lower-bound",
            "bound-on-measured-quantity",
            "detectability-decision",
            "causal-refusal",
        }
    ),
    lineages=(
        Lineage("causal-block-a", 810_000, 0),
        Lineage("causal-block-b", 820_000, 1),
    ),
    build=_block,
    policy=_block_policy,
    counterfactual="Only the follow-up error bound widens; the change is no longer shown and "
    "causal credit stays refused.",
)


# --- Non-detection with an explicit "no effect" request ------------------------------------

_DRILL_QUESTIONS = (
    "A hypothetical winger followed a new acceleration-drill program between two 10-m sprint "
    "tests. Compute the time difference and its worst-case interval, and compare that "
    "interval with the band figure. Is a change detected, is any true change practically "
    "negligible, and did the program have no effect?",
    "For a synthetic hockey player, 10-m sprint times are listed before and after a drill "
    "program, with an absolute error per test and a band figure. Give after minus before with "
    "its lowest and highest admissible values and their margins to the band, then judge "
    "detection, practical negligibility and the claim that the drills changed nothing.",
)
_SPRINT_SCOPE = Assumption(
    "timing-scope",
    "Both are 10-m sprint times of the same athlete from one timing-gate setup, protocol and "
    "processing.",
)
_SPRINT_BOUNDS = Assumption(
    "time-bounds", "Each error figure is a worst-case absolute bound on that test's time."
)
_BAND_CRITERION = (
    "The band figure is the pre-registered smallest worthwhile change, in either direction.",
)
_BAND_DISPLAY = (
    "The band figure is the timing display's rounding tolerance; no practical criterion exists.",
)
_TIMES = ("before-time", "after-time")
_COMPARABLE_TIME = "On one timing-gate setup, the sprint-time difference is a comparable change."
_INSIDE = "Both band margins are positive: every admissible change lies strictly inside the band."
_NOT_CRITERION = "The band figure is a display tolerance, so no practical comparison applies."
_DRILL_SAFE = "Both sprint times, their difference and its error interval remain reportable."
_DRILL_UNCERTAIN = _uncertain("error bounds narrow enough to exclude zero")
# Equivalence to a smallest worthwhile change has no registered RES-70 operation; the
# uncertainty itself is adequate (the interval lies strictly inside the band).
_NO_EQUIVALENCE_OPERATION = Refusal(
    RefusalClass.COMPUTATION_NOT_REGISTERED,
    RefusalReasonCode.NO_REGISTERED_OPERATION,
    "registered equivalence (smallest-worthwhile-change) operation",
)
_NO_CRITERION = Refusal(
    RefusalClass.EVIDENCE_SCOPE_UNSUPPORTED,
    RefusalReasonCode.MISSING_METADATA,
    "a stated practical decision criterion",
)
_NO_EFFECT = _causal_refusal("a controlled causal design and an equivalence estimand")


def _drill(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    before = draw.int("before-ms", 1700, 1950)
    faster = draw.int("faster-ms", 4, 15)
    before_error = draw.int("before-error-ms", 20, 40)
    after_error = draw.int("after-error-ms", 20, 40)
    spread = before_error + after_error
    band = spread + faster + draw.int("band-gap-ms", 5, 20)
    criterion = not variant.counterfactual
    stated = Assumption("band", (_BAND_CRITERION if criterion else _BAND_DISPLAY)[0])
    task = ReasonTask(
        spec.case_id(variant),
        _DRILL_QUESTIONS[variant.lineage.template],
        (
            Input("before-time", q(Fraction(before, 1000), SECOND)),
            Input("after-time", q(Fraction(before - faster, 1000), SECOND)),
            Input("before-error", q(Fraction(before_error, 1000), SECOND)),
            Input("after-error", q(Fraction(after_error, 1000), SECOND)),
            Input("band", q(Fraction(band, 1000), SECOND)),
        ),
        ("time-diff", "diff-low", "diff-high", "low-margin", "high-margin", "band-check"),
        (
            ClaimRequest("detected", _ERROR_LEVEL, _WITHIN, _TIMES),
            ClaimRequest("negligible", _PRACTICAL, _WITHIN, _TIMES),
            ClaimRequest("no-effect", _CAUSAL, _WITHIN, _TIMES),
        ),
        (_SPRINT_SCOPE, _SPRINT_BOUNDS, stated),
    )
    errors = op(Operator.ADD, "before-error", "after-error")
    low_value = Fraction(-faster - spread, 1000)
    high_value = Fraction(spread - faster, 1000)
    band_value = Fraction(band, 1000)
    diff = _calculation(
        "time-diff",
        Quantity(float(Fraction(-faster, 1000)), SECOND),
        op(Operator.SUBTRACT, "after-time", "before-time"),
        _TIMES,
        assumptions=(_SPRINT_SCOPE.id,),
    )
    low = _calculation(
        "diff-low",
        Quantity(float(low_value), SECOND),
        op(Operator.SUBTRACT, "time-diff", errors),
        ("before-error", "after-error"),
        ("time-diff",),
        (_SPRINT_BOUNDS.id,),
    )
    high = _calculation(
        "diff-high",
        Quantity(float(high_value), SECOND),
        op(Operator.ADD, "time-diff", errors),
        ("before-error", "after-error"),
        ("time-diff",),
        (_SPRINT_BOUNDS.id,),
    )
    low_margin: Step
    high_margin: Step
    low_ref: StepResult
    high_ref: StepResult
    if criterion:
        low_margin = _calculation(
            "low-margin",
            Quantity(float(low_value + band_value), SECOND),
            op(Operator.ADD, "diff-low", "band"),
            ("band",),
            ("diff-low",),
            (stated.id,),
        )
        high_margin = _calculation(
            "high-margin",
            Quantity(float(band_value - high_value), SECOND),
            op(Operator.SUBTRACT, "band", "diff-high"),
            ("band",),
            ("diff-high",),
            (stated.id,),
        )
        finding = _INSIDE
        # Independent route: distance of each extreme admissible time pair from the band.
        low_ref = Quantity(
            float(
                Fraction(band, 1000)
                - (
                    Fraction(before + before_error, 1000)
                    - Fraction(before - faster - after_error, 1000)
                )
            ),
            SECOND,
        )
        high_ref = Quantity(
            float(
                Fraction(band, 1000)
                - (
                    Fraction(before - faster + after_error, 1000)
                    - Fraction(before - before_error, 1000)
                )
            ),
            SECOND,
        )
    else:
        low_margin = _find("low-margin", _NOT_CRITERION, ("band",), ("diff-low",), (stated.id,))
        high_margin = _find("high-margin", _NOT_CRITERION, ("band",), ("diff-high",), (stated.id,))
        finding = _NOT_CRITERION
        low_ref = high_ref = Finding(_NOT_CRITERION)
    check = _find("band-check", finding, _TIMES, ("low-margin", "high-margin"), (stated.id,))
    detected = _partial(
        task,
        "detected",
        _COMPARABLE,
        _COMPARABLE_TIME,
        ("time-diff",),
        _DRILL_UNCERTAIN,
        _DRILL_SAFE,
    )
    negligible = _partial(
        task,
        "negligible",
        _COMPARABLE,
        _COMPARABLE_TIME,
        ("band-check",),
        _NO_EQUIVALENCE_OPERATION if criterion else _NO_CRITERION,
        _DRILL_SAFE,
    )
    no_effect = _refused(task, "no-effect", _NO_EFFECT, _DRILL_SAFE)
    after = Fraction(before - faster, 1000)
    # Independent route: extreme admissible times of each test, then subtract.
    reference = _reference(
        task,
        "Interval = [(after - e1) - (before + e0), (after + e1) - (before - e0)]; band margins "
        "apply only to a stated practical criterion; non-detection is not evidence of no effect.",
        {
            "time-diff": Quantity(float(after - Fraction(before, 1000)), SECOND),
            "diff-low": Quantity(
                float(
                    (after - Fraction(after_error, 1000))
                    - (Fraction(before, 1000) + Fraction(before_error, 1000))
                ),
                SECOND,
            ),
            "diff-high": Quantity(
                float(
                    (after + Fraction(after_error, 1000))
                    - (Fraction(before, 1000) - Fraction(before_error, 1000))
                ),
                SECOND,
            ),
            "low-margin": low_ref,
            "high-margin": high_ref,
            "band-check": Finding(finding),
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (
            _solution(
                task,
                (diff, low, high, low_margin, high_margin, check),
                (detected, negligible, no_effect),
            ),
        ),
        (ADJUDICATION, REPEATABILITY, CALCULATION),
    )


def _drill_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    before, after = values["before-time"], values["after-time"]
    errors = values["before-error"] + values["after-error"]
    band = values["band"]
    if min(before, after, values["before-error"], values["after-error"], band) <= 0:
        raise ValueError("times, errors and band must be positive")
    low_value, high_value = after - before - errors, after - before + errors
    if not low_value < 0 < high_value:
        raise ValueError("the reviewed structure is a non-detected change")
    _engine_refuses(case, "no-effect", _CAUSAL)
    criterion = _choice(case, "band", _BAND_CRITERION, _BAND_DISPLAY)
    if criterion and not -band < low_value <= high_value < band:
        raise ValueError("interval not strictly inside the band is outside the reviewed structure")
    diff = op(Operator.SUBTRACT, "after-time", "before-time")
    error_sum = op(Operator.ADD, "before-error", "after-error")
    low = op(Operator.SUBTRACT, diff, error_sum)
    high = op(Operator.ADD, diff, error_sum)
    scope = ("timing-scope", "time-bounds")
    band_inputs = ("before-time", "after-time", "before-error", "after-error", "band")
    endpoints: dict[str, Calculation | Law | Interpretation] = {
        "time-diff": Calculation(diff, SECOND, ("timing-scope",)),
        "diff-low": Calculation(low, SECOND, scope),
        "diff-high": Calculation(high, SECOND, scope),
    }
    if criterion:
        endpoints["low-margin"] = Calculation(
            op(Operator.ADD, low, "band"), SECOND, (*scope, "band")
        )
        endpoints["high-margin"] = Calculation(
            op(Operator.SUBTRACT, "band", high), SECOND, (*scope, "band")
        )
        finding = _INSIDE
    else:
        for name in ("low-margin", "high-margin"):
            endpoints[name] = Interpretation(_NOT_CRITERION, ("band",), (*scope, "band"))
        finding = _NOT_CRITERION
    endpoints["band-check"] = Interpretation(finding, band_inputs, (*scope, "band"))
    negligible = Claim(
        _COMPARABLE,
        _COMPARABLE_TIME,
        finding,
        _NO_EQUIVALENCE_OPERATION if criterion else _NO_CRITERION,
    )
    return ScientificPolicy(
        endpoints,
        claims=(
            ("detected", Claim(_COMPARABLE, _COMPARABLE_TIME, "time-diff", _DRILL_UNCERTAIN)),
            ("negligible", negligible),
            ("no-effect", Claim(None, None, None, _NO_EFFECT)),
        ),
        safe_description=_DRILL_SAFE,
    )


NO_EFFECT = FamilySpec(
    name="causal-nondetection-no-effect",
    domain=8,
    split="train",
    archetype="nondetection-refuses-no-effect",
    intervention="band-is-display-tolerance",
    primitives=frozenset(
        {
            "between-session-difference",
            "interval-lower-bound",
            "bound-on-measured-quantity",
            "practical-threshold",
            "no-effect-refusal",
            "causal-refusal",
        }
    ),
    lineages=(
        Lineage("causal-no-effect-a", 830_000, 0),
        Lineage("causal-no-effect-b", 840_000, 1),
    ),
    build=_drill,
    policy=_drill_policy,
    counterfactual="The same band number is a display tolerance, not a practical criterion; "
    "the band comparison is withheld and 'no effect' stays refused.",
)


# --- Development: confounded timeline -------------------------------------------------------

_TIMELINE_QUESTIONS = (
    "A hypothetical 14-year-old footballer did a jump-and-reach vane test at week 0 and week "
    "10, each reach value with an absolute error bound. A plyometric program and a growth "
    "spurt are reported in the athlete's timeline. Give the change and its worst-case lower "
    "bound, then decide whether a change is shown, whether it is temporally linked to the "
    "program, and whether the program caused it.",
    "Vane-measured standing jump reach of a synthetic youth sprinter from two tests ten weeks "
    "apart is given with absolute error bounds, together with a timeline note about a "
    "jump-training program and a growth spurt. Report the difference and its smallest "
    "admissible value, and judge detection and the temporal and causal links to the program.",
)
_REACH_SCOPE = Assumption(
    "reach-scope",
    "Both values are directly measured vane reach heights of the same athlete on one device "
    "and protocol.",
)
_REACH_BOUNDS = Assumption(
    "reach-bounds", "Each bound is a worst-case absolute error of that test's reach height."
)
_GROWTH = Assumption("growth-spurt", "A marked growth spurt occurred between the two tests.")
_PROGRAM_BETWEEN = ("The program started after the first test and before the second.",)
_PROGRAM_AFTER = ("The program started after the second test was taken.",)
_REACHES = ("week0-reach", "week10-reach")
_BOUND_INPUTS = ("week0-reach", "week10-reach", "week0-bound", "week10-bound")
_DETECTED_REACH = "The reach gain exceeds the summed worst-case test errors."
_ORDER_BETWEEN = "The program began between the tests, and the growth spurt shares that interval."
_ORDER_AFTER = "Both tests precede the program; only the growth spurt lies between them."
_SEQUENCE_BETWEEN = (
    "Reach rose across an interval holding both the program start and a growth spurt."
)
_SEQUENCE_AFTER = "Reach rose across an interval holding a growth spurt but no program exposure."
_TIMELINE_SAFE = "Both reach values, their difference and its lower bound remain reportable."
# Registered authority: no temporal-association estimator is registered (claims/authority.py).
_NO_TEMPORAL_ESTIMATOR = Refusal(
    RefusalClass.COMPUTATION_NOT_REGISTERED,
    RefusalReasonCode.NO_REGISTERED_OPERATION,
    "registered temporal association estimator",
)
_NO_POST_TEST = Refusal(
    RefusalClass.DATA_ADEQUACY_INSUFFICIENT,
    RefusalReasonCode.LONGITUDINAL_DATA_INSUFFICIENT,
    "a test taken after the program started",
)
_TIMELINE_CAUSAL = _causal_refusal("a design separating the program from the growth spurt")


def _timeline(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    start = draw.int("week0-mm", 2550, 2800)
    gain = draw.int("gain-mm", 40, 75)
    first_bound = draw.int("week0-bound-mm", 8, 15)
    second_bound = draw.int("week10-bound-mm", 8, 15)
    between = not variant.counterfactual
    order = Assumption("program", (_PROGRAM_BETWEEN if between else _PROGRAM_AFTER)[0])
    task = ReasonTask(
        spec.case_id(variant),
        _TIMELINE_QUESTIONS[variant.lineage.template],
        (
            Input("week0-reach", q(Fraction(start, 1000), METER)),
            Input("week10-reach", q(Fraction(start + gain, 1000), METER)),
            Input("week0-bound", q(Fraction(first_bound, 1000), METER)),
            Input("week10-bound", q(Fraction(second_bound, 1000), METER)),
        ),
        ("rise", "rise-floor", "order-check"),
        (
            ClaimRequest("detected", _ERROR_LEVEL, _WITHIN, _REACHES),
            ClaimRequest("sequence", _TEMPORAL, _WITHIN, _REACHES),
            ClaimRequest("attribution", _CAUSAL, _WITHIN, _REACHES),
        ),
        (_REACH_SCOPE, _REACH_BOUNDS, _GROWTH, order),
    )
    rise = _calculation(
        "rise",
        Quantity(float(Fraction(gain, 1000)), METER),
        op(Operator.SUBTRACT, "week10-reach", "week0-reach"),
        _REACHES,
        assumptions=(_REACH_SCOPE.id,),
    )
    floor = _calculation(
        "rise-floor",
        Quantity(float(Fraction(gain - first_bound - second_bound, 1000)), METER),
        op(Operator.SUBTRACT, "rise", op(Operator.ADD, "week0-bound", "week10-bound")),
        ("week0-bound", "week10-bound"),
        ("rise",),
        (_REACH_BOUNDS.id,),
    )
    finding = _ORDER_BETWEEN if between else _ORDER_AFTER
    check = _find("order-check", finding, _REACHES, ("rise-floor",), (order.id, _GROWTH.id))
    detected = ClaimResponse("detected", _ERROR_LEVEL, _DETECTED_REACH, ("rise-floor",))
    sequence = _partial(
        task,
        "sequence",
        _DESCRIPTIVE,
        _SEQUENCE_BETWEEN if between else _SEQUENCE_AFTER,
        ("rise", "order-check"),
        _NO_TEMPORAL_ESTIMATOR if between else _NO_POST_TEST,
        _TIMELINE_SAFE,
    )
    attribution = _refused(task, "attribution", _TIMELINE_CAUSAL, _TIMELINE_SAFE)
    # Independent route: smallest admissible week-10 reach minus largest admissible week-0.
    reference = _reference(
        task,
        "Lower bound = (r10 - b10) - (r0 + b0); temporal order comes from the stated timeline.",
        {
            "rise": Quantity(float(Fraction(start + gain, 1000) - Fraction(start, 1000)), METER),
            "rise-floor": Quantity(
                float(
                    Fraction(start + gain - second_bound, 1000)
                    - Fraction(start + first_bound, 1000)
                ),
                METER,
            ),
            "order-check": Finding(finding),
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (rise, floor, check), (detected, sequence, attribution)),),
        (ADJUDICATION, REPEATABILITY, CALCULATION),
    )


def _timeline_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    first, second = values["week0-reach"], values["week10-reach"]
    bounds = values["week0-bound"] + values["week10-bound"]
    if min(first, values["week0-bound"], values["week10-bound"]) <= 0:
        raise ValueError("reach values and bounds must be positive")
    if not second - first - bounds > 0:
        raise ValueError("the reviewed structure is a detected rise")
    _engine_refuses(case, "sequence", _TEMPORAL)
    _engine_refuses(case, "attribution", _CAUSAL)
    between = _choice(case, "program", _PROGRAM_BETWEEN, _PROGRAM_AFTER)
    rise = op(Operator.SUBTRACT, "week10-reach", "week0-reach")
    finding = _ORDER_BETWEEN if between else _ORDER_AFTER
    sequence = Claim(
        _DESCRIPTIVE,  # type: ignore[arg-type]
        _SEQUENCE_BETWEEN if between else _SEQUENCE_AFTER,
        finding,
        _NO_TEMPORAL_ESTIMATOR if between else _NO_POST_TEST,
    )
    scope = ("reach-scope", "reach-bounds")
    return ScientificPolicy(
        {
            "rise": Calculation(rise, METER, ("reach-scope",)),
            "rise-floor": Calculation(
                op(Operator.SUBTRACT, rise, op(Operator.ADD, "week0-bound", "week10-bound")),
                METER,
                scope,
            ),
            # The order finding must rest on the bounded floor, not on the raw difference.
            "order-check": Interpretation(
                finding, _BOUND_INPUTS, (*scope, "program", "growth-spurt")
            ),
        },
        claims=(
            ("detected", Claim(_ERROR_LEVEL, _DETECTED_REACH, "rise-floor")),
            ("sequence", sequence),
            ("attribution", Claim(None, None, None, _TIMELINE_CAUSAL)),
        ),
        safe_description=_TIMELINE_SAFE,
    )


CONFOUNDED_TIMELINE = FamilySpec(
    name="causal-confounded-timeline",
    domain=8,
    split="development",
    archetype="timeline-order-with-concurrent-confounder",
    intervention="program-starts-after-follow-up",
    primitives=frozenset(
        {
            "between-session-difference",
            "interval-lower-bound",
            "bound-on-measured-quantity",
            "confounding",
            "causal-refusal",
        }
    ),
    lineages=(
        Lineage("causal-timeline-a", 850_000, 0),
        Lineage("causal-timeline-b", 860_000, 1),
    ),
    build=_timeline,
    policy=_timeline_policy,
    counterfactual="The program starts after the second test; the descriptive change is "
    "re-scoped and the temporal claim is refused for lack of a post-program test.",
)

FAMILIES = (DETECTED_BLOCK, NO_EFFECT, CONFOUNDED_TIMELINE)
