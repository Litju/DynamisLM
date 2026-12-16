"""Domain 7: method comparability and scientific refusal.

Every task decides comparability only, never identifiability. The comparability state is a
stated case fact (estimator identity, protocol identity or applicable bridge evidence). Each
fact sits in one neutrally named assumption slot that is identical in base and
counterfactual; policies key on the reviewed statement text, never on the slot name.

The refusal class and reason code of a blocked comparison are derived mechanically from the
registered CMJ comparability mapping (``_REFUSAL_REASON_MAP`` in
``dynamislm.measurement.cmj.session``) and the ``COMPARABILITY_UNESTABLISHED`` class that the
registered comparability refusals use. No new comparability rule is introduced. Quantified
bounds are applied only to directly measured quantities (plate force).
"""

from __future__ import annotations

from fractions import Fraction

from dynamislm.claims.models import ClaimTarget, MeasurementClaimLevel
from dynamislm.comparability.models import ComparabilityReasonCode
from dynamislm.measurement.cmj.registry import METERS_PER_SECOND, NEWTON, NEWTON_SECOND
from dynamislm.measurement.cmj.session import _REFUSAL_REASON_MAP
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
_NUMERICAL = MeasurementClaimLevel.NUMERICAL_CHANGE


def _registered_code(reason: ComparabilityReasonCode) -> RefusalReasonCode:
    """Registered CMJ comparability reason to refusal reason; fail closed when unmapped."""
    code = _REFUSAL_REASON_MAP.get(reason)
    if code is None:
        raise ValueError(f"no registered refusal mapping for {reason}")
    return code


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


# --- Estimator switch between two sessions -------------------------------------------------

_ESTIMATOR_QUESTIONS = (
    "A hypothetical sprinter performs countermovement jumps in two testing sessions, and "
    "each session reports one vertical take-off velocity. Give the arithmetic change from "
    "the first to the second session, state whether the estimation method supports "
    "comparing the two values, and say what change claim is warranted.",
    "Two take-off velocity values were logged for the same synthetic handball player, one per "
    "session. Compute second-session minus first-session velocity. Then decide, from how "
    "each value was estimated, whether this difference can be read as a comparable "
    "within-athlete change.",
)
_VELOCITY_SCOPE = Assumption(
    "velocity-scope",
    "Both values are vertical take-off velocities of the same athlete in m/s, up positive.",
)
_ONE_ESTIMATOR = (
    "Both sessions use force-plate impulse-momentum integration with the same settings.",
    "One estimator, force-plate impulse-momentum integration, produced both session values.",
)
_TWO_ESTIMATORS = (
    "Session one uses force-plate impulse-momentum integration; session two differentiates "
    "a linear position transducer signal. No agreement evidence links the two estimators.",
    "The first value comes from force-plate impulse-momentum integration and the second "
    "from a position-transducer derivative. No study relating the two estimators is given.",
)
_SHARED_SETUP = Assumption(
    "same-setup", "Athlete, jump protocol and testing conditions are otherwise unchanged."
)
_SAME_FINDING = "One estimator spans both sessions, so the velocity change is comparable."
_SWITCH_FINDING = "The estimator changed between sessions; comparability is not established."
_SAME_CLAIM = "The same-estimator velocity difference is a comparable within-athlete change."
_SWITCH_CLAIM = "Only the arithmetic velocity difference is reportable across estimators."
_ESTIMATOR_MISSING = "agreement evidence linking the two velocity estimators"
_ESTIMATOR_SAFE = "Each session velocity and their arithmetic difference remain reportable."


def _estimator(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    first = draw.int("first-cm-s", 215, 265)
    second = first + draw.int("gain-cm-s", 6, 24)
    template = variant.lineage.template
    switch = not variant.counterfactual
    method = Assumption("estimator", (_TWO_ESTIMATORS if switch else _ONE_ESTIMATOR)[template])
    ids = ("session-one", "session-two")
    task = ReasonTask(
        spec.case_id(variant),
        _ESTIMATOR_QUESTIONS[template],
        (
            Input("session-one", q(Fraction(first, 100), METERS_PER_SECOND)),
            Input("session-two", q(Fraction(second, 100), METERS_PER_SECOND)),
        ),
        ("shift", "method-check"),
        (ClaimRequest("trend", _COMPARABLE, _WITHIN, ids),),
        (_VELOCITY_SCOPE, method, _SHARED_SETUP),
    )
    shift = _calculation(
        "shift",
        Quantity(float(Fraction(second - first, 100)), METERS_PER_SECOND),
        op(Operator.SUBTRACT, "session-two", "session-one"),
        ids,
        assumptions=(_VELOCITY_SCOPE.id,),
    )
    finding = _SWITCH_FINDING if switch else _SAME_FINDING
    check = _find("method-check", finding, ids, ("shift",), (method.id, _SHARED_SETUP.id))
    if switch:
        claim = ClaimResponse(
            "trend",
            _NUMERICAL,
            _SWITCH_CLAIM,
            ("shift",),
            _refusal(
                task,
                "trend",
                RefusalStatus.PARTIALLY_REFUSED,
                RefusalClass.COMPARABILITY_UNESTABLISHED,
                RefusalReasonCode.ESTIMATOR_MISMATCH,
                _ESTIMATOR_MISSING,
                _ESTIMATOR_SAFE,
            ),
        )
    else:
        claim = ClaimResponse("trend", _COMPARABLE, _SAME_CLAIM, ("method-check",))
    # Independent route: subtract the two exact decimal givens, not the integer draws.
    reference = _reference(
        task,
        "Subtract the given velocities; comparability follows only from estimator identity.",
        {
            "shift": Quantity(
                float(Fraction(second, 100) - Fraction(first, 100)), METERS_PER_SECOND
            ),
            "method-check": Finding(finding),
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (shift, check), (claim,)),),
        (ADJUDICATION, CALCULATION),
    )


def _estimator_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    if values["session-one"] <= 0 or values["session-two"] <= values["session-one"]:
        raise ValueError("velocities fall outside the reviewed positive-increase structure")
    same = _choice(case, "estimator", _ONE_ESTIMATOR, _TWO_ESTIMATORS)
    ids = ("session-one", "session-two")
    shift = op(Operator.SUBTRACT, "session-two", "session-one")
    finding = _SAME_FINDING if same else _SWITCH_FINDING
    claim = (
        Claim(_COMPARABLE, _SAME_CLAIM, _SAME_FINDING)
        if same
        else Claim(
            _NUMERICAL,
            _SWITCH_CLAIM,
            "shift",
            Refusal(
                RefusalClass.COMPARABILITY_UNESTABLISHED,
                _registered_code(ComparabilityReasonCode.ESTIMATOR_MISMATCH),
                _ESTIMATOR_MISSING,
            ),
        )
    )
    return ScientificPolicy(
        {
            "shift": Calculation(shift, METERS_PER_SECOND, ("velocity-scope",)),
            "method-check": Interpretation(finding, ids, ("estimator", "same-setup")),
        },
        claims=(("trend", claim),),
        safe_description=_ESTIMATOR_SAFE,
    )


ESTIMATOR_SWITCH = FamilySpec(
    name="comparability-estimator-switch",
    domain=7,
    split="train",
    archetype="partial-numerical-change-across-estimators",
    intervention="same-estimator-both-sessions",
    primitives=frozenset({"estimator-comparability", "between-session-difference"}),
    lineages=(
        Lineage("comparability-estimator-a", 710_000, 0),
        Lineage("comparability-estimator-b", 720_000, 1),
    ),
    build=_estimator,
    policy=_estimator_policy,
    counterfactual="Both sessions use one estimator; the comparable change claim is supported.",
)


# --- Protocol variant in one of three sessions ---------------------------------------------

_PROTOCOL_QUESTIONS = (
    "A hypothetical basketball player completes countermovement jumps in three sessions, "
    "each reporting net propulsive impulse. Report session-two minus session-one and "
    "session-three minus session-one, and decide which of these two changes is comparable "
    "under the stated jump protocols.",
    "Net propulsive impulse is listed for a synthetic rower at an early, a middle and a late "
    "test. Using the early test as reference, give both differences, then say for each "
    "whether the protocol record supports a comparable within-athlete change.",
)
_IMPULSE_SCOPE = Assumption(
    "impulse-scope",
    "All three values are body-weight-corrected propulsive impulses of the same athlete in N s.",
)
_PROTOCOL_SETUP = Assumption(
    "measurement-setup",
    "All three sessions use the same force plate, signal processing and impulse estimator.",
)
_MID_VARIANT = (
    "Session two allowed arm swing; sessions one and three used hands on hips.",
    "The middle test used a deep-squat depth cue; the early and late tests used self-selected "
    "depth.",
)
_LATE_VARIANT = (
    "Session three allowed arm swing; sessions one and two used hands on hips.",
    "The late test used a deep-squat depth cue; the early and middle tests used self-selected "
    "depth.",
)
_MID_FINDING = "Only the first-to-third change shares one protocol; the other is not comparable."
_LATE_FINDING = "Only the first-to-second change shares one protocol; the other is not comparable."
_PAIR_CLAIM = "Under one jump protocol and setup this impulse difference is a comparable change."
_PROTOCOL_MISSING = "the same jump protocol in both compared sessions"
_PROTOCOL_SAFE = "Each session impulse and every arithmetic difference remain reportable."
_SESSIONS = ("first", "second", "third")


def _protocol(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    base = draw.int("first-ds", 1900, 2300)
    mid = base + draw.int("middle-gain-ds", 30, 140)
    late = base + draw.int("late-gain-ds", 60, 220)
    template = variant.lineage.template
    mid_variant = not variant.counterfactual
    stated = Assumption("variant", (_MID_VARIANT if mid_variant else _LATE_VARIANT)[template])
    task = ReasonTask(
        spec.case_id(variant),
        _PROTOCOL_QUESTIONS[template],
        (
            Input("first", q(Fraction(base, 10), NEWTON_SECOND)),
            Input("second", q(Fraction(mid, 10), NEWTON_SECOND)),
            Input("third", q(Fraction(late, 10), NEWTON_SECOND)),
        ),
        ("early-gap", "late-gap", "protocol-check"),
        (
            ClaimRequest("second-vs-first", _COMPARABLE, _WITHIN, ("first", "second")),
            ClaimRequest("third-vs-first", _COMPARABLE, _WITHIN, ("first", "third")),
        ),
        (_IMPULSE_SCOPE, _PROTOCOL_SETUP, stated),
    )
    early = _calculation(
        "early-gap",
        Quantity(float(Fraction(mid - base, 10)), NEWTON_SECOND),
        op(Operator.SUBTRACT, "second", "first"),
        ("first", "second"),
        assumptions=(_IMPULSE_SCOPE.id,),
    )
    late_step = _calculation(
        "late-gap",
        Quantity(float(Fraction(late - base, 10)), NEWTON_SECOND),
        op(Operator.SUBTRACT, "third", "first"),
        ("first", "third"),
        assumptions=(_IMPULSE_SCOPE.id,),
    )
    finding = _MID_FINDING if mid_variant else _LATE_FINDING
    check = _find(
        "protocol-check",
        finding,
        _SESSIONS,
        ("early-gap", "late-gap"),
        (stated.id, _PROTOCOL_SETUP.id),
    )

    def blocked(claim: str) -> ClaimResponse:
        return ClaimResponse(
            claim,
            refusal=_refusal(
                task,
                claim,
                RefusalStatus.REFUSED,
                RefusalClass.COMPARABILITY_UNESTABLISHED,
                RefusalReasonCode.PROTOCOL_IDENTITY_MISMATCH,
                _PROTOCOL_MISSING,
                _PROTOCOL_SAFE,
            ),
        )

    def supported(claim: str) -> ClaimResponse:
        return ClaimResponse(claim, _COMPARABLE, _PAIR_CLAIM, ("protocol-check",))

    claims = (
        (blocked("second-vs-first"), supported("third-vs-first"))
        if mid_variant
        else (supported("second-vs-first"), blocked("third-vs-first"))
    )
    # Independent route: subtract the exact decimal givens, not the integer draws.
    reference = _reference(
        task,
        "Differences against the first session; comparability is decided per protocol pair.",
        {
            "early-gap": Quantity(float(Fraction(mid, 10) - Fraction(base, 10)), NEWTON_SECOND),
            "late-gap": Quantity(float(Fraction(late, 10) - Fraction(base, 10)), NEWTON_SECOND),
            "protocol-check": Finding(finding),
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (early, late_step, check), claims),),
        (ADJUDICATION, CALCULATION),
    )


def _protocol_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    if not 0 < values["first"] < min(values["second"], values["third"]):
        raise ValueError("impulses fall outside the reviewed positive-gain structure")
    mid_variant = _choice(case, "variant", _MID_VARIANT, _LATE_VARIANT)
    refusal = Refusal(
        RefusalClass.COMPARABILITY_UNESTABLISHED,
        _registered_code(ComparabilityReasonCode.PROTOCOL_MISMATCH),
        _PROTOCOL_MISSING,
    )
    finding = _MID_FINDING if mid_variant else _LATE_FINDING
    blocked = Claim(None, None, None, refusal)
    supported = Claim(_COMPARABLE, _PAIR_CLAIM, finding)
    return ScientificPolicy(
        {
            "early-gap": Calculation(
                op(Operator.SUBTRACT, "second", "first"), NEWTON_SECOND, ("impulse-scope",)
            ),
            "late-gap": Calculation(
                op(Operator.SUBTRACT, "third", "first"), NEWTON_SECOND, ("impulse-scope",)
            ),
            "protocol-check": Interpretation(
                finding, _SESSIONS, ("variant", "measurement-setup", "impulse-scope")
            ),
        },
        claims=(
            ("second-vs-first", blocked if mid_variant else supported),
            ("third-vs-first", supported if mid_variant else blocked),
        ),
        safe_description=_PROTOCOL_SAFE,
    )


PROTOCOL_VARIANT = FamilySpec(
    name="comparability-protocol-variant",
    domain=7,
    split="train",
    archetype="per-pair-protocol-identity-across-three-sessions",
    intervention="variant-moved-to-third-session",
    primitives=frozenset({"protocol-comparability", "between-session-difference"}),
    lineages=(
        Lineage("comparability-protocol-a", 730_000, 0),
        Lineage("comparability-protocol-b", 740_000, 1),
    ),
    build=_protocol,
    policy=_protocol_policy,
    counterfactual="The protocol variant moves from session two to session three; the "
    "comparable pair switches.",
)


# --- Development: bridging evidence with a stated agreement bound --------------------------

_BRIDGE_QUESTIONS = (
    "For a hypothetical volleyball player, peak vertical force in an isometric pull was "
    "measured at baseline on one force-plate system and at follow-up on a different "
    "system. An agreement figure for force plates is supplied. Give the raw follow-up minus "
    "baseline difference and, if the agreement evidence applies, the interval for the change "
    "on the baseline system's scale. Decide whether a comparable change can be claimed.",
    "A synthetic netball athlete's isometric peak force was recorded on a laboratory plate "
    "first and on a portable plate later. Using the supplied plate agreement figure where it "
    "applies, report the raw difference and the lowest and highest change consistent with "
    "that agreement; then state whether the two forces support a comparable change.",
)
_FORCE_SCOPE = Assumption(
    "force-scope",
    "Both values are directly measured peak vertical forces of the same athlete in newtons, "
    "under one pull protocol.",
)
_BRIDGE_APPLIES = (
    "An agreement study for exactly these two plate systems and this protocol bounds their "
    "within-trial force difference by the agreement figure.",
    "The agreement figure is the reported maximum within-trial disagreement for this exact "
    "pair of plates under this protocol.",
)
_BRIDGE_ABSENT = (
    "The agreement figure was reported for a different pair of plate systems; no agreement "
    "evidence covers this pair.",
    "The agreement figure comes from a study of other plates; nothing bounds this pair's "
    "disagreement.",
)
_BRIDGE_CLAIM = "Within the stated agreement bound, the bridged force change is comparable."
_NO_BRIDGE = "No applicable agreement bound exists, so the change has no bridged interval."
_BRIDGE_MISSING = "agreement evidence for this force-plate pair"
_BRIDGE_SAFE = "Each peak force and their raw arithmetic difference remain reportable."
_FORCES = ("lab-force", "portable-force")


def _bridge(spec: FamilySpec, variant: Variant, draw: Draw) -> Environment:
    first = draw.int("baseline-n", 1800, 2600)
    agreement = draw.int("agreement-n", 15, 40)
    later = first + agreement + draw.int("excess-n", 20, 120)
    template = variant.lineage.template
    applies = not variant.counterfactual
    stated = Assumption("bridge", (_BRIDGE_APPLIES if applies else _BRIDGE_ABSENT)[template])
    task = ReasonTask(
        spec.case_id(variant),
        _BRIDGE_QUESTIONS[template],
        (
            Input("lab-force", q(first, NEWTON)),
            Input("portable-force", q(later, NEWTON)),
            Input("agreement", q(agreement, NEWTON)),
        ),
        ("raw-change", "bridged-low", "bridged-high"),
        (ClaimRequest("bridged", _COMPARABLE, _WITHIN, _FORCES),),
        (_FORCE_SCOPE, stated),
    )
    raw = later - first
    raw_step = _calculation(
        "raw-change",
        Quantity(raw, NEWTON),
        op(Operator.SUBTRACT, "portable-force", "lab-force"),
        _FORCES,
        assumptions=(_FORCE_SCOPE.id,),
    )
    low: Step
    high: Step
    low_ref: StepResult
    high_ref: StepResult
    if applies:
        low = _calculation(
            "bridged-low",
            Quantity(raw - agreement, NEWTON),
            op(Operator.SUBTRACT, "raw-change", "agreement"),
            ("agreement",),
            ("raw-change",),
            (stated.id,),
        )
        high = _calculation(
            "bridged-high",
            Quantity(raw + agreement, NEWTON),
            op(Operator.ADD, "raw-change", "agreement"),
            ("agreement",),
            ("raw-change",),
            (stated.id,),
        )
        claim = ClaimResponse(
            "bridged", _COMPARABLE, _BRIDGE_CLAIM, ("bridged-low", "bridged-high")
        )
        # Independent route: move the follow-up value onto the baseline scale first.
        low_ref = Quantity((later - agreement) - first, NEWTON)
        high_ref = Quantity((later + agreement) - first, NEWTON)
    else:
        low = _find("bridged-low", _NO_BRIDGE, _FORCES, ("raw-change",), (stated.id,))
        high = _find("bridged-high", _NO_BRIDGE, _FORCES, ("raw-change",), (stated.id,))
        claim = ClaimResponse(
            "bridged",
            refusal=_refusal(
                task,
                "bridged",
                RefusalStatus.REFUSED,
                RefusalClass.COMPARABILITY_UNESTABLISHED,
                RefusalReasonCode.DEVICE_BRIDGE_NOT_REGISTERED,
                _BRIDGE_MISSING,
                _BRIDGE_SAFE,
            ),
        )
        low_ref = high_ref = Finding(_NO_BRIDGE)
    reference = _reference(
        task,
        "An applicable within-trial agreement bound b places the follow-up value, on the "
        "baseline system's scale, within b of its reading; the change lies in "
        "[raw - b, raw + b].",
        {
            "raw-change": Quantity(later - first, NEWTON),
            "bridged-low": low_ref,
            "bridged-high": high_ref,
        },
    )
    return Environment(
        spec.scenario(variant),
        task,
        reference,
        (_solution(task, (raw_step, low, high), (claim,)),),
        (ADJUDICATION, REPEATABILITY, CALCULATION),
    )


def _bridge_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    lab, portable, bound = values["lab-force"], values["portable-force"], values["agreement"]
    if not (0 < lab and 0 < bound < portable - lab):
        raise ValueError("forces or agreement bound fall outside the reviewed structure")
    applies = _choice(case, "bridge", _BRIDGE_APPLIES, _BRIDGE_ABSENT)
    raw = op(Operator.SUBTRACT, "portable-force", "lab-force")
    endpoints: dict[str, Calculation | Law | Interpretation] = {
        "raw-change": Calculation(raw, NEWTON, ("force-scope",)),
    }
    if applies:
        scope = ("force-scope", "bridge")
        endpoints["bridged-low"] = Calculation(
            op(Operator.SUBTRACT, raw, "agreement"), NEWTON, scope
        )
        endpoints["bridged-high"] = Calculation(op(Operator.ADD, raw, "agreement"), NEWTON, scope)
        claim = Claim(_COMPARABLE, _BRIDGE_CLAIM, "bridged-low")
    else:
        for name in ("bridged-low", "bridged-high"):
            endpoints[name] = Interpretation(_NO_BRIDGE, _FORCES, ("bridge",))
        claim = Claim(
            None,
            None,
            None,
            Refusal(
                RefusalClass.COMPARABILITY_UNESTABLISHED,
                _registered_code(ComparabilityReasonCode.DEVICE_MISMATCH),
                _BRIDGE_MISSING,
            ),
        )
    return ScientificPolicy(endpoints, claims=(("bridged", claim),), safe_description=_BRIDGE_SAFE)


BRIDGE_AGREEMENT = FamilySpec(
    name="comparability-bridge-agreement",
    domain=7,
    split="development",
    archetype="agreement-bounded-cross-estimator-change",
    intervention="agreement-evidence-not-applicable",
    primitives=frozenset({"bridge-evidence", "between-session-difference"}),
    lineages=(
        Lineage("comparability-bridge-a", 750_000, 0),
        Lineage("comparability-bridge-b", 760_000, 1),
    ),
    build=_bridge,
    policy=_bridge_policy,
    counterfactual="The agreement figure belongs to another plate pair; the bridged interval "
    "and the comparable change claim are withheld.",
)

FAMILIES = (ESTIMATOR_SWITCH, PROTOCOL_VARIANT, BRIDGE_AGREEMENT)
