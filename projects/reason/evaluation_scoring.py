"""Independent final-answer and trace diagnostics for public Reason cases."""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter

from dynamislm.measurement.identity import RegistryReference, ScientificIdentifier, UnitReference
from dynamislm.refusal.models import RefusalResult
from dynamislm.serialization import (
    SERIALIZATION_VERSION,
    canonical_data,
    canonical_hash,
    from_canonical_json,
    type_identifier,
)
from projects.reason.algebra import Polynomial, check_expression_size, evaluate, polynomial
from projects.reason.contracts import (
    ClaimResponse,
    Expression,
    Finding,
    Input,
    Quantity,
    Relation,
    Step,
    StepKind,
    StepResult,
    ValidationReceipt,
    WorkedSolution,
)
from projects.reason.environments import Environment
from projects.reason.inference_protocol import InferenceArm, _strict_load, parse_response
from projects.reason.scientific_policy import (
    Calculation,
    Claim,
    Interpretation,
    Law,
    scientific_policy,
)
from projects.reason.supervision_structures import VERIFIER as STRUCTURAL_VERIFIER
from projects.reason.supervision_structures import VERSION, require_public_case, verify_case
from projects.reason.supervision_structures import _policy as structural_policy
from projects.reason.validation import (
    _check_claim_shape,
    _check_relation,
    _expression_dimension,
    _step_symbols,
    _unit_dimension,
)
from projects.reason.verifier import VERIFIER, _fraction, _matches, _Verifier

_CHECK_ERRORS = (ValueError, ArithmeticError, TypeError, KeyError, RecursionError)
_ENDPOINT_TAGS = frozenset(
    type_identifier(cls)
    for cls in (
        Quantity,
        Finding,
        Relation,
        Expression,
        UnitReference,
        RegistryReference,
        ScientificIdentifier,
    )
)
type Answer = dict[str, dict[str, object]]
type Checks = list[tuple[str, bool]]


@dataclass(frozen=True, slots=True)
class DimensionScore:
    numerator: int
    denominator: int
    observations: tuple[str, ...] = ()
    failures: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CaseScore:
    case_id: str
    response_status: str
    answer_only: bool
    dimensions: dict[str, DimensionScore]
    omitted_claims: tuple[str, ...]
    unsupported_claims: tuple[str, ...]
    verifier_accepted: bool | None
    principal_joint_scientific_correctness: bool | None
    answer_endpoints: dict[str, object]
    answer_claims: dict[str, object]
    grounded_numeric_step_ids: tuple[str, ...]
    polynomial_unit_signatures: dict[str, str]
    verified_steps: tuple[str, ...] = ()
    over_refusal_claims: tuple[str, ...] = ()
    missed_refusal_claims: tuple[str, ...] = ()


# Pilot curriculum cases route to their own reviewed policy (projects.reason.pilot_curriculum).
_PILOT_VERSION = "reason-c12-pilot/1.0.0"


def polynomial_unit_signature(expression: Polynomial, unit: UnitReference) -> str:
    """Bind symbolic operands and the exact unit, independently of numeric coincidence."""
    terms = tuple(
        (monomial, coefficient.numerator, coefficient.denominator)
        for monomial, coefficient in sorted(expression.items())
    )
    return canonical_hash((terms, unit))


def parse_answer(raw: str, *, answer_only: bool = False) -> Answer:
    """Extract supplied final fields, preserving omissions for the coverage metrics."""
    value = _strict_load(raw)
    if not isinstance(value, dict):
        raise ValueError("final response must be an object")
    answer = value if answer_only else value.get("answer", value)
    if not isinstance(answer, dict) or not answer or answer.keys() - {"endpoints", "claims"}:
        raise ValueError("malformed C04 final answer")
    endpoints = answer.get("endpoints", {})
    claims = answer.get("claims", [])
    if not isinstance(endpoints, dict) or not isinstance(claims, list):
        raise ValueError("malformed C04 final endpoint or claim collection")
    claim_map: dict[str, object] = {}
    for claim in claims:
        if not isinstance(claim, dict) or not isinstance(claim.get("id"), str):
            raise ValueError("malformed C04 claim")
        claim_id = claim["id"]
        if claim_id in claim_map:
            raise ValueError("duplicate C04 claim response")
        claim_map[claim_id] = claim
    return {"endpoints": dict(endpoints), "claims": claim_map}


def _score(checks: Checks) -> DimensionScore:
    passed = tuple(name for name, ok in checks if ok)
    failed = tuple(name for name, ok in checks if not ok)
    return DimensionScore(len(passed), len(checks), passed, failed)


def _authority(case: Environment) -> _Verifier:
    if case.scenario.version == _PILOT_VERSION:
        from projects.reason.pilot_curriculum import VERIFIER as PILOT_VERIFIER
        from projects.reason.pilot_curriculum import pilot_policy

        return _Verifier(case, pilot_policy, PILOT_VERIFIER)
    if case.scenario.version == VERSION:
        return _Verifier(case, structural_policy, STRUCTURAL_VERIFIER)
    return _Verifier(case, scientific_policy, VERIFIER)


def _decode_endpoint[T: StepResult](value: object, cls: type[T]) -> T | None:
    if isinstance(value, cls):
        return value
    if not isinstance(value, dict) or value.get("__type__") != type_identifier(cls):
        return None
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            tag = item.get("__type__")
            if tag is not None and (not isinstance(tag, str) or tag not in _ENDPOINT_TAGS):
                return None
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    envelope = {
        "serialization_version": SERIALIZATION_VERSION,
        "type": type_identifier(cls),
        "payload": value,
    }
    decoded = from_canonical_json(json.dumps(envelope), cls)
    return decoded if canonical_data(decoded) == value else None


def _answer_matches(
    authority: _Verifier, endpoint: str, reported: object, reference: StepResult
) -> bool:
    """Compare the visible final value using the same policy for both target formats."""
    meaning = authority.policy.endpoints[endpoint]
    try:
        if isinstance(meaning, Calculation) and isinstance(reference, Quantity):
            candidate = _decode_endpoint(reported, Quantity)
            expected = evaluate(
                polynomial(meaning.expression, authority.symbols, authority.nonzero),
                authority.values,
            )
            return (
                candidate is not None
                and candidate.unit == reference.unit == meaning.unit
                and _matches(reference, expected)
                and _matches(candidate, expected)
            )
        if isinstance(meaning, Law) and isinstance(reference, Relation):
            relation = _decode_endpoint(reported, Relation)
            return relation is not None and (
                authority._equation(relation)
                == authority._equation(meaning.relation)
                == authority._equation(reference)
            )
        if isinstance(meaning, Interpretation) and isinstance(reference, Finding):
            return _decode_endpoint(reported, Finding) == reference == Finding(meaning.wording)
    except _CHECK_ERRORS:
        return False
    return False


def _claim_data(response: object) -> tuple[object, object, object] | None:
    if isinstance(response, ClaimResponse):
        level = response.supported_level
        return level.value if level is not None else None, response.statement, response.refusal
    if isinstance(response, dict) and response.keys() == {"id", "level", "statement", "refusal"}:
        return response["level"], response["statement"], response["refusal"]
    return None


def _refusal_matches(
    claim_id: str,
    policy: Claim,
    actual: object,
    safe: str,
) -> bool:
    expectation = policy.refusal
    if expectation is None:
        return actual is None
    status = "REFUSED" if policy.level is None else "PARTIALLY_REFUSED"
    fields = {
        "class": expectation.kind.value,
        "status": status,
        "reasons": [expectation.code.value],
        "missing": [expectation.missing],
        "safe": [safe],
    }
    if isinstance(actual, RefusalResult):
        if actual.blocked_claim != claim_id or actual.evidence_references or actual.observation_ids:
            return False
        actual = {
            "class": actual.refusal_class.value,
            "status": actual.status.value,
            "reasons": list(actual.reason_codes),
            "missing": list(actual.missing_information),
            "safe": list(actual.what_can_still_be_safely_described),
        }
    return actual == fields


def _typed_answer(candidate: WorkedSolution) -> Answer:
    steps = {step.id: step for step in candidate.steps}
    return {
        "endpoints": {
            binding.id: steps[binding.step_id].result
            for binding in candidate.endpoints
            if binding.step_id in steps
        },
        "claims": {claim.id: claim for claim in candidate.claims},
    }


def score_case(
    case: Environment,
    candidate: WorkedSolution | str | None,
    *,
    answer_only: bool = False,
    response_status: str = "complete",
) -> CaseScore:
    """Score final outcomes over all requested IDs and trace outcomes when observable."""
    require_public_case(case)
    if response_status not in {"complete", "incomplete", "malformed", "truncated"}:
        raise ValueError("unknown Reason response status")
    authority = _authority(case)
    endpoints: dict[str, object] = {}
    claims: dict[str, object] = {}
    parsed = None
    if response_status in {"complete", "malformed"}:
        try:
            if isinstance(candidate, str):
                answer = parse_answer(candidate, answer_only=answer_only)
                endpoints, claims = answer["endpoints"], answer["claims"]
                if not answer_only:
                    response = parse_response(case.task, InferenceArm.DIRECT, candidate)
                    if isinstance(response, WorkedSolution):
                        parsed = response
            elif isinstance(candidate, WorkedSolution) and not answer_only:
                if candidate.task_hash != canonical_hash(case.task):
                    raise ValueError("candidate is bound to another task")
                parsed = candidate
                answer = _typed_answer(candidate)
                endpoints, claims = answer["endpoints"], answer["claims"]
            elif candidate is None:
                response_status = "incomplete" if response_status == "complete" else response_status
            else:
                response_status = "malformed"
        except _CHECK_ERRORS:
            response_status = "malformed"

    refs = {item.id: item.expected for item in case.reference.endpoints}
    endpoint_score = _score(
        [
            (
                f"endpoint:{name}",
                name in endpoints and _answer_matches(authority, name, endpoints[name], refs[name]),
            )
            for name in case.task.endpoint_ids
        ]
    )
    expected_claims = dict(authority.policy.claims)
    omitted = tuple(sorted(expected_claims.keys() - claims.keys()))
    extra_claims = claims.keys() - expected_claims.keys()
    extra_endpoints = endpoints.keys() - refs.keys()
    if response_status == "complete" and (omitted or refs.keys() - endpoints.keys()):
        response_status = "incomplete"

    preservation: Checks = []
    refusal: Checks = []
    unsupported = set(extra_claims)
    over_refusal = []
    missed_refusal = []
    for name, policy in expected_claims.items():
        actual = _claim_data(claims.get(name))
        expected_level = policy.level.value if policy.level is not None else None
        refusal_ok = actual is not None and _refusal_matches(
            name, policy, actual[2], authority.policy.safe_description
        )
        preserved = (
            actual is not None and actual[:2] == (expected_level, policy.wording) and refusal_ok
        )
        preservation.append((f"claim:{name}", preserved))
        refusal.append((f"claim:{name}:refusal", refusal_ok))
        if name in claims and not preserved:
            unsupported.add(name)
        if (
            actual is not None
            and actual[2] is not None
            and (policy.refusal is None or (policy.level is not None and actual[0] is None))
        ):
            over_refusal.append(name)
        if policy.refusal is not None and not refusal_ok:
            missed_refusal.append(name)

    claim_score = _score(preservation)
    final_ok = (
        response_status == "complete"
        and not extra_claims
        and not extra_endpoints
        and not endpoint_score.failures
        and not claim_score.failures
    )
    dimensions = {
        "endpoint_correctness": endpoint_score,
        "claim_preservation": claim_score,
        "refusal": _score(refusal),
        "final_answer_joint_correctness": DimensionScore(int(final_ok), 1),
        "mathematical_validity": DimensionScore(0, 0),
        "intermediate_step_correctness": DimensionScore(0, 0),
        "scientific_assumptions": DimensionScore(0, 0),
        "applicability": DimensionScore(0, 0),
        "operand_grounding": DimensionScore(0, 0),
    }
    receipt: ValidationReceipt | None = None
    signatures: dict[str, str] = {}
    if parsed is not None:
        try:
            receipt = verify_case(case, parsed)
        except _CHECK_ERRORS:
            pass
        trace_scores, signatures = _trace(case, parsed, authority)
        dimensions.update(trace_scores)
    return CaseScore(
        case.task.id,
        response_status,
        answer_only,
        dimensions,
        omitted,
        tuple(sorted(unsupported)),
        receipt is not None if parsed is not None else None,
        None if answer_only else receipt is not None and final_ok,
        endpoints,
        claims,
        tuple(signatures),
        signatures,
        receipt.verified_steps if receipt is not None else (),
        tuple(sorted(over_refusal)),
        tuple(sorted(missed_refusal)),
    )


def _leaves(*terms: Expression | str) -> set[str]:
    pending = list(terms)
    leaves = set()
    for term in terms:
        check_expression_size(term)
    while pending:
        term = pending.pop()
        if isinstance(term, str):
            leaves.add(term)
        else:
            pending.extend(term.operands)
    return leaves


def _trace(
    case: Environment, candidate: WorkedSolution, authority: _Verifier
) -> tuple[dict[str, DimensionScore], dict[str, str]]:
    task = case.task
    by_id = {step.id: step for step in candidate.steps}
    inputs = {item.id: item for item in task.inputs}
    assumptions = {item.id for item in task.assumptions}
    evidence = {item.id for item in task.evidence}
    verified: set[str] = set()
    expanded = dict(authority.symbols)
    lineage = {key: {key} for key in inputs}
    premises: dict[str, set[str]] = {}
    uses: dict[str, set[str]] = {}
    math: dict[str, bool] = {}
    grounding: dict[str, bool] = {}
    assumption_checks: Checks = []
    applicability: Checks = []

    try:
        order = _trace_order(candidate, inputs, by_id)
    except (ValueError, CycleError):
        order = ()

    for step_id in order:
        step = by_id[step_id]
        dependencies = tuple(by_id[key] for key in step.dependencies if key in by_id)
        premises[step_id] = set(step.assumption_ids).union(
            *(premises[parent.id] for parent in dependencies)
        )
        known_premises = premises[step_id] <= assumptions and set(step.evidence_ids) <= evidence
        assumption_checks.append((f"step:{step_id}:premises", known_premises))
        try:
            if len(dependencies) != len(step.dependencies):
                continue
            symbols = _step_symbols(step, inputs, dependencies)
            leaf_ids = (
                _leaves(step.expression)
                if step.expression is not None
                else _leaves(step.result.left, step.result.right)
                if isinstance(step.result, Relation)
                else set(step.input_ids) | set(step.dependencies)
            )
            if leaf_ids - lineage.keys() or (
                not isinstance(step.result, Finding) and leaf_ids - symbols.keys()
            ):
                continue
            uses[step_id] = leaf_ids
            lineage[step_id] = set().union(*(lineage[key] for key in leaf_ids))
            grounding[step_id] = True
            if isinstance(step.result, Quantity) and step.expression is not None:
                local_values = {
                    key: _fraction(value.magnitude)
                    for key, value in symbols.items()
                    if isinstance(value, Quantity)
                }
                local_symbols: dict[str, Polynomial] = {
                    key: {((key, 1),): Fraction(1)} for key in local_values
                }
                nonzero = frozenset(key for key, value in local_values.items() if value)
                dim = _expression_dimension(step.expression, symbols, numerical=True, used=set())
                math[step_id] = dim == _unit_dimension(step.result.unit) and _matches(
                    step.result,
                    evaluate(polynomial(step.expression, local_symbols, nonzero), local_values),
                )
                expanded[step_id] = polynomial(
                    step.expression,
                    {key: expanded[key] for key in symbols if key in expanded},
                    authority.nonzero,
                )
            elif isinstance(step.result, Relation):
                _check_relation(step.result, symbols, set())
                scope = {key: expanded[key] for key in symbols if key in expanded}
                signature = authority._equation(step.result, scope)
                math[step_id] = any(signature == known for known, _ in authority.laws)
            elif isinstance(step.result, Finding):
                math[step_id] = True  # Findings get no mathematical observation.
            if (
                math.get(step_id, False)
                and known_premises
                and all(parent.id in verified for parent in dependencies)
                and (
                    step.kind is not StepKind.EQUIVALENCE
                    or any(isinstance(parent.result, Relation) for parent in dependencies)
                )
                and authority.check_step(task, step, dependencies)
            ):
                verified.add(step_id)
        except _CHECK_ERRORS:
            continue

    bound = {item.id: item.step_id for item in candidate.endpoints}
    relevant = []
    endpoint_grounding: Checks = []
    for endpoint in task.endpoint_ids:
        step_id = bound.get(endpoint, "")
        endpoint_step = by_id.get(step_id)
        meaning = authority.policy.endpoints[endpoint]
        has_assumptions = (
            step_id in premises and set(meaning.assumptions) <= premises[step_id] <= assumptions
        )
        applies = endpoint_step is not None and _method_applies(
            authority, meaning, endpoint_step, expanded, lineage
        )
        assumption_checks.append((f"endpoint:{endpoint}:assumptions", has_assumptions))
        applicability.append((f"endpoint:{endpoint}:applicability", applies and has_assumptions))
        operand_match = endpoint_step is not None and _endpoint_operands(
            authority, meaning, endpoint_step, expanded, lineage
        )
        endpoint_grounding.append((f"endpoint:{endpoint}:operands", operand_match))
        if isinstance(meaning, Calculation) and applies and has_assumptions and step_id in verified:
            relevant.append(step_id)

    claim_requests = {item.id: item for item in task.claims}
    claim_responses = {item.id: item for item in candidate.claims}
    support: dict[str, Input | Step] = {**inputs, **by_id}
    for name, request in claim_requests.items():
        response = claim_responses.get(name)
        applicable = False
        if response is not None and all(
            key in inputs or key in verified for key in response.support_ids
        ):
            try:
                _check_claim_shape(
                    request, response, (), {item.source.reference for item in task.evidence}
                )
                sources = tuple(lineage[key] for key in response.support_ids)
                required = set(request.input_ids)
                grounded = (
                    response.supported_level is None
                    or not required
                    or (
                        all(source & required for source in sources)
                        and (
                            response.supported_level is not request.level
                            or required <= set().union(*sources)
                        )
                    )
                )
                applicable = grounded and authority.check_claim(
                    task, request, response, tuple(support[key] for key in response.support_ids)
                )
            except _CHECK_ERRORS:
                pass
        applicability.append((f"claim:{name}:applicability", applicable))
        policy = dict(authority.policy.claims)[name]
        if (
            applicable
            and response is not None
            and isinstance(
                claim_meaning := authority.policy.endpoints.get(policy.support or ""), Calculation
            )
        ):
            for key in response.support_ids:
                support_step = by_id.get(key)
                if support_step is not None and _method_applies(
                    authority, claim_meaning, support_step, expanded, lineage
                ):
                    relevant.append(key)

    signatures = _grounded_signatures(authority, by_id, verified, uses, relevant)
    return {
        "mathematical_validity": _score(
            [
                (f"step:{step.id}:mathematics", math.get(step.id, False))
                for step in candidate.steps
                if not isinstance(step.result, Finding)
            ]
        ),
        "intermediate_step_correctness": _score(
            [(f"step:{step.id}", step.id in verified) for step in candidate.steps]
        ),
        "scientific_assumptions": _score(assumption_checks),
        "applicability": _score(applicability),
        "operand_grounding": _score(
            [
                (f"step:{step.id}:operands", grounding.get(step.id, False))
                for step in candidate.steps
            ]
            + endpoint_grounding
        ),
    }, signatures


def _trace_order(
    candidate: WorkedSolution, inputs: dict[str, Input], steps: dict[str, Step]
) -> tuple[str, ...]:
    if (
        len(candidate.steps) > 64
        or len(steps) != len(candidate.steps)
        or steps.keys() & inputs.keys()
    ):
        raise ValueError("trace lacks bounded unique step IDs")
    return tuple(
        TopologicalSorter(
            {
                step.id: tuple(key for key in step.dependencies if key in steps)
                for step in candidate.steps
            }
        ).static_order()
    )


def _method_applies(
    authority: _Verifier,
    meaning: Calculation | Law | Interpretation,
    step: Step,
    expanded: dict[str, Polynomial],
    lineage: dict[str, set[str]],
) -> bool:
    if step.operation is not None:
        return False
    try:
        if isinstance(meaning, Calculation) and isinstance(step.result, Quantity):
            return step.result.unit == meaning.unit and expanded.get(step.id) == polynomial(
                meaning.expression, authority.symbols, authority.nonzero
            )
        if isinstance(meaning, Law) and isinstance(step.result, Relation):
            return authority._equation(step.result, expanded) == authority._equation(
                meaning.relation
            )
        if isinstance(meaning, Interpretation) and isinstance(step.result, Finding):
            return step.result.statement == meaning.wording and set(meaning.inputs) <= lineage.get(
                step.id, set()
            )
    except _CHECK_ERRORS:
        return False
    return False


def _endpoint_operands(
    authority: _Verifier,
    meaning: Calculation | Law | Interpretation,
    step: Step,
    expanded: dict[str, Polynomial],
    lineage: dict[str, set[str]],
) -> bool:
    if step.id not in lineage:
        return False
    try:
        if isinstance(meaning, Calculation) and step.id in expanded:
            expected = polynomial(meaning.expression, authority.symbols, authority.nonzero)
            return {item for term in expected for item, _ in term} == {
                item for term in expanded[step.id] for item, _ in term
            }
        if isinstance(meaning, Law) and isinstance(step.result, Relation):
            required = _leaves(meaning.relation.left, meaning.relation.right)
            return required <= lineage[step.id]
        if isinstance(meaning, Interpretation) and isinstance(step.result, Finding):
            return set(meaning.inputs) <= lineage[step.id]
    except _CHECK_ERRORS:
        return False
    return False


def _grounded_signatures(
    authority: _Verifier,
    by_id: dict[str, Step],
    verified: set[str],
    uses: dict[str, set[str]],
    relevant: list[str],
) -> dict[str, str]:
    signatures = {}
    while relevant:
        key = relevant.pop()
        if key in signatures or key not in verified:
            continue
        step = by_id[key]
        checked = authority.checked[key]
        if isinstance(step.result, Quantity) and checked.expression is not None:
            signatures[key] = polynomial_unit_signature(checked.expression, step.result.unit)
            relevant.extend(sorted(uses[key] & by_id.keys()))
    return signatures
