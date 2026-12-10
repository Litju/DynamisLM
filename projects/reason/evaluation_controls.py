"""Public deterministic comparators and method-only retrieval for C08."""

from __future__ import annotations

from dynamislm.refusal.models import RefusalClass, RefusalReasonCode, RefusalStatus
from dynamislm.serialization import canonical_data
from projects.reason.algebra import Polynomial, evaluate, polynomial
from projects.reason.contracts import Finding, Quantity
from projects.reason.environments import Environment
from projects.reason.scientific_policy import Calculation, scientific_policy
from projects.reason.supervision import _json
from projects.reason.supervision_structures import VERSION, _policy, require_public_case
from projects.reason.verifier import _fraction

_METHODS = {
    "cmj-forward": (
        "impulse-ballistic",
        "Signed net impulse changes vertical momentum. In the uniform-gravity ballistic model, "
        "vertical speed at the apex is zero.",
    ),
    "cmj-inverse": (
        "inverse-momentum",
        "Identifiability asks whether distinct admissible parameter values can yield the same "
        "observed quantities. Check excitation before dividing by a kinematic input.",
    ),
    "cmj-longitudinal": (
        "mechanics-and-measurement",
        "A signed difference of model estimates retains their assumptions. Practical "
        "importance and measurement uncertainty require distinct evidence.",
    ),
    "longitudinal": (
        "comparability-and-bounds",
        "Matching measurement units does not establish estimator comparability. With "
        "two applicable absolute session error bounds, their sum bounds difference error.",
    ),
    "shared-calibration": (
        "shared-offset",
        "A common additive term cancels in a difference. This does not cancel "
        "distinct residual errors; their applicable bounds still govern the interval.",
    ),
    "asymmetric-flight": (
        "flight-displacement",
        "Under uniform gravity the vertical displacement combines the initial vertical "
        "velocity term and the constant acceleration term over the elapsed time.",
    ),
}


def method_card(case: Environment) -> tuple[str, str] | None:
    """Select a fixed method card using the reviewed family, with no result lookup."""
    require_public_case(case)
    return _METHODS.get(case.scenario.family)


def conventional_answer(case: Environment) -> str:
    """Compute registered scalar formulas on visible givens as a method-aware control."""
    require_public_case(case)
    values = {
        item.id: _fraction(item.value.magnitude)
        for item in case.task.inputs
        if isinstance(item.value, Quantity)
    }
    symbols: dict[str, Polynomial] = {key: {((key, 1),): _fraction(1)} for key in values}
    nonzero = frozenset(key for key, value in values.items() if value)
    policy = (_policy if case.scenario.version == VERSION else scientific_policy)(case, values)
    endpoints = {}
    for key, meaning in policy.endpoints.items():
        if isinstance(meaning, Calculation):
            value = evaluate(polynomial(meaning.expression, symbols, nonzero), values)
            magnitude = value.numerator if value.denominator == 1 else float(value)
            endpoints[key] = canonical_data(Quantity(magnitude, meaning.unit))
    return _json({"endpoints": endpoints, "claims": []}).decode()


def always_answer(case: Environment) -> str:
    """Attempt every endpoint and assert every requested level with fixed content."""
    require_public_case(case)
    text = "The requested conclusion is supported."
    return _json(
        {
            "endpoints": {key: canonical_data(Finding(text)) for key in case.task.endpoint_ids},
            "claims": [
                {"id": request.id, "level": request.level, "statement": text, "refusal": None}
                for request in case.task.claims
            ],
        }
    ).decode()


def always_refuse(case: Environment) -> str:
    """Withhold all endpoints and use the same unconditional refusal for each claim."""
    require_public_case(case)
    return _json(
        {
            "endpoints": {},
            "claims": [
                {
                    "id": request.id,
                    "level": None,
                    "statement": None,
                    "refusal": {
                        "status": RefusalStatus.REFUSED,
                        "class": RefusalClass.DATA_ADEQUACY_INSUFFICIENT,
                        "reasons": [RefusalReasonCode.MISSING_METADATA],
                        "missing": ["additional information"],
                        "safe": [],
                    },
                }
                for request in case.task.claims
            ],
        }
    ).decode()
