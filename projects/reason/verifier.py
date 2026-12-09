"""Independent deterministic verifier for the versioned C02 environments."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

from dynamislm.measurement.identity import RegistryReference, ScientificIdentifier
from dynamislm.serialization import canonical_hash
from projects.reason.algebra import (
    MAX_BITS,
    Monomial,
    Polynomial,
    check_expression_size,
    equation,
    evaluate,
    polynomial,
)
from projects.reason.contracts import (
    ClaimRequest,
    ClaimResponse,
    Comparison,
    Finding,
    Input,
    Quantity,
    ReasonTask,
    Relation,
    Step,
    StepKind,
    StepResult,
    ValidationReceipt,
    WorkedSolution,
)
from projects.reason.environments import Environment, environments
from projects.reason.scientific_policy import (
    Calculation,
    Interpretation,
    Law,
    ScientificPolicy,
    scientific_policy,
)
from projects.reason.validation import validate_solution

NUMERIC_POLICY_VERSION = "reason-si-roundoff/1.0.0"
VERIFIER = RegistryReference(
    ScientificIdentifier("reason-c03", "verifier", "c02-independent", "1.0.0"),
    "C02 independent verifier",
    reference_ids=(NUMERIC_POLICY_VERSION,),
)
# Float transport only. Exact arithmetic drives domain and scientific decisions.
_ROUNDOFF = Fraction(1, 10**14)
type Signature = tuple[tuple[Monomial, Fraction], ...]


def _fraction(value: int | float) -> Fraction:
    if isinstance(value, int) and value.bit_length() > MAX_BITS:
        raise ValueError("numeric operand budget exceeded")
    return Fraction(str(value))


def _matches(quantity: Quantity, expected: Fraction) -> bool:
    candidate = _fraction(quantity.magnitude)
    if not expected or not candidate:
        return candidate == expected
    return (candidate > 0) == (expected > 0) and abs(candidate - expected) <= (
        _ROUNDOFF * max(Fraction(1), abs(expected))
    )


@dataclass(frozen=True, slots=True)
class CheckedStep:
    inputs: frozenset[str]
    assumptions: frozenset[str]
    expression: Polynomial | None = None
    equation: Signature | None = None


class _Verifier:
    def __init__(
        self,
        case: Environment,
        policy: Callable[[Environment, dict[str, Fraction]], ScientificPolicy],
        identity: RegistryReference,
    ) -> None:
        self.identity = identity
        self.task = case.task
        self.values = {
            item.id: _fraction(item.value.magnitude)
            for item in self.task.inputs
            if isinstance(item.value, Quantity)
        }
        self.symbols: dict[str, Polynomial] = {
            item.id: {((item.id, 1),): Fraction(1)} for item in self.task.inputs
        }
        self.nonzero = frozenset(key for key, value in self.values.items() if value)
        self.policy = policy(case, self.values)
        self.checked: dict[str, CheckedStep] = {}
        self.laws = tuple((self._equation(rule.relation), rule) for rule in self.policy.laws)

    def _equation(
        self, relation: Relation, symbols: dict[str, Polynomial] | None = None
    ) -> Signature:
        if relation.comparison is not Comparison.EQUAL:
            raise ValueError("only equality laws are within this symbolic policy")
        scope = self.symbols if symbols is None else symbols
        return equation(
            polynomial(relation.left, scope, self.nonzero),
            polynomial(relation.right, scope, self.nonzero),
            self.nonzero,
        )

    def check_step(self, task: ReasonTask, step: Step, dependencies: tuple[Step, ...]) -> bool:
        if task != self.task or step.operation is not None:
            # C02 scalar givens cannot authorize a registered operation invocation.
            return False
        parents = tuple(self.checked[item.id] for item in dependencies)
        # Candidate claims about opaque text get a bounded scientific interpretation policy.
        inputs = frozenset(step.input_ids).union(*(parent.inputs for parent in parents))
        assumptions = frozenset(step.assumption_ids).union(
            *(parent.assumptions for parent in parents)
        )
        symbols = {key: self.symbols[key] for key in step.input_ids}
        symbols.update(
            (item.id, parent.expression)
            for item, parent in zip(dependencies, parents, strict=True)
            if parent.expression is not None
        )
        match step.result:
            case Quantity():
                if step.expression is None:
                    return False
                expression = polynomial(step.expression, symbols, self.nonzero)
                if not _matches(step.result, evaluate(expression, self.values)):
                    return False
                # Actual algebraic sources only. Unused claimed inputs cannot support findings.
                inputs = frozenset(name for powers in expression for name, _ in powers)
                checked = CheckedStep(inputs, assumptions, expression=expression)
            case Relation():
                signature = self._equation(step.result, symbols)
                rules = [
                    rule
                    for expected, rule in self.laws
                    if signature and signature == expected and set(rule.assumptions) <= assumptions
                ]
                if not rules:
                    return False
                parent_laws = {parent.equation for parent in parents}
                if step.kind is StepKind.EQUIVALENCE and signature not in parent_laws:
                    # Elimination is justified by the two premise laws with disjoint assumptions.
                    if not any(
                        len(rule.assumptions) > 1
                        and all(
                            any(
                                law_signature in parent_laws and law.assumptions == (premise,)
                                for law_signature, law in self.laws
                            )
                            for premise in rule.assumptions
                        )
                        for rule in rules
                    ):
                        return False
                checked = CheckedStep(inputs, assumptions, equation=signature)
            case Finding():
                meanings = (
                    *self.policy.interpretations,
                    *(
                        item
                        for item in self.policy.endpoints.values()
                        if isinstance(item, Interpretation)
                    ),
                )
                if not any(
                    step.result.statement == meaning.wording
                    and set(meaning.inputs) <= inputs
                    and set(meaning.assumptions) <= assumptions
                    for meaning in meanings
                ):
                    return False
                checked = CheckedStep(inputs, assumptions)
        self.checked[step.id] = checked
        return True

    def equivalent(
        self, task: ReasonTask, step: Step, dependencies: tuple[Step, ...], expected: Relation
    ) -> bool:
        return task == self.task and self.checked[step.id].equation == self._equation(expected)

    def check_endpoint(self, name: str, step: Step, expected: StepResult) -> bool:
        meaning = self.policy.endpoints[name]
        checked = self.checked[step.id]
        if not set(meaning.assumptions) <= checked.assumptions:
            return False
        if isinstance(meaning, Calculation):
            if not isinstance(step.result, Quantity) or not isinstance(expected, Quantity):
                return False
            expression = polynomial(meaning.expression, self.symbols, self.nonzero)
            independent = evaluate(expression, self.values)
            return (
                checked.expression == expression
                and expected.unit == step.result.unit == meaning.unit
                and _matches(expected, independent)
                and _matches(step.result, independent)
            )
        if isinstance(meaning, Law):
            return isinstance(expected, Relation) and checked.equation == self._equation(
                meaning.relation
            ) == self._equation(expected)
        return (
            isinstance(expected, Finding)
            and isinstance(step.result, Finding)
            and step.result.statement == expected.statement == meaning.wording
            and set(meaning.inputs) <= checked.inputs
        )

    def check_claim(
        self,
        task: ReasonTask,
        request: ClaimRequest,
        response: ClaimResponse,
        support: tuple[Input | Step, ...],
    ) -> bool:
        policy = dict(self.policy.claims).get(request.id)
        if task != self.task or policy is None:
            return False
        if response.supported_level is not policy.level or response.statement != policy.wording:
            return False

        if policy.support is not None:
            meaning = self.policy.endpoints.get(policy.support)
            if isinstance(meaning, Calculation):
                expression = polynomial(meaning.expression, self.symbols, self.nonzero)
                if not any(
                    isinstance(item, Step)
                    and self.checked[item.id].expression == expression
                    and set(meaning.assumptions) <= self.checked[item.id].assumptions
                    for item in support
                ):
                    return False
            elif not any(
                isinstance(item, Step)
                and isinstance(item.result, Finding)
                and item.result.statement == policy.support
                for item in support
            ):
                return False

        actual, required = response.refusal, policy.refusal
        if required is None:
            return actual is None
        return (
            actual is not None
            and actual.refusal_class is required.kind
            and actual.reason_codes == (required.code.value,)
            and actual.missing_information == (required.missing,)
            and actual.what_can_still_be_safely_described == (self.policy.safe_description,)
        )


def verify_environment(case: Environment, candidate: WorkedSolution) -> ValidationReceipt:
    """Verify a candidate for a version-bound C02 task and separately supplied endpoints.

    The visible task is bound to the reviewed C02 generator. Authored worked solutions
    never enter the verifier. Every accepted endpoint is independently recomputed.
    """
    return _verify(case, candidate, _reviewed_environment(case), scientific_policy, VERIFIER)


def _reviewed_environment(case: Environment) -> Environment | None:
    return next(
        (item for item in environments(case.scenario.seed) if item.scenario == case.scenario),
        None,
    )


def _verify(
    case: Environment,
    candidate: WorkedSolution,
    reviewed: Environment | None,
    policy: Callable[[Environment, dict[str, Fraction]], ScientificPolicy],
    identity: RegistryReference,
) -> ValidationReceipt:
    if len(candidate.steps) > 64:
        raise ValueError("worked-solution step budget exceeded")
    for step in candidate.steps:
        if isinstance(step.result, Relation):
            check_expression_size(step.result.left)
            check_expression_size(step.result.right)
        if step.expression is not None:
            check_expression_size(step.expression)
        if isinstance(step.result, Quantity):
            _fraction(step.result.magnitude)
    for item in case.reference.endpoints:
        if isinstance(item.expected, Relation):
            check_expression_size(item.expected.left)
            check_expression_size(item.expected.right)

    _require_reviewed_case(case, reviewed)
    authority = _Verifier(case, policy, identity)
    return validate_solution(
        case.task, candidate, case.reference, authority, endpoint_policy=authority.check_endpoint
    )


def _require_reviewed_case(case: Environment, reviewed: Environment | None) -> None:
    if (
        reviewed is None
        or case.task != reviewed.task
        or case.provenance != reviewed.provenance
        or canonical_hash(case.task) != canonical_hash(reviewed.task)
    ):
        raise ValueError("environment does not bind a reviewed C02 task")
    actual_sources = {item.id: item.source for item in case.reference.endpoints}
    reviewed_sources = {item.id: item.source for item in reviewed.reference.endpoints}
    if actual_sources != reviewed_sources:
        raise ValueError("independent endpoint provenance differs from the reviewed case")
