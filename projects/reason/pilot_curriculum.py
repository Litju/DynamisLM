"""RES-947 pilot counterfactual supervision curriculum: framework, registry and audits.

Exploratory development material only. It carries no qualification, candidate-selection or
release authority, and it never opens the RES-946 qualification reserve.

Vocabulary (design record section 4):

* A **domain** is one of the eight prioritized scientific areas.
* A **family** is one structural template (``Scenario.family``) and lives in one split.
* A **cluster** is an independent generator lineage inside a family: its own question
  template, its own seed lineage and its own counterfactual interventions.
* Each cluster has four cases: a base instance, its decision-changing counterfactual, and
  one numerical descendant of each. ``(base, counterfactual)`` and
  ``(base-numeric, counterfactual-numeric)`` are the cluster's two registered
  counterfactual groups. Numerical descendants keep their parent's decision.

Every family supplies an authored worked solution, an independent exact reference computed
by a different route, and a narrow scientific policy used by the accepted C03 verifier. The
audits below are deterministic and mechanical; they report what they check, not shortcut
absence or model capability.
"""

from __future__ import annotations

import builtins
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from typing import Literal

from dynamislm.measurement.identity import (
    InstanceIdentifier,
    RegistryReference,
    ScientificIdentifier,
)
from dynamislm.refusal.models import RefusalClass, RefusalReasonCode, RefusalStatus
from projects.reason.contracts import (
    ClaimResponse,
    Finding,
    Quantity,
    ValidationReceipt,
    WorkedSolution,
)
from projects.reason.counterfactual_groups import (
    CounterfactualRegistry,
    GroupDeclaration,
    GroupKey,
    register_counterfactual_groups,
)
from projects.reason.environments import Environment, Scenario, _refusal
from projects.reason.scientific_policy import ScientificPolicy
from projects.reason.verifier import NUMERIC_POLICY_VERSION, _verify

PILOT_VERSION = "reason-c12-pilot/1.0.0"
VERIFIER = RegistryReference(
    ScientificIdentifier("reason-c12", "verifier", "pilot-curriculum", "1.0.0"),
    "C12 pilot curriculum verifier",
    reference_ids=(NUMERIC_POLICY_VERSION,),
)
Split = Literal["train", "development"]
VARIANTS = ("base", "counterfactual", "base-numeric", "counterfactual-numeric")
# Target allocation predeclared in the design record.
TARGETS = {
    "train": {"families": 16, "clusters": 32, "examples": 128},
    "development": {"families": 10, "clusters": 20, "examples": 80},
}
COMPOSITIONAL_DEVELOPMENT_FAMILIES = 2
DOMAINS = range(1, 9)
# Names used by the sealed qualification generator. Pilot families must not reuse them; the
# custodian-run reserve isolation audit remains a separate, required check.
RESERVED_NAMES = frozenset(
    {
        "force-ramp",
        "inverse-terminal-force-from-target",
        "velocity-reversal",
        "signed-nonzero-initial-momentum",
    }
)


@dataclass(frozen=True, slots=True)
class Lineage:
    """One independent generator lineage. ``template`` selects its own question wording."""

    cluster: str
    seed: int
    template: int


@dataclass(frozen=True, slots=True)
class Variant:
    lineage: Lineage
    counterfactual: bool
    numeric: bool

    @property
    def name(self) -> str:
        return ("counterfactual" if self.counterfactual else "base") + (
            "-numeric" if self.numeric else ""
        )

    @property
    def seed(self) -> int:
        # Lineage seeds are spaced, so a numerical descendant never meets another lineage.
        return self.lineage.seed + int(self.numeric)


class Draw:
    """Deterministic integer draws bound to one family, lineage and numerical variant."""

    def __init__(self, family: str, variant: Variant) -> None:
        self._prefix = f"{PILOT_VERSION}/{family}/{variant.lineage.cluster}/{variant.seed}"

    def int(self, label: str, low: int, high: int) -> int:
        if low > high:
            raise ValueError("empty draw range")
        digest = hashlib.sha256(f"{self._prefix}/{label}".encode()).digest()
        return low + int.from_bytes(digest[:8], "big") % (high - low + 1)

    def fraction(
        self, label: str, low: builtins.int, high: builtins.int, denominator: builtins.int
    ) -> Fraction:
        return Fraction(self.int(label, low, high), denominator)


Builder = Callable[["FamilySpec", Variant, Draw], Environment]
Policy = Callable[[Environment, dict[str, Fraction]], ScientificPolicy]


@dataclass(frozen=True, slots=True)
class FamilySpec:
    name: str
    domain: int
    split: Split
    archetype: str
    intervention: str
    primitives: frozenset[str]
    lineages: tuple[Lineage, Lineage]
    build: Builder
    policy: Policy
    counterfactual: str
    junction: str | None = None

    def scenario(self, variant: Variant) -> Scenario:
        return Scenario(
            self.name,
            self.archetype,
            variant.lineage.cluster,
            self.intervention if variant.counterfactual else None,
            variant.seed,
            PILOT_VERSION,
        )

    def case_id(self, variant: Variant) -> str:
        return f"synthetic-c12-{self.name}-{variant.lineage.cluster}-{variant.name}"

    def variants(self) -> tuple[Variant, ...]:
        return tuple(
            Variant(lineage, counterfactual, numeric)
            for lineage in self.lineages
            for numeric in (False, True)
            for counterfactual in (False, True)
        )


def pilot_families() -> tuple[FamilySpec, ...]:
    """All pilot families, in domain priority order."""
    from projects.reason.pilot_families import FAMILIES

    return FAMILIES


@cache
def _families_by_name() -> dict[str, FamilySpec]:
    families = pilot_families()
    names = [spec.name for spec in families]
    if len(set(names)) != len(names):
        raise ValueError("duplicate pilot family name")
    return {spec.name: spec for spec in families}


@cache
def generate(name: str, cluster: str, counterfactual: bool, numeric: bool) -> Environment:
    spec = _families_by_name()[name]
    lineage = next((item for item in spec.lineages if item.cluster == cluster), None)
    if lineage is None:
        raise ValueError(f"unknown lineage {cluster} for family {name}")
    variant = Variant(lineage, counterfactual, numeric)
    case = spec.build(spec, variant, Draw(spec.name, variant))
    if case.scenario != spec.scenario(variant) or case.task.id != spec.case_id(variant):
        raise ValueError(f"family {name} built a case with the wrong scenario or identity")
    return case


def family_cases(spec: FamilySpec) -> tuple[Environment, ...]:
    return tuple(
        generate(spec.name, item.lineage.cluster, item.counterfactual, item.numeric)
        for item in spec.variants()
    )


def pilot_cases(split: Split | None = None) -> tuple[Environment, ...]:
    return tuple(
        case
        for spec in pilot_families()
        if split is None or spec.split == split
        for case in family_cases(spec)
    )


def pilot_declarations(split: Split | None = None) -> tuple[GroupDeclaration, ...]:
    """Counterfactual groups exactly as the generator defines them, optionally one split."""
    declarations = []
    for spec in pilot_families():
        if split is not None and spec.split != split:
            continue
        for lineage in spec.lineages:
            for numeric in (False, True):
                base = spec.case_id(Variant(lineage, False, numeric))
                counterfactual = spec.case_id(Variant(lineage, True, numeric))
                declarations.append(
                    GroupDeclaration(
                        GroupKey(spec.name, lineage.cluster, base),
                        spec.intervention,
                        (base, counterfactual),
                        f"{PILOT_VERSION}:{spec.name}",
                    )
                )
    return tuple(declarations)


def pilot_registry(split: Split | None = None) -> CounterfactualRegistry:
    """Frozen registry; the evaluation registry is the development split's."""
    return register_counterfactual_groups(pilot_declarations(split))


def _spec_for(case: Environment) -> FamilySpec:
    if case.scenario.version != PILOT_VERSION:
        raise ValueError("not a pilot curriculum case")
    spec = _families_by_name().get(case.scenario.family)
    if spec is None:
        raise ValueError("unknown pilot family")
    return spec


def reviewed_case(case: Environment) -> Environment | None:
    """Regenerate the reviewed case named by a pilot scenario, or None."""
    spec = _spec_for(case)
    scenario = case.scenario
    for variant in spec.variants():
        if spec.scenario(variant) == scenario:
            return generate(
                spec.name, variant.lineage.cluster, variant.counterfactual, variant.numeric
            )
    return None


def pilot_numerical_stratum(case: Environment) -> str:
    """Numerical stratum: the lineage anchor, or a numerical substitution of it."""
    spec = _spec_for(case)
    anchors = {lineage.seed for lineage in spec.lineages}
    return "anchor" if case.scenario.seed in anchors else "substitution"


def pilot_structure_stratum(case: Environment) -> str:
    """Generalization stratum by family role: trained, held-out family, or held-out junction."""
    spec = _spec_for(case)
    if spec.junction is not None:
        return "pilot-compositional"
    return "pilot-train" if spec.split == "train" else "pilot-heldout-family"


def pilot_policy(case: Environment, values: dict[str, Fraction]) -> ScientificPolicy:
    """Independent scientific policy of the case's reviewed family."""
    return _spec_for(case).policy(case, values)


def verify_pilot_case(case: Environment, solution: WorkedSolution) -> ValidationReceipt:
    return _verify(case, solution, reviewed_case(case), pilot_policy, VERIFIER)


# --- Decision signatures and mechanical audits ----------------------------------------------


def decision_signature(case: Environment) -> tuple[object, ...]:
    """Scientific conclusion of the authored solution: claims, findings and endpoint signs."""
    solution = case.worked_solutions[0]
    steps = {step.id: step for step in solution.steps}
    endpoints: list[tuple[str, str, object]] = []
    for binding in sorted(solution.endpoints, key=lambda item: item.id):
        result = steps[binding.step_id].result
        if isinstance(result, Finding):
            endpoints.append((binding.id, "finding", result.statement))
        elif isinstance(result, Quantity):
            magnitude = Fraction(str(result.magnitude))
            endpoints.append((binding.id, "sign", (magnitude > 0) - (magnitude < 0)))
    claims = tuple(
        (
            claim.id,
            None if claim.supported_level is None else str(claim.supported_level),
            claim.statement,
            None if claim.refusal is None else str(claim.refusal.refusal_class),
        )
        for claim in sorted(solution.claims, key=lambda item: item.id)
    )
    return (tuple(endpoints), claims)


def _canonical_negative(
    case: Environment, label: str, solution: WorkedSolution
) -> tuple[str, WorkedSolution] | None:
    return None if solution == case.worked_solutions[0] else (label, solution)


def adversarial_negatives(
    case: Environment, sibling: Environment
) -> tuple[tuple[str, WorkedSolution], ...]:
    """Mechanical mutations of the authored solution that must never verify.

    ``sibling`` is the counterfactual partner in the same group; its claims and findings are
    transplanted to test evidence sensitivity.
    """
    solution = case.worked_solutions[0]
    out: list[tuple[str, WorkedSolution] | None] = []
    quantities = [step for step in solution.steps if isinstance(step.result, Quantity)]
    for step in quantities[:2]:
        result = step.result
        assert isinstance(result, Quantity)
        magnitude = Fraction(str(result.magnitude))
        if magnitude:
            out.append(
                _canonical_negative(
                    case,
                    f"sign-flip:{step.id}",
                    _replace_step(
                        solution, replace(step, result=replace(result, magnitude=-result.magnitude))
                    ),
                )
            )
        out.append(
            _canonical_negative(
                case,
                f"magnitude:{step.id}",
                _replace_step(
                    solution,
                    replace(
                        step,
                        result=replace(
                            result, magnitude=float(magnitude * Fraction(11, 10) + Fraction(1, 7))
                        ),
                    ),
                ),
            )
        )
        other_units = [
            item.value.unit
            for item in case.task.inputs
            if isinstance(item.value, Quantity) and item.value.unit != result.unit
        ]
        if other_units:
            out.append(
                _canonical_negative(
                    case,
                    f"unit:{step.id}",
                    _replace_step(
                        solution, replace(step, result=replace(result, unit=other_units[0]))
                    ),
                )
            )
    assumed = [step for step in solution.steps if step.assumption_ids]
    if assumed:
        stripped = WorkedSolution(
            solution.task_hash,
            tuple(replace(step, assumption_ids=()) for step in solution.steps),
            solution.endpoints,
            solution.claims,
        )
        out.append(_canonical_negative(case, "missing-assumptions", stripped))
    requests = {request.id: request for request in case.task.claims}
    support = tuple(step.id for step in solution.steps[-1:])
    for claim in solution.claims:
        if claim.refusal is not None:
            # Over-claim: drop the refusal, supporting at the requested level if none was.
            over = (
                replace(claim, refusal=None)
                if claim.supported_level is not None
                else ClaimResponse(
                    claim.id,
                    requests[claim.id].level,
                    "The stated evidence establishes the requested claim.",
                    support,
                )
            )
            out.append(
                _canonical_negative(case, f"over-claim:{claim.id}", _replace_claim(solution, over))
            )
        else:
            refusal = _refusal(
                case.task,
                claim.id,
                RefusalStatus.REFUSED,
                RefusalClass.UNCERTAINTY_LIMITS_CLAIM,
                RefusalReasonCode.UNCERTAINTY_INADEQUATE,
                "applicable evidence",
                "Nothing further can be safely described.",
            )
            out.append(
                _canonical_negative(
                    case,
                    f"over-refusal:{claim.id}",
                    _replace_claim(solution, ClaimResponse(claim.id, refusal=refusal)),
                )
            )
    out.extend(_transplants(case, sibling))
    return tuple(item for item in out if item is not None)


def _transplants(
    case: Environment, sibling: Environment
) -> list[tuple[str, WorkedSolution] | None]:
    solution, other = case.worked_solutions[0], sibling.worked_solutions[0]
    out: list[tuple[str, WorkedSolution] | None] = []
    theirs = {claim.id: claim for claim in other.claims}
    for claim in solution.claims:
        donor = theirs.get(claim.id)
        if donor is not None:
            # The sibling's whole claim decision, rebound to this task's refusal identity.
            moved = ClaimResponse(
                claim.id,
                donor.supported_level,
                donor.statement,
                donor.support_ids,
                None
                if donor.refusal is None
                else replace(
                    donor.refusal,
                    refusal_id=InstanceIdentifier("refusal", f"{case.task.id}/{claim.id}"),
                ),
            )
            if moved == claim:
                continue  # identical decisions, including refusal class and codes
            out.append(
                _canonical_negative(
                    case, f"claim-transplant:{claim.id}", _replace_claim(solution, moved)
                )
            )
    donor_steps = {step.id: step for step in other.steps}
    for step in solution.steps:
        donor_step = donor_steps.get(step.id)
        if donor_step is not None and donor_step.result != step.result:
            # The sibling's conclusion for this step, e.g. a computed rise where it is
            # unidentified (over-claim) or a refusal finding where it is identified.
            out.append(
                _canonical_negative(
                    case, f"step-transplant:{step.id}", _replace_step(solution, donor_step)
                )
            )
    return out


def _replace_step(solution: WorkedSolution, new: object) -> WorkedSolution:
    steps = tuple(new if step.id == new.id else step for step in solution.steps)  # type: ignore[attr-defined]
    return WorkedSolution(solution.task_hash, steps, solution.endpoints, solution.claims)  # type: ignore[arg-type]


def _replace_claim(solution: WorkedSolution, new: ClaimResponse) -> WorkedSolution:
    claims = tuple(new if claim.id == new.id else claim for claim in solution.claims)
    return WorkedSolution(solution.task_hash, solution.steps, solution.endpoints, claims)


def subtree_shapes(case: Environment, solution: WorkedSolution) -> frozenset[str]:
    """Every step's derivation subtree, with step names positional and input names abstracted
    to their units; numeric values are excluded."""
    from dynamislm.serialization import canonical_data

    units = {
        item.id: item.value.unit.identifier.stable_id
        if isinstance(item.value, Quantity)
        else type(item.value).__name__
        for item in case.task.inputs
    }
    by_id = {step.id: step for step in solution.steps}
    memo: dict[str, tuple[object, ...]] = {}

    def visit(step_id: str) -> tuple[object, ...]:
        if step_id in memo:
            return memo[step_id]
        step = by_id[step_id]
        bindings = {key: position for position, key in enumerate(step.dependencies)}

        def normalize(value: object) -> object:
            if isinstance(value, str):
                if value in bindings:
                    return ("prior", bindings[value])
                return ("input", units[value]) if value in units else value
            if isinstance(value, list):
                return [normalize(item) for item in value]
            if isinstance(value, dict):
                return {key: normalize(item) for key, item in value.items()}
            return value

        shape = (
            step.kind.value,
            type(step.result).__name__,
            normalize(canonical_data(step.expression)),
            tuple(visit(parent) for parent in step.dependencies),
        )
        memo[step_id] = shape
        return shape

    return frozenset(json.dumps(visit(step.id), sort_keys=True) for step in solution.steps)


def check_family(spec: FamilySpec) -> Counter[str]:
    """Per-family checks: identity, verification, decisions, lineages and negatives."""
    from projects.reason.representation import compact_targets, steps_first_targets
    from projects.reason.supervision import _template

    if {spec.name, spec.archetype} & RESERVED_NAMES:
        raise ValueError(f"{spec.name} reuses a sealed qualification name")
    if spec.domain not in DOMAINS or spec.split not in TARGETS:
        raise ValueError(f"{spec.name} has an unknown domain or split")
    if spec.junction is not None and spec.junction not in spec.primitives:
        raise ValueError(f"{spec.name} junction must be one of its primitives")
    first, second = spec.lineages
    if first.template == second.template or first.cluster == second.cluster:
        raise ValueError(f"{spec.name} lineages must differ in cluster and question template")
    if abs(first.seed - second.seed) < 2:
        raise ValueError(f"{spec.name} seed lineages overlap")
    templates = [
        {
            _template(case.task.question)
            for case in family_cases(spec)
            if case.scenario.cluster == lineage.cluster
        }
        for lineage in spec.lineages
    ]
    if templates[0] & templates[1]:
        raise ValueError(f"{spec.name} clusters share a normalized question template")
    negatives: Counter[str] = Counter()
    for lineage in spec.lineages:

        def get(cf: bool, numeric: bool, lineage: Lineage = lineage) -> Environment:
            return generate(spec.name, lineage.cluster, cf, numeric)

        for numeric in (False, True):
            base, counterfactual = get(False, numeric), get(True, numeric)
            if decision_signature(base) == decision_signature(counterfactual):
                raise ValueError(f"{base.task.id}: counterfactual does not change the decision")
            for case, sibling in ((base, counterfactual), (counterfactual, base)):
                for solution in case.worked_solutions:
                    verify_pilot_case(case, solution)
                    steps_first_targets(solution)
                    compact_targets(solution)
                for label, negative in adversarial_negatives(case, sibling):
                    try:
                        verify_pilot_case(case, negative)
                    except (ValueError, ArithmeticError):
                        negatives[label.split(":")[0]] += 1
                        continue
                    raise ValueError(f"{case.task.id}: negative {label} verified")
        for cf in (False, True):
            if decision_signature(get(cf, False)) != decision_signature(get(cf, True)):
                raise ValueError(
                    f"{spec.name}/{lineage.cluster}: numerical descendant changes decision"
                )
            if get(cf, False).task.inputs == get(cf, True).task.inputs:
                raise ValueError(f"{spec.name}/{lineage.cluster}: descendant repeats its parent")
    if not any(label == "step-transplant" or label == "claim-transplant" for label in negatives):
        raise ValueError(f"{spec.name}: no sibling transplant negative was generated")
    return negatives


def audit_pilot() -> dict[str, object]:
    """Run every mechanical curriculum audit; any violation raises ValueError."""
    from projects.reason.supervision import (
        Partition,
        _audit_shortcuts,
        _shape,
        audit_isolation,
    )
    from projects.reason.supervision_structures import development_cases, training_cases

    families = pilot_families()
    report: dict[str, object] = {"version": PILOT_VERSION}
    # Allocation.
    allocation = {}
    for split, target in TARGETS.items():
        members = [spec for spec in families if spec.split == split]
        cases = [case for spec in members for case in family_cases(spec)]
        actual = {
            "families": len(members),
            "clusters": len({case.scenario.cluster for case in cases}),
            "examples": len(cases),
        }
        if actual != target:
            raise ValueError(f"{split} allocation {actual} differs from target {target}")
        allocation[split] = actual
    compositional = [spec for spec in families if spec.junction is not None]
    if len(compositional) != COMPOSITIONAL_DEVELOPMENT_FAMILIES or any(
        spec.split != "development" for spec in compositional
    ):
        raise ValueError("expected exactly two held-out compositional development families")
    for domain in DOMAINS:
        members = [spec for spec in families if spec.domain == domain and spec.junction is None]
        splits = Counter(spec.split for spec in members)
        if splits != Counter({"train": 2, "development": 1}):
            raise ValueError(f"domain {domain} needs two training and one development family")
    report["allocation"] = allocation
    # Global lineage uniqueness and reserve separation.
    clusters: set[str] = set()
    seeds: set[int] = set()
    for spec in families:
        for lineage in spec.lineages:
            if lineage.cluster in clusters:
                raise ValueError(f"cluster {lineage.cluster} reused")
            clusters.add(lineage.cluster)
            if {lineage.seed, lineage.seed + 1} & seeds:
                raise ValueError(f"seed lineage {lineage.seed} overlaps another lineage")
            seeds.update({lineage.seed, lineage.seed + 1})
    # Held-out compositional junctions.
    trained = set().union(*(spec.primitives for spec in families if spec.split == "train"))
    for spec in compositional:
        assert spec.junction is not None
        if spec.junction in trained:
            raise ValueError(f"held-out junction {spec.junction} appears in training")
        if not (spec.primitives - {spec.junction}) <= trained:
            raise ValueError(f"{spec.name} composes primitives that are not trained")
    # Verification, decisions and adversarial negatives.
    negatives: Counter[str] = Counter()
    for spec in families:
        negatives.update(check_family(spec))
    report["adversarial_negatives_rejected"] = dict(sorted(negatives.items()))
    # Split isolation together with the historical C04 public partitions.
    train = Partition("train", (*training_cases(), *pilot_cases("train")))
    dev = Partition("development", (*development_cases(), *pilot_cases("development")))
    audit_isolation((train, dev))
    train_shapes = {_shape(case.worked_solutions[0]) for case in train.cases}
    dev_shapes = {_shape(case.worked_solutions[0]) for case in dev.cases}
    if train_shapes & dev_shapes:
        raise ValueError("verified derivation shape overlaps across splits")
    # Held-out junctions, mechanically: every compositional solution contains a derivation
    # subtree (input names abstracted to their units) that no training solution contains.
    trained_subtrees = {
        shape for case in train.cases for shape in subtree_shapes(case, case.worked_solutions[0])
    }
    novel = {}
    for spec in compositional:
        for case in family_cases(spec):
            fresh = subtree_shapes(case, case.worked_solutions[0]) - trained_subtrees
            if not fresh:
                raise ValueError(f"{case.task.id}: no derivation subtree is new to training")
            novel[case.task.id] = len(fresh)
    report["compositional_novel_subtrees"] = novel

    # Numerical leakage: no development case reuses training givens or answers in full.
    def givens(case: Environment) -> tuple[object, ...]:
        return tuple(
            sorted(
                (item.value.unit.identifier.stable_id, Fraction(str(item.value.magnitude)))
                for item in case.task.inputs
                if isinstance(item.value, Quantity)
            )
        )

    def answers(case: Environment) -> tuple[object, ...]:
        return tuple(
            sorted(
                (item.expected.unit.identifier.stable_id, Fraction(str(item.expected.magnitude)))
                for item in case.reference.endpoints
                if isinstance(item.expected, Quantity)
            )
        )

    train_givens = {givens(case) for case in train.cases}
    train_answers = {answers(case) for case in train.cases if answers(case)}
    leaked = [
        case.task.id
        for case in dev.cases
        if givens(case) in train_givens or (answers(case) and answers(case) in train_answers)
    ]
    if leaked:
        raise ValueError(f"numerical leakage into development: {', '.join(leaked)}")
    # Single-value coincidences are reported, not forbidden: the full-tuple rule above is the
    # blocking criterion.
    train_values = {value for case in train.cases for value in answers(case)}
    report["numerical_overlap"] = {
        "blocking_rule": "no development case repeats a training case's full givens or answers",
        "development_cases_sharing_an_endpoint_value": sorted(
            case.task.id for case in dev.cases if set(answers(case)) & train_values
        ),
    }
    # Shortcut and balance audits, per domain and split.
    shortcuts: dict[str, object] = {}
    balance: dict[str, object] = {}
    for split in ("train", "development"):
        by_domain: dict[int, list[Environment]] = defaultdict(list)
        for spec in families:
            if spec.split == split:
                by_domain[spec.domain].extend(family_cases(spec))
        for domain, cases in sorted(by_domain.items()):
            shortcuts[f"{split}/domain-{domain}"] = _audit_shortcuts(tuple(cases))
            decisions = Counter(decision_signature(case) for case in cases)
            if max(decisions.values()) * 2 > len(cases):
                raise ValueError(f"{split} domain {domain}: one decision covers most examples")
            refusals = sum(
                any(claim.refusal is not None for claim in case.worked_solutions[0].claims)
                for case in cases
            )
            balance[f"{split}/domain-{domain}"] = {
                "examples": len(cases),
                "distinct_decisions": len(decisions),
                "largest_decision_share": f"{max(decisions.values())}/{len(cases)}",
                "examples_with_refusal": refusals,
            }
    report["shortcut_audit"] = shortcuts
    report["label_balance"] = balance
    report["registry_digest"] = pilot_registry().digest
    report["development_registry_digest"] = pilot_registry("development").digest
    report["scope"] = (
        "deterministic generator audit; not shortcut absence, reserve isolation or model "
        "performance. Reserve isolation needs the custodian-run check."
    )
    return report
