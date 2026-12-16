"""Generator-registered counterfactual groups and the prospective all-groups outcome.

The legacy C08 statistics in ``evaluation_statistics`` derive counterfactual groups from a
hard-coded size table keyed ``family/seed`` and report groups with non-complete members as
unobserved. That behavior is preserved unchanged for historical results.

This module adds a separate, prospective outcome for new families:

* Groups are declared by the generator that produced their members, never by hand, and are
  identified by ``family / cluster / base instance`` so independently generated clusters of
  one family cannot collide.
* Membership is frozen in a registry whose digest must be supplied before scoring.
* The denominator is every registered group. A group passes only when every registered
  member is present, complete and jointly correct. Missing, incomplete, malformed,
  truncated, unscored and receipt-invalid members fail their group, and groups with no
  evaluated member at all count as failed.
* Paired inference uses the family as the unit, with clusters nested within families.

Nothing here interprets model responses; rows carry already-scored outcomes.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction

from projects.reason.evaluation_statistics import EvaluationRow

REGISTRY_VERSION = "reason-counterfactual-registry/1.0.0"
PROSPECTIVE_VERSION = "reason-prospective-counterfactual/1.0.0"
PRIMARY_GROUP_OUTCOME = "final_answer_joint_correctness"
MEMBER_CATEGORIES = frozenset({"missing", "noncomplete", "unscored", "incorrect", "correct"})
# Allowlist of row statuses that may count as a complete member; every other status fails.
# ``rejected`` keeps a complete, scored response whose worked derivation failed C03 checks. The
# final-answer outcome is scored independently by C08 and answer-only arms never face that
# check, so for arm parity it counts as complete here; derivation validity is the separate
# worked-correctness outcome. Rejections without a response are scored incomplete upstream.
COMPLETE_STATUSES = frozenset({"complete", "verified", "answer-only", "refusal", "rejected"})
# Below this many families the percentile interval is degenerate and is not reported.
MIN_BOOTSTRAP_FAMILIES = 5
_SEPARATOR = "/"


def _identifier(value: object, name: str) -> str:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a nonempty string without surrounding whitespace")
    if _SEPARATOR in value:
        raise ValueError(f"{name} must not contain {_SEPARATOR!r}")
    return value


@dataclass(frozen=True, slots=True, order=True)
class GroupKey:
    """Identity of one counterfactual group: its family, cluster lineage and base instance."""

    family: str
    cluster: str
    base_instance: str

    def __post_init__(self) -> None:
        _identifier(self.family, "family")
        _identifier(self.cluster, "cluster")
        _identifier(self.base_instance, "base_instance")

    @property
    def label(self) -> str:
        return _SEPARATOR.join((self.family, self.cluster, self.base_instance))


@dataclass(frozen=True, slots=True)
class GroupDeclaration:
    """A generator's declaration of one counterfactual group and its exact members."""

    key: GroupKey
    contract: str
    members: tuple[str, ...]
    generator: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, GroupKey):
            raise ValueError("group key must be a GroupKey")
        if type(self.contract) is not str or not self.contract.strip():
            raise ValueError("group contract must be nonempty")
        if type(self.generator) is not str or not self.generator.strip():
            raise ValueError("group generator identity must be nonempty")
        if type(self.members) is not tuple or any(
            type(member) is not str or not member.strip() for member in self.members
        ):
            raise ValueError("group members must be a tuple of nonempty case identifiers")
        if len(set(self.members)) != len(self.members):
            raise ValueError(f"duplicate member in group {self.key.label}")
        if len(self.members) < 2:
            raise ValueError(f"counterfactual group {self.key.label} needs at least two members")
        if self.key.base_instance not in self.members:
            raise ValueError(f"group {self.key.label} does not contain its base instance")


@dataclass(frozen=True, slots=True)
class CounterfactualRegistry:
    """Frozen, collision-free group membership, fixed before any evaluation."""

    groups: tuple[GroupDeclaration, ...]
    # Cases of non-legacy families explicitly declared to have no counterfactual sibling.
    ungrouped: tuple[str, ...] = ()
    version: str = REGISTRY_VERSION
    _index: dict[str, GroupDeclaration] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        if self.version != REGISTRY_VERSION:
            raise ValueError("unsupported counterfactual registry version")
        if type(self.groups) is not tuple or any(
            type(group) is not GroupDeclaration for group in self.groups
        ):
            raise ValueError("registry groups must be a tuple of GroupDeclarations")
        if not self.groups:
            raise ValueError("a counterfactual registry needs at least one group")
        if type(self.ungrouped) is not tuple or any(
            type(item) is not str or not item.strip() for item in self.ungrouped
        ):
            raise ValueError("ungrouped cases must be a tuple of nonempty case identifiers")
        if list(self.ungrouped) != sorted(set(self.ungrouped)):
            raise ValueError("ungrouped cases must be unique and sorted")
        keys = [group.key for group in self.groups]
        if keys != sorted(keys):
            raise ValueError("registry groups must be in key order")
        labels: set[str] = set()
        owners: dict[str, str] = {}
        for group in self.groups:
            if group.key.label in labels:
                raise ValueError(f"colliding counterfactual group {group.key.label}")
            labels.add(group.key.label)
            for member in group.members:
                if member in owners:
                    raise ValueError(
                        f"case {member} is registered in both {owners[member]} "
                        f"and {group.key.label}"
                    )
                owners[member] = group.key.label
        overlap = sorted(set(self.ungrouped) & owners.keys())
        if overlap:
            raise ValueError(f"cases both grouped and ungrouped: {', '.join(overlap)}")
        index = {member: group for group in self.groups for member in group.members}
        object.__setattr__(self, "_index", index)

    @property
    def digest(self) -> str:
        payload = {
            "version": self.version,
            "groups": [
                {
                    "family": group.key.family,
                    "cluster": group.key.cluster,
                    "base_instance": group.key.base_instance,
                    "contract": group.contract,
                    "generator": group.generator,
                    "members": sorted(group.members),
                }
                for group in self.groups
            ],
            "ungrouped": list(self.ungrouped),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(encoded.encode("ascii")).hexdigest()

    @property
    def member_index(self) -> Mapping[str, GroupDeclaration]:
        return dict(self._index)

    def group_of(self, case_id: str) -> GroupDeclaration | None:
        return self._index.get(case_id)

    def group(self, label: str) -> GroupDeclaration:
        for group in self.groups:
            if group.key.label == label:
                return group
        raise KeyError(label)


def register_counterfactual_groups(
    declarations: Iterable[GroupDeclaration], ungrouped: Iterable[str] = ()
) -> CounterfactualRegistry:
    """Freeze generator declarations into a registry; duplicates and overlaps fail closed."""
    items = tuple(declarations)
    if any(not isinstance(item, GroupDeclaration) for item in items):
        raise ValueError("registry entries must be generator GroupDeclarations")
    labels = [item.key.label for item in items]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise ValueError(f"colliding counterfactual groups: {', '.join(duplicates)}")
    singles = tuple(ungrouped)
    if len(set(singles)) != len(singles):
        raise ValueError("duplicate ungrouped case")
    return CounterfactualRegistry(
        tuple(sorted(items, key=lambda item: item.key)), tuple(sorted(singles))
    )


@dataclass(frozen=True, slots=True)
class MemberOutcome:
    """``category`` is a closed classification; ``status`` is the raw observed row status."""

    case_id: str
    status: str
    correct: bool
    category: str

    def __post_init__(self) -> None:
        if self.category not in MEMBER_CATEGORIES:
            raise ValueError(f"unknown member category {self.category}")
        if self.correct != (self.category == "correct"):
            raise ValueError("member correctness must agree with its category")


@dataclass(frozen=True, slots=True)
class GroupOutcome:
    key: GroupKey
    contract: str
    passed: bool
    reason: str
    members: tuple[MemberOutcome, ...]


@dataclass(frozen=True, slots=True)
class ProspectiveCounterfactualOutcome:
    """Prospective co-primary outcome: passing groups over all registered groups."""

    arm: str
    registry_digest: str
    outcome: str
    registered_groups: int
    passing_groups: int
    absent_groups: int
    groups_with_missing_members: int
    groups_with_noncomplete_members: int
    groups_with_incorrect_members: int
    groups: tuple[GroupOutcome, ...]
    version: str = PROSPECTIVE_VERSION

    @property
    def rate(self) -> float:
        return self.passing_groups / self.registered_groups


def _member_outcome(row: EvaluationRow | None, case_id: str, outcome: str) -> MemberOutcome:
    if row is None:
        return MemberOutcome(case_id, "missing", False, "missing")
    # A row without the declared outcome is a schema error, not a model failure: fail closed.
    value = dict(row.outcomes).get(outcome, "undeclared")
    if value == "undeclared":
        raise ValueError(f"row {case_id} does not declare the {outcome} outcome")
    if not row.completed or row.outcome_status not in COMPLETE_STATUSES:
        # Keep the observed failure status; a "complete" status on an incomplete row is relabeled.
        status = "incomplete" if row.outcome_status in COMPLETE_STATUSES else row.outcome_status
        return MemberOutcome(case_id, status, False, "noncomplete")
    if value is None:
        return MemberOutcome(case_id, row.outcome_status, False, "unscored")
    if value != (1, 1):
        return MemberOutcome(case_id, row.outcome_status, False, "incorrect")
    return MemberOutcome(case_id, row.outcome_status, True, "correct")


def _arm_rows(rows: Iterable[EvaluationRow], arm: str) -> dict[str, EvaluationRow]:
    selected: dict[str, EvaluationRow] = {}
    for row in rows:
        if not isinstance(row, EvaluationRow):
            raise ValueError("expected scored EvaluationRow values")
        if row.arm != arm:
            continue
        if row.case_id in selected:
            raise ValueError(f"duplicate row for case {row.case_id} in arm {arm}")
        selected[row.case_id] = row
    return selected


def score_prospective_counterfactuals(
    registry: CounterfactualRegistry,
    rows: Iterable[EvaluationRow],
    *,
    arm: str,
    expected_digest: str,
    outcome: str = PRIMARY_GROUP_OUTCOME,
) -> ProspectiveCounterfactualOutcome:
    """Score every registered group for one arm; nothing registered may leave the denominator.

    Rows carry no family, so this checks each member's cluster only. ``compare_registered``
    additionally checks every member's scenario family and cluster against its group key
    over a frozen inventory; use it for any decisional comparison.
    """
    if not isinstance(registry, CounterfactualRegistry):
        raise ValueError("expected a frozen CounterfactualRegistry")
    if expected_digest != registry.digest:
        raise ValueError("counterfactual registry does not match the frozen digest")
    if not arm:
        raise ValueError("arm must be nonempty")
    by_case = _arm_rows(rows, arm)
    results: list[GroupOutcome] = []
    for group in registry.groups:
        members: list[MemberOutcome] = []
        for case_id in sorted(group.members):
            row = by_case.get(case_id)
            if row is not None and row.cluster_id != group.key.cluster:
                raise ValueError(
                    f"row {case_id} names cluster {row.cluster_id}, "
                    f"registered as {group.key.cluster}"
                )
            members.append(_member_outcome(row, case_id, outcome))
        # Reasons come only from closed categories; raw statuses can never decide a pass.
        categories = {member.category for member in members}
        if categories == {"missing"}:
            reason = "absent"
        elif "missing" in categories:
            reason = "missing-member"
        elif categories & {"noncomplete", "unscored"}:
            reason = "noncomplete-member"
        elif "incorrect" in categories:
            reason = "incorrect-member"
        else:
            reason = "pass"
        if (reason == "pass") != all(member.correct for member in members):
            raise ValueError("group pass must equal all members correct")
        results.append(
            GroupOutcome(group.key, group.contract, reason == "pass", reason, tuple(members))
        )
    reasons = [item.reason for item in results]
    return ProspectiveCounterfactualOutcome(
        arm=arm,
        registry_digest=registry.digest,
        outcome=outcome,
        registered_groups=len(results),
        passing_groups=reasons.count("pass"),
        absent_groups=reasons.count("absent"),
        groups_with_missing_members=reasons.count("missing-member"),
        groups_with_noncomplete_members=reasons.count("noncomplete-member"),
        groups_with_incorrect_members=reasons.count("incorrect-member"),
        groups=tuple(results),
    )


# --- Family-level paired inference with clusters nested within families -------------------


@dataclass(frozen=True, slots=True)
class UnitOutcome:
    """One scored unit (a group or a case) located in its family and cluster."""

    family: str
    cluster: str
    unit: str
    success: bool


@dataclass(frozen=True, slots=True)
class FamilyDifference:
    """Exact rates: cluster means within family, so ties are never lost to rounding."""

    family: str
    clusters: int
    units: int
    control_rate: Fraction
    treatment_rate: Fraction
    difference: Fraction


@dataclass(frozen=True, slots=True)
class NestedPairedSummary:
    """Paired family-level contrast; clusters are averaged within family before families.

    Signs, ties and the sign test use exact rational rates. The bootstrap interval is
    descriptive only and is omitted below ``MIN_BOOTSTRAP_FAMILIES`` families.
    """

    families: tuple[FamilyDifference, ...]
    control_units_passed: int
    treatment_units_passed: int
    units: int
    mean_family_difference: Fraction
    families_favoring_treatment: int
    families_favoring_control: int
    tied_families: int
    sign_test_p_two_sided: float
    family_bootstrap_ci95: tuple[float, float] | None


def group_units(outcome: ProspectiveCounterfactualOutcome) -> tuple[UnitOutcome, ...]:
    return tuple(
        UnitOutcome(item.key.family, item.key.cluster, item.key.label, item.passed)
        for item in outcome.groups
    )


def case_units(
    inventory: Mapping[str, tuple[str, str]],
    rows: Iterable[EvaluationRow],
    *,
    arm: str,
    outcome: str = PRIMARY_GROUP_OUTCOME,
) -> tuple[UnitOutcome, ...]:
    """Per-case primary outcome over a frozen inventory; absent or noncomplete cases fail.

    ``inventory`` maps each case identifier to its ``(family, cluster)``.
    """
    if not inventory:
        raise ValueError("case inventory must be nonempty")
    by_case = _arm_rows(rows, arm)
    unexpected = sorted(by_case.keys() - inventory.keys())
    if unexpected:
        raise ValueError(f"rows outside the frozen inventory: {', '.join(unexpected)}")
    units = []
    for case_id, (family, cluster) in sorted(inventory.items()):
        row = by_case.get(case_id)
        if row is not None and row.cluster_id != cluster:
            raise ValueError(f"row {case_id} names cluster {row.cluster_id}, expected {cluster}")
        units.append(
            UnitOutcome(family, cluster, case_id, _member_outcome(row, case_id, outcome).correct)
        )
    return tuple(units)


def sign_test_two_sided(positive: int, negative: int) -> float:
    """Exact two-sided binomial sign test with ties already excluded."""
    if positive < 0 or negative < 0:
        raise ValueError("counts must be nonnegative")
    n = positive + negative
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(positive, negative) + 1))
    return min(1.0, 2 * tail / float(2**n))


def nested_family_paired(
    control: Iterable[UnitOutcome],
    treatment: Iterable[UnitOutcome],
    *,
    bootstrap_replicates: int = 4000,
    seed: int = 943,
) -> NestedPairedSummary:
    """Compare two arms on identical units; the family is the inferential unit."""
    if bootstrap_replicates < 100:
        raise ValueError("bootstrap_replicates must be at least 100")
    left_items, right_items = tuple(control), tuple(treatment)
    left = {item.unit: item for item in left_items}
    right = {item.unit: item for item in right_items}
    if len(left) != len(left_items) or len(right) != len(right_items):
        raise ValueError("duplicate unit identifiers in paired family inference")
    if not left or left.keys() != right.keys():
        raise ValueError("paired family inference requires identical nonempty unit sets")
    nested: dict[str, dict[str, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    for unit, item in left.items():
        other = right[unit]
        if (item.family, item.cluster) != (other.family, other.cluster):
            raise ValueError(f"unit {unit} is located differently across arms")
        nested[item.family][item.cluster].append((int(item.success), int(other.success)))

    families: list[FamilyDifference] = []
    per_family_clusters: list[list[tuple[Fraction, Fraction]]] = []
    for family, clusters in sorted(nested.items()):
        means = [
            (
                Fraction(sum(c for c, _ in values), len(values)),
                Fraction(sum(t for _, t in values), len(values)),
            )
            for _, values in sorted(clusters.items())
        ]
        per_family_clusters.append(means)
        control_rate = sum((c for c, _ in means), Fraction(0)) / len(means)
        treatment_rate = sum((t for _, t in means), Fraction(0)) / len(means)
        families.append(
            FamilyDifference(
                family,
                len(means),
                sum(len(values) for values in clusters.values()),
                control_rate,
                treatment_rate,
                treatment_rate - control_rate,
            )
        )
    differences = [item.difference for item in families]
    positive = sum(value > 0 for value in differences)
    negative = sum(value < 0 for value in differences)
    interval = None
    if len(families) >= MIN_BOOTSTRAP_FAMILIES:
        rng = random.Random(seed)
        float_clusters = [[float(t - c) for c, t in means] for means in per_family_clusters]
        samples = []
        for _ in range(bootstrap_replicates):
            total = 0.0
            for _ in families:
                cluster_differences = rng.choice(float_clusters)
                drawn = [rng.choice(cluster_differences) for _ in cluster_differences]
                total += sum(drawn) / len(drawn)
            samples.append(total / len(families))
        samples.sort()
        interval = (
            samples[math.floor(0.025 * (bootstrap_replicates - 1))],
            samples[math.ceil(0.975 * (bootstrap_replicates - 1))],
        )
    return NestedPairedSummary(
        families=tuple(families),
        control_units_passed=sum(item.success for item in left.values()),
        treatment_units_passed=sum(item.success for item in right.values()),
        units=len(left),
        mean_family_difference=sum(differences, Fraction(0)) / len(differences),
        families_favoring_treatment=positive,
        families_favoring_control=negative,
        tied_families=len(differences) - positive - negative,
        sign_test_p_two_sided=sign_test_two_sided(positive, negative),
        family_bootstrap_ci95=interval,
    )


# --- Legacy C02/C04 groups, derived mechanically for comparison only -----------------------

LEGACY_GROUP_SIZES = {"cmj-inverse": 2, "longitudinal": 3, "shared-calibration": 2}


def legacy_declarations(cases: Iterable[object]) -> tuple[GroupDeclaration, ...]:
    """Derive groups for the historical families from their generated scenarios.

    Members share family, cluster and seed lineage; the base instance is the member with no
    intervention. This reproduces, but never replaces, the legacy C08 size table.
    """
    from projects.reason.environments import Environment

    lineages: dict[tuple[str, str, int | None], list[Environment]] = defaultdict(list)
    for case in cases:
        if not isinstance(case, Environment):
            raise ValueError("expected generated Environment cases")
        scenario = case.scenario
        if scenario.family in LEGACY_GROUP_SIZES:
            lineages[(scenario.family, scenario.cluster, scenario.seed)].append(case)
    declarations = []
    for (family, cluster, seed), members in sorted(
        lineages.items(), key=lambda item: (item[0][0], item[0][1], str(item[0][2]))
    ):
        bases = [case for case in members if case.scenario.intervention is None]
        if len(bases) != 1:
            raise ValueError(f"lineage {family}/{cluster}/{seed} needs exactly one base instance")
        declarations.append(
            GroupDeclaration(
                GroupKey(family, cluster, bases[0].task.id),
                family,
                tuple(sorted(case.task.id for case in members)),
                f"{members[0].scenario.version}:seed={seed}",
            )
        )
    return tuple(declarations)
