"""Paired, cluster-aware summaries for reason evaluation outcomes.

Rows contain only already-scored outcomes. This module does not interpret model
responses or define scientific scoring rules.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EvaluationRow:
    case_id: str
    cluster_id: str
    arm: str
    strata: tuple[tuple[str, str], ...]
    counterfactual_group: str
    counterfactual_contract: str
    expected_group_members: int
    counterfactual_pass: bool | None
    numeric_group: str
    expected_numeric_members: int
    numeric_pass: bool | None
    outcomes: tuple[tuple[str, tuple[int, int] | None], ...]
    outcome_status: str = "scored"
    completed: bool = True
    transport_status: str | None = None
    receipt_failure_stage: str | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "case_id",
            "cluster_id",
            "arm",
            "counterfactual_group",
            "counterfactual_contract",
        ):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must be nonempty")
        if tuple(sorted(self.strata)) != self.strata or len(dict(self.strata)) != len(self.strata):
            raise ValueError("strata must have unique keys in sorted order")
        if any(not key or not value for key, value in self.strata):
            raise ValueError("strata keys and values must be nonempty")
        if tuple(sorted(self.outcomes)) != self.outcomes or len(dict(self.outcomes)) != len(
            self.outcomes
        ):
            raise ValueError("outcomes must have unique names in sorted order")
        if any(not name for name, _ in self.outcomes) or not self.outcome_status:
            raise ValueError("outcome names and status must be nonempty")
        for name, value in self.outcomes:
            if value is not None and (
                len(value) != 2
                or any(type(count) is not int for count in value)
                or value[0] < 0
                or value[1] <= 0
                or value[0] > value[1]
            ):
                raise ValueError(f"invalid success/opportunity counts for {name}")
            if name == "joint_scientific_correctness" and value is not None and value[1] != 1:
                raise ValueError("joint_scientific_correctness must be a 0/1 case outcome")
        if self.expected_group_members < 1:
            raise ValueError("expected_group_members must be positive")
        if self.expected_group_members == 1 and self.counterfactual_pass is not None:
            raise ValueError("counterfactual scoring requires at least two cases")
        if self.numeric_group and self.expected_numeric_members < 2:
            raise ValueError("numerical robustness requires at least two cases")
        if not self.numeric_group and (
            self.expected_numeric_members or self.numeric_pass is not None
        ):
            raise ValueError("inapplicable numerical robustness group carries a result")


@dataclass(frozen=True, slots=True)
class MetricSummary:
    successes: int
    denominator: int
    missing: int
    cases_observed: int

    @property
    def rate(self) -> float | None:
        return self.successes / self.denominator if self.denominator else None


@dataclass(frozen=True, slots=True)
class PairedMetricSummary:
    control: MetricSummary
    treatment: MetricSummary
    paired_cases: int
    paired_cluster_difference: float | None
    cluster_ci95: tuple[float, float] | None
    observed_clusters: int


@dataclass(frozen=True, slots=True)
class StratumSummary:
    kind: str
    strata: tuple[tuple[str, str], ...]
    eligible: int
    control_metrics: tuple[tuple[str, MetricSummary], ...]
    treatment_metrics: tuple[tuple[str, MetricSummary], ...]


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    rows: int
    cases: int
    clusters: int
    incomplete_rows: int
    counterfactual_groups_incomplete: int
    outcome_status_counts: tuple[tuple[str, int], ...]
    arm_outcome_status_counts: tuple[tuple[str, tuple[tuple[str, int], ...]], ...]
    arm_transport_status_counts: tuple[tuple[str, tuple[tuple[str, int], ...]], ...]
    arm_receipt_failure_counts: tuple[tuple[str, tuple[tuple[str, int], ...]], ...]
    metrics: tuple[tuple[str, PairedMetricSummary], ...]
    joint_scientific_correctness_control: MetricSummary
    joint_scientific_correctness_treatment: MetricSummary
    structural_by_stratum: tuple[StratumSummary, ...]
    group_summaries: tuple[GroupSummary, ...]


@dataclass(frozen=True, slots=True)
class GroupSummary:
    arm: str
    group_kind: str
    groups: int
    complete_groups: int
    incomplete_groups: int
    passing_groups: int
    unobserved_groups: int
    unobserved_members: int


def summarize_paired(
    rows: Iterable[EvaluationRow],
    *,
    control_arm: str,
    treatment_arm: str,
    bootstrap_replicates: int = 4000,
    seed: int = 943,
) -> EvaluationSummary:
    """Summarize two arms on the same cases; uncertainty resamples whole clusters."""
    materialized = tuple(rows)
    if not control_arm or not treatment_arm or control_arm == treatment_arm:
        raise ValueError("control_arm and treatment_arm must be distinct nonempty names")
    if bootstrap_replicates < 100:
        raise ValueError("bootstrap_replicates must be at least 100")
    if not materialized:
        raise ValueError("at least one evaluation row is required")
    by_case_arm: dict[tuple[str, str], EvaluationRow] = {}
    for row in materialized:
        key = (row.case_id, row.arm)
        if key in by_case_arm:
            raise ValueError(f"duplicate case and arm: {key}")
        by_case_arm[key] = row
        if row.arm not in (control_arm, treatment_arm):
            raise ValueError(f"unexpected arm: {row.arm}")
    cases = sorted({case for case, _ in by_case_arm})
    if any(
        (case, arm) not in by_case_arm for case in cases for arm in (control_arm, treatment_arm)
    ):
        raise ValueError("paired evaluation requires both arms for every case")
    for case in cases:
        left, right = by_case_arm[(case, control_arm)], by_case_arm[(case, treatment_arm)]
        if (
            left.cluster_id,
            left.strata,
            left.counterfactual_group,
            left.counterfactual_contract,
            left.expected_group_members,
            left.numeric_group,
            left.expected_numeric_members,
        ) != (
            right.cluster_id,
            right.strata,
            right.counterfactual_group,
            right.counterfactual_contract,
            right.expected_group_members,
            right.numeric_group,
            right.expected_numeric_members,
        ):
            raise ValueError(f"paired metadata mismatch for case {case}")
    cluster_ids = sorted({by_case_arm[(case, control_arm)].cluster_id for case in cases})
    schemas = {tuple(name for name, _ in row.outcomes) for row in materialized}
    if len(schemas) != 1:
        raise ValueError("all rows must declare the same outcome metric names")
    metric_names = next(iter(schemas))
    group_summaries = _group_summaries(materialized, control_arm, treatment_arm)

    def metric(name: str) -> PairedMetricSummary:
        control = [by_case_arm[(case, control_arm)] for case in cases]
        treatment = [by_case_arm[(case, treatment_arm)] for case in cases]
        c = _metric([_outcome(row, name) for row in control])
        t = _metric([_outcome(row, name) for row in treatment])
        paired = [
            (
                case,
                _outcome(by_case_arm[(case, control_arm)], name),
                _outcome(by_case_arm[(case, treatment_arm)], name),
            )
            for case in cases
        ]
        valid = [
            (case, tv[0] / tv[1] - cv[0] / cv[1])
            for case, cv, tv in paired
            if cv is not None and tv is not None
        ]
        diffs_by_cluster: dict[str, list[float]] = defaultdict(list)
        for case, diff in valid:
            diffs_by_cluster[by_case_arm[(case, control_arm)].cluster_id].append(diff)
        cluster_diffs = [sum(values) / len(values) for values in diffs_by_cluster.values()]
        if not cluster_diffs:
            return PairedMetricSummary(c, t, len(valid), None, None, 0)
        difference = sum(cluster_diffs) / len(cluster_diffs)
        ci = (
            _cluster_bootstrap_ci(
                diffs_by_cluster, bootstrap_replicates, seed + _stable_offset(name)
            )
            if len(cluster_diffs) >= 2
            else None
        )
        return PairedMetricSummary(c, t, len(valid), difference, ci, len(cluster_diffs))

    if "joint_scientific_correctness" not in metric_names:
        raise ValueError("joint_scientific_correctness must be an explicit declared outcome")
    strata_groups: dict[tuple[str, tuple[tuple[str, str], ...]], list[EvaluationRow]] = defaultdict(
        list
    )
    for case in cases:
        row = by_case_arm[(case, treatment_arm)]
        for item in row.strata:
            strata_groups[("one_way", (item,))].append(row)
        if row.strata:
            strata_groups[("cross", row.strata)].append(row)
    stratum_summaries = tuple(
        StratumSummary(
            kind=kind,
            strata=key,
            eligible=len(group),
            control_metrics=tuple(
                (
                    name,
                    _metric(
                        [_outcome(by_case_arm[(row.case_id, control_arm)], name) for row in group]
                    ),
                )
                for name in metric_names
            ),
            treatment_metrics=tuple(
                (name, _metric([_outcome(row, name) for row in group])) for name in metric_names
            ),
        )
        for (kind, key), group in sorted(strata_groups.items())
    )
    return EvaluationSummary(
        rows=len(materialized),
        cases=len(cases),
        clusters=len(cluster_ids),
        incomplete_rows=sum(not row.completed for row in materialized),
        counterfactual_groups_incomplete=sum(
            group.incomplete_groups
            for group in group_summaries
            if group.group_kind == "counterfactual"
        ),
        outcome_status_counts=tuple(
            sorted(Counter(row.outcome_status for row in materialized).items())
        ),
        arm_outcome_status_counts=_arm_counts(
            materialized, (control_arm, treatment_arm), "outcome_status"
        ),
        arm_transport_status_counts=_arm_counts(
            materialized, (control_arm, treatment_arm), "transport_status"
        ),
        arm_receipt_failure_counts=_arm_counts(
            materialized, (control_arm, treatment_arm), "receipt_failure_stage"
        ),
        metrics=tuple((name, metric(name)) for name in metric_names),
        joint_scientific_correctness_control=_metric(
            [
                _outcome(by_case_arm[(case, control_arm)], "joint_scientific_correctness")
                for case in cases
            ]
        ),
        joint_scientific_correctness_treatment=_metric(
            [
                _outcome(by_case_arm[(case, treatment_arm)], "joint_scientific_correctness")
                for case in cases
            ]
        ),
        structural_by_stratum=stratum_summaries,
        group_summaries=group_summaries,
    )


def _outcome(row: EvaluationRow, name: str) -> tuple[int, int] | None:
    return dict(row.outcomes)[name]


def _arm_counts(
    rows: tuple[EvaluationRow, ...], arms: tuple[str, str], field: str
) -> tuple[tuple[str, tuple[tuple[str, int], ...]], ...]:
    return tuple(
        (
            arm,
            tuple(
                sorted(
                    Counter(
                        value for row in rows if row.arm == arm and (value := getattr(row, field))
                    ).items()
                )
            ),
        )
        for arm in arms
    )


def _group_summaries(
    rows: tuple[EvaluationRow, ...], control_arm: str, treatment_arm: str
) -> tuple[GroupSummary, ...]:
    result: list[GroupSummary] = []
    for arm in (control_arm, treatment_arm):
        for group_kind in ("counterfactual", "numeric"):
            members_by_group: dict[str, list[EvaluationRow]] = defaultdict(list)
            expected_by_group: dict[str, int] = {}
            for row in rows:
                if row.arm != arm:
                    continue
                group = (
                    row.counterfactual_group
                    if group_kind == "counterfactual"
                    else row.numeric_group
                )
                expected = (
                    row.expected_group_members
                    if group_kind == "counterfactual"
                    else row.expected_numeric_members
                )
                if expected < 2:
                    continue
                if group in expected_by_group and expected_by_group[group] != expected:
                    raise ValueError(f"inconsistent expected {group_kind} group size for {group}")
                expected_by_group[group] = expected
                members_by_group[group].append(row)
            complete = passing = unobserved = missing_members = 0
            for group, members in members_by_group.items():
                expected = expected_by_group[group]
                passed = [
                    row.counterfactual_pass if group_kind == "counterfactual" else row.numeric_pass
                    for row in members
                ]
                if len(members) > expected:
                    raise ValueError(f"unexpected members in {group_kind} group {group}")
                is_complete = len(members) == expected and all(
                    value is not None for value in passed
                )
                if is_complete:
                    complete += 1
                    passing += all(value is True for value in passed)
                else:
                    unobserved += 1
                    missing_members += (
                        expected - len(members) + sum(value is None for value in passed)
                    )
            groups = len(members_by_group)
            result.append(
                GroupSummary(
                    arm=arm,
                    group_kind=group_kind,
                    groups=groups,
                    complete_groups=complete,
                    incomplete_groups=groups - complete,
                    passing_groups=passing,
                    unobserved_groups=unobserved,
                    unobserved_members=missing_members,
                )
            )
    return tuple(result)


def _metric(values: list[tuple[int, int] | None]) -> MetricSummary:
    observed = [value for value in values if value is not None]
    return MetricSummary(
        successes=sum(value[0] for value in observed),
        denominator=sum(value[1] for value in observed),
        missing=len(values) - len(observed),
        cases_observed=len(observed),
    )


def _stable_offset(value: str) -> int:
    return sum((index + 1) * ord(char) for index, char in enumerate(value))


def _cluster_bootstrap_ci(
    differences: dict[str, list[float]], replicates: int, seed: int
) -> tuple[float, float]:
    """Percentile interval from resampling cluster means, with fixed PRNG seed."""
    cluster_means = [sum(values) / len(values) for values in differences.values() if values]
    rng = random.Random(seed)
    samples = sorted(
        sum(rng.choice(cluster_means) for _ in cluster_means) / len(cluster_means)
        for _ in range(replicates)
    )
    low = samples[math.floor(0.025 * (replicates - 1))]
    high = samples[math.ceil(0.975 * (replicates - 1))]
    return (low, high)
