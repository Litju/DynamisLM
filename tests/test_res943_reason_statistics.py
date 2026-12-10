"""Deterministic public synthetic checks for RES-943 evaluation statistics."""

from __future__ import annotations

from dataclasses import replace

import pytest
from projects.reason.evaluation_statistics import EvaluationRow, summarize_paired

METRICS = ("joint_scientific_correctness", "numeric_relation", "structural_transfer")


def row(
    case: int,
    arm: str,
    *,
    cluster: int | None = None,
    joint: int | None = 1,
    numeric: tuple[int, int] | None = (1, 1),
    structural: tuple[int, int] | None = (1, 1),
    completed: bool = True,
    status: str = "scored",
    group: str | None = None,
    expected: int = 2,
    cf_pass: bool | None = True,
    numeric_group: str | None = None,
    expected_numeric: int = 2,
    numeric_pass: bool | None = True,
) -> EvaluationRow:
    return EvaluationRow(
        case_id=f"case-{case}",
        cluster_id=f"cluster-{cluster if cluster is not None else case // 2}",
        arm=arm,
        strata=(("difficulty", "hard" if case % 2 else "easy"),),
        counterfactual_group=group or f"family-{case // 2}",
        counterfactual_contract="inverse-excitation",
        expected_group_members=expected,
        counterfactual_pass=cf_pass if expected > 1 else None,
        numeric_group=(numeric_group or f"numeric-family-{case // 2}")
        if expected_numeric > 1
        else "",
        expected_numeric_members=expected_numeric if expected_numeric > 1 else 0,
        numeric_pass=numeric_pass if expected_numeric > 1 else None,
        outcomes=tuple(
            sorted(
                (
                    ("joint_scientific_correctness", None if joint is None else (joint, 1)),
                    ("numeric_relation", numeric),
                    ("structural_transfer", structural),
                )
            )
        ),
        outcome_status=status,
        completed=completed,
    )


def test_paired_clustered_metrics_keep_explicit_denominators_and_statuses() -> None:
    rows = []
    for case in range(4):
        for arm in ("base", "candidate"):
            missing = case == 3 and arm == "candidate"
            rows.append(
                row(
                    case,
                    arm,
                    cluster=case // 2,
                    joint=None if missing else (1 if arm == "candidate" else 0),
                    numeric=None if missing else (2, 3),
                    structural=None if missing else ((0, 1) if case == 1 else (1, 1)),
                    completed=not missing,
                    status="truncated" if missing else "scored",
                )
            )
    report = summarize_paired(
        rows, control_arm="base", treatment_arm="candidate", bootstrap_replicates=500
    )
    metrics = dict(report.metrics)
    assert report.rows == 8 and report.cases == 4 and report.clusters == 2
    assert report.incomplete_rows == 1
    assert dict(report.outcome_status_counts) == {"scored": 7, "truncated": 1}
    assert metrics["numeric_relation"].control.rate == metrics["numeric_relation"].treatment.rate
    assert metrics["numeric_relation"].treatment.successes == 6
    assert metrics["numeric_relation"].treatment.denominator == 9
    assert metrics["numeric_relation"].treatment.missing == 1
    assert metrics["numeric_relation"].paired_cases == 3
    # Two clusters, not four cases, determine the resampling unit.
    assert metrics["joint_scientific_correctness"].paired_cluster_difference == 1
    assert metrics["joint_scientific_correctness"].cluster_ci95 == (1, 1)
    structural_easy = next(
        s
        for s in report.structural_by_stratum
        if s.kind == "one_way" and s.strata == (("difficulty", "easy"),)
    )
    assert dict(structural_easy.treatment_metrics)["structural_transfer"].denominator == 2


def test_incomplete_expected_counterfactual_group_is_reported() -> None:
    rows = [
        row(0, arm, cluster=0, group="family-seed-a", expected=2) for arm in ("base", "candidate")
    ]
    # A second independent cluster permits an uncertainty estimate, while the
    # expected group size remains two and flags the absent variant.
    rows.extend(
        row(1, arm, cluster=1, group="family-seed-b", expected=2) for arm in ("base", "candidate")
    )
    report = summarize_paired(
        rows, control_arm="base", treatment_arm="candidate", bootstrap_replicates=500
    )
    assert report.counterfactual_groups_incomplete == 4
    cf_reports = [g for g in report.group_summaries if g.group_kind == "counterfactual"]
    assert all(
        g.groups == 2 and g.incomplete_groups == 2 and g.unobserved_groups == 2 for g in cf_reports
    )


@pytest.mark.parametrize("mutation", ["cluster", "strata", "contract", "group"])
def test_paired_case_metadata_must_match_across_arms(mutation: str) -> None:
    control = row(0, "base")
    treatment = row(0, "candidate")
    if mutation == "cluster":
        treatment = row(0, "candidate", cluster=9)
    elif mutation == "strata":
        treatment = replace(treatment, strata=(("difficulty", "hard"),))
    elif mutation == "contract":
        treatment = replace(treatment, counterfactual_contract="other")
    else:
        treatment = row(0, "candidate", group="other")
    with pytest.raises(ValueError, match="paired metadata mismatch"):
        summarize_paired(
            [control, treatment, row(2, "base"), row(2, "candidate")],
            control_arm="base",
            treatment_arm="candidate",
        )


def test_rejects_unpaired_cases_and_invalid_counts() -> None:
    with pytest.raises(ValueError, match="both arms"):
        summarize_paired(
            [row(0, "base"), row(2, "base"), row(2, "candidate")],
            control_arm="base",
            treatment_arm="candidate",
        )
    with pytest.raises(ValueError, match="invalid success/opportunity"):
        row(4, "base", numeric=(4, 2))


def test_incomplete_attempt_can_keep_observed_failures_and_diagnostics() -> None:
    rows = [
        row(
            0,
            arm,
            joint=0,
            numeric=(0, 2),
            structural=(1, 1),
            completed=False,
            status="malformed",
            cf_pass=None,
            numeric_pass=None,
            expected=2,
            expected_numeric=1,
        )
        for arm in ("base", "candidate")
    ]
    report = summarize_paired(rows, control_arm="base", treatment_arm="candidate")
    metric = dict(report.metrics)["numeric_relation"]
    assert metric.control.successes == 0 and metric.control.denominator == 2
    assert metric.control.missing == 0
    assert dict(report.arm_outcome_status_counts)["base"] == (("malformed", 1),)
    groups = [g for g in report.group_summaries if g.group_kind == "counterfactual"]
    assert all(
        g.groups == 1 and g.incomplete_groups == 1 and g.unobserved_groups == 1 for g in groups
    )


def test_one_cluster_has_point_estimate_without_cluster_interval() -> None:
    rows = [
        row(0, "base", cluster=0, joint=0, expected=1, expected_numeric=1),
        row(0, "candidate", cluster=0, joint=1, expected=1, expected_numeric=1),
    ]
    result = dict(summarize_paired(rows, control_arm="base", treatment_arm="candidate").metrics)[
        "joint_scientific_correctness"
    ]
    assert result.paired_cluster_difference == 1
    assert result.observed_clusters == 1
    assert result.cluster_ci95 is None


def test_reports_one_way_and_exact_cross_strata() -> None:
    rows = []
    for case, strata in enumerate(
        (
            (("difficulty", "easy"), ("family", "linear")),
            (("difficulty", "hard"), ("family", "linear")),
        )
    ):
        for arm in ("base", "candidate"):
            rows.append(
                replace(row(case, arm, cluster=case, expected=1, expected_numeric=1), strata=strata)
            )
    summaries = summarize_paired(
        rows, control_arm="base", treatment_arm="candidate"
    ).structural_by_stratum
    assert {s.kind for s in summaries} == {"one_way", "cross"}
    assert ("cross", (("difficulty", "easy"), ("family", "linear"))) in {
        (s.kind, s.strata) for s in summaries
    }
