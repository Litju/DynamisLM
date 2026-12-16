"""Adversarial checks for generator-registered counterfactual groups (RES-947 C08 repair)."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from fractions import Fraction

import pytest
from projects.reason.counterfactual_groups import (
    LEGACY_GROUP_SIZES,
    CounterfactualRegistry,
    GroupDeclaration,
    GroupKey,
    MemberOutcome,
    ProspectiveCounterfactualOutcome,
    UnitOutcome,
    case_units,
    group_units,
    legacy_declarations,
    nested_family_paired,
    register_counterfactual_groups,
    score_prospective_counterfactuals,
    sign_test_two_sided,
)
from projects.reason.environments import Environment
from projects.reason.evaluation import (
    EvaluationArm,
    Treatment,
    compare_registered,
    compare_treatments,
    evaluate_control,
    evaluate_prediction,
    evaluation_row,
    panel_digest,
    public_cases,
)
from projects.reason.evaluation_statistics import EvaluationRow, summarize_paired
from projects.reason.sft import SupervisionArm
from projects.reason.supervision import _json, _targets

GEN = "synthetic-test-generator/1.0.0"
# Computed on unmodified main b9cca3a6 before this change; see _legacy_blob.
LEGACY_C08_DIGEST = "0e369996b84b28aa37d51bf75289b7b39fbd04bb15ca8be161dcf81254c5c885"


def decl(family: str, cluster: str, base: str, *others: str) -> GroupDeclaration:
    return GroupDeclaration(GroupKey(family, cluster, base), family, (base, *others), GEN)


def row(
    case: str,
    *,
    cluster: str,
    arm: str = "treatment",
    final: tuple[int, int] | None = (1, 1),
    status: str = "verified",
    completed: bool = True,
) -> EvaluationRow:
    return EvaluationRow(
        case_id=case,
        cluster_id=cluster,
        arm=arm,
        strata=(),
        counterfactual_group=f"legacy/{case}",
        counterfactual_contract="synthetic",
        expected_group_members=1,
        counterfactual_pass=None,
        numeric_group="",
        expected_numeric_members=0,
        numeric_pass=None,
        outcomes=(
            ("final_answer_joint_correctness", final),
            ("joint_scientific_correctness", None if final is None else (final[0], 1)),
        ),
        outcome_status=status,
        completed=completed,
    )


def two_groups() -> CounterfactualRegistry:
    return register_counterfactual_groups(
        (decl("fam", "c1", "a0", "a1"), decl("fam", "c2", "b0", "b1"))
    )


def score(
    registry: CounterfactualRegistry, rows: list[EvaluationRow], arm: str = "treatment"
) -> ProspectiveCounterfactualOutcome:
    return score_prospective_counterfactuals(
        registry, rows, arm=arm, expected_digest=registry.digest
    )


# --- The required worked example and every failure mode --------------------------------------


def test_one_passing_group_and_one_entirely_absent_group_scores_one_half() -> None:
    registry = two_groups()
    outcome = score(registry, [row("a0", cluster="c1"), row("a1", cluster="c1")])
    assert (outcome.passing_groups, outcome.registered_groups) == (1, 2)
    assert outcome.rate == 0.5
    assert outcome.absent_groups == 1
    assert [group.reason for group in outcome.groups] == ["pass", "absent"]


def test_no_rows_at_all_keeps_every_registered_group_in_the_denominator() -> None:
    outcome = score(two_groups(), [])
    assert (outcome.passing_groups, outcome.registered_groups, outcome.absent_groups) == (0, 2, 2)


@pytest.mark.parametrize(
    ("mutation", "reason", "member_status"),
    [
        ({"final": (0, 1)}, "incorrect-member", "incorrect"),
        ({"final": None}, "noncomplete-member", "unscored"),
        ({"status": "malformed", "completed": False}, "noncomplete-member", "malformed"),
        ({"status": "truncated", "completed": False}, "noncomplete-member", "truncated"),
        ({"status": "incomplete", "completed": False}, "noncomplete-member", "incomplete"),
        (
            {"status": "invalid-receipt", "completed": False},
            "noncomplete-member",
            "invalid-receipt",
        ),
        # A failure status overrides a row that claims completion.
        ({"status": "truncated", "completed": True}, "noncomplete-member", "truncated"),
        ({"status": "invalid-receipt", "completed": True}, "noncomplete-member", "invalid-receipt"),
        # A non-complete row with an otherwise benign status is still not complete.
        (
            {"status": "budget-exhausted", "completed": False},
            "noncomplete-member",
            "budget-exhausted",
        ),
        # An allowlisted status on a row that is not complete is still not complete.
        ({"status": "verified", "completed": False}, "noncomplete-member", "incomplete"),
        # Statuses outside the allowlist fail even when the row claims completion.
        ({"status": "runtime-error", "completed": True}, "noncomplete-member", "runtime-error"),
        (
            {"status": "budget-exhausted", "completed": True},
            "noncomplete-member",
            "budget-exhausted",
        ),
        ({"status": "garbage-status", "completed": True}, "noncomplete-member", "garbage-status"),
        ({"status": "scored", "completed": True}, "noncomplete-member", "scored"),
        # A correct-looking outcome never rescues a non-complete member.
        (
            {"status": "malformed", "completed": False, "final": (1, 1)},
            "noncomplete-member",
            "malformed",
        ),
    ],
)
def test_every_noncomplete_or_incorrect_member_fails_its_group(
    mutation: dict[str, object], reason: str, member_status: str
) -> None:
    registry = two_groups()
    rows = [
        row("a0", cluster="c1"),
        row("a1", cluster="c1", **mutation),  # type: ignore[arg-type]
        row("b0", cluster="c2"),
        row("b1", cluster="c2"),
    ]
    outcome = score(registry, rows)
    assert (outcome.passing_groups, outcome.registered_groups) == (1, 2)
    first = outcome.groups[0]
    assert first.reason == reason and not first.passed
    member = next(item for item in first.members if item.case_id == "a1")
    observed = member.status if member.category == "noncomplete" else member.category
    assert observed == member_status and not member.correct


def test_one_missing_member_fails_the_group_without_shrinking_the_denominator() -> None:
    registry = two_groups()
    outcome = score(
        registry, [row("a0", cluster="c1"), row("b0", cluster="c2"), row("b1", cluster="c2")]
    )
    assert (outcome.passing_groups, outcome.registered_groups) == (1, 2)
    assert outcome.groups_with_missing_members == 1
    assert outcome.groups[0].reason == "missing-member"


def test_missing_member_takes_precedence_over_other_failures_in_reporting() -> None:
    registry = register_counterfactual_groups((decl("fam", "c1", "a0", "a1", "a2"),))
    outcome = score(registry, [row("a0", cluster="c1", final=(0, 1)), row("a1", cluster="c1")])
    assert outcome.groups[0].reason == "missing-member"


def test_legacy_complete_groups_denominator_would_favour_noncompleting_arms() -> None:
    """The legacy statistic drops non-complete groups; the prospective one never does."""
    legacy_rows = []
    for arm, broken in (("control", False), ("treatment", True)):
        for case in ("a0", "a1"):
            truncated = broken and case == "a1"
            legacy_rows.append(
                replace(
                    row(case, cluster="c1", arm=arm),
                    counterfactual_group="fam/None",
                    expected_group_members=2,
                    counterfactual_pass=None if truncated else True,
                    completed=not truncated,
                    outcome_status="truncated" if truncated else "verified",
                )
            )
    legacy = summarize_paired(legacy_rows, control_arm="control", treatment_arm="treatment")
    treated = next(
        item
        for item in legacy.group_summaries
        if item.arm == "treatment" and item.group_kind == "counterfactual"
    )
    assert (treated.complete_groups, treated.passing_groups, treated.unobserved_groups) == (0, 0, 1)
    registry = register_counterfactual_groups((decl("fam", "c1", "a0", "a1"),))
    prospective = score(registry, legacy_rows)
    assert (prospective.passing_groups, prospective.registered_groups) == (0, 1)


# --- Registration, freezing and collisions ---------------------------------------------------


def test_independent_clusters_of_one_family_never_collide() -> None:
    """Legacy ``family/seed`` keys collide for two public clusters; registered keys do not."""
    colliding = [
        replace(
            row(case, cluster=cluster),
            counterfactual_group="fam/None",
            expected_group_members=2,
            counterfactual_pass=True,
        )
        for case, cluster in (("a0", "c1"), ("a1", "c1"), ("b0", "c2"), ("b1", "c2"))
    ]
    with pytest.raises(ValueError, match="unexpected members"):
        summarize_paired(
            [*colliding, *(replace(item, arm="control") for item in colliding)],
            control_arm="control",
            treatment_arm="treatment",
        )
    outcome = score(two_groups(), colliding)
    assert (outcome.passing_groups, outcome.registered_groups) == (2, 2)
    assert {group.key.label for group in outcome.groups} == {"fam/c1/a0", "fam/c2/b0"}


def test_one_base_case_cannot_anchor_groups_in_two_clusters() -> None:
    with pytest.raises(ValueError, match="registered in both"):
        register_counterfactual_groups(
            (decl("fam", "c1", "base", "x1"), decl("fam", "c2", "base", "y1"))
        )


@pytest.mark.parametrize(
    "declarations",
    [
        (decl("fam", "c1", "a0", "a1"), decl("fam", "c1", "a0", "a2")),
        (decl("fam", "c1", "a0", "a1"), decl("fam", "c1", "a0", "a1")),
    ],
)
def test_colliding_group_keys_fail_closed(declarations: tuple[GroupDeclaration, ...]) -> None:
    with pytest.raises(ValueError, match="colliding"):
        register_counterfactual_groups(declarations)


def test_a_case_in_two_groups_fails_closed() -> None:
    with pytest.raises(ValueError, match="registered in both"):
        register_counterfactual_groups((decl("fam", "c1", "a0", "x"), decl("fam", "c2", "b0", "x")))


@pytest.mark.parametrize(
    "build",
    [
        lambda: GroupKey("fa/m", "c", "b"),
        lambda: GroupKey("fam", "c/1", "b"),
        lambda: GroupKey("fam", "c", "b/0"),
        lambda: GroupKey("", "c", "b"),
        lambda: GroupKey(" fam", "c", "b"),
        lambda: GroupKey("fam", "c", None),  # type: ignore[arg-type]
        lambda: GroupDeclaration(GroupKey("f", "c", "b"), "f", ("b",), GEN),
        lambda: GroupDeclaration(GroupKey("f", "c", "b"), "f", ("x", "y"), GEN),
        lambda: GroupDeclaration(GroupKey("f", "c", "b"), "f", ("b", "b"), GEN),
        lambda: GroupDeclaration(GroupKey("f", "c", "b"), "f", ["b", "x"], GEN),  # type: ignore[arg-type]
        lambda: GroupDeclaration(GroupKey("f", "c", "b"), "f", ("b", ""), GEN),
        lambda: GroupDeclaration(GroupKey("f", "c", "b"), "", ("b", "x"), GEN),
        lambda: GroupDeclaration(GroupKey("f", "c", "b"), "f", ("b", "x"), ""),
        lambda: GroupDeclaration(("f", "c", "b"), "f", ("b", "x"), GEN),  # type: ignore[arg-type]
        lambda: CounterfactualRegistry(()),
        lambda: CounterfactualRegistry((decl("z", "c", "b", "x"), decl("a", "c", "d", "y"))),
        lambda: CounterfactualRegistry((decl("a", "c", "b", "x"),), version="other/1"),
        lambda: register_counterfactual_groups([("a", "c", "b")]),  # type: ignore[list-item]
    ],
)
def test_malformed_registrations_fail_closed(build) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        build()


def test_label_separator_cannot_forge_a_collision() -> None:
    """``a/b`` + ``c`` and ``a`` + ``b/c`` would share a label if separators were allowed."""
    with pytest.raises(ValueError):
        GroupKey("a/b", "c", "d")
    with pytest.raises(ValueError):
        GroupKey("a", "b/c", "d")


def test_registry_digest_freezes_membership_and_is_order_insensitive() -> None:
    first = register_counterfactual_groups(
        (decl("fam", "c2", "b0", "b1"), decl("fam", "c1", "a0", "a1"))
    )
    second = register_counterfactual_groups(
        (decl("fam", "c1", "a0", "a1"), decl("fam", "c2", "b0", "b1"))
    )
    assert first == second and first.digest == second.digest
    reordered = register_counterfactual_groups(
        (decl("fam", "c1", "a1", "a0"), decl("fam", "c2", "b0", "b1"))
    )
    assert reordered.digest != first.digest  # a different base instance is a different group
    added = register_counterfactual_groups(
        (decl("fam", "c1", "a0", "a1", "a2"), decl("fam", "c2", "b0", "b1"))
    )
    assert added.digest != first.digest
    regenerated = register_counterfactual_groups(
        (
            GroupDeclaration(GroupKey("fam", "c1", "a0"), "fam", ("a0", "a1"), "other/2"),
            decl("fam", "c2", "b0", "b1"),
        )
    )
    assert regenerated.digest != first.digest


def test_scoring_refuses_an_unfrozen_or_altered_registry() -> None:
    registry = two_groups()
    frozen = registry.digest
    altered = register_counterfactual_groups((decl("fam", "c1", "a0", "a1", "a9"),))
    with pytest.raises(ValueError, match="frozen digest"):
        score_prospective_counterfactuals(altered, [], arm="treatment", expected_digest=frozen)
    with pytest.raises(ValueError, match="frozen digest"):
        score_prospective_counterfactuals(registry, [], arm="treatment", expected_digest="")
    with pytest.raises(ValueError, match="CounterfactualRegistry"):
        score_prospective_counterfactuals(
            (decl("fam", "c1", "a0", "a1"),),  # type: ignore[arg-type]
            [],
            arm="treatment",
            expected_digest=frozen,
        )


def test_rows_cannot_relocate_a_registered_member_or_duplicate_it() -> None:
    registry = two_groups()
    with pytest.raises(ValueError, match="registered as c1"):
        score(registry, [row("a0", cluster="c2")])
    with pytest.raises(ValueError, match="duplicate row"):
        score(registry, [row("a0", cluster="c1"), row("a0", cluster="c1")])
    with pytest.raises(ValueError, match="does not declare"):
        score(registry, [replace(row("a0", cluster="c1"), outcomes=(("other", (1, 1)),))])
    with pytest.raises(ValueError, match="EvaluationRow"):
        score(registry, [("a0", "c1")])  # type: ignore[list-item]


def test_other_arms_and_unregistered_rows_do_not_change_the_outcome() -> None:
    registry = two_groups()
    rows = [
        row("a0", cluster="c1"),
        row("a1", cluster="c1"),
        row("b0", cluster="c2", arm="control"),
        row("b1", cluster="c2", arm="control"),
        row("stray", cluster="c9"),
    ]
    outcome = score(registry, rows)
    assert (outcome.passing_groups, outcome.registered_groups, outcome.absent_groups) == (1, 2, 1)
    control = score(registry, rows, arm="control")
    assert (control.passing_groups, control.absent_groups) == (1, 1)


# --- Family-level inference with nested clusters ---------------------------------------------


def test_exact_sign_test_matches_the_design_record() -> None:
    assert sign_test_two_sided(9, 1) == pytest.approx(0.021484375)
    assert sign_test_two_sided(8, 2) == pytest.approx(0.109375)
    assert sign_test_two_sided(15, 5) == pytest.approx(0.04138946533203125)
    assert sign_test_two_sided(16, 4) == pytest.approx(0.01181793212890625)
    assert sign_test_two_sided(0, 0) == 1.0
    assert sign_test_two_sided(3, 3) == 1.0
    with pytest.raises(ValueError):
        sign_test_two_sided(-1, 2)


def units(spec: dict[tuple[str, str], list[bool]]) -> list[UnitOutcome]:
    return [
        UnitOutcome(family, cluster, f"{family}/{cluster}/{index}", value)
        for (family, cluster), values in spec.items()
        for index, value in enumerate(values)
    ]


def test_clusters_are_averaged_within_family_before_families() -> None:
    """A family with many units cannot outweigh another family, nor a crowded cluster its peer."""
    control = units(
        {("f1", "c1"): [False] * 9, ("f1", "c2"): [False], ("f2", "c3"): [False, False]}
    )
    treatment = units(
        {("f1", "c1"): [True] * 9, ("f1", "c2"): [False], ("f2", "c3"): [False, False]}
    )
    summary = nested_family_paired(control, treatment)
    by_family = {item.family: item for item in summary.families}
    assert by_family["f1"].difference == pytest.approx(0.5)  # (1.0 + 0.0) / 2 clusters
    assert by_family["f1"].clusters == 2 and by_family["f1"].units == 10
    assert by_family["f2"].difference == 0.0
    assert summary.mean_family_difference == pytest.approx(0.25)
    assert (
        summary.families_favoring_treatment,
        summary.families_favoring_control,
        summary.tied_families,
    ) == (1, 0, 1)
    assert summary.sign_test_p_two_sided == 1.0
    assert summary.control_units_passed == 0 and summary.treatment_units_passed == 9
    # Two families cannot support a percentile interval, so none is reported.
    assert summary.family_bootstrap_ci95 is None


def test_nested_bootstrap_is_seeded_and_needs_five_families() -> None:
    spec = {
        (f"f{i}", f"c{i}{j}"): [bool((i + j + k) % 3) for k in range(3)]
        for i in range(6)
        for j in range(2)
    }
    control = units(spec)
    treatment = units(
        {
            key: [not value if (key[0] < "f3") else value for value in values]
            for key, values in spec.items()
        }
    )
    assert nested_family_paired(control, treatment) == nested_family_paired(control, treatment)
    summary = nested_family_paired(control, treatment)
    assert summary.family_bootstrap_ci95 is not None
    low, high = summary.family_bootstrap_ci95
    assert low <= summary.mean_family_difference <= high
    assert (summary.families_favoring_control, summary.tied_families) == (3, 3)
    one = units({("f1", "c1"): [False], ("f1", "c2"): [True]})
    assert nested_family_paired(one, one).family_bootstrap_ci95 is None
    four = [item for item in control if item.family in {"f0", "f1", "f2", "f3"}]
    assert nested_family_paired(four, four).family_bootstrap_ci95 is None
    five = four + units({("f9", "c9"): [True]})
    assert nested_family_paired(five, five).family_bootstrap_ci95 is not None


@pytest.mark.parametrize(
    "treatment",
    [
        units({("f1", "c1"): [True]}),
        units({("f1", "c1"): [True, True, True]}),
        [UnitOutcome("f2", "c1", "f1/c1/0", True), UnitOutcome("f1", "c1", "f1/c1/1", True)],
        [UnitOutcome("f1", "c9", "f1/c1/0", True), UnitOutcome("f1", "c1", "f1/c1/1", True)],
    ],
)
def test_nested_inference_requires_identically_located_units(
    treatment: list[UnitOutcome],
) -> None:
    with pytest.raises(ValueError):
        nested_family_paired(units({("f1", "c1"): [True, False]}), treatment)


def test_nested_inference_rejects_empty_input_and_tiny_bootstrap() -> None:
    with pytest.raises(ValueError):
        nested_family_paired([], [])
    some = units({("f1", "c1"): [True]})
    with pytest.raises(ValueError):
        nested_family_paired(some, some, bootstrap_replicates=10)


def test_primary_case_units_count_absent_and_noncomplete_cases_as_failures() -> None:
    inventory = {"a0": ("fam", "c1"), "a1": ("fam", "c1"), "b0": ("fam", "c2")}
    scored = case_units(
        inventory,
        [row("a0", cluster="c1"), row("a1", cluster="c1", status="truncated", completed=False)],
        arm="treatment",
    )
    assert [(item.unit, item.success) for item in scored] == [
        ("a0", True),
        ("a1", False),
        ("b0", False),
    ]
    with pytest.raises(ValueError, match="outside the frozen inventory"):
        case_units(inventory, [row("zz", cluster="c1")], arm="treatment")
    with pytest.raises(ValueError, match="expected c2"):
        case_units(inventory, [row("b0", cluster="c1")], arm="treatment")
    with pytest.raises(ValueError):
        case_units({}, [], arm="treatment")


def test_group_units_follow_registered_family_and_cluster() -> None:
    outcome = score(two_groups(), [row("a0", cluster="c1"), row("a1", cluster="c1")])
    assert group_units(outcome) == (
        UnitOutcome("fam", "c1", "fam/c1/a0", True),
        UnitOutcome("fam", "c2", "fam/c2/b0", False),
    )


# --- Historical C08 preservation and integration ---------------------------------------------


def _wire(case: Environment, worked: bool) -> str:
    return _json(_targets(case.worked_solutions[0])[int(worked)]).decode()


def _legacy_blob() -> bytes:
    """Exactly the scratch computation run on main b9cca3a6 to obtain LEGACY_C08_DIGEST."""
    cases = public_cases()
    parts = []
    for arm in (
        EvaluationArm.CONVENTIONAL,
        EvaluationArm.ALWAYS_ANSWER,
        EvaluationArm.ALWAYS_REFUSE,
    ):
        for case in cases:
            parts.append(repr(evaluation_row(case, evaluate_control(case, arm), label=arm.value)))
    perfect = {
        c.task.id: evaluate_prediction(c, _wire(c, True), target=SupervisionArm.WORKED)
        for c in cases
    }
    answer = {
        c.task.id: evaluate_prediction(c, _wire(c, False), target=SupervisionArm.ANSWER_ONLY)
        for c in cases
    }
    mixed = {
        c.task.id: (
            evaluate_prediction(c, "{", target=SupervisionArm.WORKED, response_status="malformed")
            if i % 3 == 0
            else perfect[c.task.id]
        )
        for i, c in enumerate(cases)
        if i % 5
    }
    for label, results, target in (
        ("perfect", perfect, SupervisionArm.WORKED),
        ("answer", answer, SupervisionArm.ANSWER_ONLY),
        ("mixed", mixed, SupervisionArm.WORKED),
    ):
        for case in cases:
            if case.task.id in results:
                parts.append(repr(evaluation_row(case, results[case.task.id], label=label)))
        control = {c.task.id: evaluate_control(c, EvaluationArm.CONVENTIONAL) for c in cases}
        report = compare_treatments(
            cases,
            Treatment("conventional", EvaluationArm.CONVENTIONAL),
            control,
            Treatment(label, EvaluationArm.OFFLINE, target=target),
            results,
        )
        parts.append(repr(report))
    return "\n".join(parts).encode()


def test_historical_c08_rows_and_statistics_are_byte_identical() -> None:
    assert hashlib.sha256(_legacy_blob()).hexdigest() == LEGACY_C08_DIGEST


def test_legacy_groups_derive_mechanically_and_match_the_historical_size_table() -> None:
    cases = public_cases()
    declarations = legacy_declarations(cases)
    grouped = {member for group in declarations for member in group.members}
    registry = register_counterfactual_groups(
        declarations,
        ungrouped=[
            c.task.id
            for c in cases
            if c.scenario.family not in LEGACY_GROUP_SIZES and c.task.id not in grouped
        ],
    )
    assert len(registry.groups) == 7
    for group in registry.groups:
        assert len(group.members) == LEGACY_GROUP_SIZES[group.key.family]
    perfect = {
        c.task.id: evaluate_prediction(c, _wire(c, True), target=SupervisionArm.WORKED)
        for c in cases
    }
    legacy_labels: dict[str, set[str]] = {}
    for case in cases:
        legacy = evaluation_row(case, perfect[case.task.id], label="x")
        registered = evaluation_row(case, perfect[case.task.id], label="x", registry=registry)
        assert registered == legacy  # registries never alter historical-family rows
        if case.task.id in registry.member_index:
            legacy_labels.setdefault(legacy.counterfactual_group, set()).add(case.task.id)
    assert sorted(map(frozenset, legacy_labels.values()), key=sorted) == sorted(
        (frozenset(group.members) for group in registry.groups), key=sorted
    )


def test_legacy_derivation_needs_exactly_one_base_instance() -> None:
    cases = [case for case in public_cases() if case.scenario.family == "cmj-inverse"]
    broken = [replace(cases[0], scenario=replace(cases[0].scenario, intervention="x")), *cases[1:]]
    with pytest.raises(ValueError, match="exactly one base instance"):
        legacy_declarations(broken)
    with pytest.raises(ValueError):
        legacy_declarations(["not-a-case"])


def _asymmetric() -> Environment:
    return next(c for c in public_cases() if c.scenario.family == "asymmetric-flight")


def test_new_family_rows_take_their_group_only_from_the_registry() -> None:
    case = _asymmetric()
    assert case.scenario.family not in LEGACY_GROUP_SIZES
    result = evaluate_prediction(case, _wire(case, True), target=SupervisionArm.WORKED)
    unregistered = evaluation_row(case, result, label="x")
    assert unregistered.expected_group_members == 1 and unregistered.counterfactual_pass is None
    registry = register_counterfactual_groups(
        (
            GroupDeclaration(
                GroupKey(case.scenario.family, case.scenario.cluster, case.task.id),
                "flight-posture",
                (case.task.id, "sibling-cf"),
                GEN,
            ),
        )
    )
    registered = evaluation_row(case, result, label="x", registry=registry)
    assert registered.counterfactual_group == (
        f"{case.scenario.family}/{case.scenario.cluster}/{case.task.id}"
    )
    assert registered.counterfactual_contract == "flight-posture"
    assert (registered.expected_group_members, registered.counterfactual_pass) == (2, True)
    assert (
        replace(
            registered,
            counterfactual_group=unregistered.counterfactual_group,
            counterfactual_contract=unregistered.counterfactual_contract,
            expected_group_members=1,
            counterfactual_pass=None,
        )
        == unregistered
    )
    wrong = register_counterfactual_groups(
        (
            GroupDeclaration(
                GroupKey(case.scenario.family, "other-cluster", case.task.id),
                "flight-posture",
                (case.task.id, "sibling-cf"),
                GEN,
            ),
        )
    )
    with pytest.raises(ValueError, match="does not match the case scenario"):
        evaluation_row(case, result, label="x", registry=wrong)


def _panel_registry(cases: tuple[Environment, ...]) -> CounterfactualRegistry:
    """Legacy groups, one plumbing group of two cmj-forward cases, the rest ungrouped."""
    forward = sorted(c.task.id for c in cases if c.scenario.family == "cmj-forward")
    declared = legacy_declarations(cases)
    grouped = {member for group in declared for member in group.members} | set(forward[:2])
    return register_counterfactual_groups(
        (
            *declared,
            GroupDeclaration(
                GroupKey("cmj-forward", "cmj-forward", forward[0]),
                "plumbing",
                tuple(forward[:2]),
                GEN,
            ),
        ),
        ungrouped=[c.task.id for c in cases if c.task.id not in grouped],
    )


def _panel(drop: tuple[str, ...] = ()):  # type: ignore[no-untyped-def]
    cases = public_cases()
    control = {c.task.id: evaluate_control(c, EvaluationArm.CONVENTIONAL) for c in cases}
    perfect = {
        c.task.id: evaluate_prediction(c, _wire(c, True), target=SupervisionArm.WORKED)
        for c in cases
        if c.task.id not in drop
    }
    return (
        cases,
        Treatment("conventional", EvaluationArm.CONVENTIONAL),
        control,
        Treatment("perfect", EvaluationArm.OFFLINE),
        perfect,
    )


def test_registered_comparison_keeps_legacy_results_and_scores_every_group() -> None:
    cases = public_cases()
    registry = _panel_registry(cases)
    forward = sorted(c.task.id for c in cases if c.scenario.family == "cmj-forward")
    longitudinal = next(c for c in cases if c.scenario.family == "longitudinal").task.id
    cases, control_treatment, control, treatment, perfect = _panel((longitudinal, forward[1]))
    report = compare_registered(
        cases,
        registry,
        registry.digest,
        panel_digest(cases),
        control_treatment,
        control,
        treatment,
        perfect,
    )
    assert report.legacy == compare_treatments(
        cases, control_treatment, control, treatment, perfect
    )
    groups = report.treatment_groups
    assert groups.registered_groups == 8
    assert groups.passing_groups == 6
    assert sorted(item.reason for item in groups.groups if not item.passed) == [
        "noncomplete-member",
        "noncomplete-member",
    ]
    assert report.primary_family_contrast.units == len(cases)
    assert report.primary_family_contrast.treatment_units_passed == len(cases) - 2
    assert report.group_family_contrast.units == 8
    # The registered C08 view now covers the new group with its complete-groups denominator.
    registered_view = next(
        item
        for item in report.registered_c08_complete_groups.group_summaries
        if item.arm == "perfect" and item.group_kind == "counterfactual"
    )
    assert (registered_view.groups, registered_view.unobserved_groups) == (8, 2)
    legacy_view = next(
        item
        for item in report.legacy.scores.group_summaries
        if item.arm == "perfect" and item.group_kind == "counterfactual"
    )
    assert legacy_view.groups == 7


def test_registered_comparison_requires_both_frozen_digests() -> None:
    cases, control_treatment, control, treatment, perfect = _panel()
    registry = _panel_registry(cases)
    with pytest.raises(ValueError, match="frozen digest"):
        compare_registered(
            cases,
            registry,
            "0" * 64,
            panel_digest(cases),
            control_treatment,
            control,
            treatment,
            perfect,
        )
    with pytest.raises(ValueError, match="inventory digest"):
        compare_registered(
            cases,
            registry,
            registry.digest,
            "0" * 64,
            control_treatment,
            control,
            treatment,
            perfect,
        )
    # Dropping a case from the inventory changes the frozen inventory digest.
    shrunk = cases[1:]
    with pytest.raises(ValueError, match="inventory digest"):
        compare_registered(
            shrunk,
            registry,
            registry.digest,
            panel_digest(cases),
            control_treatment,
            {k: v for k, v in control.items() if k != cases[0].task.id},
            treatment,
            {k: v for k, v in perfect.items() if k != cases[0].task.id},
        )
    # Regenerating a case with new content under the same identifier changes the digest too.
    altered = (replace(cases[0], provenance=cases[0].provenance[:-1]), *cases[1:])
    assert panel_digest(altered) != panel_digest(cases)


def test_registered_members_must_lie_inside_the_frozen_inventory() -> None:
    cases, control_treatment, control, treatment, perfect = _panel()
    registry = register_counterfactual_groups(
        (*_panel_registry(cases).groups, decl("ghost", "g", "g0", "g1")),
        ungrouped=_panel_registry(cases).ungrouped,
    )
    with pytest.raises(ValueError, match="outside the frozen inventory"):
        compare_registered(
            cases,
            registry,
            registry.digest,
            panel_digest(cases),
            control_treatment,
            control,
            treatment,
            perfect,
        )


def test_a_group_cannot_relocate_cases_into_another_family() -> None:
    cases, control_treatment, control, treatment, perfect = _panel()
    inverse = sorted(
        c.task.id for c in cases if c.scenario.family == "cmj-inverse" and c.scenario.seed is None
    )
    others = [g for g in _panel_registry(cases).groups if not set(g.members) & set(inverse)]
    registry = register_counterfactual_groups(
        (
            *others,
            GroupDeclaration(
                GroupKey("brand-new", "cmj-inverse", inverse[0]), "x", tuple(inverse), GEN
            ),
        ),
        ungrouped=_panel_registry(cases).ungrouped,
    )
    with pytest.raises(ValueError, match="registered under brand-new"):
        compare_registered(
            cases,
            registry,
            registry.digest,
            panel_digest(cases),
            control_treatment,
            control,
            treatment,
            perfect,
        )


def test_legacy_family_groups_must_equal_their_generator_derivation() -> None:
    cases, control_treatment, control, treatment, perfect = _panel()
    base = _panel_registry(cases)
    longitudinal = next(g for g in base.groups if g.key.family == "longitudinal")
    trimmed = (
        replace(longitudinal, members=longitudinal.members[:2])
        if (longitudinal.key.base_instance in longitudinal.members[:2])
        else replace(
            longitudinal,
            members=(
                longitudinal.key.base_instance,
                next(m for m in longitudinal.members if m != longitudinal.key.base_instance),
            ),
        )
    )
    dropped = sorted(set(longitudinal.members) - set(trimmed.members))
    registry = register_counterfactual_groups(
        (*(g for g in base.groups if g != longitudinal), trimmed),
        ungrouped=sorted((*base.ungrouped, *dropped)),
    )
    with pytest.raises(ValueError, match="differ from their generator"):
        compare_registered(
            cases,
            registry,
            registry.digest,
            panel_digest(cases),
            control_treatment,
            control,
            treatment,
            perfect,
        )


def test_unregistered_non_legacy_cases_fail_closed_when_a_registry_is_supplied() -> None:
    case = _asymmetric()
    result = evaluate_prediction(case, _wire(case, True), target=SupervisionArm.WORKED)
    registry = register_counterfactual_groups((decl("fam", "c1", "a0", "a1"),))
    with pytest.raises(ValueError, match="neither registered"):
        evaluation_row(case, result, label="x", registry=registry)
    declared = register_counterfactual_groups(
        (decl("fam", "c1", "a0", "a1"),), ungrouped=[case.task.id]
    )
    assert evaluation_row(case, result, label="x", registry=declared) == evaluation_row(
        case, result, label="x"
    )
    cases, control_treatment, control, treatment, perfect = _panel()
    partial = register_counterfactual_groups(legacy_declarations(cases))
    with pytest.raises(ValueError, match="neither registered"):
        compare_registered(
            cases,
            partial,
            partial.digest,
            panel_digest(cases),
            control_treatment,
            control,
            treatment,
            perfect,
        )


def test_exact_ties_are_never_classified_as_discordant_families() -> None:
    """Three clusters of three: rates 7/9 in both arms differ by -1.1e-16 in floating point."""

    def arm(passes: tuple[int, int, int]) -> list[UnitOutcome]:
        return [
            UnitOutcome("f", cluster, f"{cluster}{i}", i < k)
            for cluster, k in zip("abc", passes, strict=True)
            for i in range(3)
        ]

    summary = nested_family_paired(arm((1, 3, 3)), arm((2, 2, 3)))
    assert summary.families[0].difference == 0
    assert (summary.tied_families, summary.families_favoring_control) == (1, 0)
    assert summary.mean_family_difference == 0
    assert summary.families[0].control_rate == Fraction(7, 9)


def test_duplicate_units_are_rejected_in_either_arm() -> None:
    good = units({("f1", "c1"): [True, False]})
    duplicated = [*good, UnitOutcome("f1", "c1", good[0].unit, True)]
    with pytest.raises(ValueError, match="duplicate unit"):
        nested_family_paired(duplicated, good)
    with pytest.raises(ValueError, match="duplicate unit"):
        nested_family_paired(good, duplicated)


@pytest.mark.parametrize("status", ["verified", "answer-only", "refusal", "rejected", "complete"])
def test_allowlisted_complete_statuses_are_scored_on_the_final_answer(status: str) -> None:
    registry = register_counterfactual_groups((decl("fam", "c1", "a0", "a1"),))
    passing = score(registry, [row("a0", cluster="c1", status=status), row("a1", cluster="c1")])
    failing = score(
        registry,
        [row("a0", cluster="c1", status=status, final=(0, 1)), row("a1", cluster="c1")],
    )
    assert (passing.passing_groups, failing.passing_groups) == (1, 0)


@pytest.mark.parametrize(
    "build",
    [
        lambda: CounterfactualRegistry(iter([decl("a", "c", "b", "x")])),  # type: ignore[arg-type]
        lambda: CounterfactualRegistry([decl("a", "c", "b", "x")]),  # type: ignore[arg-type]
        lambda: CounterfactualRegistry((decl("a", "c", "b", "x"),), ungrouped=("x",)),
        lambda: CounterfactualRegistry((decl("a", "c", "b", "x"),), ungrouped=("z", "y")),
        lambda: CounterfactualRegistry((decl("a", "c", "b", "x"),), ungrouped=["y"]),  # type: ignore[arg-type]
        lambda: register_counterfactual_groups((decl("a", "c", "b", "x"),), ungrouped=["y", "y"]),
    ],
)
def test_registry_containers_and_ungrouped_declarations_are_strict(build) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        build()


def test_ungrouped_declarations_are_bound_by_the_digest() -> None:
    plain = register_counterfactual_groups((decl("a", "c", "b", "x"),))
    declared = register_counterfactual_groups((decl("a", "c", "b", "x"),), ungrouped=["y"])
    assert plain.digest != declared.digest


def test_both_arm_rates_are_cluster_means_not_pooled_unit_rates() -> None:
    crowded = units({("f1", "c1"): [True] * 9, ("f1", "c2"): [False]})
    inverted = units({("f1", "c1"): [False] * 9, ("f1", "c2"): [True]})
    summary = nested_family_paired(crowded, inverted)
    family = summary.families[0]
    # Pooled unit rates would be 0.9 and 0.1; nested cluster means are 0.5 and 0.5.
    assert (family.control_rate, family.treatment_rate, family.difference) == (
        Fraction(1, 2),
        Fraction(1, 2),
        Fraction(0),
    )
    assert summary.tied_families == 1


@pytest.mark.parametrize("status", ["correct", "incorrect", "missing", "pass", "absent"])
@pytest.mark.parametrize("completed", [True, False])
def test_raw_statuses_can_never_masquerade_as_member_categories(
    status: str, completed: bool
) -> None:
    registry = register_counterfactual_groups((decl("fam", "c1", "a0", "a1"),))
    rows = [
        row(case, cluster="c1", status=status, completed=completed, final=(0, 1))
        for case in ("a0", "a1")
    ]
    outcome = score(registry, rows)
    assert outcome.passing_groups == 0 and outcome.absent_groups == 0
    assert outcome.groups[0].reason in {"noncomplete-member", "incorrect-member"}
    assert all(not member.correct for member in outcome.groups[0].members)


def test_member_outcomes_cannot_disagree_with_their_category() -> None:
    with pytest.raises(ValueError):
        MemberOutcome("a", "verified", True, "incorrect")
    with pytest.raises(ValueError):
        MemberOutcome("a", "verified", False, "correct")
    with pytest.raises(ValueError):
        MemberOutcome("a", "verified", False, "pass")


def test_every_derived_legacy_group_must_be_registered() -> None:
    cases, control_treatment, control, treatment, perfect = _panel()
    base = _panel_registry(cases)
    dropped = next(group for group in base.groups if group.key.family == "cmj-inverse")
    registry = register_counterfactual_groups(
        (group for group in base.groups if group != dropped),
        ungrouped=base.ungrouped,
    )
    with pytest.raises(ValueError, match="missing from the registry"):
        compare_registered(
            cases,
            registry,
            registry.digest,
            panel_digest(cases),
            control_treatment,
            control,
            treatment,
            perfect,
        )
