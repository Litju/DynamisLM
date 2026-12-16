"""RES-947 pilot curriculum and six-arm preparation: falsification tests.

Every case here is synthetic and generated publicly; no reserve generator is called.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import pytest
from projects.reason.counterfactual_groups import score_prospective_counterfactuals
from projects.reason.environments import Environment
from projects.reason.evaluation import evaluation_row, panel_digest
from projects.reason.evaluation_statistics import EvaluationRow
from projects.reason.pilot_curriculum import (
    PILOT_VERSION,
    RESERVED_NAMES,
    TARGETS,
    FamilySpec,
    Lineage,
    audit_pilot,
    check_family,
    decision_signature,
    pilot_cases,
    pilot_declarations,
    pilot_families,
    pilot_registry,
    verify_pilot_case,
)
from projects.reason.pilot_experiment import (
    ARMS,
    PRIMARY_CONTRAST,
    PilotArm,
    _c04_worked,
    development_cases,
    frozen_plan,
    matched_order,
    score_response,
    singleton_batch_tokens,
    token_accounting,
    training_cases,
    training_rows,
)
from projects.reason.supervision_structures import verify_case

FAMILIES = pilot_families()


def _encode(arm: PilotArm, case):  # type: ignore[no-untyped-def]
    return (ARMS[arm].encode or _c04_worked)(case.worked_solutions[0])


def _count(prompt: str, target: str) -> tuple[int, int]:
    # Deterministic stand-in for the pinned tokenizer: whitespace pieces plus one EOS.
    return len(prompt) // 4 + 1, len(target) // 4 + 2


# --- Curriculum ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", FAMILIES, ids=lambda spec: spec.name)
def test_every_family_verifies_and_rejects_all_negatives(spec: FamilySpec) -> None:
    negatives = check_family(spec)
    assert sum(negatives.values()) > 0
    assert {"sign-flip", "magnitude"} & negatives.keys() or "missing-assumptions" in negatives


def test_full_audit_passes_and_reports_targets() -> None:
    report = audit_pilot()
    for split, target in TARGETS.items():
        assert report["allocation"][split] == target  # type: ignore[index]


def test_families_clusters_and_templates_are_disjoint_across_splits() -> None:
    from projects.reason.supervision import _template

    def keys(split: str) -> tuple[set[str], set[str], set[str]]:
        cases = pilot_cases(split)  # type: ignore[arg-type]
        return (
            {case.scenario.family for case in cases},
            {case.scenario.cluster for case in cases},
            {_template(case.task.question) for case in cases},
        )

    for train_keys, dev_keys in zip(keys("train"), keys("development"), strict=True):
        assert train_keys and dev_keys and not train_keys & dev_keys
    for spec in FAMILIES:
        assert not {spec.name, spec.archetype} & RESERVED_NAMES


def test_reserved_name_is_rejected() -> None:
    spec = replace(FAMILIES[0], archetype=next(iter(RESERVED_NAMES)))
    with pytest.raises(ValueError, match="sealed"):
        check_family(spec)


def test_shared_template_or_cluster_between_lineages_is_rejected() -> None:
    first, second = FAMILIES[0].lineages
    with pytest.raises(ValueError, match="differ"):
        check_family(
            replace(FAMILIES[0], lineages=(first, replace(second, template=first.template)))
        )
    with pytest.raises(ValueError, match="differ"):
        check_family(replace(FAMILIES[0], lineages=(first, replace(second, cluster=first.cluster))))


def test_untrained_junction_is_not_a_listed_primitive() -> None:
    with pytest.raises(ValueError, match="junction"):
        check_family(replace(FAMILIES[0], junction="not-a-primitive"))


def test_counterfactual_changes_decision_with_matched_numbers_in_every_group() -> None:
    by_id = {case.task.id: case for case in pilot_cases()}
    for group in pilot_registry().groups:
        base, counterfactual = (by_id[member] for member in group.members)
        assert base.scenario.intervention is None
        assert counterfactual.scenario.intervention == group.contract
        assert decision_signature(base) != decision_signature(counterfactual)


def test_registry_covers_every_case_exactly_once() -> None:
    registry = pilot_registry()
    members = [member for group in registry.groups for member in group.members]
    assert sorted(members) == sorted(case.task.id for case in pilot_cases())
    assert len(set(members)) == len(members)
    assert registry.digest == pilot_registry().digest
    assert len(pilot_declarations()) == len(pilot_cases()) // 2


def _forgeries(case: Environment) -> Iterator[Environment]:
    other = pilot_cases("development")[0]
    scenario = case.scenario
    assert scenario.seed is not None
    yield replace(case, scenario=replace(scenario, seed=scenario.seed + 7))
    yield replace(case, scenario=replace(scenario, cluster=other.scenario.cluster))
    yield replace(case, scenario=replace(scenario, intervention="forged-intervention"))
    yield replace(case, scenario=replace(scenario, family=other.scenario.family))
    yield replace(case, task=replace(case.task, id=case.task.id + "-x"))
    yield replace(case, task=replace(case.task, inputs=tuple(reversed(case.task.inputs))))
    yield replace(case, task=other.task)


def test_tampered_pilot_case_is_rejected_everywhere() -> None:
    from projects.reason.supervision_structures import require_public_case

    case = pilot_cases("train")[0]
    for forged in _forgeries(case):
        with pytest.raises(ValueError):
            require_public_case(forged)
        with pytest.raises(ValueError):
            verify_case(forged, case.worked_solutions[0])
    swapped = pilot_cases("train")[1]
    with pytest.raises(ValueError):
        verify_pilot_case(case, swapped.worked_solutions[0])


def test_shared_verifier_routes_pilot_cases() -> None:
    for case in pilot_cases()[::7]:
        assert verify_case(case, case.worked_solutions[0]) == verify_pilot_case(
            case, case.worked_solutions[0]
        )


def test_c08_strata_and_no_legacy_numeric_grouping() -> None:
    for case in pilot_cases()[::5]:
        result = score_response(PilotArm.C, case, _encode(PilotArm.C, case))
        row = evaluation_row(case, result, label="arm")
        strata = dict(row.strata)
        assert strata["structure"] in {"pilot-train", "pilot-heldout-family", "pilot-compositional"}
        assert strata["numerical"] in {"anchor", "substitution"}
        assert result.score.dimensions["final_answer_joint_correctness"].numerator == 1


def test_compositional_families_are_held_out_development() -> None:
    compositional = [spec for spec in FAMILIES if spec.junction is not None]
    assert len(compositional) == 2
    trained = set().union(*(spec.primitives for spec in FAMILIES if spec.split == "train"))
    for spec in compositional:
        assert spec.split == "development"
        assert spec.junction not in trained
        assert spec.primitives - {spec.junction} <= trained


# --- Six-arm preparation ------------------------------------------------------------------


def test_arms_share_identities_prompts_and_order() -> None:
    rows = {arm: training_rows(arm) for arm, spec in ARMS.items() if spec.trained}
    assert len(rows) == 5
    assert (
        len({tuple((row.key, row.prompt) for row in arm_rows) for arm_rows in rows.values()}) == 1
    )
    assert len({tuple(row.target for row in arm_rows) for arm_rows in rows.values()}) == 5
    assert all(len(arm_rows) == len(training_cases()) for arm_rows in rows.values())
    assert PRIMARY_CONTRAST == (PilotArm.D, PilotArm.B)


def test_untouched_arm_has_no_training_rows() -> None:
    with pytest.raises(ValueError, match="not trained"):
        training_rows(PilotArm.A)


@pytest.mark.parametrize("arm", list(PilotArm))
def test_reference_scores_correct_and_truncation_scores_malformed(arm: PilotArm) -> None:
    for case in development_cases()[::9]:
        raw = _encode(arm, case)
        good = score_response(arm, case, raw)
        assert good.score.response_status == "complete"
        assert good.score.dimensions["final_answer_joint_correctness"].numerator == 1
        bad = score_response(arm, case, raw[: len(raw) // 2])
        assert bad.score.response_status == "malformed"
        assert bad.score.dimensions["final_answer_joint_correctness"].numerator == 0
        deep = score_response(arm, case, "[" * 100000 + "]" * 100000)
        assert deep.score.response_status == "malformed"
        assert deep.score.dimensions["final_answer_joint_correctness"].numerator == 0
        missing = score_response(arm, case, None, response_status="truncated")
        with pytest.raises(ValueError, match="status"):
            score_response(arm, case, None, response_status="timeout")
        assert missing.score.dimensions["final_answer_joint_correctness"].numerator == 0


def _no_credit(result) -> None:  # type: ignore[no-untyped-def]
    assert result.score.response_status == "malformed"
    assert result.score.verifier_accepted is None
    for name, dimension in result.score.dimensions.items():
        assert dimension.numerator == 0, name


@pytest.mark.parametrize("arm", [PilotArm.B, PilotArm.C, PilotArm.D, PilotArm.E, PilotArm.F])
def test_wrong_representation_earns_no_credit_of_any_kind(arm: PilotArm) -> None:
    for case in development_cases()[::11]:
        for donor in PilotArm:
            raw = _encode(donor, case)
            if raw == _encode(arm, case):
                continue
            _no_credit(score_response(arm, case, raw))


def test_answer_first_order_is_enforced_for_arm_c_only() -> None:
    import json

    case = development_cases()[0]
    canonical = json.loads(_encode(PilotArm.C, case))
    reordered = json.dumps(dict(reversed(list(canonical.items()))))
    _no_credit(score_response(PilotArm.C, case, reordered))
    swapped = dict(canonical, answer=dict(reversed(list(canonical["answer"].items()))))
    _no_credit(score_response(PilotArm.C, case, json.dumps(swapped)))
    # The untouched arm was never taught an order and is decoded leniently.
    lenient = score_response(PilotArm.A, case, reordered)
    assert lenient.score.dimensions["final_answer_joint_correctness"].numerator == 1


def test_singleton_budget_fails_closed_when_batcher_would_merge() -> None:
    order = matched_order(4)
    assert sorted(order) == [0, 1, 2, 3]
    assert singleton_batch_tokens([10, 10, 10, 10]) == 10
    with pytest.raises(ValueError, match="singleton"):
        singleton_batch_tokens([10, 3, 3, 3])
    with pytest.raises(ValueError):
        singleton_batch_tokens([])
    with pytest.raises(ValueError):
        singleton_batch_tokens([4, 0])


def test_token_accounting_reports_supervised_differences() -> None:
    accounting = token_accounting(_count)
    assert accounting[PilotArm.B.value]["supervised_ratio_to_B"] == 1.0
    assert (
        accounting[PilotArm.D.value]["supervised_tokens"]
        > accounting[PilotArm.B.value]["supervised_tokens"]
    )
    assert len({item["examples"] for item in accounting.values()}) == 1


def test_frozen_plan_is_deterministic_and_binds_denominators() -> None:
    plan = frozen_plan(_count, tokenizer_identity="synthetic-length-counter")
    budgets = plan["training"]["shared_batcher_singleton_budget"]
    # Any arm the shared batcher cannot run as singletons is an explicit execution blocker.
    assert len(plan["execution_blockers"]) == sum(value is None for value in budgets.values())
    again = frozen_plan(_count, tokenizer_identity="synthetic-length-counter")
    assert plan["plan_sha256"] == again["plan_sha256"]
    evaluation = plan["evaluation"]
    assert evaluation["inventory_digest"] == panel_digest(development_cases())
    assert evaluation["registry_digest"] == pilot_registry("development").digest
    assert evaluation["primary_denominator_cases"] == len(development_cases())
    assert plan["training"]["optimizer_updates_per_arm"] == len(training_cases())


def test_prospective_absent_development_group_fails() -> None:
    registry = pilot_registry("development")
    rows: dict[str, EvaluationRow] = {}
    development = development_cases()
    first = development[0]
    for case in development:
        if registry.group_of(case.task.id) == registry.group_of(first.task.id):
            continue
        result = score_response(PilotArm.D, case, _encode(PilotArm.D, case))
        rows[case.task.id] = evaluation_row(case, result, label="D", registry=registry)
    outcome = score_prospective_counterfactuals(
        registry, rows.values(), arm="D", expected_digest=registry.digest
    )
    assert outcome.absent_groups == 1
    assert outcome.passing_groups == outcome.registered_groups - 1
    assert outcome.registered_groups == len(development_cases()) // 2


def test_pilot_version_is_distinct() -> None:
    assert PILOT_VERSION == "reason-c12-pilot/1.0.0"
    assert all(case.scenario.version == PILOT_VERSION for case in pilot_cases())


def test_lineage_seed_spacing_is_enforced() -> None:
    first, second = FAMILIES[0].lineages
    close = Lineage(second.cluster, first.seed + 1, second.template)
    with pytest.raises(ValueError, match="seed"):
        check_family(replace(FAMILIES[0], lineages=(first, close)))


def test_pilot_version_constant_is_shared_by_every_router() -> None:
    from projects.reason import evaluation_scoring, supervision_structures

    assert supervision_structures._PILOT_VERSION == PILOT_VERSION
    assert evaluation_scoring._PILOT_VERSION == PILOT_VERSION


def test_frozen_plan_digest_is_stable_across_hash_seeds() -> None:
    import subprocess
    import sys

    script = (
        "from tests.test_res947_pilot_curriculum import _count;"
        "from projects.reason.pilot_experiment import frozen_plan;"
        "print(frozen_plan(_count, tokenizer_identity='t')['plan_sha256'])"
    )
    digests = {
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
            env={**__import__("os").environ, "PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("0", "12345")
    }
    assert len(digests) == 1


# --- Audit mutants: every rejection branch must fire ---------------------------------------


@pytest.fixture
def mutate_families(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    import projects.reason.pilot_curriculum as curriculum

    def install(families: tuple[FamilySpec, ...]) -> None:
        monkeypatch.setattr(curriculum, "pilot_families", lambda: families)
        curriculum._families_by_name.cache_clear()
        curriculum.generate.cache_clear()

    yield install
    curriculum._families_by_name.cache_clear()
    curriculum.generate.cache_clear()


def _index(name: str) -> int:
    return next(i for i, spec in enumerate(FAMILIES) if spec.name == name)


def _swap(position: int, spec: FamilySpec) -> tuple[FamilySpec, ...]:
    return (*FAMILIES[:position], spec, *FAMILIES[position + 1 :])


def test_audit_rejects_junction_in_training(mutate_families) -> None:  # type: ignore[no-untyped-def]
    junction = next(spec.junction for spec in FAMILIES if spec.junction)
    trained = next(i for i, spec in enumerate(FAMILIES) if spec.split == "train")
    spec = FAMILIES[trained]
    mutate_families(_swap(trained, replace(spec, primitives=spec.primitives | {junction})))
    with pytest.raises(ValueError, match="junction"):
        audit_pilot()


def test_audit_rejects_family_moved_across_splits(mutate_families) -> None:  # type: ignore[no-untyped-def]
    trained = next(i for i, spec in enumerate(FAMILIES) if spec.split == "train")
    mutate_families(_swap(trained, replace(FAMILIES[trained], split="development")))
    with pytest.raises(ValueError, match="allocation"):
        audit_pilot()


def test_audit_rejects_untrained_composition(mutate_families) -> None:  # type: ignore[no-untyped-def]
    position = next(i for i, spec in enumerate(FAMILIES) if spec.junction)
    spec = FAMILIES[position]
    mutate_families(_swap(position, replace(spec, primitives=spec.primitives | {"never-trained"})))
    with pytest.raises(ValueError, match="not trained"):
        audit_pilot()


def test_audit_rejects_reused_cluster_or_seed(mutate_families) -> None:  # type: ignore[no-untyped-def]
    first, second = FAMILIES[0], FAMILIES[1]
    stolen = (second.lineages[0], replace(second.lineages[1], seed=first.lineages[0].seed))
    mutate_families(_swap(1, replace(second, lineages=stolen)))
    with pytest.raises(ValueError, match="seed"):
        audit_pilot()
    stolen = (replace(second.lineages[0], cluster=first.lineages[0].cluster), second.lineages[1])
    mutate_families(_swap(1, replace(second, lineages=stolen)))
    with pytest.raises(ValueError, match="cluster"):
        audit_pilot()


def test_audit_rejects_wrong_compositional_count(mutate_families) -> None:  # type: ignore[no-untyped-def]
    position = next(i for i, spec in enumerate(FAMILIES) if spec.junction)
    mutate_families(_swap(position, replace(FAMILIES[position], junction=None)))
    with pytest.raises(ValueError, match="compositional"):
        audit_pilot()


def test_registered_comparability_refusal_mapping_used_by_pilot_is_pinned() -> None:
    # d7 derives its refusal codes from the registered CMJ session mapping (a private name).
    # Pin the entries the pilot relies on so any registered change fails here first.
    from dynamislm.comparability.models import ComparabilityReasonCode
    from dynamislm.measurement.cmj.session import _REFUSAL_REASON_MAP
    from dynamislm.refusal.models import RefusalReasonCode

    assert _REFUSAL_REASON_MAP[ComparabilityReasonCode.ESTIMATOR_MISMATCH] is (
        RefusalReasonCode.ESTIMATOR_MISMATCH
    )
    assert _REFUSAL_REASON_MAP[ComparabilityReasonCode.PROTOCOL_MISMATCH] is (
        RefusalReasonCode.PROTOCOL_IDENTITY_MISMATCH
    )
    assert _REFUSAL_REASON_MAP[ComparabilityReasonCode.DEVICE_MISMATCH] is (
        RefusalReasonCode.DEVICE_BRIDGE_NOT_REGISTERED
    )


def test_audit_rejects_renamed_training_copy_in_development(mutate_families) -> None:  # type: ignore[no-untyped-def]
    trained = next(i for i, spec in enumerate(FAMILIES) if spec.split == "train")
    developed = next(
        i for i, spec in enumerate(FAMILIES) if spec.split == "development" and not spec.junction
    )
    spec = FAMILIES[trained]
    first, second = spec.lineages
    fresh = (
        Lineage(first.cluster + "-copy", 990_000, first.template),
        Lineage(second.cluster + "-copy", 1_000_000, second.template),
    )
    copy = replace(spec, name=spec.name + "-copy", split="development", lineages=fresh)
    families = list(FAMILIES)
    families[developed] = copy
    mutate_families(tuple(families))
    # Fresh identities pass the lineage checks; the joint isolation audit must catch it.
    with pytest.raises(ValueError, match="duplicate visible problem|structure|template|shape"):
        audit_pilot()


def test_audit_rejects_compositional_without_novel_subtree(  # type: ignore[no-untyped-def]
    mutate_families, monkeypatch: pytest.MonkeyPatch
) -> None:
    import projects.reason.pilot_curriculum as curriculum

    mutate_families(FAMILIES)
    monkeypatch.setattr(curriculum, "subtree_shapes", lambda case, solution: frozenset({"same"}))
    with pytest.raises(ValueError, match="no derivation subtree is new"):
        audit_pilot()
