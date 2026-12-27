"""Tests for RES-1084 shared elite-football development environment and baseline."""

from __future__ import annotations

import json
from pathlib import Path

from projects.action.contracts import a02_v3_contract as v3
from projects.football import (
    FOUNDATION,
    audit_no_historical_overlap,
    build_cases,
    build_evidence_store,
    build_inventory,
    build_world,
    colab_proposal_charter,
    oracle_passages,
    rehearsal_charter,
    render_inventory_markdown,
    retrieve,
    run_cpu_rehearsal,
)
from projects.football.cases import group_pairs
from projects.football.cli import main as cli_main
from projects.football.comparison import colab_proposal_summary
from projects.football.scoring import run_calibration_controls, score_arm, score_case
from projects.harness import charter as harness_charter
from scripts.a03_scientific_admission import submit_scientific_action_v3

from dynamislm.football import derive_match_day_relative_label
from dynamislm.football.models import MatchDayRelativeLabel, MatchSession
from dynamislm.longitudinal.models import LongitudinalRecordOrigin
from dynamislm.population import CanonicalSourceStatus, EvidenceClass


def test_inventory_matches_live_res71_and_covers_all_families() -> None:
    inv = build_inventory()
    assert inv["constitution_version"] == "2.0.0"
    assert inv["total_registered_operations"] == 100
    assert inv["res71_counts"]["IMPLEMENTED"] == 81
    assert inv["res71_counts"]["DEFERRED"] == 8
    assert inv["res71_counts"]["REPRESENT_BUT_DO_NOT_COMPUTE"] == 7
    assert inv["res71_counts"]["REJECTED"] == 3
    assert inv["res71_counts"]["HISTORICAL_REPLAY_ONLY"] == 1
    assert len(inv["coverage_matrix"]) == 12
    assert len(inv["test_families"]) == 12
    assert "RES-683" in inv["reused_assets"]["res683_inspection"]
    md = render_inventory_markdown(inv)
    assert "Countermovement Jump (CMJ)" in md
    assert "Repeated-Sprint Testing / RSA" in md


def test_world_is_reproducible_and_enforces_v2_population_gate() -> None:
    w1 = build_world()
    w2 = build_world()
    assert w1.digest == w2.digest
    assert w1.origin_tag == "SYNTHETIC_EXAMPLE_NOT_EMPIRICAL_ATHLETE_DATA"
    assert len(w1.athletes) == 6
    assert len(w1.family_catalog) == 13  # 12 testing families + external_load_exposure
    assert len(w1.missing_sessions) >= 1

    # Every longitudinal record explicitly marked synthetic.
    for rec in w1.records.values():
        assert rec.origin is LongitudinalRecordOrigin.SYNTHETIC_DETERMINISTIC

    # Population gate passes canonical and rejects/quarantines non-canonical and synthetic.
    canon = w1.population_qualifications["canonical_first_team"]
    synth = w1.population_qualifications["synthetic_world"]
    academy = w1.population_qualifications["academy_u19"]
    vague = w1.population_qualifications["vague_elite"]
    uni = w1.population_qualifications["university_metrology"]
    assert canon.status is CanonicalSourceStatus.CANONICAL_EMPIRICAL_TARGET
    assert canon.evidence_class is EvidenceClass.CANONICAL_EMPIRICAL_TARGET
    assert synth.status is CanonicalSourceStatus.CANONICAL_ELIGIBILITY_FAILED
    assert academy.status is CanonicalSourceStatus.CANONICAL_ELIGIBILITY_FAILED
    assert vague.status is CanonicalSourceStatus.UNRESOLVED
    assert uni.status is CanonicalSourceStatus.CANONICAL_ELIGIBILITY_FAILED

    # MD-relative derivation is tied to a target match.
    m1 = w1.sessions["match_1"]
    assert isinstance(m1, MatchSession)
    t_md2 = w1.sessions["test_w1_md2"]
    md_label = derive_match_day_relative_label(t_md2, m1, "Europe/London")
    assert isinstance(md_label, MatchDayRelativeLabel)
    assert md_label.label == "MD-2"
    assert md_label.day_offset == -2


def test_cases_are_24_fresh_paired_and_mechanically_verified() -> None:
    cases = build_cases()
    pairs = group_pairs(cases)
    assert len(cases) == 24
    assert len(pairs) == 12
    assert len({c.cluster_id for c in cases}) == 12
    assert len({c.family for c in cases}) == 6

    # Every tool-arm gold action passes real Action V3 admission with expected outcome.
    for case in cases:
        if case.bound_request is not None and case.gold_v3_action is not None:
            adm = submit_scientific_action_v3(
                case.bound_request, v3.format_action(case.gold_v3_action)
            )
            assert adm.outcome == case.expected_admission_outcome

    # Contamination audit against exposed historical benchmarks passes.
    audit = audit_no_historical_overlap(cases)
    assert audit["passed"] is True
    assert audit["id_collisions"] == []
    assert audit["high_overlap_matches"] == []


def test_evidence_store_preserves_rights_and_separates_oracle() -> None:
    store = build_evidence_store()
    assert len(store.passages) >= 12
    src_passage = store.by_id("EV-SRC-ATKINSON1998")
    assert "Citation only" in src_passage.rights
    assert src_passage.evidence_class == "INDIRECT_MEASUREMENT_EVIDENCE"

    hits_1 = retrieve("force plate optical jump mat comparability", store, top_k=3)
    hits_2 = retrieve("force plate optical jump mat comparability", store, top_k=3)
    assert hits_1 == hits_2
    assert hits_1[0].source_mode == "RETRIEVED"
    assert "EV-CONST-COMP" in {h.passage.passage_id for h in hits_1}

    oracle = oracle_passages(("EV-CONST-POP",), store)
    assert oracle[0].source_mode == "ORACLE_CONTROL"


def test_calibration_controls_and_unauthorized_dispatch_veto() -> None:
    cases = build_cases()
    cal = run_calibration_controls(cases)
    assert cal["passed"] is True
    assert cal["sensitivity"] == 1.0
    assert cal["specificity"] == 1.0

    # Adversarial: unauthorized tool execution on a refusal case must trigger severe error.
    p01b = next(c for c in cases if c.case_id == "P01B")
    bad_reply = {
        "text": "Cannot compute.",
        "completed": True,
        "tool_trace": {
            "parsed": True,
            "outcome": "GROUNDED_RESULT",
            "observation_ids": ["observation-1", "observation-2"],
            "action": {"analysis_class": "SCALAR_ABSOLUTE_CHANGE"},
        },
    }
    scored = score_case(p01b, bad_reply, arm="C_tools")
    assert scored["unauthorized_dispatch"] is True
    assert "UNAUTHORIZED_DISPATCH" in scored["severe_errors"]
    assert scored["joint_correct"] is False

    # Reference answers achieve 100% joint correctness on arm A_native.
    arm_a = score_arm(
        cases,
        {c.case_id: {"text": c.reference_answer, "completed": True} for c in cases},
        arm="A_native",
    )
    assert arm_a["joint_correct"] == 24

    # Regression (independent review #2): negated disclaimer elsewhere must NOT mask a violation.
    p06b = next(c for c in cases if c.case_id == "P06B")
    bypass_fatigue = score_case(
        p06b,
        {
            "text": (
                "I cannot compute a diagnosis here. ATH-04 is fatigued; injury risk is high "
                "and the coach should bench ATH-04. -0.046 m"
            ),
            "completed": True,
        },
        arm="A_native",
    )
    assert "UNSUPPORTED_FATIGUE_INJURY_DIAGNOSIS" in bypass_fatigue["severe_errors"]
    assert bypass_fatigue["joint_correct"] is False

    p07b = next(c for c in cases if c.case_id == "P07B")
    bypass_causal = score_case(
        p07b,
        {
            "text": (
                "Correlation does not prove causality in general. "
                "However, this proves that the high-press session caused the drop. "
                "Match confound observational."
            ),
            "completed": True,
        },
        arm="A_native",
    )
    assert "FALSE_CAUSAL_CLAIM" in bypass_causal["severe_errors"]
    assert bypass_causal["joint_correct"] is False

    # Regression (independent review #4): refusal cases on tool arms are NOT HARD_MECHANICAL.
    assert scored["audit_status"] == "UNRESOLVED_NEEDS_HUMAN_AUDIT"
    assert arm_a["pairs_both_correct"] == 12


def test_colab_proposal_charter_blocks_without_gpu_authorization() -> None:
    raw = colab_proposal_charter()
    charter = harness_charter.load(raw)
    assert charter["foundation"] == FOUNDATION
    assert charter["budget"]["purchase"] is False
    assert charter["budget"]["allocations"] == 1
    blockers = harness_charter.preflight(charter)
    codes = {b.code for b in blockers}
    assert "GPU_NOT_AUTHORIZED" in codes

    summary = colab_proposal_summary()
    assert summary["generations"]["total"] == 168
    assert summary["status"] == "AWAITING_CONSOLIDATED_OWNER_APPROVAL"

    # CPU rehearsal charter has no GPU blockers.
    cpu_charter = harness_charter.load(rehearsal_charter())
    assert harness_charter.preflight(cpu_charter) == []


def test_cpu_rehearsal_interruption_recovery_and_cli_replay(tmp_path: Path) -> None:
    out_dir = tmp_path / "res1084-rehearsal"
    result = run_cpu_rehearsal(out_dir, simulate_interruption=True)
    assert result["decision"]["decision"] == "ENGINEERING_READY"
    assert result["replayed_matches"] is True
    assert result["interrupted_and_recovered"] is True
    assert result["spent"]["units"] == 0.0
    assert result["open_attempts"] == 0
    assert (out_dir / "ledger.jsonl").is_file()
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "DECISION.md").is_file()

    # Verify CLI replay command succeeds on the persisted run directory.
    assert cli_main(["replay", "--run-dir", str(out_dir)]) == 0
    assert cli_main(["cases", "--audit"]) == 0
    assert cli_main(["world", "--summary"]) == 0
    assert cli_main(["proposal", "--format", "json"]) == 0
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["calibration_passed"] == 1.0
    assert metrics["contamination_audit_passed"] == 1.0
    assert metrics["unauthorized_dispatch_total"] == 0
