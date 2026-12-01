from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from scripts import a02_v3_contract as v3
from scripts import res834_a3_data as data
from scripts import res834_a3_evaluate as evaluate
from scripts import res834_a3_plan as plan
from scripts.res833_a2_scenarios import Reading, build_scenario
from scripts.res834_a3_calibrate import authorize
from scripts.research_ask import prepare_request


def case(key: str, cluster: str, split: str) -> dict[str, Any]:
    return {"example_id": key, "scenario_id": cluster, "split": split}


def test_cluster_subsets_are_nested_and_refuse_heldout() -> None:
    rows = [case(str(i), str(i // 2), "TRAIN") for i in range(10)]
    smaller, larger = (set(plan.subset(rows, fraction)) for fraction in (25, 50))
    assert smaller < larger
    for subset in (smaller, larger):
        assert all((index ^ 1) in subset for index in subset)
    with pytest.raises(ValueError, match="TRAIN"):
        plan.subset([case("o", "c", "DEV-OOD")], 25)


def test_s_min_syntax_and_scientific_incoherence_are_separate() -> None:
    row: dict[str, Any] = {"request": {"observations": [{}]}}
    minimal = {
        "analysis_class": v3.NONE,
        "observation_ids": ["observation-1"],
        "target_claims": {"measurement": [], "relationship": []},
    }
    raw = v3.format_action(minimal)
    scored = evaluate.score(row, "s-min", raw, "MODEL_EOS")
    assert scored["syntax"] is True and scored["exact"] is False
    assert scored["admission"] is None
    with pytest.raises(ValueError):
        data.syntax("s-min", v3.format_action({**minimal, "operation": v3.NONE}), ["observation-1"])
    with pytest.raises(ValueError):
        data.syntax("s-min", raw, [])
    completed = {**minimal, "observation_ids": []}
    assert data.parse("s-min", v3.format_action(completed), [])["operation"] == v3.NONE


def test_s_min_routes_only_completed_canonical_actions_to_trusted_execution() -> None:
    scenario = build_scenario(
        "res834-numerical-oracle", (Reading(0, "body-mass", 74.0), Reading(2, "body-mass", 76.0))
    )
    bound = prepare_request(scenario, "What is the signed change in body mass?")
    minimal = {
        "analysis_class": "SCALAR_ABSOLUTE_CHANGE",
        "observation_ids": ["observation-1", "observation-2"],
        "target_claims": {"measurement": ["NUMERICAL_CHANGE"], "relationship": []},
    }
    raw = v3.format_action(minimal)
    row = {
        "request": bound.model_request(),
        "gold_action": {
            **minimal,
            "operation": v3.operation_for("SCALAR_ABSOLUTE_CHANGE", 2),
        },
    }
    unit = bound.entries[0].observation.result.unit
    assert unit is not None
    complete = evaluate.score(
        row, "s-min", raw, "MODEL_EOS", bound=bound, numeric_oracle=(2.0, unit.identifier.stable_id)
    )
    assert complete["exact"] and complete["admission"]["executed"]
    assert complete["numerical_correct"] is True
    incomplete = evaluate.score(row, "s-min", raw, "INCOMPLETE", bound=bound)
    assert incomplete["syntax"] and not incomplete["exact"] and incomplete["admission"] is None


def test_checkpoint_selection_and_gate_use_distinct_splits() -> None:
    rows = [case("a", "x", "DEV"), case("b", "y", "DEV")]
    scores = {"a": True, "b": True}
    assert evaluate.select_dev(rows, {("s-min", 5): scores, ("s-hist", 5): scores}) == ("s-hist", 5)
    ood = [{**row, "split": "DEV-OOD"} for row in rows]
    with pytest.raises(ValueError, match="DEV"):
        evaluate.select_dev(ood, {("s-min", 5): scores})
    m0 = {
        f"{arm}:{decoder}": {"a": False, "b": False}
        for arm in ("m0-zero", "m0-three-shot")
        for decoder in ("C1", "N")
    }
    assert evaluate.progression(ood, scores, m0)["passed"]
    m0["m0-three-shot:N"] = scores
    assert not evaluate.progression(ood, scores, m0)["passed"]


def test_calibration_grant_is_bound_to_proposal_head_and_window() -> None:
    now = datetime(2026, 12, 1, 23, 2, tzinfo=UTC)
    grant = {
        "schema": "RES834_OWNER_CALIBRATION_GRANT_V1",
        "decision": "APPROVE_CALIBRATION_ONLY",
        "proposal_sha256": "proposal",
        "head": "head",
        "owner_approval": (
            "https://linear.app/alignerr-cmj/issue/RES-834/example"
            "#comment-11111111-1111-1111-1111-111111111111"
        ),
        "issued_at": (now - timedelta(minutes=2)).isoformat(),
        "expires_at": (now + timedelta(hours=2)).isoformat(),
    }
    assert authorize(grant, "proposal", "head", now.isoformat(), now) == grant["owner_approval"]
    for invalid in ({}, {**grant, "head": "other"}, {**grant, "decision": "PROPOSED"}):
        with pytest.raises(ValueError, match="owner authorization"):
            authorize(invalid, "proposal", "head", now.isoformat(), now)
    with pytest.raises(ValueError, match="outside"):
        authorize(grant, "proposal", "head", now.isoformat(), now + timedelta(days=3))


def test_envelope_requires_measured_parity_and_uses_exposure() -> None:
    step = {"examples": 2, "input_tokens": 20, "target_tokens": 5}
    steps = [step] * 4
    frozen = {
        "schedules": {
            f"{schema}:100": {
                "first_four_steps": steps,
                "totals": plan.exposure([step] * 20),
            }
            for schema in data.SCHEMAS
        }
    }

    def receipt(phase: str, occupied: list[dict[str, int]]) -> dict[str, Any]:
        return {
            "phase": phase,
            "binding": "synthetic",
            "reports": {
                schema: {
                    "reference_resume_parity_passed": phase == "resume",
                    "steps_this_session": len(occupied),
                    "exposure": plan.exposure(occupied),
                    "step_events": [{"seconds": 2.0}] * len(occupied),
                    "setup_seconds": 10.0,
                    "non_step_fit_seconds": 3.0,
                    "final_publish_seconds": 2.0,
                    "peak_allocated_bytes": 1,
                    "peak_reserved_bytes": 1,
                }
                for schema in data.SCHEMAS
            },
        }

    before, after = receipt("reference", steps), receipt("resume", steps[2:])
    modelled = plan.measured_envelope(before, after, frozen, cu_per_hour=2, sessions_per_arm=1)
    assert modelled["s-hist"]["seconds_projected"] == 87.5
    assert modelled["s-min"]["observed_input_tokens_per_second"] == 10
    after["reports"]["s-min"]["reference_resume_parity_passed"] = False
    with pytest.raises(ValueError, match="parity"):
        plan.measured_envelope(before, after, frozen, cu_per_hour=2, sessions_per_arm=1)
