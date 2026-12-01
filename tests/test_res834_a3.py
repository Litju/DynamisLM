from __future__ import annotations

import sys
from argparse import Namespace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from scripts import a02_v3_contract as v3
from scripts import a02_v3_precision as precision
from scripts import a02_v3_training as training
from scripts import res834_a3_calibrate as calibration
from scripts import res834_a3_data as data
from scripts import res834_a3_evaluate as evaluate
from scripts import res834_a3_plan as plan
from scripts.a03_model_core import MIN_FREE_VRAM, digest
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


def test_cursor_two_is_durable_before_update_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = Namespace(
        scratch=tmp_path / "scratch", drive=tmp_path, dataset=None, snapshot=None, phase="reference"
    )
    args.scratch.mkdir()
    row = training.TokenExample([1, 2], 1, "synthetic")
    schedule = [{"input_tokens": 1, "target_tokens": 1, "examples": 1}] * 4
    planned = {
        "schedules": {
            "s-hist:100": {
                "tokens_sha256": v3.sha256(v3.canonical([[row.id, row.start, row.ids]]).encode()),
                "first_four_steps": schedule,
                "totals": plan.exposure(schedule),
            }
        }
    }
    monkeypatch.setattr(data, "examples", lambda *_: ([row], []))
    monkeypatch.setattr(plan, "schedule", lambda *_: schedule)
    monkeypatch.setattr(precision, "load_model", lambda *_: None)
    monkeypatch.setattr(training, "attach", lambda *_: None)
    torch = SimpleNamespace(
        manual_seed=lambda _: None,
        cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None, manual_seed_all=lambda _: None),
    )

    def interrupted_fit(*pos: Any, **kwargs: Any) -> Any:
        archive = pos[3] / "checkpoint.tar"
        archive.write_bytes(b"synthetic cursor 2")
        kwargs["post_save"](archive, 2, 0.1)
        assert (tmp_path / "s-hist-step2.tar").read_bytes() == archive.read_bytes()
        raise FloatingPointError("injected update 3 failure")

    monkeypatch.setattr(training, "fit", interrupted_fit)
    report: dict[str, Any] = {"step_events": [], "drive_events": [], "serialization_events": []}
    with pytest.raises(FloatingPointError, match="update 3"):
        calibration.run_schema(args, "s-hist", report, None, planned, None, torch, {}, float("inf"))
    assert report["resume_checkpoint_sha256"] == digest(tmp_path / "s-hist-step2.tar")
    assert '"phase":"DRIVE_VERIFIED"' in (tmp_path / "reference-steps.jsonl").read_text()


def test_failed_parity_preserves_both_archives_and_prior_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = Namespace(scratch=tmp_path / "scratch", drive=tmp_path, snapshot=None, phase="resume")
    receipt: dict[str, Any] = {"binding": {"head": "tested"}, "reports": {}, "phase": "resume"}
    reference = tmp_path / "s-min-reference-final.tar"
    reference.write_bytes(b"synthetic reference")
    reference_hash = digest(reference)
    previous = {"reports": {"s-min": {"final_checkpoint_sha256": reference_hash}}}
    torch = SimpleNamespace(
        version=SimpleNamespace(cuda="13.0"),
        use_deterministic_algorithms=lambda _: None,
        cuda=SimpleNamespace(
            device_count=lambda: 1,
            get_device_name=lambda _: "T4",
            mem_get_info=lambda _: (MIN_FREE_VRAM, 0),
            get_device_capability=lambda _: (7, 5),
            get_device_properties=lambda _: SimpleNamespace(total_memory=1),
            empty_cache=lambda: None,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(precision, "configure", lambda _: None)
    monkeypatch.setattr(calibration, "verify_files", lambda *_: None)
    monkeypatch.setattr(calibration, "require_file_inventory", lambda *_: None)
    monkeypatch.setattr(calibration, "load_pinned_tokenizer", lambda _: None)
    monkeypatch.setattr(training, "unpack", lambda *_: None)

    def differences(*pos: Any) -> dict[str, Any]:
        assert pos[2].read_bytes() == b"synthetic divergence"
        return {"optimizer": "STATE_MISMATCH"}

    monkeypatch.setattr(calibration, "resume_differences", differences)

    def run_schema(args: Any, schema: str, report: dict[str, Any], *rest: Any) -> None:
        if schema == "s-min":
            args.scratch.joinpath("checkpoint.tar").write_bytes(b"synthetic divergence")
            report["next_step"] = 4
            calibration.finish_schema(
                schema, args.phase, tmp_path, args.scratch, report, previous, torch
            )

    monkeypatch.setattr(calibration, "run_schema", run_schema)
    with pytest.raises(calibration.ResumeParityError):
        calibration.persist_phase(args, receipt, previous, {}, {"training_runtime": {}}, 1)
    assert not (tmp_path / "resume.json").exists()
    assert reference.read_bytes() == b"synthetic reference"
    completed = v3.json_object((tmp_path / "resume-s-hist.json").read_text())
    assert completed["status"] == "COMPLETED"
    failed = v3.json_object((tmp_path / "resume.failed.json").read_text())
    assert failed["status"] == "FAILED"
    assert failed["failure"] == "RESUME_PARITY_MISMATCH"
    report = failed["reports"]["s-min"]
    assert report["status"] == "FAILED"
    assert report["reference_resume_parity_passed"] is False
    assert report["resume_differences"] == {"optimizer": "STATE_MISMATCH"}
    assert report["reference_checkpoint_sha256"] == reference_hash
    divergent = tmp_path / "s-min-resume-final.tar"
    assert report["final_checkpoint_sha256"] == digest(divergent)
    with pytest.raises(FileExistsError):
        calibration.publish(reference, divergent)
    assert divergent.read_bytes() == b"synthetic divergence"
