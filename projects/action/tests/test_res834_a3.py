from __future__ import annotations

import os
import sys
from argparse import Namespace
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from scripts.research_ask import prepare_request

from projects.action.contracts import a02_v3_contract as v3
from projects.action.evaluation import a02_v3_precision as precision
from projects.action.evaluation import res834_a3_evaluate as evaluate
from projects.action.inference.a03_model_core import MIN_FREE_VRAM, digest
from projects.action.operations import res834_a3_calibrate as calibration
from projects.action.operations import res834_a3_data as data
from projects.action.operations import res834_a3_plan as plan
from projects.action.operations.res834_a3_calibrate import authorize
from projects.action.training import a02_v3_training as training
from projects.action.training.res833_a2_scenarios import Reading, build_scenario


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
    head = "a" * 40
    grant = {
        "schema": "RES834_OWNER_CALIBRATION_GRANT_V1",
        "decision": "APPROVE_CALIBRATION_ONLY",
        "proposal_sha256": "proposal",
        "head": head,
        "owner_approval": (
            "https://linear.app/alignerr-cmj/issue/RES-834/example"
            "#comment-11111111-1111-1111-1111-111111111111"
        ),
        "issued_at": (now - timedelta(minutes=2)).isoformat(),
        "expires_at": (now + timedelta(hours=2)).isoformat(),
    }
    assert authorize(grant, "proposal", head, now.isoformat(), now) == grant["owner_approval"]
    for invalid in ({}, {**grant, "head": "other"}, {**grant, "decision": "PROPOSED"}):
        with pytest.raises(ValueError, match="owner authorization"):
            authorize(invalid, "proposal", head, now.isoformat(), now)
    with pytest.raises(ValueError, match="outside"):
        authorize(grant, "proposal", head, now.isoformat(), now + timedelta(days=3))


def test_a100_proposal_and_rate_budget_bind_same_workload() -> None:
    t4, _ = plan.calibration_proposal(digest(plan.PROPOSAL))
    a100, gpu = plan.calibration_proposal(digest(plan.A100_PROPOSAL))
    assert gpu == "A100"
    assert a100["request_limits"] == {**t4["request_limits"], "gpu": "A100"}
    assert a100["reference"] == t4["reference"] and a100["resume"] == t4["resume"]
    assert plan.a100_allocation_seconds(a100, 6, 0, "reference") == 1140
    assert plan.a100_allocation_seconds(a100, 6, 2.0, "resume") == 1080
    with pytest.raises(ValueError, match="cover teardown"):
        plan.a100_allocation_seconds(a100, 6, 3.6, "resume")
    with pytest.raises(ValueError, match="invalid timing"):
        plan.a100_allocation_seconds(a100, 0, 0, "reference")
    assert plan.accelerator_matches(gpu, "NVIDIA A100-SXM4-40GB")
    assert not plan.accelerator_matches(gpu, "Tesla T4")
    with pytest.raises(ValueError, match="unknown calibration proposal"):
        plan.calibration_proposal("0" * 64)


def test_envelope_projects_per_event_costs_for_all_six_schedules() -> None:
    frozen = v3.json_object((plan.SPEC.parent / "exposures-v1.json").read_text())
    epoch = datetime(2026, 12, 1, tzinfo=UTC)
    step2_hash, reference_hash, resume_hash = ("1" * 64, "2" * 64, "3" * 64)
    hist_hashes = ("a" * 64, "b" * 64, "c" * 64)
    grant = {
        "schema": "RES834_OWNER_CALIBRATION_GRANT_V1",
        "decision": "APPROVE_CALIBRATION_ONLY",
        "proposal_sha256": digest(plan.PROPOSAL),
        "head": "4" * 40,
        "owner_approval": (
            "https://linear.app/alignerr-cmj/issue/RES-834/example"
            "#comment-11111111-1111-1111-1111-111111111111"
        ),
        "issued_at": (epoch - timedelta(minutes=1)).isoformat(),
        "expires_at": (epoch + timedelta(hours=1)).isoformat(),
    }
    binding = plan.calibration_binding(grant, grant["proposal_sha256"], grant["head"])

    def at(offset: int) -> str:
        return (epoch + timedelta(seconds=offset)).isoformat()

    def receipt(phase: str, offset: int, start: int) -> dict[str, Any]:
        reports = {}
        for schema in data.SCHEMAS:
            first = frozen["schedules"][f"{schema}:100"]["first_four_steps"]
            cursor_two, reference_final, resume_final = (
                hist_hashes if schema == "s-hist" else (step2_hash, reference_hash, resume_hash)
            )
            final_hash = resume_final if start else reference_final
            reports[schema] = {
                "status": "COMPLETED",
                "target_schema": schema,
                "next_step": 4,
                "loss_sum": 10.5,
                "adapter_fingerprint": "5" * 64,
                "data_order_sha256": "6" * 64,
                "target_tokens": plan.exposure(first)["target_tokens"],
                "reference_resume_parity_passed": phase == "resume",
                "resume_differences": {},
                "resume_checkpoint_sha256": cursor_two,
                "restored_checkpoint_sha256": cursor_two,
                "final_checkpoint_sha256": final_hash,
                "checkpoint_sha256": final_hash,
                "reference_checkpoint_sha256": reference_final,
                "steps_this_session": 4 - start,
                "exposure": plan.exposure(first[start:]),
                "step_events": [{"step": step, "seconds": 2.0} for step in range(start + 1, 5)],
                "dataset_seconds": 2,
                "model_load_seconds": 5,
                "adapter_attach_seconds": 7,
                "checkpoint_read_seconds": 8,
                "optimizer_restore_seconds": 9,
                "training_engine_overhead_seconds": 4,
                "calibration_journal_seconds": 3,
                "serialization_events": [
                    {"cursor": cursor, "seconds": 3 if cursor else 1}
                    for cursor in ([3, 4, 4] if start else [0, 1, 2, 3, 4, 4])
                ],
                "drive_events": [
                    {
                        "cursor": cursor,
                        "sha256": final_hash if cursor == 4 else cursor_two,
                        "write_seconds": 4,
                        "readback_seconds": 2,
                    }
                    for cursor in ([4] if start else [2, 4])
                ],
                "peak_allocated_bytes": 1,
                "peak_reserved_bytes": 1,
            }
        return {
            "phase": phase,
            "binding": dict(binding),
            "status": "COMPLETED",
            "boot_id": phase,
            "accelerator": {"name": "T4"},
            "allocated_at": at(offset),
            "worker_started_at": at(offset + 10),
            "worker_completed_at": at(offset + 150),
            "runtime_initialization_seconds": 2,
            "snapshot_and_tokenizer_load_seconds": 3,
            "reports": reports,
        }

    before, after = receipt("reference", 0, 0), receipt("resume", 170, 2)
    lifecycle: dict[str, Any] = {
        "binding": dict(binding),
        "observed_compute_units": 0.15,
        **{
            receipt["phase"]: {
                "allocated_at": receipt["allocated_at"],
                "teardown_started_at": at(offset + 152),
                "verified_absent_at": at(offset + 161),
                "target_absent": True,
            }
            for offset, receipt in ((0, before), (170, after))
        },
    }
    boundaries = {key: [10, 11] for key in frozen["schedules"]}
    boundaries["s-hist:100"].append(262)

    def envelope(rate: float = 2) -> dict[str, Any]:
        return plan.measured_envelope(
            before,
            after,
            frozen,
            cu_per_hour=rate,
            session_boundaries=boundaries,
            lifecycle=lifecycle,
            grant=grant,
            expected_head=grant["head"],
            evaluation_timings={
                "m0_zero_dev_generations": {"seconds_per_unit": 2, "fixed_seconds": 20}
            },
        )

    result = envelope()
    a100_before, a100_after, a100_lifecycle = deepcopy((before, after, lifecycle))
    a100_hash = digest(plan.A100_PROPOSAL)
    a100_grant = {**grant, "proposal_sha256": a100_hash}
    a100_proposal, _ = plan.calibration_proposal(a100_hash)
    a100_lifecycle["binding"]["proposal_sha256"] = a100_hash
    a100_lifecycle["reference"]["verified_absent_at"] = at(162)
    for record in (a100_before, a100_after):
        record["binding"]["proposal_sha256"] = a100_hash
        record["accelerator"] = {
            "name": "NVIDIA A100-SXM4-40GB",
            "compute_capability": [8, 0],
            "total_memory_bytes": 40 * 1024**3,
        }
        spent = 0.02 if record["phase"] == "reference" else 0.29
        record["rate_limit"] = {
            "spent_cu": spent,
            "observed_cu_per_hour": 6,
            "allocation_seconds": plan.a100_allocation_seconds(
                a100_proposal, 6, spent, record["phase"]
            ),
        }

    def a100_projection() -> dict[str, Any]:
        return plan.measured_envelope(
            a100_before,
            a100_after,
            frozen,
            cu_per_hour=6,
            session_boundaries=boundaries,
            lifecycle=a100_lifecycle,
            grant=a100_grant,
            expected_head=grant["head"],
        )

    a100_result = a100_projection()
    assert "A100" in a100_result["estimate_basis"]
    assert set(a100_result["training"]) == set(result["training"])
    a100_grant["expires_at"] = at(331)
    with pytest.raises(ValueError, match="allocation limit"):
        a100_projection()
    a100_grant["expires_at"] = grant["expires_at"]
    a100_before["rate_limit"]["spent_cu"] = 0.8
    a100_before["rate_limit"]["allocation_seconds"] = plan.a100_allocation_seconds(
        a100_proposal, 6, 0.8, "reference"
    )
    with pytest.raises(ValueError, match="omits verified reference consumption"):
        a100_projection()
    a100_before["rate_limit"]["spent_cu"] = 0
    a100_before["rate_limit"]["allocation_seconds"] = plan.a100_allocation_seconds(
        a100_proposal, 6, 0, "reference"
    )
    a100_after["rate_limit"]["spent_cu"] = 0
    a100_after["rate_limit"]["allocation_seconds"] = plan.a100_allocation_seconds(
        a100_proposal, 6, 0, "resume"
    )
    with pytest.raises(ValueError, match="omits verified reference consumption"):
        a100_projection()
    for record in (a100_before, a100_after):
        del record["accelerator"]["total_memory_bytes"]
    with pytest.raises(ValueError, match="A100 capability and VRAM"):
        a100_projection()
    assert set(result["training"]) == set(frozen["schedules"])
    for key, model in result["training"].items():
        assert model["planned"] == frozen["schedules"][key]["totals"]
        costs = model["seconds_before_planning_multiplier"]
        assert model["seconds_projected"] == pytest.approx(1.25 * sum(costs.values()))
        assert model["cu_projected"] == pytest.approx(model["seconds_projected"] * 2 / 3600)
    model = result["training"]["s-hist:100"]
    schedule = model["checkpoints"]
    assert schedule["evaluation_checkpoint_cursors"] == [262, 523, 749, 780, 1046]
    assert schedule["drive_transfer_cursors"] == [10, 11, 262, 523, 749, 780, 1046]
    assert schedule["serialization_cursors"].count(10) == 2
    assert schedule["serialization_cursors"].count(11) == 1
    assert schedule["serialization_cursors"].count(262) == 2
    assert schedule["serialization_cursors"].count(1046) == 2
    costs = model["seconds_before_planning_multiplier"]
    assert costs["checkpoint_initialization"] == 1
    assert costs["checkpoint_serialization"] == 3 * (len(schedule["serialization_cursors"]) - 1)
    assert costs["drive_publication_and_readback"] == 6 * 7
    assert costs["checkpoint_restore"] == 17 * 3
    assert costs["allocation_and_provisioning"] == 10 * 4
    assert costs["teardown"] == 9 * 4
    assert costs["runtime_initialization"] == 2 * 4
    assert costs["training_engine_overhead"] == 4 * 4

    evals = result["evaluation"]
    assert evals["baseline"]["status"] == "UNMEASURED"
    baseline = evals["baseline"]["workloads"]["m0_zero_dev_generations"]
    assert baseline["seconds_projected"] == 1.25 * (581 * 2 * 2 + 20)
    assert evals["baseline"]["cu_projected"] is None
    assert (
        evals["checkpoint_selection"]["workloads"]["full_data_dev_generations"]["units"]
        == 581 * 2 * 8
    )
    assert evals["learning_curve"]["workloads"]["subset_dev_generations"]["units"] == 581 * 2 * 4
    assert evals["terminal"]["workloads"]["selected_dev_ood_generations"]["units"] == 291 * 2
    assert evals["terminal"]["workloads"]["arc_selected_questions"]["units"] == 32
    assert result["observed_calibration_compute_units"] == 0.15
    assert result["projection_rate_cu_per_hour"] == 2
    lifecycle["observed_compute_units"] = 3.9
    reconciled = envelope()
    rate = 3.9 * 3600 / (161 * 2)
    assert reconciled["projection_rate_cu_per_hour"] == pytest.approx(rate)
    projected = reconciled["training"]["s-hist:100"]
    assert projected["cu_projected"] == pytest.approx(projected["seconds_projected"] * rate / 3600)
    with pytest.raises(ValueError, match="compute-unit cap"):
        envelope(rate=50)
    lifecycle["observed_compute_units"] = 4.01
    with pytest.raises(ValueError, match="compute-unit cap"):
        envelope()
    lifecycle["observed_compute_units"] = 0.15
    after["reports"]["s-min"]["loss_sum"] = 10.6
    with pytest.raises(ValueError, match="parity"):
        envelope()
    after["reports"]["s-min"]["loss_sum"] = 10.5

    before["reports"]["s-hist"]["non_step_fit_seconds"] = 10000
    before["reports"]["s-hist"]["calibration_journal_seconds"] += 1
    assert envelope() == result
    before["reports"]["s-hist"]["calibration_journal_seconds"] += 1000
    with pytest.raises(ValueError, match="timed events exceed"):
        envelope()
    before["reports"]["s-hist"]["calibration_journal_seconds"] -= 1000
    for record in (before, after, lifecycle):
        record["binding"]["proposal_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sealed proposal"):
        envelope()
    for record in (before, after, lifecycle):
        record["binding"]["proposal_sha256"] = binding["proposal_sha256"]
    for field in ("head", "approval"):
        for record in (before, after, lifecycle):
            del record["binding"][field]
        with pytest.raises(ValueError, match="approved source head"):
            envelope()
        for record in (before, after, lifecycle):
            record["binding"][field] = binding[field]
    after["reports"]["s-min"]["reference_resume_parity_passed"] = False
    with pytest.raises(ValueError, match="parity"):
        envelope()
    after["reports"]["s-min"]["reference_resume_parity_passed"] = True
    del before["reports"]["s-min"]["final_checkpoint_sha256"]
    del after["reports"]["s-min"]["reference_checkpoint_sha256"]
    with pytest.raises(ValueError, match="checkpoint digests"):
        envelope()
    before["reports"]["s-min"]["final_checkpoint_sha256"] = reference_hash
    after["reports"]["s-min"]["reference_checkpoint_sha256"] = reference_hash
    after["reports"]["s-min"]["drive_events"][0]["sha256"] = reference_hash
    with pytest.raises(ValueError, match="checkpoint digests"):
        envelope()
    after["reports"]["s-min"]["drive_events"][0]["sha256"] = resume_hash
    before["reports"]["s-min"]["resume_checkpoint_sha256"] = reference_hash
    before["reports"]["s-min"]["drive_events"][0]["sha256"] = reference_hash
    after["reports"]["s-min"]["restored_checkpoint_sha256"] = reference_hash
    with pytest.raises(ValueError, match="checkpoint digests"):
        envelope()
    before["reports"]["s-min"]["resume_checkpoint_sha256"] = step2_hash
    before["reports"]["s-min"]["drive_events"][0]["sha256"] = step2_hash
    after["reports"]["s-min"]["restored_checkpoint_sha256"] = step2_hash
    before["reports"]["s-min"]["resume_checkpoint_sha256"] = hist_hashes[0]
    before["reports"]["s-min"]["drive_events"][0]["sha256"] = hist_hashes[0]
    after["reports"]["s-min"]["restored_checkpoint_sha256"] = hist_hashes[0]
    with pytest.raises(ValueError, match="shared across schemas"):
        envelope()
    before["reports"]["s-min"]["resume_checkpoint_sha256"] = step2_hash
    before["reports"]["s-min"]["drive_events"][0]["sha256"] = step2_hash
    after["reports"]["s-min"]["restored_checkpoint_sha256"] = step2_hash
    after["status"] = "FAILED"
    with pytest.raises(ValueError, match="completed receipts"):
        envelope()
    after["status"] = "COMPLETED"
    lifecycle["resume"]["target_absent"] = False
    with pytest.raises(ValueError, match="unverified allocation"):
        envelope()


@pytest.mark.parametrize("journal_fails", [False, True])
def test_cursor_two_is_durable_before_update_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal_fails: bool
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
    original_open = Path.open

    def open_file(path: Path, *pos: Any, **kwargs: Any) -> Any:
        if journal_fails and path.name == "reference-steps.jsonl":
            raise OSError("journal unavailable")
        return original_open(path, *pos, **kwargs)

    monkeypatch.setattr(Path, "open", open_file)
    failure = OSError if journal_fails else FloatingPointError
    with pytest.raises(failure, match="journal unavailable" if journal_fails else "update 3"):
        calibration.run_schema(args, "s-hist", report, None, planned, None, torch, {}, float("inf"))
    assert report["resume_checkpoint_sha256"] == digest(tmp_path / "s-hist-step2.tar")
    if not journal_fails:
        assert '"phase":"DRIVE_VERIFIED"' in (tmp_path / "reference-steps.jsonl").read_text()


def test_failed_parity_preserves_both_archives_and_prior_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = Namespace(scratch=tmp_path / "scratch", drive=tmp_path, snapshot=None, phase="resume")
    receipt: dict[str, Any] = {"binding": {"head": "tested"}, "reports": {}, "phase": "resume"}
    reference = tmp_path / "s-min-reference-final.tar"
    reference.write_bytes(b"synthetic reference")
    reference_hash = digest(reference)
    previous = {
        "accelerator": {"name": "T4", "compute_capability": [7, 5], "total_memory_bytes": 1},
        "reports": {"s-min": {"final_checkpoint_sha256": reference_hash}},
    }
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
        report["schema"] = training.SCHEMA
        if schema == "s-min":
            local = args.scratch / "checkpoint.tar"
            local.write_bytes(b"synthetic divergence")
            report["checkpoint_sha256"] = digest(local)
            report["next_step"] = 4
            calibration.finish_schema(
                schema, args.phase, tmp_path, args.scratch, report, previous, torch
            )

    monkeypatch.setattr(calibration, "run_schema", run_schema)
    with pytest.raises(calibration.ResumeParityError):
        calibration.persist_phase(
            args,
            receipt,
            previous,
            {},
            {"training_runtime": {}, "calibration": {"gpu": "Tesla T4"}},
            1,
        )
    assert not (tmp_path / "resume.json").exists()
    assert reference.read_bytes() == b"synthetic reference"
    completed = v3.json_object((tmp_path / "resume-s-hist.json").read_text())
    assert completed["status"] == "COMPLETED"
    assert completed["target_schema"] == "s-hist"
    assert completed["schema"] == training.SCHEMA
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


def test_failed_completion_sync_leaves_no_success_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = Namespace(scratch=tmp_path / "scratch", drive=tmp_path, phase="reference")
    receipt: dict[str, Any] = {"phase": "reference", "reports": {}}

    def phase(args: Namespace, receipt: dict[str, Any], *rest: Any) -> None:
        receipt["reports"] = {schema: {"status": "COMPLETED"} for schema in data.SCHEMAS}

    original_fsync = os.fsync

    def fail_completion_once(fd: int) -> None:
        if (tmp_path / ".reference.json.pending").exists() and not (
            tmp_path / ".reference.failed.json.pending"
        ).exists():
            raise OSError("injected completion sync failure")
        original_fsync(fd)

    monkeypatch.setattr(calibration, "run_phase", phase)
    monkeypatch.setattr(os, "fsync", fail_completion_once)
    with pytest.raises(OSError, match="completion sync failure"):
        calibration.persist_phase(args, receipt, None, {}, {}, 1)
    assert not (tmp_path / "reference.json").exists()
    failed = v3.json_object((tmp_path / "reference.failed.json").read_text())
    assert failed["status"] == "FAILED"
    assert failed["failure"] == "QUALIFICATION_ERROR"
