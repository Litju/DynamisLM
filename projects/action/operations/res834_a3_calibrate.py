"""Run only the separately approved two-session A3 calibration on Colab."""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.evaluation import a02_v3_precision as precision
from projects.action.inference.a03_model_core import (
    MIN_FREE_VRAM,
    MODEL_FILES,
    digest,
    verify_files,
)
from projects.action.inference.a03_model_runtime import require_file_inventory
from projects.action.operations import res834_a3_data as data
from projects.action.operations import res834_a3_plan as plan
from projects.action.operations.a02_v3_preflight import load_pinned_tokenizer
from projects.action.training import a02_v3_training as training


def authorize(
    grant: dict[str, Any],
    proposal_hash: str,
    head: str,
    allocated_at: str,
    now: datetime,
) -> str:
    binding = plan.calibration_binding(grant, proposal_hash, head)
    start, end = plan.timestamp(grant["issued_at"]), plan.timestamp(grant["expires_at"])
    allocation = plan.timestamp(allocated_at)
    if not start <= allocation <= now < end <= start + timedelta(hours=48):
        raise ValueError("authorization or Colab allocation time is outside the approved scope")
    return binding["approval"]


def pending_path(target: Path) -> Path:
    if os.path.lexists(target):
        raise FileExistsError(target)
    # Every writer claims the same pending name exclusively until promotion.
    return target.with_name(f".{target.name}.pending")


def promote_verified(pending: Path, target: Path) -> None:
    if os.path.lexists(target):
        raise FileExistsError(target)
    pending.rename(target)


def publish(source: Path, target: Path) -> dict[str, Any]:
    started = time.monotonic()
    expected = digest(source)
    pending = pending_path(target)
    with source.open("rb") as src, pending.open("xb") as dest:
        shutil.copyfileobj(src, dest)
        dest.flush()
        os.fsync(dest.fileno())
    written = time.monotonic()
    if digest(pending) != expected:
        raise ValueError("Drive checkpoint readback differs")
    promote_verified(pending, target)
    return {
        "sha256": expected,
        "write_seconds": written - started,
        "readback_seconds": time.monotonic() - written,
    }


def write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    payload = (v3.canonical(receipt) + "\n").encode()
    pending = pending_path(path)
    with pending.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    if pending.read_bytes() != payload:
        raise ValueError("Drive receipt readback differs")
    promote_verified(pending, path)


def _same_state(a: Any, b: Any, torch: Any) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and bool(torch.equal(a, b))
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_state(a[k], b[k], torch) for k in a)
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(_same_state(x, y, torch) for x, y in zip(a, b, strict=True))
    return bool(a == b)


class ResumeParityError(ValueError):
    pass


def resume_differences(
    result: dict[str, Any], reference: dict[str, Any], local: Path, prior: Path, torch: Any
) -> dict[str, Any]:
    from safetensors.torch import load_file  # type: ignore[import-not-found]

    differences: dict[str, Any] = {}
    for key in (
        "adapter_fingerprint",
        "loss_sum",
        "target_tokens",
        "data_order_sha256",
        "next_step",
    ):
        if result[key] != reference[key]:
            differences[key] = {"reference": reference[key], "resume": result[key]}
    training.unpack(local, prior / "new-final")
    resumed_adapter = load_file(prior / "new-final/adapter_model.safetensors", device="cpu")
    reference_adapter = load_file(prior / "reference-final/adapter_model.safetensors", device="cpu")
    adapter_names = resumed_adapter.keys() | reference_adapter.keys()
    adapter_mismatches = sorted(
        name
        for name in adapter_names
        if name not in resumed_adapter
        or name not in reference_adapter
        or not _same_state(resumed_adapter[name], reference_adapter[name], torch)
    )
    if not adapter_names or adapter_mismatches:
        differences["adapter_tensors"] = adapter_mismatches if adapter_names else "EMPTY_STATE"
    state = torch.load(prior / "new-final/optimizer.pt", map_location="cpu", weights_only=True)
    expected = torch.load(
        prior / "reference-final/optimizer.pt", map_location="cpu", weights_only=True
    )
    differences.update(
        {
            key: "STATE_MISMATCH"
            for key in state.keys()
            | expected.keys()
            | {"optimizer", "scheduler", "scaler", "cpu_rng", "cuda_rng"}
            if key not in state
            or key not in expected
            or not _same_state(state[key], expected[key], torch)
        }
    )
    return differences


def finish_schema(
    schema: str,
    phase: str,
    drive: Path,
    root: Path,
    report: dict[str, Any],
    previous: dict[str, Any] | None,
    torch: Any,
) -> None:
    local = root / "checkpoint.tar"
    target = drive / f"{schema}-{phase}-final.tar"
    event = publish(local, target)
    report["drive_events"].append({"cursor": report["next_step"], "file": target.name, **event})
    report["final_checkpoint_sha256"] = event["sha256"]
    if report["checkpoint_sha256"] != event["sha256"]:
        raise ValueError("published checkpoint differs from the training result")
    if previous is not None:
        reference = previous["reports"][schema]
        archive = drive / f"{schema}-reference-final.tar"
        report["reference_checkpoint_sha256"] = digest(archive)
        if report["reference_checkpoint_sha256"] != reference["final_checkpoint_sha256"]:
            raise ValueError("persistent reference checkpoint digest differs")
        training.unpack(archive, root / "reference-final")
        differences = resume_differences(report, reference, target, root, torch)
        report["resume_differences"] = differences
        report["reference_resume_parity_passed"] = not differences
        if differences:
            raise ResumeParityError("post-resume training state differs")
    elif "resume_checkpoint_sha256" not in report:
        raise ValueError("step two persistence was not verified")


def run_schema(
    args: argparse.Namespace,
    schema: str,
    report: dict[str, Any],
    previous: dict[str, Any] | None,
    planned: dict[str, Any],
    tokenizer: Any,
    torch: Any,
    binding: dict[str, str],
    deadline: float,
) -> None:
    if deadline <= time.monotonic():
        raise TimeoutError("calibration wall-clock cap reached")
    root = args.scratch / schema
    root.mkdir()
    started = time.monotonic()
    rows, _ = data.examples(args.dataset, tokenizer, schema)
    spec = plan.fit_spec(schema, 100, calibration=True)
    schedule = plan.schedule(rows, spec)
    frozen = planned["schedules"][f"{schema}:100"]
    tokens = v3.sha256(v3.canonical([[e.id, e.start, e.ids] for e in rows]).encode())
    if (
        tokens != frozen["tokens_sha256"]
        or schedule[:4] != frozen["first_four_steps"]
        or plan.exposure(schedule) != frozen["totals"]
    ):
        raise ValueError("calibration input or optimizer plan differs from CPU qualification")
    report["dataset_seconds"] = time.monotonic() - started
    restored = None
    if previous is not None:
        started = time.monotonic()
        prior_archive = args.drive / f"{schema}-step2.tar"
        report["restored_checkpoint_sha256"] = digest(prior_archive)
        if (
            report["restored_checkpoint_sha256"]
            != previous["reports"][schema]["resume_checkpoint_sha256"]
        ):
            raise ValueError("persistent resume checkpoint digest differs")
        restored = root / "restored"
        training.unpack(prior_archive, restored)
        if v3.json_object((restored / "metadata.json").read_text())["next_step"] != 2:
            raise ValueError("persistent resume cursor differs")
        report["checkpoint_read_seconds"] = time.monotonic() - started
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(spec["adaptation"]["optimizer"]["seed"])
    torch.cuda.manual_seed_all(spec["adaptation"]["optimizer"]["seed"])
    started = time.monotonic()
    base = precision.load_model(args.snapshot, spec["base_precision"])
    report["model_load_seconds"] = time.monotonic() - started
    started = time.monotonic()
    model = training.attach(base, spec, restored)
    report["adapter_attach_seconds"] = time.monotonic() - started

    def progress(event: dict[str, Any]) -> None:
        started = time.monotonic()
        with (args.drive / f"{args.phase}-steps.jsonl").open("a") as stream:
            stream.write(v3.canonical({"schema": schema, **event}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        report["calibration_journal_seconds"] += time.monotonic() - started

    def emit(event: dict[str, Any]) -> None:
        report["step_events"].append(event)
        progress(event)

    def saved(archive: Path, cursor: int, seconds: float) -> None:
        event = {"cursor": cursor, "seconds": seconds}
        report["serialization_events"].append(event)
        if previous is None and cursor == 2 and "resume_checkpoint_sha256" not in report:
            target = args.drive / f"{schema}-step2.tar"
            published = {"cursor": cursor, "file": target.name, **publish(archive, target)}
            report["resume_checkpoint_sha256"] = published["sha256"]
            report["drive_events"].append(published)
            progress({"phase": "SERIALIZED", **event})
            progress({"phase": "DRIVE_VERIFIED", **published})
        else:
            progress({"phase": "SERIALIZED", **event})

    def restored_state(seconds: float) -> None:
        report["optimizer_restore_seconds"] = seconds

    report["calibration_journal_seconds"] = 0.0
    started = time.monotonic()
    result = training.fit(
        model,
        rows,
        spec,
        root,
        {**binding, "schema": schema},
        deadline=deadline,
        emit=emit,
        resumed=restored,
        stop_at=4,
        post_save=saved,
        on_restore=restored_state,
    )
    # These intervals are disjoint. Calibration journal and cursor-2 Drive writes
    # belong to their own events and must not enter per-session engine overhead.
    report["training_engine_overhead_seconds"] = (
        time.monotonic()
        - started
        - sum(event["seconds"] for event in report["step_events"])
        - sum(event["seconds"] for event in report["serialization_events"])
        - sum(
            event["write_seconds"] + event["readback_seconds"] for event in report["drive_events"]
        )
        - report.get("optimizer_restore_seconds", 0.0)
        - report["calibration_journal_seconds"]
    )
    report.update(result)
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    start = 0 if previous is None else 2
    if result["next_step"] != 4 or result["steps_this_session"] != 4 - start:
        raise TimeoutError("calibration departed from its exact bounded update plan")
    report["exposure"] = plan.exposure(schedule[start:4])
    finish_schema(schema, args.phase, args.drive, root, report, previous, torch)


def run_phase(
    args: argparse.Namespace,
    receipt: dict[str, Any],
    previous: dict[str, Any] | None,
    planned: dict[str, Any],
    settings: dict[str, Any],
    deadline: float,
) -> None:
    started = time.monotonic()
    runtime = settings["training_runtime"]
    if {name: version(name) for name in runtime} != runtime:
        raise ValueError("unpinned Colab runtime")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch  # type: ignore[import-not-found]

    gpu = settings["calibration"]["gpu"]
    device_name = torch.cuda.get_device_name(0) if torch.cuda.device_count() == 1 else ""
    if (
        torch.version.cuda != "13.0"
        or not plan.accelerator_matches(gpu, device_name)
        or torch.cuda.mem_get_info(0)[0] < MIN_FREE_VRAM
    ):
        raise ValueError(f"calibration requires one {gpu} and the pinned CUDA profile")
    receipt["accelerator"] = {
        "name": device_name,
        "compute_capability": torch.cuda.get_device_capability(0),
        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
    }
    if previous is not None and v3.canonical(previous["accelerator"]) != v3.canonical(
        receipt["accelerator"]
    ):
        raise ValueError("resume hardware differs from the reference")
    precision.configure("float32")
    torch.use_deterministic_algorithms(True)
    receipt["runtime_initialization_seconds"] = time.monotonic() - started
    started = time.monotonic()
    files = MODEL_FILES | data.frozen_manifest()["tokenizer"]["files"]
    require_file_inventory(args.snapshot, files)
    verify_files(args.snapshot, files)
    tokenizer = load_pinned_tokenizer(args.snapshot)
    receipt["snapshot_and_tokenizer_load_seconds"] = time.monotonic() - started

    for schema in data.SCHEMAS:
        report: dict[str, Any] = {
            "target_schema": schema,
            "status": "IN_PROGRESS",
            "step_events": [],
            "serialization_events": [],
            "drive_events": [],
        }
        receipt["reports"][schema] = report
        schema_path = args.drive / f"{args.phase}-{schema}.json"
        run_schema(
            args, schema, report, previous, planned, tokenizer, torch, receipt["binding"], deadline
        )
        completed = {**report, "status": "COMPLETED"}
        write_receipt(
            schema_path,
            {
                "binding": receipt["binding"],
                "phase": args.phase,
                **completed,
            },
        )
        report["status"] = "COMPLETED"
        gc.collect()
        torch.cuda.empty_cache()


def persist_phase(
    args: argparse.Namespace,
    receipt: dict[str, Any],
    previous: dict[str, Any] | None,
    planned: dict[str, Any],
    settings: dict[str, Any],
    deadline: float,
) -> None:
    try:
        args.scratch.mkdir()
        run_phase(args, receipt, previous, planned, settings, deadline)
        if set(receipt["reports"]) != set(data.SCHEMAS) or any(
            report["status"] != "COMPLETED"
            or (args.phase == "resume" and report.get("reference_resume_parity_passed") is not True)
            for report in receipt["reports"].values()
        ):
            raise ValueError("calibration phase lacks completed schema evidence")
        # Only a staged and verified completion receipt may admit a following phase.
        write_receipt(
            args.drive / f"{args.phase}.json",
            {
                **receipt,
                "status": "COMPLETED",
                "worker_completed_at": datetime.now(UTC).isoformat(),
            },
        )
    except Exception as exc:
        if isinstance(exc, ResumeParityError):
            classification = "RESUME_PARITY_MISMATCH"
        elif isinstance(exc, TimeoutError):
            classification = "RESOURCE_LIMIT"
        elif isinstance(exc, FloatingPointError):
            classification = "NUMERICAL_FAILURE"
        else:
            classification = "QUALIFICATION_ERROR"
        for report in receipt["reports"].values():
            if report["status"] == "IN_PROGRESS":
                report["status"] = "FAILED"
        write_receipt(
            args.drive / f"{args.phase}.failed.json",
            {
                **receipt,
                "status": "FAILED",
                "failure": classification,
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        raise


def run(args: argparse.Namespace) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v3.ROOT, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=v3.ROOT, check=True)
    now = datetime.now(UTC)
    grant = v3.json_object(args.approval.read_text())
    proposal_hash = grant["proposal_sha256"]
    proposal, gpu = plan.calibration_proposal(proposal_hash)
    approved_by = authorize(grant, proposal_hash, head, args.allocated_at, now)
    if "COLAB_RELEASE_TAG" not in os.environ:
        raise ValueError("calibration needs a Colab runtime")
    settings = plan.specification()
    limits = settings["calibration"] = proposal["request_limits"]
    planned = v3.json_object(plan.SPEC.with_name("exposures-v1.json").read_text())
    allocation_limit = limits["maximum_minutes_per_allocation"] * 60
    teardown_reserve = 60
    if gpu == "A100":
        allocation_limit = plan.a100_allocation_seconds(
            proposal, args.observed_cu_per_hour, args.spent_cu, args.phase
        )
        teardown_reserve = proposal["a100_rate_policy"]["teardown_reserve_seconds"]
    approved_until = min(
        plan.timestamp(args.allocated_at) + timedelta(seconds=allocation_limit),
        plan.timestamp(grant["expires_at"]),
    )
    deadline = time.monotonic() + (approved_until - now).total_seconds() - teardown_reserve
    if deadline <= time.monotonic():
        raise ValueError("Colab time budget is exhausted")
    approved_drive = Path(grant["drive_directory"])
    if not approved_drive.is_absolute() or args.drive.resolve() != approved_drive.resolve():
        raise ValueError("persistent directory differs from approved private destination")
    if not args.drive.is_dir():
        raise ValueError("owner must mount the private persistent calibration directory")
    existing = args.drive / "reference.json"
    if (args.phase == "resume") != existing.is_file():
        raise ValueError("calibration phases must be consecutive with a completed reference")
    binding = {"head": head, "proposal_sha256": proposal_hash, "approval": approved_by}
    previous = v3.json_object(existing.read_text()) if args.phase == "resume" else None
    if previous is not None and (
        previous["binding"] != binding
        or previous.get("status") != "COMPLETED"
        or (args.drive / "reference.failed.json").exists()
        or set(previous.get("reports", {})) != set(data.SCHEMAS)
        or any(report.get("status") != "COMPLETED" for report in previous["reports"].values())
    ):
        raise ValueError("persistent reference is incomplete or belongs to another authorization")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if previous is not None and previous["boot_id"] == boot:
        raise ValueError("resume requires a fresh Colab VM")
    if (
        previous is not None
        and gpu == "A100"
        and (previous["rate_limit"]["observed_cu_per_hour"] != args.observed_cu_per_hour)
    ):
        raise ValueError("A100 resume rate differs from the reference")
    receipt: dict[str, Any] = {
        "binding": binding,
        "phase": args.phase,
        "boot_id": boot,
        "allocated_at": args.allocated_at,
        "worker_started_at": now.isoformat(),
        "checkpoint_scope": "CALIBRATION_DIAGNOSTIC_ONLY",
        "reports": {},
    }
    if gpu == "A100":
        receipt["rate_limit"] = {
            "observed_cu_per_hour": args.observed_cu_per_hour,
            "spent_cu": args.spent_cu,
            "allocation_seconds": allocation_limit,
        }
    write_receipt(args.drive / f"{args.phase}.started.json", {**receipt, "status": "STARTED"})
    persist_phase(args, receipt, previous, planned, settings, deadline)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reference", "resume"))
    for item in ("snapshot", "dataset", "drive", "scratch", "approval"):
        parser.add_argument(f"--{item}", required=True, type=Path)
    parser.add_argument("--allocated-at", required=True)
    parser.add_argument("--observed-cu-per-hour", type=float)
    parser.add_argument("--spent-cu", type=float)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
