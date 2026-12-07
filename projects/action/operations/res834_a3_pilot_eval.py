"""Evaluate the verified RES-834 terminal adapter in a fresh FP32-only process."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.evaluation import a02_v3_precision as precision
from projects.action.inference import a03_model_core as core
from projects.action.inference.a03_model_runtime import require_file_inventory
from projects.action.operations import res834_a3_calibrate as storage
from projects.action.operations import res834_a3_data as data
from projects.action.operations import res834_a3_pilot as pilot
from projects.action.operations import res834_a3_pilot_data as pilot_data
from projects.action.operations import res834_a3_pilot_eval_budget as budget
from projects.action.operations import res834_a3_plan as plan
from projects.action.operations.a02_v3_preflight import load_pinned_tokenizer

PROPOSAL = pilot.PROPOSAL.with_name("pilot-eval-proposal-v1.json")


def restore_terminal(
    proposal: dict[str, Any],
    inputs: Path,
    checkpoint_directory: Path,
    scratch: Path,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    checkpoint = proposal["terminal_checkpoint"]
    root = checkpoint_directory / checkpoint["allocation_directory"]
    receipt_path = root / "checkpoint-35.json"
    if core.digest(receipt_path) != checkpoint["receipt_sha256"]:
        raise ValueError("terminal checkpoint receipt bytes differ")
    receipt = pilot.read(receipt_path)
    if (
        receipt.get("cursor") != pilot.FINAL
        or receipt.get("sha256") != checkpoint["archive_sha256"]
        or receipt.get("identity") != checkpoint["training_identity"]
    ):
        raise ValueError("terminal checkpoint receipt authority differs")
    if core.digest(inputs) != proposal["inputs_sha256"]:
        raise ValueError("sealed pilot packet bytes differ")
    packet = pilot.read(inputs)
    examples, _ = pilot_data.validate_packet(packet)
    spec = pilot_data.fit_spec()
    spec_sha = v3.sha256(v3.canonical(spec).encode())
    schedule = plan.schedule(examples, spec)
    restored, cursor = pilot.restore_checkpoint(
        checkpoint_directory,
        scratch,
        checkpoint["training_identity"],
        schedule,
        spec_sha,
        packet["training_order_sha256"],
        pinned_receipt=(receipt_path, checkpoint["receipt_sha256"]),
    )
    if restored is None or cursor != pilot.FINAL:
        raise ValueError("evaluation requires the complete cursor-35 checkpoint")
    meta = pilot.read(restored / "metadata.json")
    if (
        meta["adapter_sha256"] != checkpoint["adapter_sha256"]
        or meta["target_tokens"] != checkpoint["target_tokens"]
    ):
        raise ValueError("terminal adapter or exposure differs")
    return restored, meta, packet


def gpu_processes() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "UNAVAILABLE", "command": command, "error": type(exc).__name__}
    return {
        "status": "OK" if result.returncode == 0 else "UNAVAILABLE",
        "command": command,
        "exit_code": result.returncode,
        "stdout": result.stdout.splitlines(),
        "stderr": result.stderr.strip(),
    }


def memory_admission(cuda: Any) -> dict[str, Any]:
    cuda.synchronize()
    free, total = map(int, cuda.mem_get_info(0))
    allocated = int(cuda.memory_allocated(0))
    reserved = int(cuda.memory_reserved(0))
    failures = []
    if allocated > 0:
        failures.append("RESIDUAL_CUDA_ALLOCATIONS")
    if free < core.MIN_FREE_VRAM:
        failures.append("INSUFFICIENT_FREE_VRAM")
    return {
        "allocated_bytes": allocated,
        "reserved_bytes": reserved,
        "free_bytes": free,
        "total_bytes": total,
        "maximum_allocated_bytes": 0,
        "minimum_free_bytes": core.MIN_FREE_VRAM,
        "failure_reasons": failures,
        "gpu_compute_processes": gpu_processes(),
    }


def evaluate_terminal(
    args: argparse.Namespace,
    proposal: dict[str, Any],
    launch: dict[str, Any],
    deadline: float,
) -> None:
    runtime = plan.specification()["training_runtime"]
    if {name: version(name) for name in runtime} != runtime:
        raise ValueError("unpinned evaluation runtime")
    expected_files = core.MODEL_FILES | data.frozen_manifest()["tokenizer"]["files"]
    require_file_inventory(args.snapshot, expected_files)
    core.verify_files(args.snapshot, expected_files)
    restored, meta, packet = restore_terminal(proposal, args.inputs, args.checkpoints, args.scratch)
    tokenizer = load_pinned_tokenizer(args.snapshot)

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch  # type: ignore[import-not-found]

    if (
        torch.version.cuda != "13.0"
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_name(0) != "Tesla T4"
        or torch.cuda.get_device_capability(0) != (7, 5)
    ):
        raise ValueError("evaluation requires the calibrated T4 runtime profile")
    precision.configure("float32")
    torch.use_deterministic_algorithms(True)
    admission = memory_admission(torch.cuda)
    storage.write_receipt(args.drive / "fp32-admission.json", {**launch, **admission})
    if admission["failure_reasons"]:
        raise ValueError(", ".join(admission["failure_reasons"]))
    if time.monotonic() >= deadline:
        raise TimeoutError("evaluation work deadline reached before loading FP32")

    # This binding is for new DEV outputs. Checkpoint metadata keeps its original identity.
    identity = {**meta["identity"], **launch}
    directory = args.drive / "allocation-1"
    directory.mkdir()
    report = pilot.evaluate_models(
        args.snapshot, tokenizer, packet, directory, restored, identity, deadline
    )
    storage.write_receipt(
        args.drive / "result.json",
        {
            **launch,
            "status": "DEV_SCORED_PENDING_TEARDOWN",
            "checkpoint": meta,
            "fp32_admission": admission,
            "dev": report,
        },
    )


def run(args: argparse.Namespace) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v3.ROOT, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=v3.ROOT, check=True)
    proposal_raw = PROPOSAL.read_bytes()
    proposal = v3.json_object(proposal_raw.decode())
    if (
        core.digest(pilot.PROPOSAL) != proposal["original_proposal_sha256"]
        or core.digest(pilot.PREREGISTRATION) != proposal["preregistration_sha256"]
        or args.checkpoints.resolve() != Path(proposal["checkpoint_directory"]).resolve()
        or args.drive.resolve() != Path(proposal["evaluation_directory"]).resolve()
        or "COLAB_RELEASE_TAG" not in os.environ
        or not os.path.ismount("/content/drive")
    ):
        raise ValueError("evaluation source, scope or private persistent destination differs")
    grant = pilot.read(args.approval)
    original = args.original_ledger.read_bytes()
    ledger = pilot.read(args.ledger)
    binding = budget.validate_grant(grant, v3.sha256(proposal_raw), head, v3.sha256(original))
    limits = budget.post_assignment_budget(
        proposal, ledger, original, grant, datetime.now(UTC), proposal_raw
    )
    deadline = time.monotonic() + (limits["worker_deadline"] - datetime.now(UTC)).total_seconds()
    launch = {
        "evaluation_authorization": binding,
        "training_identity": proposal["terminal_checkpoint"]["training_identity"],
        "checkpoint_archive_sha256": proposal["terminal_checkpoint"]["archive_sha256"],
        "endpoint": ledger["active"]["endpoint"],
    }
    args.drive.mkdir()
    args.scratch.mkdir()
    storage.write_receipt(args.drive / "started.json", launch)
    try:
        evaluate_terminal(args, proposal, launch, deadline)
    except Exception as exc:
        admission = args.drive / "fp32-admission.json"
        storage.write_receipt(
            args.drive / "failed.json",
            {
                **launch,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "fp32_admission": pilot.read(admission) if admission.is_file() else None,
            },
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "snapshot",
        "inputs",
        "checkpoints",
        "drive",
        "scratch",
        "approval",
        "original-ledger",
        "ledger",
    ):
        parser.add_argument(f"--{name}", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
