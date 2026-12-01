"""Run only the separately approved two-session A3 calibration on an existing Colab T4."""

from __future__ import annotations

import argparse
import gc
import os
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any

from scripts import a02_v3_contract as v3
from scripts import a02_v3_precision as precision
from scripts import a02_v3_training as training
from scripts import res834_a3_data as data
from scripts import res834_a3_plan as plan
from scripts.a02_v3_preflight import load_pinned_tokenizer
from scripts.a03_model_core import MIN_FREE_VRAM, MODEL_FILES, digest, verify_files
from scripts.a03_model_runtime import require_file_inventory

PROPOSAL = v3.ROOT / "experiments/a3/calibration-proposal-v1.json"


def timestamp(raw: str) -> datetime:
    date = datetime.fromisoformat(raw)
    if date.utcoffset() != timedelta(0):
        raise ValueError("authorization time must be UTC")
    return date


def authorize(
    grant: dict[str, Any],
    proposal_hash: str,
    head: str,
    allocated_at: str,
    now: datetime,
) -> str:
    if (
        grant.get("schema") != "RES834_OWNER_CALIBRATION_GRANT_V1"
        or grant.get("decision") != "APPROVE_CALIBRATION_ONLY"
        or grant.get("proposal_sha256") != proposal_hash
        or grant.get("head") != head
        or not re.fullmatch(
            r"https://linear\.app/alignerr-cmj/issue/RES-834/[a-z0-9-]+#comment-[0-9a-f-]{36}",
            str(grant.get("owner_approval", "")),
        )
    ):
        raise ValueError("missing owner authorization for this calibration and head")
    start, end = timestamp(grant["issued_at"]), timestamp(grant["expires_at"])
    allocation = timestamp(allocated_at)
    if not start <= allocation <= now < end <= start + timedelta(hours=48):
        raise ValueError("authorization or Colab allocation time is outside the approved scope")
    return str(grant["owner_approval"])


def publish(source: Path, target: Path) -> str:
    expected = digest(source)
    with source.open("rb") as src, target.open("xb") as dest:
        shutil.copyfileobj(src, dest)
        dest.flush()
        os.fsync(dest.fileno())
    if digest(target) != expected:
        raise ValueError("Drive checkpoint readback differs")
    return expected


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


def _verify_resume(
    result: dict[str, Any], reference: dict[str, Any], local: Path, prior: Path, torch: Any
) -> None:
    for key in (
        "adapter_fingerprint",
        "loss_sum",
        "target_tokens",
        "data_order_sha256",
        "next_step",
    ):
        if result[key] != reference[key]:
            raise ValueError(f"resumed execution disagrees with the reference: {key}")
    training.unpack(local, prior / "new-final")
    state = torch.load(prior / "new-final/optimizer.pt", map_location="cpu", weights_only=True)
    expected = torch.load(
        prior / "reference-final/optimizer.pt", map_location="cpu", weights_only=True
    )
    if not _same_state(state, expected, torch):
        raise ValueError("post-resume optimizer, scheduler, scaler or RNG state differs")


def run(args: argparse.Namespace) -> None:
    proposal_hash = digest(PROPOSAL)
    proposal = v3.json_object(PROPOSAL.read_text())
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v3.ROOT, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=v3.ROOT, check=True)
    now = datetime.now(UTC)
    grant = v3.json_object(args.approval.read_text())
    approved_by = authorize(grant, proposal_hash, head, args.allocated_at, now)
    if (
        proposal["specification_sha256"] != digest(plan.SPEC)
        or "COLAB_RELEASE_TAG" not in os.environ
    ):
        raise ValueError("calibration needs the frozen specification and a Colab runtime")
    settings = plan.specification()
    exposure_path = plan.SPEC.parent / "exposures-v1.json"
    if (
        proposal["request_limits"] != settings["calibration"]
        or digest(exposure_path) != proposal["exposure_sha256"]
    ):
        raise ValueError("calibration limits or CPU exposure receipt differ")
    planned = v3.json_object(exposure_path.read_text())
    approved_until = min(
        timestamp(args.allocated_at) + timedelta(minutes=45), timestamp(grant["expires_at"])
    )
    deadline = time.monotonic() + (approved_until - now).total_seconds() - 60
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
    if previous is not None and previous["binding"] != binding:
        raise ValueError("persistent reference belongs to another authorization")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if previous is not None and previous["boot_id"] == boot:
        raise ValueError("resume requires a fresh Colab VM")
    receipt_path = args.drive / f"{args.phase}.json"
    with (args.drive / f"{args.phase}.started.json").open("x") as f:
        f.write(v3.canonical({**binding, "allocated_at": args.allocated_at}) + "\n")
    args.scratch.mkdir()
    runtime = settings["training_runtime"]
    if {name: version(name) for name in runtime} != runtime:
        raise ValueError("unpinned Colab runtime")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch  # type: ignore[import-not-found]

    if (
        torch.version.cuda != "13.0"
        or torch.cuda.device_count() != 1
        or "T4" not in torch.cuda.get_device_name(0)
        or torch.cuda.mem_get_info(0)[0] < MIN_FREE_VRAM
    ):
        raise ValueError("calibration requires one T4 and the pinned CUDA profile")
    accelerator = {
        "name": torch.cuda.get_device_name(0),
        "compute_capability": torch.cuda.get_device_capability(0),
        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
    }
    precision.configure("float32")
    torch.use_deterministic_algorithms(True)
    files = MODEL_FILES | data.frozen_manifest()["tokenizer"]["files"]
    require_file_inventory(args.snapshot, files)
    verify_files(args.snapshot, files)
    tokenizer = load_pinned_tokenizer(args.snapshot)
    reports: dict[str, Any] = {}
    for schema in data.SCHEMAS:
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
        identity = {**binding, "schema": schema}
        events: list[dict[str, Any]] = []
        restored = None
        if previous is not None:
            prior_archive = args.drive / f"{schema}-step2.tar"
            if digest(prior_archive) != previous["reports"][schema]["resume_checkpoint_sha256"]:
                raise ValueError("persistent resume checkpoint digest differs")
            restored = root / "restored"
            training.unpack(prior_archive, restored)
            if v3.json_object((restored / "metadata.json").read_text())["next_step"] != 2:
                raise ValueError("persistent resume cursor differs")
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(spec["adaptation"]["optimizer"]["seed"])
        torch.cuda.manual_seed_all(spec["adaptation"]["optimizer"]["seed"])
        base = precision.load_model(args.snapshot, spec["base_precision"])
        model = training.attach(base, spec, restored)
        setup = time.monotonic() - started
        retained: str | None = None

        def emit(
            event: dict[str, Any],
            schema: str = schema,
            root: Path = root,
            events: list[dict[str, Any]] = events,
        ) -> None:
            nonlocal retained
            events.append(event)
            with (args.drive / f"{args.phase}-steps.jsonl").open("a") as stream:
                stream.write(v3.canonical({"schema": schema, **event}) + "\n")
            if args.phase == "reference" and event["step"] == 3:
                retained = publish(root / "checkpoint.tar", args.drive / f"{schema}-step2.tar")

        fit_started = time.monotonic()
        result = training.fit(
            model,
            rows,
            spec,
            root,
            identity,
            deadline=deadline,
            emit=emit,
            resumed=restored,
            stop_at=4,
        )
        if result["next_step"] != 4 or result["steps_this_session"] != (
            4 if previous is None else 2
        ):
            raise TimeoutError("calibration departed from its exact bounded update plan")
        report = {
            **result,
            "setup_seconds": setup,
            "non_step_fit_seconds": time.monotonic()
            - fit_started
            - sum(event["seconds"] for event in events),
            "step_events": events,
            "exposure": plan.exposure(schedule[0 if previous is None else 2 : 4]),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        if previous is None:
            if retained is None:
                raise ValueError("step two persistence was not verified")
            report["resume_checkpoint_sha256"] = retained
        else:
            reference = previous["reports"][schema]
            archive = args.drive / f"{schema}-reference-final.tar"
            if digest(archive) != reference["final_checkpoint_sha256"]:
                raise ValueError("persistent reference checkpoint digest differs")
            training.unpack(archive, root / "reference-final")
            _verify_resume(result, reference, root / "checkpoint.tar", root, torch)
            report["reference_resume_parity_passed"] = True
        publish_started = time.monotonic()
        report["final_checkpoint_sha256"] = publish(
            root / "checkpoint.tar", args.drive / f"{schema}-{args.phase}-final.tar"
        )
        report["final_publish_seconds"] = time.monotonic() - publish_started
        reports[schema] = report
        del model, base
        gc.collect()
        torch.cuda.empty_cache()
    with receipt_path.open("x") as f:
        f.write(
            v3.canonical(
                {
                    "binding": binding,
                    "phase": args.phase,
                    "boot_id": boot,
                    "accelerator": accelerator,
                    "allocated_at": args.allocated_at,
                    "reports": reports,
                }
            )
            + "\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reference", "resume"))
    for item in ("snapshot", "dataset", "drive", "scratch", "approval"):
        parser.add_argument(f"--{item}", required=True, type=Path)
    parser.add_argument("--allocated-at", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
