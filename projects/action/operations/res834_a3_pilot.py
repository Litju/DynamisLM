"""Execute one authorized allocation of the frozen RES-834 feasibility pilot."""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.evaluation import a02_v3_precision as precision
from projects.action.evaluation import res834_a3_evaluate as evaluate
from projects.action.inference import a03_model_core as core
from projects.action.inference.a03_model_runtime import require_file_inventory
from projects.action.inference.a03_token_decoder import TokenMask, Vocabulary
from projects.action.operations import res834_a3_calibrate as storage
from projects.action.operations import res834_a3_data as data
from projects.action.operations import res834_a3_pilot_budget as budget
from projects.action.operations import res834_a3_pilot_data as pilot
from projects.action.operations import res834_a3_plan as plan
from projects.action.operations.a02_v3_preflight import load_pinned_tokenizer
from projects.action.training import a02_v3_training as training

PROPOSAL = v3.ROOT / "projects/action/experiments/a3/pilot-proposal-v1.json"
PREREGISTRATION = v3.ROOT / "projects/action/docs/A3-PREPARATION.md"
RECOVERY_CURSORS = (10, 20, 30, 35)
FINAL = RECOVERY_CURSORS[-1]
CALL_RESERVE_SECONDS = 30


def read(path: Path) -> dict[str, Any]:
    return v3.json_object(path.read_text())


def restore_checkpoint(
    drive: Path,
    scratch: Path,
    identity: dict[str, Any],
    schedule: list[dict[str, int]],
    specification_sha256: str,
    data_order_sha256: str,
    *,
    pinned_receipt: tuple[Path, str] | None = None,
) -> tuple[Path | None, int]:
    if pinned_receipt is None:
        receipts = sorted(drive.glob("allocation-*/checkpoint-*.json"), reverse=True)
    else:
        receipts = [pinned_receipt[0]]
    best = 0
    chosen = None
    for receipt_path in receipts:
        payload = receipt_path.read_bytes()
        if pinned_receipt is not None and v3.sha256(payload) != pinned_receipt[1]:
            raise ValueError("pilot recovery receipt digest differs")
        receipt = v3.json_object(payload.decode())
        cursor = receipt.get("cursor")
        if (
            type(cursor) is not int
            or not 0 < cursor <= len(schedule)
            or receipt_path.name != f"checkpoint-{cursor:02d}.json"
            or receipt.get("identity") != identity
        ):
            raise ValueError("pilot recovery receipt identity or cursor differs")
        archive = receipt_path.with_suffix(".tar")
        if core.digest(archive) != receipt.get("sha256"):
            raise ValueError("pilot recovery archive digest differs")
        if cursor > best:
            best, chosen = cursor, archive
    if chosen is None:
        return None, 0
    restored = scratch / "restored"
    training.unpack(chosen, restored)
    meta = read(restored / "metadata.json")
    expected = {
        "identity": identity,
        "next_step": best,
        "total_steps": len(schedule),
        "completed": best == len(schedule),
        "specification_sha256": specification_sha256,
        "data_order_sha256": data_order_sha256,
        "target_tokens": plan.exposure(schedule[:best])["target_tokens"],
        "adapter_sha256": core.digest(restored / "adapter_model.safetensors"),
    }
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError("pilot checkpoint metadata, exposure or adapter differs")
    if best == len(schedule) and meta["adapter_fingerprint"] == meta["initial_adapter_fingerprint"]:
        raise ValueError("terminal checkpoint has unchanged adapter")
    return restored, best


def persist_checkpoint(
    archive: Path, directory: Path, cursor: int, identity: dict[str, Any]
) -> None:
    if cursor == 0:
        return
    target = directory / f"checkpoint-{cursor:02d}.tar"
    receipt = target.with_suffix(".json")
    if receipt.exists():
        return  # fit may serialize a periodic checkpoint again when stopping at that same cursor.
    published = storage.publish(archive, target)
    if core.digest(target) != published["sha256"]:
        raise ValueError("promoted pilot checkpoint readback differs")
    storage.write_receipt(receipt, {"identity": identity, "cursor": cursor, **published})


def train(
    snapshot: Path,
    scratch: Path,
    directory: Path,
    examples: list[training.TokenExample],
    spec: dict[str, Any],
    identity: dict[str, Any],
    restored: Path | None,
    deadline: float,
) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    torch.manual_seed(spec["adaptation"]["optimizer"]["seed"])
    torch.cuda.manual_seed_all(spec["adaptation"]["optimizer"]["seed"])
    model = training.attach(precision.load_model(snapshot, "float16"), spec, restored)
    fit_dir = scratch / "fit"
    fit_dir.mkdir()

    def emit(event: dict[str, Any]) -> None:
        storage.write_receipt(directory / f"update-{event['step']:02d}.json", event)

    result = training.fit(
        model,
        examples,
        spec,
        fit_dir,
        identity,
        deadline=deadline,
        emit=emit,
        resumed=restored,
        checkpoint_cursors=RECOVERY_CURSORS,
        post_save=lambda archive, cursor, _: persist_checkpoint(
            archive, directory, cursor, identity
        ),
    )
    del model
    return result


def release_training_memory(torch: Any, before_bytes: int) -> dict[str, int]:
    """Require the training tensors to be gone before loading any FP32 weights."""
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    allocated = int(torch.cuda.memory_allocated())
    free, total = map(int, torch.cuda.mem_get_info())
    if allocated > before_bytes or free < core.MIN_FREE_VRAM:
        raise ValueError("training allocations remain or FP32 inference lacks free VRAM")
    return {"allocated_bytes": allocated, "free_bytes": free, "total_bytes": total}


def untouched_parameters(model: Any) -> tuple[tuple[str, int, int], ...]:
    if hasattr(model, "peft_config") or getattr(model, "_hf_peft_config_loaded", False):
        raise ValueError("M0 must be the untouched foundation model")
    precision.verify_parameters(model, "float32")
    return tuple((name, id(param), param._version) for name, param in model.named_parameters())


def dev_loss(model: Any, cases: list[dict[str, Any]], deadline: float) -> float:
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel  # type: ignore[import-not-found]

    loss, count = 0.0, 0
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for case in cases:
            if time.monotonic() + CALL_RESERVE_SECONDS >= deadline:
                raise TimeoutError("pilot optional DEV loss deadline reached")
            ids, start = case["loss_example"]["ids"], case["loss_example"]["start"]
            tokens = torch.tensor([ids[:-1]], device=model.device)
            targets = torch.tensor(ids[start:], device=model.device)
            logits = model(tokens, use_cache=False, logits_to_keep=len(targets)).logits
            if logits.dtype != torch.float32 or not bool(torch.isfinite(logits).all().item()):
                raise ValueError("pilot DEV loss logits must be finite stock FP32")
            loss += float(torch.nn.functional.cross_entropy(logits[0], targets, reduction="sum"))
            count += len(targets)
    return loss / count


def evaluate_models(
    snapshot: Path,
    tokenizer: Any,
    packet: dict[str, Any],
    directory: Path,
    restored: Path,
    identity: dict[str, Any],
    deadline: float,
) -> dict[str, Any]:
    from peft import PeftModel  # type: ignore[import-not-found]

    terminal = read(restored / "metadata.json")
    adapter_sha = terminal["adapter_sha256"]
    model = precision.load_model(snapshot, "float32")
    m0 = untouched_parameters(model)
    m0_identity = precision.verify_parameters(model, "float32")
    mask = TokenMask(Vocabulary.from_tokenizer(tokenizer))
    outputs: dict[str, dict[str, Any]] = {}
    for arm, schema in pilot.MODEL_SCHEMAS.items():
        if arm == "m2":
            if untouched_parameters(model) != m0:
                raise ValueError("M0 parameters changed before adapter attachment")
            model = PeftModel.from_pretrained(model, restored, is_trainable=False).eval()
            precision.verify_parameters(model, "float32")
        arm_outputs: dict[str, Any] = {}
        for index, case in enumerate(packet["dev"]):
            case_id = case["example_id"]
            prompt = case["prompts"][arm]
            filename = f"eval-{arm}-{index:02d}.json"
            prior = list(directory.parent.glob(f"allocation-*/{filename}"))
            binding = {
                "identity": identity,
                "arm": arm,
                "case_id": case_id,
                "prompt_sha256": core.tokens_sha256(prompt),
                "adapter_sha256": adapter_sha if arm == "m2" else None,
            }
            if prior:
                if len(prior) != 1:
                    raise ValueError("pilot DEV result has duplicate durable receipts")
                entry = read(prior[0])
                if entry.get("binding") != binding or entry.get("output_sha256") != output_digest(
                    entry["raw"], entry["completion"]
                ):
                    raise ValueError("pilot DEV result binding differs")
            else:
                if time.monotonic() + CALL_RESERVE_SECONDS >= deadline:
                    raise TimeoutError("pilot evaluation work deadline reached")
                started = time.monotonic()
                raw, completion = evaluate.generate(
                    model,
                    tokenizer,
                    mask,
                    case["request"],
                    prompt,
                    schema,
                    "C1",
                    deadline,
                    prompt_limit=4096 if arm == "m0-three-shot" else 1536,
                )
                entry = {
                    "binding": binding,
                    "raw": raw,
                    "completion": completion,
                    "output_sha256": output_digest(raw, completion),
                    "seconds": time.monotonic() - started,
                }
                storage.write_receipt(directory / filename, entry)
            arm_outputs[case_id] = {"raw": entry["raw"], "completion": entry["completion"]}
        outputs[arm] = arm_outputs
    report = pilot.score_outputs(packet, outputs)
    report["m0_identity"] = {**m0_identity, "base_revision": identity["base_revision"]}
    report["dev_loss"] = {"status": "SKIPPED_FOR_BUDGET"}
    if time.monotonic() + 180 < deadline:
        try:
            with model.disable_adapter():
                m0_loss = dev_loss(model, packet["dev"], deadline)
            m2_loss = dev_loss(model, packet["dev"], deadline)
        except TimeoutError:
            return report
        report["dev_loss"] = {"status": "COMPLETED", "m0-zero": m0_loss, "m2": m2_loss}
    return report


def output_digest(raw: str, completion: str) -> str:
    return v3.sha256(v3.canonical([raw, completion]).encode())


def run(args: argparse.Namespace) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v3.ROOT, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=v3.ROOT, check=True)
    proposal = read(PROPOSAL)
    proposal_sha = core.digest(PROPOSAL)
    grant = read(args.approval)
    ledger = read(args.ledger)
    binding = budget.validate_grant(grant, proposal_sha, head)
    limits = budget.post_assignment_budget(proposal, ledger, grant, datetime.now(UTC))
    deadline = time.monotonic() + (limits["worker_deadline"] - datetime.now(UTC)).total_seconds()
    if (
        deadline <= time.monotonic()
        or "COLAB_RELEASE_TAG" not in os.environ
        or args.drive.resolve() != Path(grant["drive_directory"]).resolve()
        or not args.drive.is_dir()
        or core.digest(PREREGISTRATION) != proposal["preregistration_sha256"]
        or core.digest(args.inputs) != proposal["inputs_sha256"]
    ):
        raise ValueError("pilot grant, input, runtime or persistent destination differs")

    index = len(ledger["prior"]) + 1
    prior = args.drive / f"allocation-{index - 1}"
    if index > 1:
        previous = ledger["prior"][0]
        if prior.is_dir():
            started = read(prior / "started.json")
            if (
                started["binding"] != binding
                or started["endpoint"] != previous["endpoint"]
                or (prior / "failed.json").exists()
            ):
                raise ValueError("pilot recovery has no eligible prior allocation")
        elif previous["worker_status"] != "INTERRUPTED":
            raise ValueError("pilot recovery has no previous worker receipt")
    if any(args.drive.glob("allocation-*/result.json")):
        raise ValueError("pilot evaluation is already complete")
    args.scratch.mkdir()
    directory = args.drive / f"allocation-{index}"
    directory.mkdir()
    launch = {"binding": binding, "endpoint": ledger["active"]["endpoint"]}
    storage.write_receipt(directory / "started.json", launch)

    try:
        run_work(args, proposal, directory, binding, deadline)
    except TimeoutError:
        storage.write_receipt(directory / "stopped.json", {**launch, "status": "RESOURCE_LIMIT"})
    except Exception as exc:
        storage.write_receipt(
            directory / "failed.json",
            {**launch, "error_type": type(exc).__name__, "error": str(exc)},
        )
        raise


def run_work(
    args: argparse.Namespace,
    proposal: dict[str, Any],
    directory: Path,
    binding: dict[str, Any],
    deadline: float,
) -> None:
    runtime = plan.specification()["training_runtime"]
    if {name: version(name) for name in runtime} != runtime:
        raise ValueError("unpinned pilot runtime")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    if (
        torch.version.cuda != "13.0"
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_name(0) != "Tesla T4"
        or torch.cuda.get_device_capability(0) != (7, 5)
    ):
        raise ValueError("pilot requires the calibrated T4 profile")
    precision.configure("float32")
    torch.use_deterministic_algorithms(True)
    before_bytes = int(torch.cuda.memory_allocated())
    release_training_memory(torch, before_bytes)
    expected_files = core.MODEL_FILES | data.frozen_manifest()["tokenizer"]["files"]
    require_file_inventory(args.snapshot, expected_files)
    core.verify_files(args.snapshot, expected_files)
    tokenizer = load_pinned_tokenizer(args.snapshot)
    packet = read(args.inputs)
    examples, _ = pilot.validate_packet(packet)
    spec = pilot.fit_spec()
    schedule = plan.schedule(examples, spec)
    identity = {
        **binding,
        "inputs_sha256": proposal["inputs_sha256"],
        "base_revision": plan.specification()["base_revision"],
        "runtime": runtime,
        "accelerator": "Tesla T4",
        "total_vram_bytes": int(torch.cuda.get_device_properties(0).total_memory),
    }
    spec_sha = v3.sha256(v3.canonical(spec).encode())
    order_sha = v3.sha256(
        v3.canonical(
            [[examples[i].id for i in batch] for batch in training.batches(examples, spec)]
        ).encode()
    )
    restored, cursor = restore_checkpoint(
        args.drive, args.scratch, identity, schedule, spec_sha, order_sha
    )
    if cursor < FINAL:
        result = train(
            args.snapshot, args.scratch, directory, examples, spec, identity, restored, deadline
        )
        if not result["completed"]:
            raise TimeoutError("pilot fit stopped at a verified update boundary")
        restored, cursor = restore_checkpoint(
            args.drive, args.scratch / "terminal", identity, schedule, spec_sha, order_sha
        )
    if cursor != FINAL or restored is None:
        raise ValueError("verified terminal pilot checkpoint is missing")
    memory = release_training_memory(torch, before_bytes)
    report = evaluate_models(
        args.snapshot, tokenizer, packet, directory, restored, identity, deadline
    )
    storage.write_receipt(
        directory / "result.json",
        {
            "identity": identity,
            "status": "DEV_SCORED_PENDING_TEARDOWN",
            "checkpoint": read(restored / "metadata.json"),
            "fp32_admission": memory,
            "dev": report,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "inputs", "drive", "scratch", "approval", "ledger"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
