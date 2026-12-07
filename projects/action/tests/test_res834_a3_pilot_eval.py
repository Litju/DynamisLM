"""Check that evaluation-only recovery preserves checkpoint and memory gates."""

from __future__ import annotations

import tarfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from projects.action.contracts import a02_v3_contract as v3
from projects.action.inference import a03_model_core as core
from projects.action.operations import res834_a3_pilot as pilot
from projects.action.operations import res834_a3_pilot_data as pilot_data
from projects.action.operations import res834_a3_pilot_eval as recovery
from projects.action.operations import res834_a3_plan as plan


@pytest.mark.parametrize(
    ("allocated", "below_floor", "reasons"),
    [
        (0, False, []),
        (1, False, ["RESIDUAL_CUDA_ALLOCATIONS"]),
        (0, True, ["INSUFFICIENT_FREE_VRAM"]),
        (1, True, ["RESIDUAL_CUDA_ALLOCATIONS", "INSUFFICIENT_FREE_VRAM"]),
    ],
)
def test_memory_admission_reports_each_original_predicate(
    monkeypatch: pytest.MonkeyPatch, allocated: int, below_floor: bool, reasons: list[str]
) -> None:
    monkeypatch.setattr(
        recovery, "gpu_processes", lambda: {"status": "OK", "stdout": ["gpu process"]}
    )
    cuda = SimpleNamespace(
        synchronize=Mock(),
        mem_get_info=lambda _device: (core.MIN_FREE_VRAM - int(below_floor), 16 * 1024**3),
        memory_allocated=lambda _device: allocated,
        memory_reserved=lambda _device: 64,
    )
    admission = recovery.memory_admission(cuda)
    cuda.synchronize.assert_called_once_with()
    assert admission["failure_reasons"] == reasons
    assert admission["reserved_bytes"] == 64
    assert admission["maximum_allocated_bytes"] == 0
    assert admission["minimum_free_bytes"] == core.MIN_FREE_VRAM
    assert admission["gpu_compute_processes"]["stdout"] == ["gpu process"]


def test_exact_terminal_restoration_uses_original_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    inputs = tmp_path / "inputs.json"
    inputs.write_text('{"training_order_sha256":"order"}')
    spec: dict[str, Any] = {"fake": "spec"}
    monkeypatch.setattr(pilot_data, "validate_packet", lambda _packet: ([], []))
    monkeypatch.setattr(pilot_data, "fit_spec", lambda: spec)
    schedule = [{"examples": 1, "input_tokens": 1, "target_tokens": 1}] * 35
    monkeypatch.setattr(plan, "schedule", lambda _inputs, _spec: schedule)
    training_identity = {"head": "training head", "approval": "historical grant"}
    root = tmp_path / "training"
    slot = root / "allocation-1"
    slot.mkdir(parents=True)
    adapter = b"terminal adapter bytes"
    metadata = {
        "identity": training_identity,
        "next_step": 35,
        "total_steps": 35,
        "completed": True,
        "specification_sha256": v3.sha256(v3.canonical(spec).encode()),
        "data_order_sha256": "order",
        "target_tokens": 35,
        "adapter_sha256": v3.sha256(adapter),
        "initial_adapter_fingerprint": "initial",
        "adapter_fingerprint": "trained",
    }
    archive = slot / "checkpoint-35.tar"
    with tarfile.open(archive, "w") as handle:
        for name, body in {
            "adapter_config.json": b"{}",
            "adapter_model.safetensors": adapter,
            "optimizer.pt": b"opaque optimizer bytes",
            "metadata.json": v3.canonical(metadata).encode(),
        }.items():
            file = tmp_path / name
            file.write_bytes(body)
            handle.add(file, arcname=name)
    receipt = slot / "checkpoint-35.json"
    receipt.write_text(
        v3.canonical({"cursor": 35, "identity": training_identity, "sha256": core.digest(archive)})
    )
    other_slot = root / "allocation-2"
    other_slot.mkdir()
    other_archive = other_slot / archive.name
    changed = v3.canonical({**metadata, "loss_sum": 9000}).encode()
    with tarfile.open(archive) as source, tarfile.open(other_archive, "w") as target:
        for entry in source:
            if entry.name == "metadata.json":
                entry.size = len(changed)
                target.addfile(entry, BytesIO(changed))
            else:
                target.addfile(entry, source.extractfile(entry))
    (other_slot / receipt.name).write_text(
        v3.canonical(
            {"cursor": 35, "identity": training_identity, "sha256": core.digest(other_archive)}
        )
    )
    proposal = {
        "inputs_sha256": core.digest(inputs),
        "terminal_checkpoint": {
            "allocation_directory": "allocation-1",
            "receipt_sha256": core.digest(receipt),
            "archive_sha256": core.digest(archive),
            "training_identity": training_identity,
            "adapter_sha256": v3.sha256(adapter),
            "target_tokens": 35,
        },
    }
    monkeypatch.setattr(pilot, "train", Mock(side_effect=AssertionError("unexpected training")))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    restored, restored_meta, _ = recovery.restore_terminal(proposal, inputs, root, scratch)
    assert restored_meta == metadata
    assert (restored / "adapter_model.safetensors").read_bytes() == adapter
    archive.write_bytes(b"changed archive")
    with pytest.raises(ValueError, match="archive digest"):
        recovery.restore_terminal(proposal, inputs, root, scratch)
