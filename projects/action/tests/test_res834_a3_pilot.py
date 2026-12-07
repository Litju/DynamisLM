"""Adversarial checks for pilot-specific checkpoint and model lifecycle binding."""

from __future__ import annotations

import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from projects.action.contracts import a02_v3_contract as v3
from projects.action.evaluation import a02_v3_precision as precision
from projects.action.inference import a03_model_core as core
from projects.action.operations import res834_a3_pilot as pilot
from projects.action.operations import res834_a3_pilot_data as pilot_data
from projects.action.operations import res834_a3_plan as plan
from projects.action.training import a02_v3_training as training


def test_persisted_checkpoint_receipt_and_archive_fail_closed(tmp_path: Path) -> None:
    drive = tmp_path / "drive"
    slot = drive / "allocation-1"
    slot.mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    identity = {"reviewed": "pilot"}
    schedule = [{"examples": 1, "input_tokens": 12, "target_tokens": 2}] * 35
    files = {
        "adapter_config.json": b"{}",
        "adapter_model.safetensors": b"fixture",
        "optimizer.pt": b"fixture",
        "metadata.json": v3.canonical(
            {
                "identity": identity,
                "next_step": 20,
                "total_steps": 35,
                "completed": False,
                "specification_sha256": "spec",
                "data_order_sha256": "order",
                "target_tokens": 40,
                "adapter_sha256": v3.sha256(b"fixture"),
            }
        ).encode(),
    }
    archive = tmp_path / "checkpoint.tar"
    with tarfile.open(archive, "w:") as handle:
        for name, payload in files.items():
            local = tmp_path / name
            local.write_bytes(payload)
            handle.add(local, arcname=name)
    pilot.persist_checkpoint(archive, slot, 20, identity)
    pilot.persist_checkpoint(archive, slot, 20, identity)
    (slot / "checkpoint-30.tar").write_bytes(b"Interrupted before receipt publication")
    restored, cursor = pilot.restore_checkpoint(drive, scratch, identity, schedule, "spec", "order")
    assert cursor == 20 and restored is not None
    assert (restored / "optimizer.pt").read_bytes() == b"fixture"
    assert pilot.read(slot / "checkpoint-20.json")["sha256"] == core.digest(archive)
    with pytest.raises(ValueError, match="identity"):
        pilot.restore_checkpoint(drive, scratch, {"reviewed": "other"}, schedule, "spec", "order")
    (slot / "checkpoint-20.tar").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="archive digest"):
        pilot.restore_checkpoint(drive, scratch, identity, schedule, "spec", "order")


def test_fp32_admission_rejects_live_training_tensors_and_insufficient_vram() -> None:
    calls: list[str] = []
    cuda = SimpleNamespace(
        synchronize=lambda: calls.append("sync"),
        empty_cache=lambda: calls.append("release"),
        memory_allocated=lambda: 10,
        mem_get_info=lambda: (core.MIN_FREE_VRAM, core.MIN_FREE_VRAM + 10),
    )
    torch = SimpleNamespace(cuda=cuda)
    assert pilot.release_training_memory(torch, 10)["free_bytes"] == core.MIN_FREE_VRAM
    assert calls == ["sync", "release"]
    with pytest.raises(ValueError, match="training allocations remain"):
        pilot.release_training_memory(torch, 9)
    cuda.mem_get_info = lambda: (core.MIN_FREE_VRAM - 1, core.MIN_FREE_VRAM + 10)
    with pytest.raises(ValueError, match="lacks free VRAM"):
        pilot.release_training_memory(torch, 10)


def test_untouched_m0_checks_precision_peft_and_weight_version() -> None:
    parameter = SimpleNamespace(
        dtype="torch.float32", _version=1, numel=lambda: 3, element_size=lambda: 4
    )
    model: Any = SimpleNamespace(
        parameters=lambda: [parameter], named_parameters=lambda: [("weight", parameter)]
    )
    original = pilot.untouched_parameters(model)
    parameter._version += 1
    assert pilot.untouched_parameters(model) != original
    parameter.dtype = "torch.float16"
    with pytest.raises(ValueError, match="precision differs"):
        pilot.untouched_parameters(model)
    model.peft_config = {}
    with pytest.raises(ValueError, match="untouched"):
        pilot.untouched_parameters(model)


def test_real_cpu_fit_persistence_and_fp32_inference(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    torch.set_num_threads(2)
    torch.manual_seed(834)
    config = transformers.SmolLM3Config(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    snapshot = tmp_path / "snapshot"
    transformers.SmolLM3ForCausalLM(config).float().save_pretrained(snapshot)
    examples = [training.TokenExample([1, 5 + i, 3, 2], 2, str(i)) for i in range(35)]
    spec = pilot_data.fit_spec()
    spec["adaptation"]["optimizer"]["batch_tokens"] = 3
    schedule = plan.schedule(examples, spec)
    assert len(schedule) == 35
    spec_sha = v3.sha256(v3.canonical(spec).encode())
    order_sha = v3.sha256(
        v3.canonical(
            [[examples[i].id for i in batch] for batch in training.batches(examples, spec)]
        ).encode()
    )
    identity = {"fixture": "tiny CPU SmolLM3"}
    drive = tmp_path / "drive"
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    def fit(index: int, stop_at: int, restored: Path | None = None) -> dict[str, Any]:
        slot = drive / f"allocation-{index}"
        slot.mkdir(parents=True)
        torch.manual_seed(541)
        base = precision.load_model(snapshot, "float32", device="cpu")
        model = training.attach(base, spec, restored)
        return training.fit(
            model,
            examples,
            spec,
            slot,
            identity,
            deadline=float("inf"),
            emit=lambda _: None,
            stop_at=stop_at,
            resumed=restored,
            checkpoint_cursors=pilot.RECOVERY_CURSORS,
            post_save=lambda archive, cursor, _: pilot.persist_checkpoint(
                archive, slot, cursor, identity
            ),
        )

    first = fit(1, 20)
    restored, cursor = pilot.restore_checkpoint(
        drive, scratch, identity, schedule, spec_sha, order_sha
    )
    assert first["next_step"] == cursor == 20
    final = fit(2, 35, restored)
    restored, cursor = pilot.restore_checkpoint(
        drive, scratch / "terminal", identity, schedule, spec_sha, order_sha
    )
    assert final["completed"] and final["steps_this_session"] == 15
    assert cursor == 35 and restored is not None
    base = precision.load_model(snapshot, "float32", device="cpu")
    m0 = pilot.untouched_parameters(base)
    dev = [{"loss_example": {"ids": [1, 5, 3, 2], "start": 2}}]
    reference_loss = pilot.dev_loss(base, dev, float("inf"))
    assert pilot.untouched_parameters(base) == m0
    model = peft.PeftModel.from_pretrained(base, restored, is_trainable=False).eval()
    precision.verify_parameters(model, "float32")
    with model.disable_adapter():
        assert pilot.dev_loss(model, dev, float("inf")) == reference_loss
    assert pilot.dev_loss(model, dev, float("inf")) != reference_loss
