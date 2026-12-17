"""Prepare public assets and rehearse the RES-947 CUDA profile on tiny local fixtures."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from dynamislm.serialization import canonical_hash
from projects.action.inference.a03_model_core import digest
from projects.action.training import a02_v3_training as lora
from projects.reason import sft
from projects.reason.local_profile import QWEN17, RUNTIME, cuda_runtime_identity, verify_artifacts

CUDA_REHEARSAL = "reason-c12-cuda-rehearsal/1.0.0"
ROOT = Path(__file__).resolve().parents[2]


def reviewed_source() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def install() -> None:
    """Install the Reason model stack into the notebook's isolated environment."""
    import sys

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--index-url",
            "https://download.pytorch.org/whl/cu126",
            "torch==2.7.1",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-e",
            str(ROOT),
            *(f"{name}=={version}" for name, version in RUNTIME if name != "torch"),
        ],
        check=True,
    )


def prepare_snapshot(snapshot: Path) -> Path:
    if snapshot.exists():
        verify_artifacts(snapshot, QWEN17)
        return snapshot
    hub = importlib.import_module("huggingface_hub")
    with tempfile.TemporaryDirectory(dir=snapshot.parent) as directory:
        build = Path(directory) / "snapshot"
        build.mkdir()
        for name, _ in QWEN17.artifacts:
            cached = hub.hf_hub_download(QWEN17.model, name, revision=QWEN17.revision)
            shutil.copyfile(cached, build / name)
        verify_artifacts(build, QWEN17)
        build.rename(snapshot)
    return snapshot


def _equal_state(torch: Any, expected: Any, restored: Any) -> bool:
    if isinstance(expected, dict):
        return expected.keys() == restored.keys() and all(
            _equal_state(torch, value, restored[key]) for key, value in expected.items()
        )
    if isinstance(expected, torch.Tensor):
        return bool(torch.equal(expected, restored))
    return bool(expected == restored)


def rehearse(runtime: dict[str, Any]) -> dict[str, Any]:
    """Falsify CUDA singleton updates, the target boundary, and exact checkpoint resume."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    dtype = torch.bfloat16 if runtime["precision"] == "bf16" else torch.float16
    config = sft.CudaPilotSftConfig()
    spec = sft._spec(config)
    spec["cuda_precision"] = runtime["precision"]
    examples = (
        lora.TokenExample(ids=[1, 2, 4, 5, 3], start=2, id="tiny-1"),
        lora.TokenExample(ids=[1, 3, 2, 6, 7, 5], start=3, id="tiny-2"),
        lora.TokenExample(ids=[2, 1, 3, 7, 5], start=3, id="tiny-3"),
    )
    schedule = lora.batches(examples, spec)
    if len(schedule) != 3 or any(len(batch) != 1 for batch in schedule):
        raise ValueError("CUDA rehearsal did not preserve singleton updates")
    qwen = transformers.Qwen3Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    torch.manual_seed(config.seed)
    initial = transformers.Qwen3ForCausalLM(qwen).state_dict()
    identity = {"rehearsal": CUDA_REHEARSAL, "runtime": canonical_hash(runtime)}

    def fit(root: Path, *, stop: int | None = None, restore: Path | None = None) -> dict[str, Any]:
        root.mkdir()
        base = transformers.Qwen3ForCausalLM(qwen)
        base.load_state_dict(initial)
        base.to(device="cuda", dtype=dtype)
        torch.manual_seed(config.seed)
        model = lora.attach(base, spec, restore)
        return lora.fit(
            model,
            examples,
            spec,
            root,
            identity,
            deadline=float("inf"),
            emit=lambda _: None,
            resumed=restore,
            stop_at=stop,
        )

    started = time.monotonic()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        expected = fit(root / "whole")
        prefix = fit(root / "prefix", stop=1)
        unpacked = root / "restored"
        lora.unpack(root / "prefix" / "checkpoint.tar", unpacked)
        resumed = fit(root / "resumed", restore=unpacked)
        expected_tokens = sum(len(example.ids) - example.start for example in examples)
        fields = ("adapter_fingerprint", "initial_adapter_fingerprint", "loss_sum", "target_tokens")
        if (
            prefix["next_step"] != 1
            or resumed["steps_this_session"] != 2
            or resumed["next_step"] != 3
            or resumed["target_tokens"] != expected_tokens
            or any(expected[key] != resumed[key] for key in fields)
        ):
            raise ValueError("CUDA rehearsal did not match uninterrupted training")
        final_states = []
        for arm in ("whole", "resumed"):
            unpacked = root / f"check-{arm}"
            lora.unpack(root / arm / "checkpoint.tar", unpacked)
            final_states.append(
                torch.load(unpacked / "optimizer.pt", map_location="cpu", weights_only=True)
            )
        if not _equal_state(torch, *final_states):
            raise ValueError("CUDA rehearsal optimizer, scheduler, scaler or RNG drifted")

    return {
        "schema": CUDA_REHEARSAL,
        "result": "PASS",
        "commit": reviewed_source(),
        "runtime": runtime,
        "updates": 3,
        "supervised_tokens": expected_tokens,
        "adapter_fingerprint": resumed["adapter_fingerprint"],
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
        "wall_seconds": time.monotonic() - started,
    }


def verify_rehearsal(path: Path, runtime: dict[str, Any]) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("CUDA rehearsal receipt must be a regular file")
    receipt = json.loads(path.read_bytes())
    if (
        receipt.get("schema") != CUDA_REHEARSAL
        or receipt.get("result") != "PASS"
        or receipt.get("runtime") != runtime
        or receipt.get("commit") != reviewed_source()
        or receipt.get("updates") != 3
        or receipt.get("supervised_tokens") != 8
        or not isinstance(receipt.get("peak_gpu_allocated_bytes"), int)
        or receipt["peak_gpu_allocated_bytes"] <= 0
    ):
        raise ValueError("CUDA rehearsal receipt differs from the reviewed run profile")
    return "sha256:" + digest(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("install")
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--snapshot", type=Path, required=True)
    prepare.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "install":
        install()
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    runtime = cuda_runtime_identity()
    if args.receipt.exists():
        verify_rehearsal(args.receipt, runtime)
    else:
        from projects.reason.pilot_run import write_json

        write_json(args.receipt, rehearse(runtime))
    prepare_snapshot(args.snapshot)
    print(json.dumps({"runtime": runtime, "snapshot": str(args.snapshot)}, sort_keys=True))


if __name__ == "__main__":
    main()
