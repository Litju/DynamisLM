"""Execute one frozen native pilot dispatch on the authorized Colab T4."""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import tarfile
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.reason.conversation import recovery_worker as native
from projects.reason.conversation import worker

RUNTIME = (
    "accelerate==1.11.0",
    "bitsandbytes==0.48.2",
    "datasets==4.3.0",
    "huggingface-hub==0.36.0",
    "Jinja2==3.1.6",
    "peft==0.17.1",
    "safetensors==0.6.2",
    "tokenizers==0.22.1",
    "transformers==4.57.3",
    "trl==0.24.0",
)


def _install() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", *RUNTIME], check=True)


def run(directory: Path) -> None:
    request = json.loads((directory / "dispatch.json").read_bytes())
    output = directory / "output"
    output.mkdir(exist_ok=False)
    _install()
    torch = import_module("torch")
    hub = import_module("huggingface_hub")
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("the approved workload requires one CUDA T4")
    (output / "runtime.json").write_text(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "total_memory": torch.cuda.get_device_properties(0).total_memory,
                "packages": subprocess.check_output(
                    [sys.executable, "-m", "pip", "freeze"],
                    text=True,
                ).splitlines(),
            }
        )
    )
    started = time.monotonic()
    snapshot = Path(
        hub.snapshot_download(
            worker.MODEL,
            revision=worker.REVISION,
            allow_patterns=[
                "*.safetensors",
                "*.safetensors.index.json",
                "*.json",
                "*.txt",
                "*.jinja",
            ],
        )
    )
    tokenizer = native.tokenizer_audit(snapshot)
    (output / "snapshot.json").write_text(
        json.dumps(
            {
                "revision": snapshot.name,
                "setup_seconds": round(time.monotonic() - started, 3),
            }
        )
    )
    if snapshot.name != worker.REVISION:
        raise ValueError("foundation snapshot differs from the pinned revision")
    _, model = worker.load(source=str(snapshot))
    adapter_dir = directory / "adapter"
    if request["stage"] == "selection":
        native.train(tokenizer, model, worker.read_rows(directory / "train.jsonl"), adapter_dir)
        with tarfile.open(output / "checkpoint.tar", "x") as archive:
            archive.add(adapter_dir, arcname="adapter")
        del model
        gc.collect()
        worker.release()
        _, model = worker.load(source=str(snapshot))
    elif (directory / "checkpoint.tar").is_file():
        with tarfile.open(directory / "checkpoint.tar") as archive:
            archive.extractall(directory, filter="data")
    active_adapter = False
    for job in request["jobs"]:
        if job["adapter"] and not active_adapter:
            model = _restore(model, adapter_dir)
            active_adapter = True
        if active_adapter != job["adapter"]:
            raise ValueError("untouched and adapted jobs are out of order")
        name = job["name"]
        native.generate(
            tokenizer,
            model,
            worker.read_rows(directory / f"{name}.jsonl"),
            output / f"{name}.jsonl",
            label=name,
            budget=job["budget"],
            seed=job["seed"],
        )
    (output / "finished.json").write_text(
        json.dumps(
            {
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
            }
        )
    )


def _restore(model: Any, adapter: Path) -> Any:
    restored = import_module("peft").PeftModel.from_pretrained(model, str(adapter)).eval()
    metrics = json.loads((adapter / "metrics.json").read_bytes())
    if worker.adapter_digest(restored) != metrics["adapter_sha256"]:
        raise ValueError("reloaded adapter differs from the verified checkpoint")
    return restored


if __name__ == "__main__":
    run(Path(sys.argv[1]))
