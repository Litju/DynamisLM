"""Execute one frozen native pilot dispatch on the authorized Colab T4.

The controller starts ``launch`` as a detached process and reads ``probe``. No result depends on a
long-lived notebook connection, and the exit status of the worker is recorded in a file.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.reason.conversation import recovery_worker as native
from projects.reason.conversation import worker

MODULE = "projects.reason.conversation.recovery_remote"
CHUNK = 16 * 1024 * 1024
MIN_FREE_BYTES = 20 * 1024**3
TORCH = "torch==2.7.1"
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
# The whole tested Python 3.13 resolution. Torch selects its own CUDA libraries by exact version.
RUNTIME = (
    "accelerate==1.11.0",
    "aiohappyeyeballs==2.7.1",
    "aiohttp==3.14.5",
    "aiosignal==1.4.0",
    "anyio==4.16.0",
    "attrs==26.1.0",
    "bitsandbytes==0.48.2",
    "certifi==2026.11.20",
    "charset-normalizer==3.5.3",
    "datasets==4.3.0",
    "dill==0.4.0",
    "filelock==4.6.1",
    "frozenlist==1.8.0",
    "fsspec==2025.9.0",
    "h11==0.16.0",
    "hf-xet==1.8.2",
    "httpcore==1.0.9",
    "httpx==0.29.0",
    "huggingface-hub==0.36.0",
    "idna==3.22",
    "Jinja2==3.1.6",
    "MarkupSafe==3.0.3",
    "mpmath==1.3.0",
    "multidict==7.3.0",
    "multiprocess==0.70.16",
    "networkx==3.7",
    "numpy==2.5.5",
    "packaging==26.4",
    "pandas==3.1.2",
    "peft==0.17.1",
    "propcache==0.5.4",
    "psutil==7.2.2",
    "pyarrow==27.0.0",
    "python-dateutil==4.0.0",
    "PyYAML==6.0.5",
    "regex==2026.12.19",
    "requests==2.34.2",
    "safetensors==0.6.2",
    "sympy==1.14.0",
    "tokenizers==0.22.1",
    "tqdm==4.70.2",
    "transformers==4.57.3",
    "trl==0.24.0",
    "typing_extensions==4.16.0",
    "tzdata==2026.6",
    "urllib3==2.8.1",
    "xxhash==4.1.0",
    "yarl==1.25.1",
)


def _clean() -> dict[str, str]:
    """Drop notebook settings that would leak packages or pip options into the worker."""
    return {
        **{k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "PIP_"))},
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
        "MPLBACKEND": "agg",
    }


def _environment(directory: Path, log: Any) -> str:
    """Build one isolated interpreter per allocation. Later stages reuse it."""
    venv = directory.parent / ".venv"
    python = str(venv / "bin/python")
    ready = directory.parent / ".venv-ready"
    if ready.is_file():
        return python

    def run(*command: str) -> None:
        print("$", *command, file=log, flush=True)
        subprocess.run(command, check=True, env=_clean(), stdout=log, stderr=subprocess.STDOUT)

    run(sys.executable, "-m", "venv", "--without-pip", str(venv))
    # Colab's system Python can lack ensurepip. Seed only the isolated environment.
    pip = ("install", "--disable-pip-version-check", "--no-input")
    run(sys.executable, "-m", "pip", "--python", python, *pip, "--no-deps", "pip==25.3")
    run(python, "-m", "pip", *pip, "--index-url", TORCH_INDEX, TORCH)
    run(python, "-m", "pip", *pip, *RUNTIME)
    run(python, "-m", "pip", "check")
    ready.touch()
    return python


def _write(path: Path, raw: bytes) -> None:
    pending = path.with_name(f".{path.name}.pending")
    pending.write_bytes(raw)
    pending.replace(path)


def launch(directory: Path) -> int:
    """Install, run and always leave an exit record that the controller can read."""
    code = 1
    with (directory / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
        try:
            python = _environment(directory, log)
            code = subprocess.run(
                [python, "-m", MODULE, "run", str(directory)],
                cwd=directory,
                env=_clean(),
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
            ).returncode
        except Exception as error:
            print(f"{type(error).__name__}: {error}", file=log, flush=True)
        finally:
            _write(directory / "exit.json", json.dumps({"returncode": code}).encode())
    return code


def start(directory: Path) -> int:
    """Detach the worker once. A repeated start reports the first process."""
    record = directory / "pid.json"
    if not record.is_file():
        process = subprocess.Popen(
            [sys.executable, "-m", MODULE, "launch", str(directory)],
            cwd=directory,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        _write(record, json.dumps({"pid": process.pid}).encode())
    return int(json.loads(record.read_bytes())["pid"])


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state not in {"Z", "X"}


def probe(directory: Path) -> dict[str, Any]:
    """Report the exit record, process state and exact digest of every finished write."""
    alive = _alive(int(json.loads((directory / "pid.json").read_bytes())["pid"]))
    record = directory / "exit.json"
    returncode = json.loads(record.read_bytes())["returncode"] if record.is_file() else None
    paths = [p for p in (directory / "output").glob("*") if not p.name.startswith(".")]
    log = directory / "worker.log"
    if returncode is not None or not alive:
        paths.append(log)
    return {
        "running": returncode is None and alive,
        "returncode": returncode,
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()},
        "log_tail": log.read_text(errors="replace")[-1500:] if log.is_file() else "",
    }


def _verify_runtime(output: Path) -> None:
    """Imports, CUDA, 4-bit arithmetic and disk must work before any model weight is read."""
    torch = import_module("torch")
    for name in ("accelerate", "datasets", "peft", "transformers", "trl"):
        import_module(name)
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("the approved workload requires one CUDA T4")
    layer = import_module("bitsandbytes").nn.Linear4bit(
        64, 64, bias=False, compute_dtype=torch.float16, quant_type="nf4"
    )
    result = layer.to("cuda")(torch.ones(2, 64, device="cuda", dtype=torch.float16))
    if not torch.isfinite(result).all():
        raise RuntimeError("4-bit CUDA arithmetic is not finite")
    free = shutil.disk_usage(output).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError("insufficient disk for the pinned foundation")
    _write(
        output / "runtime.json",
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0),
                "python": sys.version,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "total_memory": torch.cuda.get_device_properties(0).total_memory,
                "free_disk_bytes": free,
                "packages": subprocess.check_output(
                    [sys.executable, "-m", "pip", "freeze"], text=True
                ).splitlines(),
            }
        ).encode(),
    )


def _publish_checkpoint(directory: Path, adapter: Path) -> None:
    """Split the checkpoint so that no transfer depends on one large request."""
    cached = directory.parent / "checkpoint.tar"
    with tarfile.open(cached, "w") as archive:
        archive.add(adapter, arcname="adapter")
    raw = cached.read_bytes()
    parts = []
    for number, start_byte in enumerate(range(0, len(raw), CHUNK)):
        name = f"checkpoint.part{number:03d}"
        _write(directory / "output" / name, raw[start_byte : start_byte + CHUNK])
        parts.append(name)
    _write(
        directory / "output/checkpoint.json",
        json.dumps({"parts": parts, "sha256": hashlib.sha256(raw).hexdigest()}).encode(),
    )


def _extract_checkpoint(directory: Path, expected: str) -> None:
    sent, cached = directory / "checkpoint.tar", directory.parent / "checkpoint.tar"
    path = sent if sent.is_file() else cached
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("checkpoint differs from the retained training artifact")
    with tarfile.open(path) as archive:
        archive.extractall(directory, filter="data")


def run(directory: Path) -> None:
    request = json.loads((directory / "dispatch.json").read_bytes())
    output = directory / "output"
    output.mkdir(exist_ok=False)
    _verify_runtime(output)
    torch = import_module("torch")
    started = time.monotonic()
    snapshot = Path(
        import_module("huggingface_hub").snapshot_download(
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
    if snapshot.name != worker.REVISION:
        raise ValueError("foundation snapshot differs from the pinned revision")
    tokenizer = native.tokenizer_audit(snapshot)
    _, model = worker.load(source=str(snapshot))
    _write(
        output / "snapshot.json",
        json.dumps(
            {
                "revision": snapshot.name,
                "setup_seconds": round(time.monotonic() - started, 3),
                "model_gpu_bytes": torch.cuda.memory_allocated(),
            }
        ).encode(),
    )
    adapter_dir = directory / "adapter"
    if request["train"]:
        native.train(tokenizer, model, worker.read_rows(directory / "train.jsonl"), adapter_dir)
        _publish_checkpoint(directory, adapter_dir)
        del model
        gc.collect()
        worker.release()
        _, model = worker.load(source=str(snapshot))
    elif request["checkpoint_sha256"]:
        _extract_checkpoint(directory, request["checkpoint_sha256"])
    active_adapter = False
    for job in request["jobs"]:
        if job["adapter"] and not active_adapter:
            model = _restore(tokenizer, model, adapter_dir, output)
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
            order=request["order"],
        )
    _write(
        output / "finished.json",
        json.dumps(
            {
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
        ).encode(),
    )


def _restore(tokenizer: Any, model: Any, adapter: Path, output: Path) -> Any:
    """Reload the saved adapter, match its digest and prove that it changes the logits."""
    torch = import_module("torch")
    restored = import_module("peft").PeftModel.from_pretrained(model, str(adapter)).eval()
    metrics = json.loads((adapter / "metrics.json").read_bytes())
    if worker.adapter_digest(restored) != metrics["adapter_sha256"]:
        raise ValueError("reloaded adapter differs from the verified checkpoint")
    inputs = tokenizer("State the net force.", return_tensors="pt").to(restored.device)
    with torch.inference_mode():
        adapted = restored(**inputs).logits.float()
        with restored.disable_adapter():
            untouched = restored(**inputs).logits.float()
    shift = float((adapted - untouched).abs().max())
    if not shift > 0:
        raise ValueError("the adapter is not active during inference")
    _write(
        output / "adapter.json",
        json.dumps(
            {"adapter_sha256": metrics["adapter_sha256"], "max_logit_shift": shift}
        ).encode(),
    )
    return restored


if __name__ == "__main__":
    command, location = sys.argv[1], Path(sys.argv[2])
    if command == "launch":
        sys.exit(launch(location))
    if command != "run":
        raise SystemExit("unregistered remote command")
    run(location)
