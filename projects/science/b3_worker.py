"""The B3 worker: one stage of the matched adaptation-by-evidence comparison.

``fixture`` rehearses the pipeline on a CPU with scripted replies. ``native`` loads the pinned
foundation. The native path has been exercised only with tiny random models; no real weight has
been trained with it.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.harness.runner import write_receipt
from projects.science import student_worker as student

MODULE = "projects.science.b3_worker"
_STARTED = "DYNAMISLM_STAGE_STARTED"
# The window opens before the payload is sent and closes after the last file has arrived.
CLOSING_SECONDS = 240


def _deadline(request: dict[str, Any]) -> float:
    """When to stop starting work, on this process's monotonic clock."""
    if "window" not in request:
        return math.inf
    # Installing the environment happens before this process and counts too.
    elapsed = time.time() - float(os.environ.get(_STARTED, time.time()))
    return time.monotonic() - elapsed + float(request["window"]) - CLOSING_SECONDS


def _slots(directory: Path) -> list[student.Slot]:
    return [student.Slot(**row) for row in json.loads((directory / "slots.json").read_bytes())]


def add_adapter(model: Any, recipe: student.Recipe) -> Any:
    """A fresh float32 LoRA on ``model``. Nothing else about the model changes."""
    torch, peft = import_module("torch"), import_module("peft")
    model.requires_grad_(False)
    torch.manual_seed(recipe.seed)
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=recipe.rank,
            lora_alpha=recipe.alpha,
            lora_dropout=recipe.dropout,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            parameter.data = parameter.data.float()
    return model


def _load(source: str) -> tuple[Any, Any]:
    return import_module("projects.reason.conversation.worker").load(source=source)  # type: ignore[no-any-return]


def adapted_for_generation(model: Any, recipe: student.Recipe, adapter: bytes) -> Any:
    """Attach the trained adapter to the model exactly as the base arm loads it.

    Preparing a model for 4-bit training also raises its norms and head to float32. Answering with
    that model would compare a precision change together with the adaptation.
    """
    model = add_adapter(model, recipe)
    student.load_adapter(model, adapter)
    return model.eval()


def _foundation(request: dict[str, Any]) -> str:
    snapshot = Path(
        import_module("huggingface_hub").snapshot_download(
            request["foundation"]["model"], revision=request["foundation"]["revision"]
        )
    )
    if snapshot.name != request["foundation"]["revision"]:
        raise ValueError("the foundation snapshot differs from the pinned revision")
    student.check_generation_config((snapshot / "generation_config.json").read_bytes())
    return str(snapshot)


def _train(directory: Path, request: dict[str, Any], output: Path) -> list[str]:
    recipe = student.Recipe(**request["recipe"])
    rows = [json.loads(line) for line in (directory / "train.jsonl").read_bytes().splitlines()]
    receipts: list[dict[str, Any]] = []
    if request["backend"] == "fixture":
        fixture = import_module("projects.science.b3_fixture")
        tokenizer: Any = fixture.ToyTokenizer()
        engine: Any = fixture.ToyEngine(recipe, overflow_above=request["overflow_above"])
    else:
        tokenizer, model = _load(_foundation(request))
        model = import_module("peft").prepare_model_for_kbit_training(model)
        engine = student.TorchEngine(add_adapter(model, recipe), recipe)
    examples = [student.encode(tokenizer, row, recipe.max_tokens) for row in rows]
    began = time.monotonic()

    def updated(receipt: dict[str, Any]) -> None:
        receipts.append(receipt)
        shown = f"{receipt['loss']:.3f}, {time.monotonic() - began:.0f} s"
        print(f"update {receipt['update'] + 1}: loss {shown}", flush=True)

    metrics = student.fit(engine, examples, recipe, on_update=updated)
    fixture_run = request["backend"] == "fixture"
    metrics["seconds"] = round(time.monotonic() - began, 1)
    if not fixture_run:
        metrics["peak_reserved_bytes"] = import_module("torch").cuda.max_memory_reserved()
    raw = json.dumps(engine.weights).encode() if fixture_run else engine.adapter_bytes()
    parts = student.write_parts(output, raw)
    (output / "receipts.json").write_text(json.dumps(receipts))
    (output / "training.json").write_text(json.dumps(metrics))
    return [*parts, "receipts.json", "training.json"]


def _generate(directory: Path, request: dict[str, Any], output: Path) -> None:
    slots, arm = _slots(directory), request["arm"]
    adapter = directory / "adapter.bin"
    if adapter.is_file() != (arm == "adapted"):
        raise ValueError("exactly the adapted arm receives an adapter")
    target = output / "replies.jsonl"
    if request["backend"] == "fixture":
        fixture = import_module("projects.science.b3_fixture")
        fixture.generate(
            fixture.load_script(directory),
            slots,
            target,
            seed=request["seed"],
            budget=request["budget"],
            arm=arm,
        )
        return
    tokenizer, model = _load(_foundation(request))
    if arm == "adapted":
        recipe = student.Recipe(**request["recipe"])
        model = adapted_for_generation(model, recipe, adapter.read_bytes())
    student.generate(
        tokenizer,
        model,
        slots,
        target,
        seed=request["seed"],
        budget=request["budget"],
        sampling=request["sampling"],
        concurrency=request["concurrency"],
        long_prompts=request.get("long_prompts", 0),
        long_concurrency=request.get("long_concurrency", 0),
        until=_deadline(request),
    )


def run(directory: Path) -> None:
    request = json.loads((directory / "dispatch.json").read_bytes())
    output = directory / "output"
    output.mkdir(exist_ok=True)
    if request["backend"] not in ("fixture", "native"):
        raise ValueError("unknown backend")
    if request["backend"] == "native":
        import_module("projects.reason.conversation.recovery_remote")._verify_runtime(output)
    if request["task"] == "train":
        write_receipt(directory, _train(directory, request, output))
    elif request["task"] == "generate":
        _generate(directory, request, output)
        write_receipt(directory, ["replies.jsonl"])
    else:
        raise ValueError("unknown task")


def launch(directory: Path) -> int:  # pragma: no cover - remote machine only
    """Install the pinned environment, run, and always leave an exit record."""
    remote = import_module("projects.reason.conversation.recovery_remote")
    code, began = 1, time.time()
    with (directory / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
        try:
            code = subprocess.run(
                [remote._environment(directory, log), "-m", MODULE, "run", str(directory)],
                cwd=directory,
                env={**remote._clean(), _STARTED: str(began)},
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
            ).returncode
        except Exception as error:
            print(f"{type(error).__name__}: {error}", file=log, flush=True)
        finally:
            remote._write(directory / "exit.json", json.dumps({"returncode": code}).encode())
    return code


def start(directory: Path) -> int:  # pragma: no cover - remote machine only
    """Detach the worker once. A repeated start reports the first process."""
    remote = import_module("projects.reason.conversation.recovery_remote")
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
        remote._write(record, json.dumps({"pid": process.pid}).encode())
    return int(json.loads(record.read_bytes())["pid"])


if __name__ == "__main__":
    command, location = sys.argv[1], Path(sys.argv[2])
    if command == "launch":
        sys.exit(launch(location))
    if command != "run":
        raise SystemExit("unregistered command")
    run(location)
