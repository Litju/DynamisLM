"""The B3 worker: one stage of the matched adaptation-by-evidence comparison.

``fixture`` rehearses the pipeline on a CPU with scripted replies. ``native`` loads the pinned
foundation. The native path has been exercised only with tiny random models; no real weight has
been trained with it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.harness.runner import write_receipt
from projects.science import student_worker as student

MODULE = "projects.science.b3_worker"


def _slots(directory: Path) -> list[student.Slot]:
    return [student.Slot(**row) for row in json.loads((directory / "slots.json").read_bytes())]


def native_model(source: str, recipe: student.Recipe, *, quantized: bool) -> tuple[Any, Any]:
    """The pinned foundation with a fresh float32 LoRA adapter, ready to train."""
    torch, peft = import_module("torch"), import_module("peft")
    if quantized:
        worker = import_module("projects.reason.conversation.worker")
        tokenizer, model = worker.load(source=source)
        model = peft.prepare_model_for_kbit_training(model)
    else:
        transformers = import_module("transformers")
        tokenizer = None
        model = transformers.AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32)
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
    return tokenizer, model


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


def _train(directory: Path, request: dict[str, Any], output: Path) -> None:
    recipe = student.Recipe(**request["recipe"])
    rows = [json.loads(line) for line in (directory / "train.jsonl").read_bytes().splitlines()]
    receipts: list[dict[str, Any]] = []
    if request["backend"] == "fixture":
        fixture = import_module("projects.science.b3_fixture")
        tokenizer: Any = fixture.ToyTokenizer()
        engine: Any = fixture.ToyEngine(recipe, overflow_above=request["overflow_above"])
    else:
        tokenizer, model = native_model(_foundation(request), recipe, quantized=True)
        engine = student.TorchEngine(model, recipe)
    examples = [student.encode(tokenizer, row, recipe.max_tokens) for row in rows]
    metrics = student.fit(engine, examples, recipe, on_update=receipts.append)
    if request["backend"] == "fixture":
        (output / "adapter.bin").write_text(json.dumps(engine.weights))
    else:
        engine.save(output / "adapter.bin")
    (output / "receipts.json").write_text(json.dumps(receipts))
    (output / "training.json").write_text(json.dumps(metrics))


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
    recipe = student.Recipe(**request["recipe"])
    source = _foundation(request)
    if arm == "adapted":
        tokenizer, model = native_model(source, recipe, quantized=True)
        student.TorchEngine(model, recipe).restore(adapter)
    else:
        tokenizer, model = import_module("projects.reason.conversation.worker").load(source=source)
    student.generate(
        tokenizer,
        model,
        slots,
        target,
        seed=request["seed"],
        budget=request["budget"],
        sampling=request["sampling"],
        concurrency=request["concurrency"],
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
        _train(directory, request, output)
        write_receipt(directory, ["adapter.bin", "receipts.json", "training.json"])
    elif request["task"] == "generate":
        _generate(directory, request, output)
        write_receipt(directory, ["replies.jsonl"])
    else:
        raise ValueError("unknown task")


def launch(directory: Path) -> int:  # pragma: no cover - remote machine only
    """Install the pinned environment, run, and always leave an exit record."""
    remote = import_module("projects.reason.conversation.recovery_remote")
    code = 1
    with (directory / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
        try:
            code = subprocess.run(
                [remote._environment(directory, log), "-m", MODULE, "run", str(directory)],
                cwd=directory,
                env=remote._clean(),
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
