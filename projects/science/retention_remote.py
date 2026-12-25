"""RES-1029 GPU worker: the untouched foundation answers the general retention prompts.

These replies become self-distillation targets, so they must come from the exact weights, 4-bit
loading and sampling that the student starts from. It therefore uses the unchanged RES-957/960
loader and slot decoder, not the teacher's server.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.reason.conversation import recovery_remote as remote
from projects.reason.conversation import recovery_worker as native
from projects.reason.conversation import worker
from projects.reason.conversation.recovery_decode import Request
from projects.reason.conversation.recovery_decode import run as decode

MODULE = "projects.science.retention_remote"
SEED = 1030
BUDGET = 1536
PROMPT_LIMIT = 512
SLOTS = 16


def run(directory: Path) -> None:
    request = json.loads((directory / "dispatch.json").read_bytes())
    if set(request) != {"mission", "stage"} or request["mission"] != "RES-1029":
        raise ValueError("unregistered dispatch")
    output = directory / "output"
    output.mkdir(exist_ok=False)
    remote._verify_runtime(output)
    torch, started = import_module("torch"), time.monotonic()
    snapshot = Path(
        import_module("huggingface_hub").snapshot_download(
            worker.MODEL,
            revision=worker.REVISION,
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"],
        )
    )
    if snapshot.name != worker.REVISION:
        raise ValueError("foundation snapshot differs from the pinned revision")
    tokenizer = native.tokenizer_audit(snapshot)
    _, model = worker.load(source=str(snapshot))
    if getattr(model, "peft_config", None):
        raise ValueError("retention targets come from the untouched foundation")
    rows = worker.read_rows(directory / "retention.jsonl")
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("empty job or repeated row")
    encoded = []
    for row in rows:
        if [m["role"] for m in row["messages"]] != ["user"]:
            raise ValueError("generation accepts one user turn")
        native._content(tokenizer, row["messages"][0]["content"])
        encoded.append(
            list(
                tokenizer.apply_chat_template(
                    row["messages"], tokenize=True, add_generation_prompt=True
                )
            )
        )
        if len(encoded[-1]) > PROMPT_LIMIT:
            raise ValueError("prompt exceeds the registered cap")
    began = time.monotonic()
    with (output / "retention.jsonl").open("x", encoding="utf-8") as stream:

        def finished(done: Request) -> None:
            row = rows[done.key]
            stopped = done.reply[-1] in native.STOP_IDS
            text = tokenizer.decode(
                done.reply[:-1] if stopped else done.reply, skip_special_tokens=True
            )
            record: dict[str, Any] = {
                "id": row["id"],
                "seed": done.seed,
                "prompt_sha256": hashlib.sha256(row["messages"][0]["content"].encode()).hexdigest(),
                "prompt_tokens": len(done.tokens),
                "tokens": len(done.reply),
                "finish": "eos" if stopped else "length",
                "text": text,
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()

        decode(
            model,
            [Request(i, t, BUDGET, SEED * 1_000 + i) for i, t in enumerate(encoded)],
            slots=SLOTS,
            capacity=max(map(len, encoded)) + BUDGET,
            stop_ids=native.STOP_IDS,
            sampling=worker.SAMPLING,
            finished=finished,
            label="retention",
        )
    remote._write(
        output / "finished.json",
        json.dumps(
            {
                "elapsed_seconds": round(time.monotonic() - started, 1),
                "generation_seconds": round(time.monotonic() - began, 1),
                "revision": snapshot.name,
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "free_disk_bytes": shutil.disk_usage(output).free,
            }
        ).encode(),
    )


def launch(directory: Path) -> int:
    """Install, run and always leave an exit record that the controller can read."""
    code = 1
    with (directory / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
        try:
            python = remote._environment(directory, log)
            code = subprocess.run(
                [python, "-m", MODULE, "run", str(directory)],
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
        remote._write(record, json.dumps({"pid": process.pid}).encode())
    return int(json.loads(record.read_bytes())["pid"])


if __name__ == "__main__":
    command, location = sys.argv[1], Path(sys.argv[2])
    if command == "launch":
        sys.exit(launch(location))
    if command != "run":
        raise SystemExit("unregistered remote command")
    run(location)
