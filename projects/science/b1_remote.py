"""RES-1028 B1 remote worker: native replies from the untouched foundation on one T4.

It runs beside the unchanged RES-960 modules it reuses: the runtime check, the pinned loader,
the slot decoder and the native termination check. It receives only rendered prompts. Key
points, references, severe errors and grades never leave the controller.

Delivery is the frozen B1 protocol: one user turn, no system prompt, at most 4,096 new tokens
and no closing turn. A reply that reaches the limit is recorded as finish ``length``.
"""

from __future__ import annotations

import hashlib
import json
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

MODULE = "projects.science.b1_remote"
BUDGET = 4096
SEED = 1028
# The longest rendered B1 prompt is 2,268 native tokens.
PROMPT_LIMIT = 2304
CONDITIONS = ("closed_book", "retention", "evidence")
# Preferred concurrent slots. The decoder lowers them if the cache does not fit.
SLOTS = {"closed_book": 16, "retention": 16, "evidence": 8}
FINISH = {"chat_end": "eos", "end_of_text": "eos", "limit": "length"}


def key(row: dict[str, Any]) -> str:
    return f"{row['condition']}/{row['id']}"


def row_seed(position: int) -> int:
    """One stream per registered slot. Positions are unique across the whole session."""
    return SEED * 1_000 + position


def prompt_tokens(tokenizer: Any, rows: list[dict[str, Any]], condition: str) -> list[list[int]]:
    """Refuse anything but registered native prompts within the cap."""
    encoded = []
    for row in rows:
        if (
            set(row) != {"id", "condition", "messages"}
            or row["condition"] != condition
            or [m.get("role") for m in row["messages"]] != ["user"]
            or set(row["messages"][0]) != {"role", "content"}
        ):
            raise ValueError("generation accepts only registered prompt rows")
        native._content(tokenizer, row["messages"][0]["content"])
        tokens = list(
            tokenizer.apply_chat_template(
                row["messages"], tokenize=True, add_generation_prompt=True
            )
        )
        if len(tokens) > PROMPT_LIMIT:
            raise ValueError("prompt exceeds the registered cap")
        encoded.append(tokens)
    return encoded


def report(
    tokenizer: Any,
    row: dict[str, Any],
    position: int,
    reply: list[int],
    prompt_length: int,
    began: float,
) -> dict[str, Any]:
    tokens, stop, count = native.termination(reply, BUDGET)
    return {
        "id": row["id"],
        "condition": row["condition"],
        "position": position,
        "seed": row_seed(position),
        "budget": BUDGET,
        "prompt_sha256": hashlib.sha256(row["messages"][0]["content"].encode()).hexdigest(),
        "prompt_tokens": prompt_length,
        "text": tokenizer.decode(tokens, skip_special_tokens=True),
        "stop": stop,
        "finish": FINISH[stop],
        "tokens": count,
        "job_seconds": round(time.monotonic() - began, 3),
    }


def generate(
    tokenizer: Any,
    model: Any,
    rows: list[dict[str, Any]],
    output: Path,
    *,
    condition: str,
    order: list[str],
) -> None:
    """Write each reply the moment it ends, so a cap keeps every finished slot."""
    if condition not in CONDITIONS or not rows:
        raise ValueError("unregistered or empty job")
    keys = [key(row) for row in rows]
    if len(set(order)) != len(order) or len(set(keys)) != len(keys) or not set(keys) <= set(order):
        raise ValueError("prompt rows are outside the registered order")
    encoded = prompt_tokens(tokenizer, rows, condition)
    by_position = {
        order.index(k): (row, tokens) for k, row, tokens in zip(keys, rows, encoded, strict=True)
    }
    began = time.monotonic()
    with output.open("x", encoding="utf-8") as stream:

        def finished(request: Request) -> None:
            row, tokens = by_position[request.key]
            record = report(tokenizer, row, request.key, request.reply, len(tokens), began)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()

        requests = [
            Request(position, tokens, BUDGET, row_seed(position))
            for position, (_, tokens) in sorted(by_position.items())
        ]
        steps = decode(
            model,
            requests,
            slots=SLOTS[condition],
            capacity=max(len(r.tokens) for r in requests) + BUDGET,
            stop_ids=native.STOP_IDS,
            sampling=worker.SAMPLING,
            finished=finished,
            label=condition,
        )
    print(
        f"{condition}: {len(rows)} rows {steps} steps {time.monotonic() - began:.0f}s", flush=True
    )


def check_dispatch(request: dict[str, Any]) -> None:
    if request != {
        "mission": "RES-1028",
        "conditions": list(CONDITIONS),
        "order": request.get("order"),
        "budget": BUDGET,
        "seed": SEED,
    } or not isinstance(request.get("order"), list):
        raise ValueError("dispatch differs from the registered B1 session")


def run(directory: Path) -> None:
    request = json.loads((directory / "dispatch.json").read_bytes())
    check_dispatch(request)
    output = directory / "output"
    output.mkdir(exist_ok=False)
    remote._verify_runtime(output)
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
    if getattr(model, "peft_config", None):
        raise ValueError("B1 measures the untouched foundation")
    remote._write(
        output / "snapshot.json",
        json.dumps(
            {
                "revision": snapshot.name,
                "setup_seconds": round(time.monotonic() - started, 3),
                "model_gpu_bytes": torch.cuda.memory_allocated(),
            }
        ).encode(),
    )
    for condition in CONDITIONS:
        generate(
            tokenizer,
            model,
            worker.read_rows(directory / f"{condition}.jsonl"),
            output / f"{condition}.jsonl",
            condition=condition,
            order=request["order"],
        )
    remote._write(
        output / "finished.json",
        json.dumps(
            {
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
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
