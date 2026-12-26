"""RES-1029 GPU worker: an open-weight model words verified facts, and another one reviews them.

The writer receives a question and either the source evidence or a registered solution. It adds
wording and nothing else. Every row is verified again on the controller, so a reply of this worker
has no authority. ``fixture`` returns scripted replies, to rehearse the study on a CPU.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.harness.runner import write_receipt

MODULE = "projects.science.fact_worker"
# The registered Qwen3-14B file, without its reasoning mode: the facts are supplied, so there is
# nothing to work out, and the checks catch a wrong number.
WRITER = {
    "sampling": {"temperature": 0.6, "top_p": 0.9, "top_k": 20, "min_p": 0.0},
    "template": {"enable_thinking": False},
    "budget": 1200,
    "prompt_limit": 1900,
    "slots": 14,
}


# The longest reply of a full server at the measured rates, plus the last transfer.
LAST_REPLY_SECONDS = {"writer": 340, "reviewer": 420}
# A server that dies answers every later request with an error. That is not a finished stage.
MAXIMUM_ERRORS = 0.05


def _write(
    directory: Path, role: str, rows: list[dict[str, Any]], output: Path, base: int, until: float
) -> None:
    serve = import_module("projects.science.teacher_serve")
    if role == "writer":
        serve.MODELS["writer"] = {**serve.MODELS["teacher"], **WRITER}
    home = directory.parent / "models"
    home.mkdir(exist_ok=True)
    serve._accelerator(output)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        # Both models are needed within one allocation, so their downloads overlap.
        waiting = {r: pool.submit(serve.weights, r, home) for r in ("teacher", "reviewer")}
        binary = pool.submit(serve.engine, home).result()
        paths = {r: job.result() for r, job in waiting.items()}
    path = paths["teacher" if role == "writer" else role]
    with serve.serve(role, binary, path, output / "server.log") as slots:
        serve._require_offload(path)
        replies = serve.generate(role, rows, slots, output / "replies.jsonl", base, until)
    failed = sum(r["finish"] == "error" for r in replies.values())
    if not replies or failed > MAXIMUM_ERRORS * len(replies):
        raise RuntimeError(f"{failed} of {len(replies)} requests failed")


def run(directory: Path) -> None:
    started = time.monotonic()
    request = json.loads((directory / "dispatch.json").read_bytes())
    output = directory / "output"
    output.mkdir(exist_ok=True)
    if request["role"] not in ("writer", "reviewer"):
        raise ValueError("unknown role")
    rows = [json.loads(line) for line in (directory / "rows.jsonl").read_bytes().splitlines()]
    if request["backend"] == "native":
        until = started + request["seconds"] - LAST_REPLY_SECONDS[request["role"]]
        _write(directory, request["role"], rows, output, request["base"], until)
    elif request["backend"] == "fixture":
        script = json.loads((directory / "script.json").read_bytes())
        with (output / "replies.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                prompt = hashlib.sha256(row["messages"][0]["content"].encode()).hexdigest()
                reply = {
                    "id": row["id"],
                    "prompt_sha256": prompt,
                    "finish": "eos",
                    "text": script[row["id"]],
                }
                stream.write(json.dumps(reply) + "\n")
    else:
        raise ValueError("unknown backend")
    write_receipt(directory, ["replies.jsonl"])


def launch(directory: Path) -> int:  # pragma: no cover - remote machine only
    """Run and always leave an exit record that the controller can read."""
    remote = import_module("projects.reason.conversation.recovery_remote")
    code = 1
    with (directory / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
        try:
            code = subprocess.run(
                [sys.executable, "-u", "-m", MODULE, "run", str(directory)],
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
