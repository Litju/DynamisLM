"""One stage of the RES-1092 study: train a quarter, or measure one set of weights.

The recipe, the schedule, the update receipts and the checkpoint format are those of
``campaign_worker``. Two things differ. A quarter stops only for its own deadline, because whether
to train further is a decision of the host. A turn that may not call a tool cannot emit the call
token, so a reply to a receipt is an explanation and never another request.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.football import campaign_worker as mechanics
from projects.football import instrument as bench
from projects.football import (
    integrated_worker,
    recovery_probe,
    recovery_study,
    resume_panel,
    resume_worker,
)
from projects.football.corpus import Row
from projects.harness import slots
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import write_receipt
from projects.reason.conversation import recovery_remote as remote
from projects.science import b3_worker
from projects.science import student_worker as sw
from projects.science.b3_fixture import ToyEngine

MODULE = "projects.football.learning_worker"
TRAIN = ["training.json", "receipts.json", "adapter.json"]
MEASURED = ["records.jsonl", "outcomes.json", "contract.json"]
# One more update must fit before collection starts, with room for an overflow retry.
SPARE = 2.0


# ------------------------------------------------------------------ training


def segment(
    directory: Path, request: Row, engine: Any, examples: list[sw.Example], until: float
) -> list[str]:
    """Apply the updates of one quarter, resumed from the exact retained state."""
    recipe = sw.Recipe(**request["recipe"])
    output = directory / "output"
    cuts = mechanics.boundaries(len(examples), recipe)
    index = request["quarter"] - 1
    if index not in range(4) or request["cuts"] != cuts:
        raise ValueError("checkpoint schedule drift")
    tokens = mechanics.workload([len(e.tokens) for e in examples], recipe)
    if tokens != request["tokens_by_update"]:
        raise ValueError("training workload differs from charter")
    frozen = engine.frozen_digest()
    done: list[Row] = []
    if index:
        raw = (directory / "checkpoint").read_bytes()
        receipts = (directory / "receipts.json").read_bytes()
        if (
            sha256(raw) != request["checkpoint"]
            or sha256(receipts) != request["receipts"]
            or request["frozen"] != frozen
        ):
            raise ValueError("checkpoint or foundation drift")
        done = json.loads(receipts)
        mechanics.verify_receipts(done, examples, recipe, cuts[index - 1])
        if isinstance(engine, ToyEngine):
            engine.weights = json.loads(raw)
        else:
            engine.restore(directory / "checkpoint")
            states = engine.optimizer.state
            if any(
                int(states[p]["step"]) != len(done)
                or any(
                    not engine.torch.isfinite(states[p][key]).all()
                    for key in ("exp_avg", "exp_avg_sq")
                )
                for _, p in engine.trainable
            ):
                raise ValueError("optimizer state drift")

    times: list[float] = []

    class BoundaryError(Exception):
        pass

    def applied(receipt: Row) -> None:
        done.append(receipt)
        times.append(time.monotonic() - began)
        print("Applied", len(done), f"{times[-1]:.1f} s", flush=True)
        if len(done) == cuts[index]:
            if len(done) < cuts[-1]:
                raise BoundaryError
            return
        start = len(done) - len(times)
        rate = sum(tokens[start : len(done)]) / max(times[-1], 1e-9)
        if time.monotonic() + SPARE * tokens[len(done)] / rate > until:
            raise BoundaryError

    began = time.monotonic()
    if began >= until:
        raise TimeoutError("no training window")
    try:
        sw.fit(engine, examples, recipe, receipts=done, on_update=applied)
    except BoundaryError:
        pass
    mechanics.verify_receipts(done, examples, recipe, len(done))
    if engine.frozen_digest() != frozen or engine.digest() != done[-1]["weights"]:
        raise ValueError("weights changed outside updates")
    if isinstance(engine, ToyEngine):
        checkpoint = canonical(engine.weights)
    else:
        engine.save(directory / "state.pt")
        checkpoint = (directory / "state.pt").read_bytes()
    start = cuts[index - 1] if index else 0
    report = dict(
        start=start,
        end=len(done),
        cut=cuts[index],
        cuts=cuts,
        tokens=sum(tokens[start : len(done)]),
        targets=sum(r["supervised_tokens"] for r in done[start:]),
        elapsed=times,
        room=until - began if math.isfinite(until) else None,
        peak_bytes=0 if isinstance(engine, ToyEngine) else engine.torch.cuda.max_memory_reserved(),
        frozen=frozen,
        weights=engine.digest(),
        train_digest=request["train_digest"],
        seconds=time.monotonic() - began,
        checkpoint=sha256(checkpoint),
        receipts=sha256(canonical(done)),
    )
    (output / "training.json").write_bytes(canonical(report))
    (output / "receipts.json").write_bytes(canonical(done))
    return ["training.json", "receipts.json", *sw.write_parts(output, checkpoint)]


def toy(count: int) -> list[sw.Example]:
    return [sw.Example(str(i), (1, 2, 3), (-100, 2, 3)) for i in range(count)]


def train(directory: Path, request: Row, model: Any, until: float) -> list[str]:
    recipe = sw.Recipe(**request["recipe"])
    if request["backend"] == "fixture":
        return segment(directory, request, ToyEngine(recipe), toy(32), until)
    path = directory / "train.parquet"
    if sha256(path.read_bytes()) != request["train_digest"]:
        raise ValueError("corpus drift")
    rows = import_module("pyarrow.parquet").read_table(path).to_pylist()
    examples = [
        sw.Example(str(i), tuple(r["input_ids"]), tuple(r["labels"])) for i, r in enumerate(rows)
    ]
    if any(
        len(e.tokens) > recipe.max_tokens or r["attention_mask"] != [1] * len(e.tokens)
        for e, r in zip(examples, rows, strict=True)
    ):
        raise ValueError("invalid context")
    prepared = import_module("peft").prepare_model_for_kbit_training(model)
    engine = integrated_worker.IntegratedEngine(b3_worker.add_adapter(prepared, recipe), recipe)
    return segment(directory, request, engine, examples, until)


# ------------------------------------------------------------------ measurement


class _DeadlineError(Exception):
    pass


def call_token(tokenizer: Any) -> int:
    """The single native token that opens a tool call."""
    ids = tokenizer.encode(bench.CALL, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError("the call marker is not one token in this tokenizer")
    return int(ids[0])


@contextmanager
def without(model: Any, token: int | None) -> Iterator[None]:
    """Remove one token from every next-token choice. The other scores are unchanged."""
    if token is None:
        yield
        return

    def hide(_module: Any, _inputs: Any, output: Any) -> None:
        output.logits[..., token] = -math.inf

    hook = model.register_forward_hook(hide)
    try:
        yield
    finally:
        hook.remove()


def generated(book: Any, tokenizer: Any, model: Any, until: float) -> tuple[int, list[Row]]:
    """Decode each channel in its own job. A conversation waits for the job of its next turn."""
    decode = import_module("projects.reason.conversation.recovery_decode")
    masked_token = call_token(tokenizer)
    timing: list[Row] = []

    def overdue(*_: Any) -> None:
        if time.monotonic() > until:
            raise _DeadlineError

    model.eval()
    steps = 0
    hook = model.register_forward_pre_hook(overdue) if until < math.inf else None
    try:
        for job in bench.JOBS:
            room = job["capacity"]

            def request(key: str, job: Row = job, room: int = room) -> Any:
                """The next turn in this job. An oversized one fails as context."""
                while key in book.turns and book.turns[key].channel in job["channels"]:
                    turn: resume_panel.Turn = book.turns[key]
                    tokens = list(
                        tokenizer.apply_chat_template(
                            turn.chat, tools=turn.tools, tokenize=True, add_generation_prompt=True
                        )
                    )
                    limit = book.limits[turn.channel]
                    if len(tokens) + limit <= room:
                        return decode.Request(key, tokens, limit, 0)
                    book.answer(
                        key,
                        "",
                        slots.CONTEXT,
                        prompt=sha256(canonical(tokens)),
                        prompt_tokens=len(tokens),
                        new_tokens=0,
                    )
                return None

            def ended(done: Any, request: Any = request) -> Any:
                visible, stop = sw.finish(done.reply, done.limit)
                book.answer(
                    done.key,
                    str(tokenizer.decode(visible, clean_up_tokenization_spaces=False)),
                    stop,
                    prompt=sha256(canonical(done.tokens)),
                    prompt_tokens=len(done.tokens),
                    new_tokens=len(done.reply),
                )
                return request(done.key)

            ready = [r for r in (request(k) for k in list(book.keys)) if r is not None]
            if not ready:
                continue
            began = time.monotonic()
            with without(model, masked_token if job["masked"] else None):
                ran = decode.run(
                    model,
                    ready,
                    slots=job["width"],
                    capacity=room,
                    stop_ids=sw.STOP_IDS,
                    sampling=resume_worker.GREEDY,
                    finished=ended,
                    label="+".join(job["channels"]),
                )
            steps += ran
            timing.append(
                dict(channels=job["channels"], steps=ran, seconds=time.monotonic() - began)
            )
    except _DeadlineError:
        print(f"deadline: {len(book.outcomes)} of {len(book.keys)} slots ended", flush=True)
    finally:
        if hook is not None:
            hook.remove()
    return steps, timing


def evaluate(directory: Path, request: Row, tokenizer: Any, model: Any, until: float) -> None:
    output = directory / "output"
    fixture = request["backend"] == "fixture"
    worlds = bench.Book.load((directory / "worlds.json").read_bytes(), request["worlds"])
    weights, active = None, False
    if request["weights"] is not None:
        if sha256((directory / "checkpoint").read_bytes()) != request["checkpoint"]:
            raise ValueError("evaluation checkpoint drift")
        if fixture:
            weights = request["weights"]
        else:
            model, weights, active = resume_worker._adapter(directory, request, model)
    book = recovery_study.Probe(bench.flows(request["full"], worlds), output, request["stage"])
    book.limits = bench.LIMITS
    began = time.monotonic()
    timing: list[Row] = []
    steps = 0
    if fixture:
        script = bench.scripts(request["full"], request["ability"], worlds)
        for key in book.keys:
            for text in script[key]:
                turn = book.turns[key]
                book.answer(key, text, "eos", prompt=turn.digest, prompt_tokens=1, new_tokens=1)
    else:
        steps, timing = generated(book, tokenizer, model, until)
    seconds = time.monotonic() - began
    book.close()
    contract = dict(
        stage=request["stage"],
        weights=weights,
        active=active,
        worlds=request["worlds"],
        limits=bench.LIMITS,
        jobs=list(bench.JOBS),
        seconds=seconds,
        steps=steps,
        timing=timing,
        template=request["template"],
        foundation=request["foundation"],
        peak_bytes=0 if fixture else import_module("torch").cuda.max_memory_reserved(),
    )
    (output / "contract.json").write_bytes(canonical(contract))


# ------------------------------------------------------------------ process


def run(directory: Path) -> None:
    output = directory / "output"
    output.mkdir(exist_ok=True)
    request = json.loads((directory / "dispatch.json").read_bytes())
    files: list[str] = []
    until = math.inf
    model = tokenizer = None
    if request["backend"] == "native":
        remote._verify_runtime(output)
        files.append("runtime.json")
        tokenizer, model = b3_worker._load(b3_worker._foundation(request))
        until = recovery_probe.deadline(request)
        recovery_probe.precision(model)
        if sha256(tokenizer.chat_template.encode()) != request["template"]:
            raise ValueError("native template drift")
    elif request["backend"] != "fixture":
        raise ValueError("unknown backend")
    monitor = None
    samples = output / "gpu.csv"
    with samples.open("w") as stream:
        if model is not None and shutil.which("nvidia-smi"):
            monitor = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=timestamp,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                    "--loop=15",
                ],
                stdout=stream,
            )
        try:
            if "quarter" in request:
                files += train(directory, request, model, until)
            else:
                evaluate(directory, request, tokenizer, model, until)
                files += MEASURED
        finally:
            if monitor is not None:
                monitor.terminate()
                monitor.wait()
    if samples.stat().st_size:
        files.append("gpu.csv")
    else:
        samples.unlink()
    write_receipt(directory, files)


def launch(directory: Path) -> int:  # pragma: no cover - remote machine only
    code, began = 1, time.time()
    with (directory / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
        try:
            code = subprocess.run(
                [remote._environment(directory, log), "-m", MODULE, "run", str(directory)],
                cwd=directory,
                env={**remote._clean(), b3_worker._STARTED: str(began)},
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
    record = directory / "pid.json"
    if not record.is_file():
        process = subprocess.Popen(
            [sys.executable, "-m", MODULE, "launch", str(directory)],
            cwd=directory,
            env=dict(os.environ),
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
