"""One stage of the V2.3 campaign. The host owns grants, selection and time."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.football import campaign_panel as panel
from projects.football import integrated_worker, recovery_probe, recovery_study, resume_worker
from projects.football.corpus import Row
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import write_receipt
from projects.reason.conversation import recovery_remote as remote
from projects.science import b3_worker
from projects.science import student_worker as sw
from projects.science.b3_fixture import ToyEngine

MODULE = "projects.football.campaign_worker"
TRAIN = ["training.json", "receipts.json", "adapter.json"]


FIT_SECONDS = 2850
FIT_OVERHEAD = 480


def workload(lengths: list[int], recipe: sw.Recipe) -> list[int]:
    return [sum(lengths[i] for i in batch) for _, batch in sw.schedule(len(lengths), recipe)]


def forecast(
    tokens: list[int], cuts: list[int], quarter: int, times: list[float], room: float, later: int
) -> Row:
    """The worker deadline already excludes collection. Leave all later evaluations intact."""
    start = 0 if quarter == 1 else cuts[quarter - 2]
    end = cuts[quarter - 1]
    at = start + len(times)
    if (
        not times
        or at > end
        or not math.isfinite(room)
        or room <= 0
        or any(
            not math.isfinite(t) or t <= last
            for last, t in zip([0.0, *times[:-1]], times, strict=True)
        )
    ):
        raise ValueError("invalid fit timing")
    elapsed = times[-1]
    rate = sum(tokens[start:at]) / elapsed
    eta = sum(tokens[at:end]) / rate
    remaining = room - elapsed
    future = [
        sum(tokens[a:b]) / rate + FIT_OVERHEAD
        for a, b in zip(cuts[quarter - 1 : -1], cuts[quarter:], strict=True)
    ]
    # Include the current collection and all subsequent screen/comparison windows.
    reserve = b3_worker.CLOSING_SECONDS + later
    stop = (
        remaining <= 0
        or (at < end and tokens[at] / rate >= remaining)
        or (
            (len(times) >= 4 or at == end)
            and (eta > remaining or any(s > FIT_SECONDS for s in future))
        )
    )
    return dict(
        update=at,
        tokens_per_second=rate,
        quarter_eta=eta,
        quarter_left=remaining,
        remaining_eta=eta + sum(future) + reserve,
        remaining_window=remaining + len(future) * FIT_SECONDS + reserve,
        stop=stop,
    )


def boundaries(count: int, recipe: sw.Recipe) -> list[int]:
    n = len(sw.schedule(count, recipe))
    if n < 4:
        raise ValueError("need four distinct checkpoints")
    return [(n * i + 3) // 4 for i in range(1, 5)]


def verify_receipts(
    done: list[Row], examples: list[sw.Example], recipe: sw.Recipe, end: int
) -> None:
    plan = sw.schedule(len(examples), recipe)
    if len(done) != end or len({r["weights"] for r in done}) != end:
        raise ValueError("missing or repeated update")
    scale = recipe.initial_scale
    for i, r in enumerate(done):
        epoch, indices = plan[i]
        retries = r["overflow_retries"]
        if type(retries) is not int or not 0 <= retries <= recipe.max_retries:
            raise ValueError("invalid retries")
        for _ in range(retries):
            if scale <= 1:
                raise ValueError("overflow retried at minimum scale")
            scale = max(1.0, scale / 2)
        if (
            r["update"] != i
            or r["epoch"] != epoch
            or r["rows"] != [examples[j].id for j in indices]
            or r["supervised_tokens"] != sum(examples[j].supervised for j in indices)
            or r["scale"] != scale
            or r["next_scale"] != scale
            or not math.isfinite(r["loss"])
            or r["learning_rate"] != sw.learning_rate(i, len(plan), recipe)
            or not 0 < r["gradient_norm"] < math.inf
        ):
            raise ValueError("update receipt drift")


def segment(
    directory: Path, request: Row, engine: Any, examples: list[sw.Example], until: float
) -> list[str]:
    recipe = sw.Recipe(**request["recipe"])
    output = directory / "output"
    cuts = boundaries(len(examples), recipe)
    index = request["quarter"] - 1
    if index not in range(4) or request["cuts"] != cuts:
        raise ValueError("checkpoint schedule drift")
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
        verify_receipts(done, examples, recipe, cuts[index - 1])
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

    tokens = workload([len(e.tokens) for e in examples], recipe)
    if tokens != request.get("tokens_by_update", tokens):
        raise ValueError("training workload differs from charter")
    times: list[float] = []
    progress: Row = {}

    class BoundaryError(Exception):
        pass

    def applied(receipt: Row) -> None:
        done.append(receipt)
        times.append(time.monotonic() - began)
        if math.isfinite(until):
            progress.update(
                forecast(tokens, cuts, index + 1, times, until - began, request["later"])
            )
        print("Applied", len(done), progress, flush=True)
        if len(done) < cuts[-1] and (len(done) == cuts[index] or progress.get("stop")):
            raise BoundaryError

    began = time.monotonic()
    if began >= until:
        raise TimeoutError("no training window")
    try:
        sw.fit(engine, examples, recipe, receipts=done, on_update=applied)
    except BoundaryError:
        pass
    verify_receipts(done, examples, recipe, len(done))
    if engine.frozen_digest() != frozen or engine.digest() != done[-1]["weights"]:
        raise ValueError("weights changed outside updates")
    if isinstance(engine, ToyEngine):
        checkpoint = canonical(engine.weights)
    else:
        engine.save(directory / "state.pt")
        checkpoint = (directory / "state.pt").read_bytes()
    start = cuts[index - 1] if index else 0
    metrics = dict(
        tokens=sum(tokens[start : len(done)]),
        elapsed=times,
        room=until - began if math.isfinite(until) else None,
        projection=progress,
        targets=sum(r["supervised_tokens"] for r in done[start:]),
        peak_bytes=0 if isinstance(engine, ToyEngine) else engine.torch.cuda.max_memory_reserved(),
        frozen=frozen,
        weights=engine.digest(),
        end=len(done),
        cuts=cuts,
        train_digest=request["train_digest"],
        seconds=time.monotonic() - began,
        checkpoint=sha256(checkpoint),
        receipts=sha256(canonical(done)),
    )
    (output / "training.json").write_bytes(canonical(metrics))
    (output / "receipts.json").write_bytes(canonical(done))
    return ["training.json", "receipts.json", *sw.write_parts(output, checkpoint)]


def train(directory: Path, request: Row, model: Any, until: float) -> list[str]:
    recipe = sw.Recipe(**request["recipe"])
    engine: Any
    if request["backend"] == "fixture":
        examples = [sw.Example(str(i), (1, 2, 3), (-100, 2, 3)) for i in range(32)]
        engine = ToyEngine(recipe)
    else:
        path = directory / "train.parquet"
        if sha256(path.read_bytes()) != request["train_digest"]:
            raise ValueError("corpus drift")
        rows = import_module("pyarrow.parquet").read_table(path).to_pylist()
        examples = [
            sw.Example(str(i), tuple(r["input_ids"]), tuple(r["labels"]))
            for i, r in enumerate(rows)
        ]
        if any(
            len(e.tokens) > recipe.max_tokens or r["attention_mask"] != [1] * len(e.tokens)
            for e, r in zip(examples, rows, strict=True)
        ):
            raise ValueError("invalid context")
        prepared = import_module("peft").prepare_model_for_kbit_training(model)
        engine = integrated_worker.IntegratedEngine(b3_worker.add_adapter(prepared, recipe), recipe)
    return segment(directory, request, engine, examples, until)


def evaluate(directory: Path, request: Row, tok: Any, model: Any, until: float) -> None:
    output = directory / "output"
    fixture = request["backend"] == "fixture"
    full = request["stage"] in panel.ARMS
    weights = None
    active = False
    if request["weights"] is not None:
        raw = (directory / "checkpoint").read_bytes()
        if sha256(raw) != request["checkpoint"]:
            raise ValueError("evaluation checkpoint drift")
        if fixture:
            weights = request["weights"]
        else:
            model, weights, active = resume_worker._adapter(directory, request, model)
    book = recovery_study.Probe(panel.flows(full, fixture), output, request["stage"])
    book.limits = panel.LIMITS
    began = time.monotonic()
    if fixture:
        scripts = panel.script(full)
        for key in book.keys:
            for text in scripts[key]:
                turn = book.turns[key]
                book.answer(key, text, "eos", prompt=turn.digest, prompt_tokens=1, new_tokens=1)
        steps = 0
    else:
        steps = resume_worker.generated(book, tok, model, panel.CAPACITY, panel.WIDTH, until)
    elapsed = time.monotonic() - began
    book.close()
    tokens = sum(
        json.loads(line)["new_tokens"]
        for line in (output / "records.jsonl").read_bytes().splitlines()
    )
    report = dict(
        stage=request["stage"],
        weights=weights,
        active=active,
        seconds=elapsed,
        tokens=tokens,
        steps=steps,
        template=request["template"],
        foundation=request["foundation"],
        peak_bytes=0 if fixture else import_module("torch").cuda.max_memory_reserved(),
    )
    (output / "contract.json").write_bytes(canonical(report))


def run(directory: Path) -> None:
    (directory / "output").mkdir(exist_ok=True)
    request = json.loads((directory / "dispatch.json").read_bytes())
    files = []
    until = math.inf
    model = tok = None
    if request["backend"] == "native":
        remote._verify_runtime(directory / "output")
        files.append("runtime.json")
        tok, model = b3_worker._load(b3_worker._foundation(request))
        until = recovery_probe.deadline(request)
        recovery_probe.precision(model)
        if sha256(tok.chat_template.encode()) != request["template"]:
            raise ValueError("native template drift")
    elif request["backend"] != "fixture":
        raise ValueError("unknown backend")
    monitor = None
    with (directory / "output/gpu.csv").open("w") as samples:
        if model is not None and shutil.which("nvidia-smi"):
            monitor = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=timestamp,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                    "--loop=15",
                ],
                stdout=samples,
            )
        try:
            if "quarter" in request:
                files.extend(train(directory, request, model, until))
            else:
                evaluate(directory, request, tok, model, until)
                files.extend(resume_worker.OUTPUTS)
        finally:
            if monitor is not None:
                monitor.terminate()
                monitor.wait()
    if (directory / "output/gpu.csv").stat().st_size:
        files.append("gpu.csv")
    else:
        (directory / "output/gpu.csv").unlink()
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
