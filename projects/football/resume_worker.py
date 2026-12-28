"""RES-1086 continuation worker: calibrate, evaluate one arm, or finish the training.

The controller sends every budget and the worker reports the contract it actually ran. Replies are
greedy and come from the slot decoder of the earlier Science study. Training is the unchanged
``integrated_worker.train``.
"""

from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.football import integrated_worker as original
from projects.football import resume_panel as items
from projects.football.corpus import Row
from projects.harness import slots as state
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import write_receipt
from projects.science import b3_worker
from projects.science import student_worker as sw

MODULE = "projects.football.resume_worker"
OUTPUTS = ["records.jsonl", "outcomes.json", "contract.json"]
# Arg-max through the decoder's own sampling rule.
GREEDY = dict(temperature=1.0, top_p=1.0, top_k=1)
# Conversations that share one preallocated cache.
JOBS = (("retention", "reasoning", "native"), ("decision",), ("combined",))


class _DeadlineError(Exception):
    pass


class Book:
    """Advance the registered conversations and write each reply as soon as it ends."""

    def __init__(self, rows: dict[str, list[Row]], limits: dict[str, int], output: Path) -> None:
        self.limits, self.output = limits, output
        self.open = items.dialogues(rows)
        self.keys = list(self.open)
        self.turns: dict[str, items.Turn] = {}
        self.count = dict.fromkeys(self.keys, 0)
        self.outcomes: dict[str, Row] = {}
        self.began = time.monotonic()
        for key in self.keys:
            self.turns[key] = next(self.open[key])

    def answer(self, key: str, text: str, stop: str, **facts: Any) -> items.Turn | None:
        turn = self.turns.pop(key)
        record = dict(
            slot=key,
            turn=self.count[key],
            channel=turn.channel,
            request=turn.digest,
            limit=self.limits[turn.channel],
            stop=stop,
            text=text,
            seconds=round(time.monotonic() - self.began, 2),
            **facts,
        )
        with (self.output / "records.jsonl").open("ab") as stream:
            stream.write(canonical(record) + b"\n")
        self.count[key] += 1
        try:
            following = self.open[key].send(items.Reply(text, stop))
        except StopIteration as end:
            self.outcomes[key] = end.value
            return None
        self.turns[key] = following
        return following

    def close(self) -> None:
        missing = [k for k in self.keys if k not in self.outcomes]
        (self.output / "outcomes.json").write_bytes(
            canonical(dict(outcomes=self.outcomes, unfinished=missing))
        )


def scripted(book: Book, script: dict[str, list[str]], tokenizer: Any) -> None:
    """SYNTHETIC replies for rehearsal. One token is one character."""
    for key in book.keys:
        while key in book.turns:
            turn, text = book.turns[key], script[key][book.count[key]]
            prompt = tokenizer.apply_chat_template(turn.chat, add_generation_prompt=True)
            limit = book.limits[turn.channel]
            tokens = [*tokenizer.encode(text), sw.STOP_IDS[0]][:limit]
            visible, stop = sw.finish(tokens, limit)
            book.answer(
                key,
                tokenizer.decode(visible),
                stop,
                prompt=sha256(canonical(prompt)),
                prompt_tokens=len(prompt),
                new_tokens=len(tokens),
            )


def generated(
    book: Book,
    tokenizer: Any,
    model: Any,
    capacity: dict[str, int],
    width: dict[str, int],
    until: float,
) -> int:
    """Return the decoder steps. A step costs the same however many slots are busy."""
    decode = import_module("projects.reason.conversation.recovery_decode")

    def request(key: str, room: int) -> Any:
        """The next decodable turn of a conversation. One that cannot fit fails as context."""
        while key in book.turns:
            turn = book.turns[key]
            tokens = list(
                tokenizer.apply_chat_template(
                    turn.chat, tools=turn.tools, tokenize=True, add_generation_prompt=True
                )
            )
            limit = book.limits[turn.channel]
            if len(tokens) + limit <= room:
                return decode.Request(key, tokens, limit, 0)
            facts = dict(prompt=sha256(canonical(tokens)), prompt_tokens=len(tokens), new_tokens=0)
            book.answer(key, "", state.CONTEXT, **facts)
        return None

    def overdue(*_: Any) -> None:
        if time.monotonic() > until:
            raise _DeadlineError

    model.eval()
    steps = 0
    hook = model.register_forward_pre_hook(overdue) if until < math.inf else None
    try:
        for job in JOBS:
            keys = [k for k in book.keys if k.partition("/")[0] in job]
            room = max(capacity[kind] for kind in job)

            def ended(done: Any, room: int = room) -> Any:
                visible, stop = sw.finish(done.reply, done.limit)
                text = str(tokenizer.decode(visible, clean_up_tokenization_spaces=False))
                facts = dict(
                    prompt=sha256(canonical(done.tokens)),
                    prompt_tokens=len(done.tokens),
                    new_tokens=len(done.reply),
                )
                following = book.answer(done.key, text, stop, **facts)
                return request(done.key, room) if following else None

            ready = [r for r in (request(k, room) for k in keys) if r is not None]
            if ready:
                steps += decode.run(
                    model,
                    ready,
                    slots=min(width[kind] for kind in job),
                    capacity=room,
                    stop_ids=sw.STOP_IDS,
                    sampling=GREEDY,
                    finished=ended,
                    label="+".join(job),
                )
    except _DeadlineError:
        print(f"deadline: {len(book.outcomes)} of {len(book.keys)} slots ended", flush=True)
    finally:
        if hook is not None:
            hook.remove()
    return steps


def _adapter(directory: Path, request: Row, model: Any) -> tuple[Any, str, bool]:
    """Attach the weights, check their identity and prove that they change the scores."""
    torch = import_module("torch")
    raw = (directory / "checkpoint").read_bytes()
    loaded = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    buffer = io.BytesIO()
    torch.save(loaded.get("adapter", loaded), buffer)
    model = b3_worker.adapted_for_generation(
        model, sw.Recipe(**request["recipe"]), buffer.getvalue()
    )
    engine = sw.TorchEngine.__new__(sw.TorchEngine)
    engine.torch = torch
    named = [(n, p) for n, p in sorted(model.named_parameters()) if "lora_" in n]
    digest = engine._digest(named)
    if digest != request["weights"]:
        raise ValueError("the served adapter is not the registered checkpoint")
    ids = torch.arange(100, 116, device=named[0][1].device)[None]
    with torch.inference_mode():
        adapted = model(input_ids=ids, use_cache=False).logits
        with model.disable_adapter():
            active = not torch.equal(adapted, model(input_ids=ids, use_cache=False).logits)
    if not active:
        raise ValueError("the adapter is loaded but does not act")
    return model, digest, active


def evaluate(directory: Path, request: Row, tokenizer: Any, model: Any) -> None:
    output = directory / "output"
    config = request["generation"]
    weights, active = None, False
    if request["backend"] == "native" and request["weights"] is not None:
        model, weights, active = _adapter(directory, request, model)
    book = Book(request["panel"], config["limits"], output)
    began = time.monotonic()
    if request["backend"] == "fixture":
        scripted(book, request["script"], tokenizer)
        steps = len(book.outcomes)
    else:
        steps = generated(
            book,
            tokenizer,
            model,
            config["capacity"],
            config["width"],
            b3_worker._deadline(request),
        )
    book.close()
    seconds = time.monotonic() - began
    records = [json.loads(r) for r in (output / "records.jsonl").read_bytes().splitlines()]
    tokens = sum(r["new_tokens"] for r in records)
    contract = dict(
        arm=request["stage"],
        generation=config,
        foundation=request["foundation"],
        template=request["template"],
        stop_ids=list(sw.STOP_IDS),
        weights=weights,
        adapter_active=active,
        panel=sha256(canonical(request["panel"])),
        seconds=round(seconds, 2),
        new_tokens=tokens,
        tokens_per_second=round(tokens / seconds, 2) if seconds else None,
        steps=steps,
        steps_per_second=round(steps / seconds, 3) if seconds else None,
        peak_bytes=0
        if request["backend"] == "fixture"
        else import_module("torch").cuda.max_memory_reserved(),
    )
    (output / "contract.json").write_bytes(canonical(contract))


def run(directory: Path) -> None:
    output = directory / "output"
    output.mkdir(exist_ok=True)
    request = json.loads((directory / "dispatch.json").read_bytes())
    files, model = [], None
    if request["backend"] == "fixture":
        tokenizer: Any = import_module("projects.science.b3_fixture").ToyTokenizer()
    elif request["backend"] == "native":
        import_module("projects.reason.conversation.recovery_remote")._verify_runtime(output)
        files.append("runtime.json")
        tokenizer, model = b3_worker._load(b3_worker._foundation(request))
        if sha256(tokenizer.chat_template.encode()) != request["template"]:
            raise ValueError("template drift")
    else:
        raise ValueError("unknown backend")
    if request["stage"] == "finish":
        files.extend(original.train(directory, request, model))
    else:
        evaluate(directory, request, tokenizer, model)
        files.extend(OUTPUTS)
    write_receipt(directory, files)


def launch(directory: Path) -> int:  # pragma: no cover - remote machine only
    remote = import_module("projects.reason.conversation.recovery_remote")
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
    remote = import_module("projects.reason.conversation.recovery_remote")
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
