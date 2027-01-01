"""One stage of the RES-1107 study: train one adapter, or measure one arm.

Training and serving load the foundation the same way, in plain FP16. V2.3 trained on an NF4 base
and RES-1095 showed that the adapter then behaved differently in each precision. The worker proves
three things that no earlier study did: the trained adapter leaves the foundation's scores exact
when it is disabled, the served checkpoint gives the scores that the trainer had, and tool turns as
well as explanations agree with a plain forward pass.
"""

from __future__ import annotations

import json
import math
import sys
import time
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from projects.football import balance_eval as ev
from projects.football import (
    campaign_worker,
    integrated_worker,
    learning_worker,
    recovery_probe,
    recovery_study,
    resume_worker,
    serving_worker,
    twins,
)
from projects.football import serving as sv
from projects.football.corpus import Row
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import write_receipt
from projects.reason.conversation import recovery_remote as remote
from projects.science import b3_worker
from projects.science import student_worker as sw
from projects.science.b3_fixture import ToyEngine

MODULE = "projects.football.balance_worker"
TRAIN = ["training.json", "receipts.json", "adapter.json"]
MEASURED = ["records.jsonl", "outcomes.json", "contract.json"]
QUALIFIED = ["qualification.json"]
OUTPUTS = dict(fit=TRAIN, arm=MEASURED, qualify=QUALIFIED)
# Updates on the longest rows of the training file, with weights that are then thrown away.
SMOKE = 2
# Replies whose every token is recomputed. Tool turns and explanations, allowed and refused.
AUDITED = ("plan/8", "plan/9", "autonomous/0", "autonomous/1", "synthesis/2", "synthesis/3",
           "native/4", "native/5")  # fmt: skip
WATCHED = 32


# ------------------------------------------------------------------ identity of the served model


def probes(tokenizer: Any) -> list[list[int]]:
    """One tool prompt and one plain prompt of the RES-1095 calibration. No study content."""
    turns = serving_worker.calibration()
    return [
        list(
            tokenizer.apply_chat_template(
                turns[k].chat, tools=turns[k].tools, tokenize=True, add_generation_prompt=True
            )
        )
        for k in ("action/0", "native/0")
    ]


def fingerprint(model: Any, prompts: list[list[int]]) -> list[Row]:
    """The strongest scores at the last eight positions of each prompt."""
    found = []
    for tokens in prompts:
        top = serving_worker.identity(model, tokens)[0].float().topk(WATCHED, dim=-1)
        found.append(dict(tokens=top.indices.tolist(), scores=top.values.tolist()))
    return found


def distance(model: Any, prompts: list[list[int]], expected: list[Row]) -> Row:
    """How far this model's scores lie from recorded ones, and whether the choices agree."""
    torch = import_module("torch")
    worst, same = 0.0, True
    for tokens, old in zip(prompts, expected, strict=True):
        scores = serving_worker.identity(model, tokens)[0].float()
        ids = torch.tensor(old["tokens"], device=scores.device)
        was = torch.tensor(old["scores"], device=scores.device)
        worst = max(worst, float((scores.gather(-1, ids) - was).abs().max()))
        same &= bool((scores.argmax(-1) == ids[:, 0]).all())
    if not math.isfinite(worst):
        raise ValueError("a score is not finite")
    return dict(largest=worst, choices=same)


# ------------------------------------------------------------------ training


def trainable(model: Any, recipe: sw.Recipe) -> Any:
    """A fresh FP32 adapter on the FP16 foundation, with checkpointed activations.

    ``prepare_model_for_kbit_training`` is not used, because it raises the norms and the head to
    FP32. That model is not the one that is served.
    """
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapted = b3_worker.add_adapter(model, recipe)
    serving_worker.plain(adapted)
    return adapted


def fit(
    engine: Any, examples: list[sw.Example], recipe: sw.Recipe, tokens: list[int], until: float
) -> tuple[Row, list[Row], list[float]]:
    """Every registered update once. A run that cannot finish in time stops early and fails."""
    done: list[Row] = []
    times: list[float] = []
    began = time.monotonic()

    def applied(receipt: Row) -> None:
        done.append(receipt)
        times.append(time.monotonic() - began)
        shown = f"loss {receipt['loss']:.3f}, norm {receipt['gradient_norm']:.2f}"
        print("Applied", len(done), shown, f"{times[-1]:.1f} s", flush=True)
        n = len(done)
        if 4 <= n < len(tokens):
            # The first update also pays for hashing the foundation, once.
            rate = sum(tokens[1:n]) / max(times[-1] - times[0], 1e-9)
            left = sum(tokens[n:]) / rate
            if time.monotonic() + left > until:
                raise TimeoutError(f"{left:.0f} s of updates cannot fit the window")

    return sw.fit(engine, examples, recipe, on_update=applied), done, times


def rows_of(directory: Path, request: Row, recipe: sw.Recipe) -> list[sw.Example]:
    """The admitted training file, byte for byte. Nothing is truncated or padded."""
    path = directory / "train.parquet"
    if sha256(path.read_bytes()) != request["train_digest"]:
        raise ValueError("corpus drift")
    rows = import_module("pyarrow.parquet").read_table(path).to_pylist()
    made = [
        sw.Example(str(i), tuple(r["input_ids"]), tuple(r["labels"])) for i, r in enumerate(rows)
    ]
    if [len(e.tokens) for e in made] != request["lengths"] or any(
        len(e.tokens) > recipe.max_tokens or r["attention_mask"] != [1] * len(e.tokens)
        for e, r in zip(made, rows, strict=True)
    ):
        raise ValueError("another training export")
    return made


def released(torch: Any, engine: Any) -> int:
    """Empty every tensor of a finished model, so that a stray reference cannot keep it alive."""
    engine.optimizer.state.clear()
    for tensor in (*engine.model.parameters(), *engine.model.buffers()):
        tensor.grad = None
        tensor.data = torch.empty(0, dtype=tensor.dtype)
    import_module("gc").collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return int(torch.cuda.memory_allocated())


def qualify(directory: Path, request: Row, tokenizer: Any, model: Any, again: Any) -> list[str]:
    """Train the real model for two updates on the longest rows, then reload the checkpoint.

    It measures memory, speed, gradients and the optimizer where they are hardest. The adapter is
    discarded. The registered fits start from a fresh model in another process.
    """
    recipe = sw.Recipe(**request["recipe"])
    if request["backend"] == "fixture":
        report: Row = dict(updates=SMOKE, tokens=1000, seconds=1.0, problems=[], peak_bytes=0)
    else:
        torch = import_module("torch")
        longest = sorted(rows_of(directory, request, recipe), key=lambda e: -len(e.tokens))
        chosen = longest[: SMOKE * recipe.accumulation]
        prompts = probes(tokenizer)
        base = [serving_worker.identity(model, p) for p in prompts]
        scores = fingerprint(model, prompts)
        engine = integrated_worker.IntegratedEngine(trainable(model, recipe), recipe)
        first = engine.digest()
        tokens = campaign_worker.workload([len(e.tokens) for e in chosen], recipe)
        metrics, done, times = fit(engine, chosen, recipe, tokens, math.inf)
        peak = torch.cuda.max_memory_reserved()
        model = engine.model.eval()
        model.gradient_checkpointing_disable()
        with model.disable_adapter():
            same = all(
                bool(torch.equal(b, serving_worker.identity(model, p)))
                for b, p in zip(base, prompts, strict=True)
            )
        trained = fingerprint(model, prompts)
        states = engine.optimizer.state
        moments = all(
            int(states[p]["step"]) == SMOKE
            and all(bool(torch.isfinite(states[p][k]).all()) for k in ("exp_avg", "exp_avg_sq"))
            for _, p in engine.trainable
        )
        weights, raw = engine.digest(), engine.adapter_bytes()
        left = released(torch, engine)
        del model, engine, base, states
        # Load the foundation anew, so that the reload is the one that the study serves.
        (directory / "checkpoint").write_bytes(raw)
        fresh = again()
        held = int(torch.cuda.memory_allocated())
        served, _, _ = resume_worker._adapter(directory, dict(request, weights=weights), fresh)
        serving_worker.plain(served)
        reload = distance(served, prompts, trained)
        with served.disable_adapter():
            disabled = distance(served, prompts, scores)
        problems = [
            name
            for name, bad in (
                ("the adapter changed the foundation", not same),
                ("optimizer state", not moments),
                ("updates", metrics["applied_updates"] != SMOKE or weights == first),
                ("gradients", any(not 0 < r["gradient_norm"] < math.inf for r in done)),
                ("reload", not reload["choices"] or reload["largest"] > request["served"]),
                (
                    "disabled reload",
                    not disabled["choices"] or disabled["largest"] > request["served"],
                ),
            )
            if bad
        ]
        # The first update also pays for hashing the foundation, once.
        report = dict(
            updates=SMOKE,
            rows=[e.id for e in chosen],
            tokens=tokens[1],
            seconds=times[1] - times[0],
            receipts=done,
            longest=len(chosen[0].tokens),
            peak_bytes=peak,
            total_bytes=int(torch.cuda.mem_get_info()[1]) if torch.cuda.is_available() else 0,
            left_bytes=left,
            reloaded_bytes=held,
            reload=reload,
            disabled=disabled,
            problems=problems,
        )
    (directory / "output" / "qualification.json").write_bytes(canonical(report))
    return QUALIFIED


def train(directory: Path, request: Row, tokenizer: Any, model: Any, until: float) -> list[str]:
    output, recipe = directory / "output", sw.Recipe(**request["recipe"])
    identity: Row = {}
    if request["backend"] == "fixture":
        engine: Any = ToyEngine(recipe)
        examples = [
            sw.Example(str(i), (1, 2, 3), (sw.IGNORE, 2, 3)) for i in range(len(request["lengths"]))
        ]
        tokens = campaign_worker.workload([3] * len(examples), recipe)
        metrics, done, times = fit(engine, examples, recipe, tokens, until)
        raw, peak = canonical(engine.weights), 0
        identity = dict(untouched=True, fingerprint=[])
    else:
        examples = rows_of(directory, request, recipe)
        torch = import_module("torch")
        prompts = probes(tokenizer)
        base = [serving_worker.identity(model, p) for p in prompts]
        base_scores = fingerprint(model, prompts)
        model = trainable(model, recipe)
        engine = integrated_worker.IntegratedEngine(model, recipe)
        tokens = campaign_worker.workload(request["lengths"], recipe)
        metrics, done, times = fit(engine, examples, recipe, tokens, until)
        model.eval()
        model.gradient_checkpointing_disable()
        serving_worker.plain(model)
        with model.disable_adapter():
            untouched = all(
                bool(torch.equal(b, serving_worker.identity(model, p)))
                for b, p in zip(base, prompts, strict=True)
            )
        identity = dict(
            untouched=untouched, fingerprint=fingerprint(model, prompts), foundation=base_scores
        )
        raw, peak = engine.adapter_bytes(), torch.cuda.max_memory_reserved()
    report = dict(
        metrics,
        identity=identity,
        arm=request["arm"],
        weights=engine.digest(),
        frozen=engine.frozen_digest(),
        checkpoint=sha256(raw),
        receipts=sha256(canonical(done)),
        train_digest=request["train_digest"],
        elapsed=times,
        peak_bytes=peak,
    )
    (output / "training.json").write_bytes(canonical(report))
    (output / "receipts.json").write_bytes(canonical(done))
    return ["training.json", "receipts.json", *sw.write_parts(output, raw)]


# ------------------------------------------------------------------ measurement


class Book(recovery_study.Probe):
    """The retained replies, and the exact turns that will be recomputed."""

    kept: dict[str, Any]

    def answer(self, key: str, text: str, stop: str, **facts: Any) -> Any:
        if key in AUDITED and key not in self.kept and facts["ids"]:
            self.kept[key] = (self.turns[key], list(facts["ids"]), stop)
        return super().answer(key, text, stop, **facts)


def recomputed(tokenizer: Any, model: Any, book: Book, until: float) -> Row:
    """The first turn of each audited slot, scored again without a cache."""
    torch = import_module("torch")
    token = learning_worker.call_token(tokenizer)
    masked = {c for j in sv.JOBS if j["masked"] for c in j["channels"]}
    found: Row = {}
    for key, (turn, ids, _) in sorted(book.kept.items()):
        if time.monotonic() > until:
            break
        prompt = tokenizer.apply_chat_template(
            turn.chat, tools=turn.tools, tokenize=True, add_generation_prompt=True
        )
        draws = torch.full((len(ids),), 0.5, device=model.device)
        done = SimpleNamespace(tokens=list(prompt), reply=ids, uniforms=draws)
        mask = token if turn.channel in masked else None
        found[key] = dict(serving_worker.audit(model, done, mask, "greedy"), channel=turn.channel)
    return found


def measure(directory: Path, request: Row, tokenizer: Any, model: Any, until: float) -> None:
    output, arm = directory / "output", request["arm"]
    fixture = request["backend"] == "fixture"
    study = twins.Panel.load((directory / "panel.json").read_bytes(), request["panel"])
    served: Row = {}
    weights = None
    if request["weights"] is not None:
        if sha256((directory / "checkpoint").read_bytes()) != request["checkpoint"]:
            raise ValueError("evaluation checkpoint drift")
        weights = request["weights"]
        if not fixture:
            model, weights, _ = resume_worker._adapter(directory, request, model)
            serving_worker.plain(model)
            prompts = probes(tokenizer)
            served["adapter"] = distance(model, prompts, request["identity"]["fingerprint"])
            with model.disable_adapter():
                served["disabled"] = distance(model, prompts, request["identity"]["foundation"])
    book = Book(ev.flows(study, arm), output, arm)
    book.limits, book.kept = dict(sv.LIMITS), {}
    timing: list[Row] = []
    audits: Row = {}
    began = time.monotonic()
    if fixture:
        script = ev.scripts(study, arm, request["ability"])
        book.limits = serving_worker.rehearsal_limits(script)
        serving_worker.scripted(book, script, request["ability"] == "loops")
        timing = [dict(channels=["fixture"], steps=1, seconds=time.monotonic() - began)]
    else:
        timing, _ = serving_worker.generated(book, tokenizer, model, "greedy", until)
        audits = recomputed(tokenizer, model, book, until)
    book.close()
    contract = dict(
        arm=arm,
        weights=weights,
        served=served,
        panel=request["panel"],
        limits=book.limits,
        jobs=list(sv.JOBS),
        template=request["template"],
        foundation=request["foundation"],
        seconds=time.monotonic() - began,
        timing=timing,
        audits=audits,
        peak_bytes=0 if fixture else import_module("torch").cuda.max_memory_reserved(),
    )
    (output / "contract.json").write_bytes(canonical(contract))


# ------------------------------------------------------------------ process


def run(directory: Path) -> None:
    output = directory / "output"
    output.mkdir(exist_ok=True)
    request = json.loads((directory / "dispatch.json").read_bytes())
    files: list[str] = []
    tokenizer = model = None
    until = math.inf
    if request["backend"] == "native":
        remote._verify_runtime(output)
        files.append("runtime.json")
        until = recovery_probe.deadline(request)
        tokenizer, model = serving_worker.load(b3_worker._foundation(request), "fp16")
        if sha256(tokenizer.chat_template.encode()) != request["template"]:
            raise ValueError("native template drift")
    elif request["backend"] != "fixture":
        raise ValueError("unknown backend")
    if request["task"] == "qualify":

        def again() -> Any:
            return serving_worker.load(b3_worker._foundation(request), "fp16")[1]

        # The worker keeps no reference, so the first model is really gone before the second loads.
        held = [model]
        del model
        files += qualify(directory, request, tokenizer, held.pop(), again)
    elif request["task"] == "train":
        files += train(directory, request, tokenizer, model, until)
    elif request["task"] == "measure" and request["arm"] in ev.ARMS:
        measure(directory, request, tokenizer, model, until)
        files += MEASURED
    else:
        raise ValueError("unknown task")
    write_receipt(directory, files)


def launch(directory: Path) -> int:  # pragma: no cover - remote machine only
    learning_worker.MODULE = MODULE
    return learning_worker.launch(directory)


def start(directory: Path) -> int:  # pragma: no cover - remote machine only
    """Detach the worker once. A repeated start reports the first process."""
    learning_worker.MODULE = MODULE
    return learning_worker.start(directory)


if __name__ == "__main__":
    command, location = sys.argv[1], Path(sys.argv[2])
    if command == "launch":
        sys.exit(launch(location))
    if command != "run":
        raise SystemExit("unregistered command")
    run(location)
