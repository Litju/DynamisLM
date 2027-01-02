"""A bounded FP16 quarter, a serving pass, or both. No new optimizer or decoder."""

from __future__ import annotations

import json
import math
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.football import (
    balance_worker,
    calls,
    campaign_worker,
    integrated_worker,
    learning_worker,
    recovery_probe,
    resume_worker,
    serving,
    serving_worker,
    twins,
)
from projects.football import recipe_eval as ev
from projects.football.corpus import Row
from projects.football.instrument import TOOLS
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import write_receipt
from projects.reason.conversation import recovery_remote as remote
from projects.science import b3_worker
from projects.science import student_worker as sw
from projects.science.b3_fixture import ToyEngine

MODULE = "projects.football.recipe_worker"
FROZEN = "afa1f06be8385a8354c35d3df4d35a387a2652d65a115f1c5cfbba44d024b828"


class MeasuredEngine(integrated_worker.IntegratedEngine):
    """Keep the successful attempt's sum once per row, even after a scale retry."""

    def __init__(self, model: Any, recipe: sw.Recipe) -> None:
        super().__init__(model, recipe)
        self.sums: dict[str, float] = {}

    def backward(self, example: sw.Example, denominator: int, scale: float) -> float:
        loss = super().backward(example, denominator, scale)
        self.sums[example.id] = loss
        return loss


def fit(directory: Path, req: Row, tok: Any, model: Any, until: float) -> list[str]:
    recipe = sw.Recipe(**req["recipe"])
    fixture = req["backend"] == "fixture"
    engine: Any
    if fixture:
        engine = ToyEngine(recipe)
        rows = [sw.Example(str(i), (1, 2, 3), (-100, 2, 3)) for i in range(len(req["lengths"]))]
    else:
        rows = balance_worker.rows_of(directory, req, recipe)
        prompts = balance_worker.probes(tok)
        original = balance_worker.fingerprint(model, prompts)
        engine = MeasuredEngine(balance_worker.trainable(model, recipe), recipe)
        if req.get("v3") and engine.frozen_digest() != FROZEN:
            raise ValueError("wrong frozen foundation")
    files = campaign_worker.segment(directory, req, engine, rows, until)
    path = directory / "output/training.json"
    report = json.loads(path.read_bytes())
    if report["end"] != req["cuts"][req["quarter"] - 1]:
        raise TimeoutError("incomplete quarter")
    if not fixture:
        torch = engine.torch
        states = engine.optimizer.state
        if any(
            int(states[p]["step"]) != report["end"]
            or not all(torch.isfinite(states[p][k]).all() for k in ("exp_avg", "exp_avg_sq"))
            for _, p in engine.trainable
        ):
            raise ValueError("AdamW state")
        model = engine.model.eval()
        model.gradient_checkpointing_disable()
        with model.disable_adapter():
            if balance_worker.distance(model, prompts, original) != {
                "largest": 0.0,
                "choices": True,
            }:
                raise ValueError("disabled adapter differs")
        report.update(
            identity=dict(
                foundation=original, fingerprint=balance_worker.fingerprint(model, prompts)
            ),
            trainable=sum(p.numel() for _, p in engine.trainable),
            optimizer_bytes=sum(
                x.numel() * x.element_size() for s in states.values() for x in s.values()
            ),
            summed_nll=engine.sums,
        )
        balance_worker.released(torch, engine)
        (directory / "state.pt").replace(directory / "checkpoint")
    path.write_bytes(canonical(report))
    req.update(
        weights=report["weights"], checkpoint=report["checkpoint"], identity=report.get("identity")
    )
    return files


def forced(model: Any, tok: Any, study: twins.Panel) -> list[Row]:
    """Diagnostic only. Force the canonical call, including the exact operands."""
    torch = import_module("torch")
    results = []
    with torch.inference_mode():
        for w in study.worlds:
            ids = tok.apply_chat_template(
                [dict(role="user", content=w.text)],
                tools=TOOLS,
                add_generation_prompt=True,
                tokenize=True,
            )
            a, b = [
                tok.encode(calls.intent(action, w.selection), add_special_tokens=False)
                for action in calls.ACTIONS
            ]
            pos = next(i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)
            target = a if w.valid else b
            seq = torch.tensor([ids + target], device=model.device)
            logits = (
                model(input_ids=seq, use_cache=False, logits_to_keep=len(target) + 1)
                .logits[0]
                .float()
            )
            labels = torch.tensor([*target, sw.STOP_IDS[0]], device=model.device)
            losses = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
            scores = logits[pos, [a[pos], b[pos]]].softmax(0)
            results.append(
                dict(
                    valid=w.valid,
                    nll=float(losses.sum()),
                    targets=len(labels),
                    p_change=float(scores[0]),
                    decision=float(losses[pos]),
                    arguments=float(losses[:pos].mean()),
                    eos=float(losses[-1]),
                )
            )
    return results


class ProbeBook(balance_worker.Book):
    def answer(self, key: str, text: str, stop: str, **facts: Any) -> Any:
        if key in ("native/0", "synthesis/0") and facts["ids"]:
            self.kept[key] = (self.turns[key], list(facts["ids"]), stop)
        return super().answer(key, text, stop, **facts)


def measure(directory: Path, req: Row, tok: Any, model: Any, until: float) -> None:
    output = directory / "output"
    role, arm = req["role"], req["stage"]
    study = twins.Panel.load((directory / "panel.json").read_bytes(), req["panel"])
    exact = (
        twins.Panel.load((directory / "exact.json").read_bytes(), req["exact"])
        if role == "probe"
        else twins.Panel((), ())
    )
    book = ProbeBook(
        ev.flows(study, role, exact, arm == "prompted", req.get("v3", False)), output, arm
    )
    book.limits, book.kept = dict(ev.LIMITS), {}
    began = time.monotonic()
    contract = dict(
        arm=arm,
        panel=req["panel"],
        weights=req["weights"],
        limits=book.limits,
        version=ev.VERSION,
        peak_bytes=0,
    )
    if req["backend"] == "fixture":
        script = ev.scripted(book.keys, study, role, exact, req["ability"])
        serving_worker.scripted(book, script, False)
    else:
        prompts = balance_worker.probes(tok)
        if req["weights"] is not None:
            if sha256((directory / "checkpoint").read_bytes()) != req["checkpoint"]:
                raise ValueError("changed checkpoint")
            model, _, _ = resume_worker._adapter(directory, req, model)
            serving_worker.plain(model)
            with model.disable_adapter():
                base = balance_worker.distance(model, prompts, req["identity"]["foundation"])
            contract.update(
                disabled=base,
                adapter=balance_worker.distance(model, prompts, req["identity"]["fingerprint"]),
            )
        timing, _ = serving_worker.generated(book, tok, model, "greedy", until)
        if req.get("v3") and role == "probe":
            # After decoding, teacher-force one held pair per family, never used for ranking.
            held = twins.Panel(tuple(w for i, w in enumerate(study.worlds) if i % 8 < 2), ())
            validation = forced(model, tok, held)
            contract["validation_call_nll"] = sum(x["nll"] for x in validation) / sum(
                x["targets"] for x in validation
            )
        contract.update(
            timing=timing,
            audits=balance_worker.recomputed(tok, model, book, until),
            forced=forced(model, tok, exact) if role == "probe" else [],
            peak_bytes=import_module("torch").cuda.max_memory_reserved(),
        )
    book.close()
    contract["seconds"] = time.monotonic() - began
    (output / "contract.json").write_bytes(canonical(contract))


def calibrate(tok: Any, model: Any) -> Row:
    """Check unrelated prompts at the search widths before any training or study turn."""
    report = {}
    for channel, ids in zip(("action", "native"), balance_worker.probes(tok), strict=True):
        job = next(j for j in serving.JOBS if channel in j["channels"])
        mask = learning_worker.call_token(tok) if job["masked"] else None
        prompts = [(f"{channel}/{i}", ids, ev.LIMITS[channel]) for i in range(job["width"])]
        done, steps, seconds = serving_worker.slotted(
            model, prompts, "greedy", mask, job["width"], job["capacity"]
        )
        if len(done) != job["width"] or any(d.reply != done[0].reply for d in done):
            raise ValueError("width-dependent calibration")
        report[channel] = dict(
            serving_worker.audit(model, done[0], mask, "greedy"),
            ids=list(done[0].reply),
            steps=steps,
            seconds=seconds,
        )
    return report


def run(directory: Path) -> None:
    req = json.loads((directory / "dispatch.json").read_bytes())
    output = directory / "output"
    output.mkdir(exist_ok=True)
    files = []
    until = math.inf
    tok = model = None

    def load() -> Any:
        return serving_worker.load(b3_worker._foundation(req), "fp16")

    if req["backend"] == "native":
        remote._verify_runtime(output)
        files.append("runtime.json")
        until = recovery_probe.deadline(req)
        tok, model = load()
        if sha256(tok.chat_template.encode()) != req["template"]:
            raise ValueError("template drift")
    elif req["backend"] != "fixture":
        raise ValueError("unknown backend")
    if req["stage"] == "qualify":
        calibration = calibrate(tok, model) if tok is not None else {}
        held = [model]
        del model
        files += balance_worker.qualify(directory, req, tok, held.pop(), lambda: load()[1])
        path = output / "qualification.json"
        path.write_bytes(canonical(dict(json.loads(path.read_bytes()), calibration=calibration)))
    else:
        if req["quarter"]:
            files += fit(directory, req, tok, model, until)
            if tok is not None:
                tok, model = load()
        measure(directory, req, tok, model, until)
        files += balance_worker.MEASURED
    write_receipt(directory, files)


def start(directory: Path) -> int:
    learning_worker.MODULE = MODULE
    return learning_worker.start(directory)


if __name__ == "__main__":
    command, location = sys.argv[1], Path(sys.argv[2])
    if command == "launch":
        learning_worker.MODULE = MODULE
        sys.exit(learning_worker.launch(location))
    if command != "run":
        raise SystemExit("unknown command")
    run(location)
