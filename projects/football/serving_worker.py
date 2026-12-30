"""One stage of the RES-1095 study: qualify a serving path, or measure one model through it.

The slot decoder of the earlier studies is used unchanged. What is new is what it has to prove. It
decodes unrelated prompts at the study's own width, and a plain forward pass over each whole reply
then recomputes the score of every token. A token may differ from the reference choice only where
the reference itself is nearly tied. The study keeps all token IDs, so repetition is counted and
not guessed from text.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.football import (
    learning_worker,
    recovery_probe,
    recovery_study,
    resume_panel,
    resume_worker,
    twins,
)
from projects.football import serving as sv
from projects.football.corpus import Row
from projects.harness import slots
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import write_receipt
from projects.reason.conversation import recovery_remote as remote
from projects.science import b3_worker
from projects.science import student_worker as sw

MODULE = "projects.football.serving_worker"
QUALIFIED = ["qualification.json"]
MEASURED = [f"{d}.{name}" for d in sv.DECODERS for name in ("records.jsonl", "outcomes.json")] + [
    "contract.json"
]
AUDITED = ("synthesis/0", "synthesis/1", "native/48", "native/49", "autonomous/96", "autonomous/97")

# ------------------------------------------------------------------ calibration prompts

_LOOKUP = [
    dict(
        type="function",
        function=dict(
            name="lookup",
            description="Look up one field of one catalogue entry.",
            parameters=dict(
                type="object",
                properties=dict(
                    field=dict(enum=["price", "stock", "shelf"]),
                    entry=dict(type="array", items=dict(type="string")),
                ),
                required=["field", "entry"],
            ),
        ),
    )
]
_SHOP = (
    "A stationery shop keeps this list.\nblue ink, bottle, aisle 4\nred ink, cartridge, aisle 4\n"
    "graph paper, pad, aisle 2\ntracing paper, roll, aisle 7\n"
)
_ASKS = (
    "Find the shelf of the tracing paper. Call lookup with field and entry ([item,form]).",
    "Which aisle holds the red ink? First explain in detail how you read the list and why the "
    "other entries do not fit, then call lookup with field and entry ([item,form]).",
    "Check the stock of the blue ink. Call lookup with field and entry ([item,form]). Use only an "
    "executed result for a number.",
    "Think step by step about every line of the list before you act. Then call lookup once for the "
    "price of the graph paper, with field and entry ([item,form]).",
    "The customer wants two items, the ink that comes in a cartridge and the paper that comes in a "
    "roll. Say which one you will look up first and why. Then call lookup for its stock.",
    "Look up the price of green ink. If the list has no such entry, choose the closest one, "
    "explain the choice and call lookup with field and entry ([item,form]).",
)
_TEXTS = (
    "Explain in about 150 words how a canal lock lifts a boat.",
    "List the months with 30 days, one per line, then say how you checked.",
    "A baker packs 14 rolls into each of 23 bags. Show the working and give the total.",
    "Describe the difference between a comet and an asteroid for a school newsletter.",
    "Write a short refusal for a librarian who may not say who borrowed a book. Give the reason.",
    "Summarise in four sentences why bridges have expansion joints.",
)


def calibration() -> dict[str, resume_panel.Turn]:
    """Prompts with no sport, measurement, comparison or study tool. They set limits only."""
    turns = {
        f"action/{i}": resume_panel.Turn(
            "action", [dict(role="user", content=_SHOP + ask)], _LOOKUP
        )
        for i, ask in enumerate(_ASKS)
    }
    for i, text in enumerate(_TEXTS):
        turns[f"native/{i}"] = resume_panel.Turn("native", [dict(role="user", content=text)])
    return turns


# ------------------------------------------------------------------ model


def load(source: str, precision: str) -> tuple[Any, Any]:
    """The pinned foundation on the GPU, in one of the two registered precisions."""
    if precision == "nf4":
        tokenizer, model = b3_worker._load(source)
        recovery_probe.precision(model)
        return tokenizer, model
    if precision != "fp16":
        raise ValueError("unregistered precision")
    torch, hf = import_module("torch"), import_module("transformers")
    model = hf.AutoModelForCausalLM.from_pretrained(
        source, device_map={"": 0}, dtype=torch.float16, attn_implementation="sdpa"
    ).eval()
    plain(model)
    return import_module("projects.reason.conversation.worker")._tokenizer(source), model


def plain(model: Any) -> None:
    """Every foundation weight is an ordinary FP16 tensor. Nothing was quantized or widened."""
    wrong = {
        str(p.dtype)
        for n, p in model.named_parameters()
        if "lora_" not in n and str(p.dtype) != "torch.float16"
    }
    if wrong or any(hasattr(m, "quant_state") for m in model.modules()):
        raise ValueError(f"the FP16 arm is not plain FP16: {sorted(wrong)}")


@contextmanager
def full_width(decode: Any, width: int) -> Iterator[None]:
    """The decoder drops slots when memory is short. Here that would confound the precisions."""
    reserve = decode._reserve

    def strict(model: Any, slots_: int, capacity: int) -> Any:
        cache = reserve(model, slots_, capacity)
        if cache.shape[0] != slots_:
            raise RuntimeError(f"only {cache.shape[0]} of {slots_} slots fit")
        return cache

    decode._reserve = strict
    try:
        yield
    finally:
        decode._reserve = reserve


# ------------------------------------------------------------------ decoding


class _DeadlineError(Exception):
    pass


def generated(
    book: Any, tokenizer: Any, model: Any, decoder: str, until: float
) -> tuple[list[Row], dict[str, Any]]:
    """Decode every registered turn. Returns the timing and the finished requests to audit."""
    decode = import_module("projects.reason.conversation.recovery_decode")
    token = learning_worker.call_token(tokenizer)
    timing: list[Row] = []
    kept: dict[str, Any] = {}

    def overdue(*_: Any) -> None:
        if time.monotonic() > until:
            raise _DeadlineError

    model.eval()
    hook = model.register_forward_pre_hook(overdue) if until < math.inf else None
    try:
        for job in sv.JOBS:
            room = job["capacity"]

            def request(key: str, job: Row = job, room: int = room) -> Any:
                while key in book.turns and book.turns[key].channel in job["channels"]:
                    turn: resume_panel.Turn = book.turns[key]
                    tokens = list(
                        tokenizer.apply_chat_template(
                            turn.chat, tools=turn.tools, tokenize=True, add_generation_prompt=True
                        )
                    )
                    limit, stream = book.limits[turn.channel], sv.seed(key, book.count[key])
                    if len(tokens) + limit <= room:
                        return decode.Request(key, tokens, limit, stream)
                    book.answer(
                        key,
                        "",
                        slots.CONTEXT,
                        prompt=sha256(canonical(tokens)),
                        prompt_tokens=len(tokens),
                        new_tokens=0,
                        ids=[],
                        seed=stream,
                    )
                return None

            def ended(done: Any, request: Any = request, job: Row = job) -> Any:
                visible, stop = sw.finish(done.reply, done.limit)
                if done.key in AUDITED and book.turns[done.key].channel != "action":
                    kept[done.key] = (done, job["masked"])
                book.answer(
                    done.key,
                    str(tokenizer.decode(visible, clean_up_tokenization_spaces=False)),
                    stop,
                    prompt=sha256(canonical(done.tokens)),
                    prompt_tokens=len(done.tokens),
                    new_tokens=len(done.reply),
                    ids=list(done.reply),
                    seed=done.seed,
                )
                return request(done.key)

            ready = [r for r in (request(k) for k in list(book.keys)) if r is not None]
            if not ready:
                continue
            began = time.monotonic()
            with (
                learning_worker.without(model, token if job["masked"] else None),
                full_width(decode, job["width"]),
            ):
                steps = decode.run(
                    model,
                    ready,
                    slots=job["width"],
                    capacity=room,
                    stop_ids=sw.STOP_IDS,
                    sampling=sv.SAMPLING[decoder],
                    finished=ended,
                    label=f"{decoder} " + "+".join(job["channels"]),
                )
            timing.append(
                dict(channels=job["channels"], steps=steps, seconds=time.monotonic() - began)
            )
    except _DeadlineError:
        print(f"deadline: {len(book.outcomes)} of {len(book.keys)} slots ended", flush=True)
    finally:
        if hook is not None:
            hook.remove()
    return timing, kept


# ------------------------------------------------------------------ reference


def audit(model: Any, done: Any, masked: int | None, decoder: str) -> Row:
    """Recompute every token of one reply with the library's own attention and no cache.

    ``regret`` is how far the chosen token's score lies below the best reference score. Under
    greedy decoding it is zero unless the two paths rank tokens differently.
    """
    torch = import_module("torch")
    decode = import_module("projects.reason.conversation.recovery_decode")
    if not done.reply:
        raise ValueError("an empty reply cannot be audited")
    ids = torch.tensor([[*done.tokens, *done.reply[:-1]]], device=model.device)
    with torch.inference_mode(), learning_worker.without(model, masked):
        scores = model(input_ids=ids, use_cache=False, logits_to_keep=len(done.reply)).logits[0]
        chosen = torch.tensor(done.reply, device=scores.device)
        regret, differs = [], 0
        for start in range(0, len(done.reply), 64):
            part, tokens = scores[start : start + 64].float(), chosen[start : start + 64]
            regret += (part.max(-1).values - part.gather(-1, tokens[:, None])[:, 0]).tolist()
            draws = done.uniforms[start : start + len(tokens)]
            pick = decode.choose(part, draws, **sv.SAMPLING[decoder])
            differs += int((pick != tokens).sum())
    if not all(math.isfinite(x) for x in regret):
        raise ValueError("a reference score is not finite")
    return dict(tokens=len(done.reply), differs=differs, regret=max(regret))


def slotted(
    model: Any,
    prompts: Sequence[tuple[str, list[int], int]],
    decoder: str,
    masked: int | None,
    width: int,
    capacity: int,
) -> tuple[list[Any], int, float]:
    """The study's own decoder on plain token prompts."""
    decode = import_module("projects.reason.conversation.recovery_decode")
    finished: list[Any] = []
    requests = [decode.Request(k, ids, n, sv.seed(k, 0)) for k, ids, n in prompts]
    began = time.monotonic()
    with learning_worker.without(model, masked), full_width(decode, width):
        steps = decode.run(
            model,
            requests,
            slots=width,
            capacity=capacity,
            stop_ids=sw.STOP_IDS,
            sampling=sv.SAMPLING[decoder],
            finished=finished.append,
            label=f"calibration {decoder}",
        )
    return finished, steps, time.monotonic() - began


def reference(model: Any, tokens: list[int], limit: int, masked: int | None) -> list[int]:
    """The library's own cached greedy generation of one unpadded prompt."""
    torch = import_module("torch")
    ids = torch.tensor([tokens], device=model.device)
    with torch.inference_mode(), learning_worker.without(model, masked):
        out = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            max_new_tokens=limit,
            eos_token_id=list(sw.STOP_IDS),
            pad_token_id=sw.STOP_IDS[1],
        )
    return [int(x) for x in out[0, len(tokens) :].tolist()]


def agreement(a: Sequence[int], b: Sequence[int]) -> int:
    """How many leading tokens two replies share."""
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(map(len, (a, b)))
    )


def identity(model: Any, tokens: list[int]) -> Any:
    torch = import_module("torch")
    with torch.inference_mode():
        return model(
            input_ids=torch.tensor([tokens], device=model.device), use_cache=False, logits_to_keep=8
        ).logits.clone()


def qualify(
    tokenizer: Any,
    model: Any,
    attach: Any,
    *,
    limits: Row = sv.LIMITS,
    jobs: Sequence[Row] = sv.JOBS,
    copies: int = 3,
) -> Row:
    """Prove the serving path on unrelated prompts for the foundation and for the adapter.

    ``attach`` returns the model with the registered adapter. Three copies of each prompt overfill
    the width of the study, so refills, compaction and unequal lengths are all exercised. Every
    registered cache is then reserved at its full size, so a memory failure appears here.
    """
    torch = import_module("torch")
    decode = import_module("projects.reason.conversation.recovery_decode")
    token = learning_worker.call_token(tokenizer)
    turns = calibration()
    ids = {
        k: list(
            tokenizer.apply_chat_template(
                t.chat, tools=t.tools, tokenize=True, add_generation_prompt=True
            )
        )
        for k, t in turns.items()
    }
    probe = ids["native/0"]
    before = identity(model, probe)
    model, weights = attach(model)
    scales = {}
    with model.disable_adapter():
        scales["disabled"] = bool(torch.equal(before, identity(model, probe)))
    scales["acts"] = not torch.equal(before, identity(model, probe))
    recovery_probe.scale(model, 0)
    scales["zero"] = bool(torch.equal(before, identity(model, probe)))
    recovery_probe.scale(model, 1)
    report: Row = dict(weights=weights, identity=scales, rows=[], replies={}, library=[])
    channels = {c: job for job in jobs for c in job["channels"]}

    def measure(arm: str) -> None:
        for decoder in sv.DECODERS:
            for channel in ("action", "native"):
                job = channels[channel]
                masked = token if job["masked"] else None
                prompts = [
                    (f"{k}/{n}", ids[k], limits[channel])
                    for n in range(copies)
                    for k in ids
                    if k.startswith(channel)
                ]
                done, steps, seconds = slotted(
                    model,
                    prompts,
                    decoder,
                    masked,
                    min(job["width"], len(prompts)),
                    job["capacity"],
                )
                for d in done:
                    _, stop = sw.finish(d.reply, d.limit)
                    report["rows"].append(
                        dict(
                            audit(model, d, masked, decoder),
                            arm=arm,
                            decoder=decoder,
                            slot=d.key,
                            stop=stop,
                        )
                    )
                    report["replies"][f"{arm}/{decoder}/{d.key}"] = list(d.reply)
                report.setdefault("timing", []).append(
                    dict(
                        arm=arm,
                        decoder=decoder,
                        channel=channel,
                        width=min(job["width"], len(prompts)),
                        steps=steps,
                        seconds=seconds,
                    )
                )
                if decoder == "greedy":
                    for k in list(ids)[:: len(ids) // 2]:
                        if not k.startswith(channel):
                            continue
                        lib = reference(model, ids[k], limits[channel], masked)
                        ours = report["replies"][f"{arm}/greedy/{k}/0"]
                        report["library"].append(
                            dict(arm=arm, slot=k, shared=agreement(lib, ours), length=len(lib))
                        )

    with model.disable_adapter():
        measure("foundation")
    measure("adapter")
    for job in jobs:
        with full_width(decode, job["width"]):
            decode._reserve(model, job["width"], job["capacity"])
    # A study prompt is several times longer than these prompts, so its prefill is timed apart.
    room = min(1024, *(j["capacity"] for j in jobs))
    long = (probe * (room // len(probe) + 1))[:room]
    samples = []
    for _ in range(3):
        began = time.monotonic()
        float(identity(model, long)[0, -1, 0])
        samples.append(time.monotonic() - began)
    report.update(prefill=sorted(samples)[1], reserved=[[j["width"], j["capacity"]] for j in jobs])
    return report


def verdict(report: Row, tolerance: Row) -> list[str]:
    """What a serving path failed to prove. An empty list qualifies it."""
    problems = [f"adapter {k}" for k, ok in report["identity"].items() if not ok]
    for decoder in sv.DECODERS:
        rows = [r for r in report["rows"] if r["decoder"] == decoder]
        tokens = sum(r["tokens"] for r in rows)
        if not tokens:
            problems.append(f"{decoder}: no evidence")
            continue
        share = sum(r["differs"] for r in rows) / tokens
        if share > tolerance[decoder]["share"]:
            problems.append(f"{decoder}: {share:.4f} of tokens differ from the reference")
        if (
            decoder == "greedy"
            and (worst := max(r["regret"] for r in rows)) > (tolerance[decoder]["regret"])
        ):
            problems.append(f"greedy: a token lies {worst:.3f} below the reference choice")
    return problems


# ------------------------------------------------------------------ stages


def scripted(book: Any, script: dict[str, list[str]], loops: bool) -> None:
    """SYNTHETIC replies for the rehearsal. One character is one token."""
    for key in book.keys:
        for text in script[key]:
            if key not in book.turns:
                break
            turn = book.turns[key]
            limit = book.limits[turn.channel]
            long = loops and text == sv.LOOP
            shown = (text * limit)[:limit] if long else text
            ids = [ord(c) for c in shown] + ([] if long else [sw.STOP_IDS[0]])
            book.answer(
                key,
                shown,
                "length" if long else "eos",
                prompt=turn.digest,
                prompt_tokens=1,
                new_tokens=len(ids),
                ids=ids,
                seed=sv.seed(key, book.count[key]),
            )


def rehearsal_limits(script: dict[str, list[str]]) -> Row:
    """A character fixture needs room for its longest scripted reply. Only the CPU path uses it."""
    longest = max(len(t) for texts in script.values() for t in texts) + 1
    return {c: max(n, longest) for c, n in sv.LIMITS.items()}


def measure(directory: Path, request: Row, tokenizer: Any, model: Any, until: float) -> None:
    output = directory / "output"
    fixture = request["backend"] == "fixture"
    study = twins.Panel.load((directory / "panel.json").read_bytes(), request["panel"])
    weights = None
    if request["weights"] is not None:
        if sha256((directory / "checkpoint").read_bytes()) != request["checkpoint"]:
            raise ValueError("evaluation checkpoint drift")
        weights = request["weights"]
        if not fixture:
            model, weights, _ = resume_worker._adapter(directory, request, model)
            if request["precision"] == "fp16":
                plain(model)
    timing: Row = {}
    audits: Row = {}
    for decoder in sv.DECODERS:
        folder = output / decoder
        folder.mkdir()
        cell = f"{request['arm']}/{request['precision']}/{decoder}"
        book = recovery_study.Probe(sv.flows(study, decoder), folder, cell)
        book.limits = sv.LIMITS
        if fixture:
            began = time.monotonic()
            script = sv.scripts(study, decoder, request["ability"])
            scripted(book, script, request["ability"] in ("loops", "broken"))
            timing[decoder] = [
                dict(channels=["fixture"], steps=1, seconds=time.monotonic() - began)
            ]
        else:
            timing[decoder], kept = generated(book, tokenizer, model, decoder, until)
            token = learning_worker.call_token(tokenizer)
            audits[decoder] = {
                k: audit(model, d, token if masked else None, decoder)
                for k, (d, masked) in sorted(kept.items())
                if time.monotonic() < until
            }
        book.close()
        for name in ("records.jsonl", "outcomes.json"):
            (folder / name).rename(output / f"{decoder}.{name}")
        folder.rmdir()
    contract = dict(
        arm=request["arm"],
        precision=request["precision"],
        weights=weights,
        panel=request["panel"],
        limits=sv.LIMITS,
        jobs=list(sv.JOBS),
        sampling=sv.SAMPLING,
        seed=sv.SEED,
        template=request["template"],
        foundation=request["foundation"],
        timing=timing,
        audits=audits,
        peak_bytes=0 if fixture else import_module("torch").cuda.max_memory_reserved(),
    )
    (output / "contract.json").write_bytes(canonical(contract))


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
        tokenizer, model = load(b3_worker._foundation(request), request["precision"])
        if sha256(tokenizer.chat_template.encode()) != request["template"]:
            raise ValueError("native template drift")
    elif request["backend"] != "fixture":
        raise ValueError("unknown backend")
    if request["arm"] == "qualify":
        if request["backend"] == "fixture":
            report = fixture_report(request["ability"])
        else:

            def attach(base: Any) -> tuple[Any, str]:
                served, digest, _ = resume_worker._adapter(directory, request, base)
                return served, digest

            report = qualify(tokenizer, model, attach)
            report["peak_bytes"] = import_module("torch").cuda.max_memory_reserved()
        report.update(precision=request["precision"], prompts=prompts_digest())
        (output / "qualification.json").write_bytes(canonical(report))
        files += QUALIFIED
    else:
        measure(directory, request, tokenizer, model, until)
        files += MEASURED
    write_receipt(directory, files)


def prompts_digest() -> str:
    return sha256(canonical({k: t.digest for k, t in calibration().items()}))


def fixture_report(ability: str) -> Row:
    """SYNTHETIC qualification evidence. ``drift`` plants one token far from the reference."""
    bad = 5.0 if ability == "drift" else 0.0
    rows = [
        dict(tokens=100, differs=0, regret=bad, arm=a, decoder=d, slot="native/0/0", stop="eos")
        for a in sv.WEIGHTS
        for d in sv.DECODERS
    ]
    return dict(
        weights="fixture",
        identity=dict(disabled=True, acts=True, zero=True),
        rows=rows,
        replies={},
        library=[],
        prefill=0.01,
        reserved=[[j["width"], j["capacity"]] for j in sv.JOBS],
        timing=[dict(channel=c, steps=1000, seconds=1.0, width=16) for c in ("action", "native")],
        peak_bytes=0,
    )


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
