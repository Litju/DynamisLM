"""Frozen retained-checkpoint inference. No optimizer, reserve or allocation entry point."""

from __future__ import annotations

import io
import json
import time
from importlib import import_module
from pathlib import Path
from statistics import mean
from typing import Any

from projects.football import recovery_score as score
from projects.football import recovery_tools as tools
from projects.football import resume_worker as worker
from projects.football.corpus import TASKS, Row
from projects.football.integrated_study import RECIPE
from projects.harness.ledger import canonical, sha256
from projects.science import b3_worker, student_worker


def scale(model: Any, multiplier: float) -> None:
    if multiplier not in (0, 0.25, 0.5, 1):
        raise ValueError("unregistered scale")
    found = 0
    for layer in model.modules():
        if hasattr(layer, "lora_A") and "default" in layer.lora_A:
            layer.set_scale("default", multiplier)
            if layer.scaling["default"] != multiplier * RECIPE.alpha / RECIPE.rank:
                raise ValueError("LoRA scaling drift")
            found += 1
    if not found:
        raise ValueError("no active adapter layers")


def precision(model: Any) -> Row:
    linear = [
        layer
        for layer in model.modules()
        if hasattr(layer, "compute_dtype")
        and hasattr(layer, "weight")
        and hasattr(layer.weight, "quant_type")
    ]
    dtypes = {str(p.dtype) for name, p in model.named_parameters() if "lora_" in name}
    if (
        not linear
        or any(
            str(m.compute_dtype) != "torch.float16" or m.weight.quant_type != "nf4" for m in linear
        )
        or dtypes - {"torch.float32"}
    ):
        raise ValueError("precision drift")
    return dict(nf4_fp16_layers=len(linear), adapter=sorted(dtypes))


def generate(
    directory: Path, request: Row, rows: list[Row], states: dict[str, tuple[Row, str]]
) -> None:
    from projects.football.recovery_study import ARMS, FINAL, TEMPLATE, Probe, calibration
    from projects.football.resume_study import PARENT

    output = directory / "output"
    torch = import_module("torch")
    remote = import_module("projects.reason.conversation.recovery_remote")
    remote._verify_runtime(output)
    cfg = request["generation"]
    until = b3_worker._deadline(request)
    tok, model = b3_worker._load(b3_worker._foundation(request))
    if sha256(tok.chat_template.encode()) != TEMPLATE:
        raise ValueError("template drift")
    # Keep the fresh untouched base before PEFT inserts any modules.
    records = {}
    steps = 0
    for arm, multiplier in [("pilot", None), *ARMS.items()]:
        if arm == "zero":
            raw = (directory / "final").read_bytes()
            if sha256(raw) != FINAL:
                raise ValueError("final drift")
            model = b3_worker.adapted_for_generation(model, RECIPE, raw)
        elif arm == "mid":
            raw = (directory / "mid").read_bytes()
            if sha256(raw) != PARENT["checkpoint"]:
                raise ValueError("midpoint drift")
            state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            buf = io.BytesIO()
            torch.save(state["adapter"], buf)
            student_worker.load_adapter(model, buf.getvalue())
        if multiplier is not None:
            scale(model, multiplier)
        measured = precision(model)
        flows = {"native/" + r["id"]: tools.dialogue(r, tools=False) for r in rows}
        flows.update({k: tools.dialogue(i, forced=call) for k, (i, call) in states.items()})
        if arm == "pilot":
            flows = {"native/" + r["id"]: tools.dialogue(r, tools=False) for r in calibration()}
        # Checkpoint files and per-arm working directories use distinct paths.
        temp = directory / ("logs-" + arm)
        temp.mkdir()
        book = Probe(flows, temp)
        book.limits = cfg["limits"]
        start = time.monotonic()
        count = worker.generated(
            book,
            tok,
            model,
            {**cfg["capacity"], "retention": 2304, "reasoning": 2304, "decision": 4096},
            {**cfg["width"], "retention": 16, "reasoning": 16, "decision": 12},
            until,
        )
        elapsed = time.monotonic() - start
        steps += count
        if count <= 0 or book.turns or steps > cfg["max_batch_steps"]:
            raise ValueError("incomplete diagnostic or decoder ceiling")
        with (output / "records.jsonl").open("ab") as log:
            for line in (temp / "records.jsonl").read_bytes().splitlines():
                log.write(canonical(dict(json.loads(line), arm=arm)) + b"\n")
        records[arm] = dict(
            outcomes=book.outcomes, steps=count, seconds=elapsed, precision=measured
        )
        (output / "outcomes.json").write_bytes(canonical(records))
        if arm == "pilot" and not any(
            o["grade"]["complete"]
            and o["grade"]["endpoint"] == "CORRECT"
            and o["grade"]["answer"] == "change"
            for o in book.outcomes.values()
        ):
            return
        if arm == "zero" and records["base"]["outcomes"] != book.outcomes:
            return
        if (
            count / elapsed < cfg["minimum_steps_per_second"]
            and time.monotonic() + (cfg["max_batch_steps"] - steps) * elapsed / count > until
        ):
            raise ValueError("measured throughput insufficient")


def decode_steps(lengths: list[int], width: int) -> int:
    # Prefill emits token one. A free decoder slot immediately takes the next prompt.
    loads = [0] * width
    for n in lengths:
        if type(n) is not int or n < 1:
            raise ValueError("invalid generated length")
        loads[loads.index(min(loads))] += n - 1
    return max(loads)


def analyse(
    rows: list[Row],
    states: dict[str, tuple[Row, str]],
    records: list[Row],
    contracts: dict[str, Row],
) -> Row:
    from projects.football.recovery_study import ARMS, calibration
    from projects.football.resume_panel import Reply

    controls = calibration()
    seen: dict[str, dict[str, Row]] = {arm: {} for arm in ["pilot", *ARMS]}
    for r in records:
        arm, key = r["arm"], r["slot"]
        if arm not in seen or key in seen[arm]:
            raise ValueError("unexpected slot")
        seen[arm][key] = r
    arms = {}
    gaps = {}
    for arm, slots in seen.items():
        pilot = arm == "pilot"
        items = controls if pilot else rows
        indexed = {"native/" + i["id"]: i for i in items}
        if not pilot:
            indexed.update({k: v[0] for k, v in states.items()})
        if set(slots) != set(indexed):
            raise ValueError("incomplete arm")
        expected_steps = sum(
            decode_steps([slots[k]["new_tokens"] for k in indexed if k.startswith(prefix)], width)
            for prefix, width in (("native/", 16), ("combined/", 12))
        )
        if contracts[arm]["steps"] != expected_steps:
            raise ValueError("decoder step mismatch")
        replies = {}
        synthesis = {}
        for key, r in slots.items():
            item = indexed[key]
            flow = tools.dialogue(
                item, tools=key in states, forced=states[key][1] if key in states else None
            )
            turn = next(flow)
            if (
                turn.digest != r.get("request")
                or r.get("turn") != 0
                or not r.get("prompt")
                or (not pilot and r["prompt"] != seen["base"][key]["prompt"])
                or r.get("limit") != (256 if key in states else 144)
                or r.get("stop") not in ("eos", "length")
                or not 0 < r.get("new_tokens", 0) <= r["limit"]
            ):
                raise ValueError("unmatched inference")
            try:
                flow.send(Reply(r["text"], r["stop"]))
            except StopIteration as end:
                if contracts[arm]["outcomes"][key] != end.value:
                    raise ValueError("outcome replay mismatch") from None
                if key in states:
                    synthesis[key] = end.value
                else:
                    replies[item["id"]] = dict(reply=r["text"], stop=r["stop"])
            else:
                raise ValueError("unexpected extra turn")
        result = score.metrics(items, replies)
        result["forced"] = synthesis
        arms[arm] = result
        if pilot:
            if not result["valid"]:
                return dict(arms=arms, integrity=0)
            continue
        if arm == "zero" and any(
            (r["text"], r["stop"]) != (seen["base"][k]["text"], seen["base"][k]["stop"])
            for k, r in slots.items()
        ):
            return dict(arms=arms, integrity=0)

        def accuracy(names: int, atlas: list[Row] = result["atlas"]) -> float:
            return mean(
                float(s["complete"] and s["endpoint"] == "CORRECT" and not s["conflict"])
                for i, s in zip(rows, atlas, strict=True)
                if i["gold"]["endpoint"]
                and sum(m in i["request"]["question"] for m in TASKS[i["family"]][1:3]) == names
            )

        gaps[arm] = accuracy(1) - accuracy(2)
        result["valid_endpoint_naming_gap"] = gaps[arm]
    return dict(
        arms=arms,
        integrity=1,
        interaction=gaps["final"] - gaps["base"],
        paired=score.paired(rows, arms["base"], arms["final"]),
    )
