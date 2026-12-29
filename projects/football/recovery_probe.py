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
            raise ValueError("foundation calibration at floor")
        if arm == "zero" and records["base"]["outcomes"] != book.outcomes:
            raise ValueError("zero differs from foundation")
        if (
            count / elapsed < cfg["minimum_steps_per_second"]
            and time.monotonic() + (cfg["max_batch_steps"] - steps) * elapsed / count > until
        ):
            raise ValueError("measured throughput insufficient")


def analyse(rows: list[Row], states: dict[str, tuple[Row, str]], records: list[Row]) -> Row:
    from projects.football.recovery_study import ARMS, calibration

    expected = {"native/" + i["id"] for i in rows} | set(states)
    seen: dict[str, dict[str, Row]] = {arm: {} for arm in ARMS}
    pilot = [r for r in records if r["arm"] == "pilot"]
    controls = calibration()
    if len(pilot) != len(controls) or {r["slot"] for r in pilot} != {
        "native/" + i["id"] for i in controls
    }:
        raise ValueError("missing calibration")
    for r in records:
        if r["arm"] == "pilot":
            continue
        arm, key = r["arm"], r["slot"]
        if key not in expected or key in seen[arm] or r["turn"] != 0:
            raise ValueError("unexpected slot")
        seen[arm][key] = r
    if any(set(s) != expected for s in seen.values()):
        raise ValueError("incomplete arm")
    arms = {}
    gaps = {}
    for arm, slots in seen.items():
        replies = {}
        synthesis = {}
        for key, r in slots.items():
            item = (
                states[key][0]
                if key in states
                else next(i for i in rows if "native/" + i["id"] == key)
            )
            flow = tools.dialogue(
                item, tools=key in states, forced=states[key][1] if key in states else None
            )
            turn = next(flow)
            if (
                turn.digest != r["request"]
                or r["prompt"] != seen["base"][key]["prompt"]
                or r["limit"] != 256
                or r["stop"] not in ("eos", "length")
                or not 0 < r["new_tokens"] <= 256
            ):
                raise ValueError("unmatched inference")
            if key in states:
                from projects.football.resume_panel import Reply

                try:
                    flow.send(Reply(r["text"], r["stop"]))
                except StopIteration as end:
                    synthesis[key] = end.value["synthesis"]
            else:
                replies[item["id"]] = dict(reply=r["text"], stop=r["stop"])
        result = score.metrics(rows, replies)
        result["forced"] = synthesis
        arms[arm] = result

        def accuracy(names: int, atlas: list[Row] = result["atlas"]) -> float:
            return mean(
                float(s["complete"] and s["endpoint"] == "CORRECT" and not s["conflict"])
                for i, s in zip(rows, atlas, strict=True)
                if i["gold"]["endpoint"]
                and sum(m in i["request"]["question"] for m in TASKS[i["family"]][1:3]) == names
            )

        gaps[arm] = accuracy(1) - accuracy(2)
        result["naming_gap"] = gaps[arm]
    integrity = all(
        (seen["zero"][k]["text"], seen["zero"][k]["stop"])
        == (seen["base"][k]["text"], seen["base"][k]["stop"])
        for k in expected
    )
    return dict(
        arms=arms,
        integrity=int(integrity),
        interaction=gaps["final"] - gaps["base"],
        paired=score.paired(rows, arms["base"], arms["final"]),
    )
