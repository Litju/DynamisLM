"""Frozen retained-checkpoint inference. No optimizer, reserve or allocation entry point."""

from __future__ import annotations

import io
import json
import math
import time
from collections import Counter, defaultdict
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


FINAL_WEIGHTS = "b3f5ddd9b7e5e6819b1511c4e5c0f15a1e75d52ac4991eb6b04f890e4f5d382a"


def deadline(request: Row) -> float:
    # The host window starts before packing and transfer. The remote clock starts at launch.
    remaining = float(request["expires_at"]) - time.time()
    if not math.isfinite(remaining) or remaining <= b3_worker.CLOSING_SECONDS:
        raise TimeoutError("window consumed before setup")
    return min(
        b3_worker._deadline(request), time.monotonic() + remaining - b3_worker.CLOSING_SECONDS
    )


def projection(remaining_arms: int, rate: float, available: float, cfg: Row) -> Row:
    """Completed short replies cannot enlarge the remaining registered workload."""
    steps = remaining_arms * cfg["arm_steps"]
    if remaining_arms < 0 or not math.isfinite(rate) or rate <= 0 or not math.isfinite(available):
        raise ValueError("invalid projection")
    seconds = (
        steps / min(rate, cfg["prior_steps_per_second"]) + remaining_arms * cfg["switch_seconds"]
    )
    return dict(
        remaining_arms=remaining_arms,
        steps=steps,
        rate=rate,
        seconds=seconds,
        available=available,
        fits=seconds <= available,
    )


def fingerprint(torch: Any, model: Any, adapter: bool) -> Row:
    params = sorted((n, p) for n, p in model.named_parameters() if "lora_" in n)
    if bool(params) != adapter:
        raise ValueError("unexpected adapter presence")
    engine = student_worker.TorchEngine.__new__(student_worker.TorchEngine)
    engine.torch = torch
    weights = engine._digest(params) if params else None
    with torch.inference_mode():
        ids = torch.arange(100, 116, device=model.device)[None]
        logits = model(input_ids=ids, use_cache=False).logits
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite probe logits")
        return dict(weights=weights, logits=engine._digest([("probe", logits)]))


def verify_activation(arm: str, proof: Row, base: str) -> None:
    from projects.football.resume_study import PARENT

    plain = arm in ("pilot", "base")
    expected = None if plain else PARENT["weights"] if arm == "mid" else FINAL_WEIGHTS
    if (
        proof["weights"] != expected
        or not isinstance(proof["logits"], str)
        or set(proof["logits"]) - set("0123456789abcdef")
        or len(proof["logits"]) != 64
        or (proof["logits"] == base) != (plain or arm == "zero")
    ):
        raise ValueError("checkpoint identity or activation mismatch")


def generate(
    directory: Path, request: Row, rows: list[Row], states: dict[str, tuple[Row, str]]
) -> None:
    from projects.football.recovery_study import ARMS, FINAL, TEMPLATE, Probe, calibration
    from projects.football.resume_study import PARENT

    output = directory / "output"
    torch = import_module("torch")
    remote = import_module("projects.reason.conversation.recovery_remote")
    until = deadline(request)
    remote._verify_runtime(output)
    cfg = request["generation"]
    tok, model = b3_worker._load(b3_worker._foundation(request))
    if sha256(tok.chat_template.encode()) != TEMPLATE:
        raise ValueError("template drift")
    # Keep the fresh untouched base before PEFT inserts any modules.
    records: dict[str, Row] = {}
    steps = 0
    rate = cfg["prior_steps_per_second"]
    remaining = len(ARMS)

    def guard(label: str, *, stopping: bool = False) -> None:
        estimate = projection(remaining, rate, until - time.monotonic(), cfg)
        with (output / "timing.jsonl").open("ab") as log:
            log.write(canonical(dict(boundary=label, **estimate)) + b"\n")
        if not estimate["fits"] and not stopping:
            raise TimeoutError("insufficient remaining time at " + label)

    for arm, multiplier in [("pilot", None), *ARMS.items()]:
        if time.monotonic() >= until:
            raise TimeoutError("no decoder time left")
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
        proof = fingerprint(torch, model, multiplier is not None)
        verify_activation(
            arm, proof, records["pilot"]["proof"]["logits"] if records else proof["logits"]
        )
        flows = {"native/" + r["id"]: tools.dialogue(r, tools=False) for r in rows}
        flows.update({k: tools.dialogue(i, forced=call) for k, (i, call) in states.items()})
        if arm == "pilot":
            flows = {"native/" + r["id"]: tools.dialogue(r, tools=False) for r in calibration()}
        book = Probe(flows, output, arm)
        book.limits = cfg["limits"]
        if arm != "pilot":
            guard("before-" + arm)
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
        if book.turns or time.monotonic() > until:
            raise TimeoutError(f"incomplete {arm}: {len(book.outcomes)} slots completed")
        if count <= 0 or elapsed <= 0 or steps > cfg["max_batch_steps"]:
            raise ValueError("invalid decoder cost")
        records[arm] = dict(
            outcomes=book.outcomes, steps=count, seconds=elapsed, precision=measured, proof=proof
        )
        pending = output / ".outcomes.tmp"
        pending.write_bytes(canonical(records))
        pending.replace(output / "outcomes.json")
        if arm != "pilot":
            remaining -= 1
        rate = count / elapsed
        failed_pilot = arm == "pilot" and not any(
            o["grade"]["complete"]
            and o["grade"]["endpoint"] == "CORRECT"
            and o["grade"]["answer"] == "change"
            and not o["grade"]["conflict"]
            for o in book.outcomes.values()
        )
        stopping = failed_pilot or (arm == "zero" and records["base"]["outcomes"] != book.outcomes)
        guard("after-" + arm, stopping=stopping)
        if stopping:
            return


def verify_timing(timing: list[Row], contracts: dict[str, Row], cfg: Row, window: float) -> None:
    from projects.football.recovery_study import ARMS

    remaining = len(ARMS)
    available = window - cfg["closing_seconds"]
    rate = cfg["prior_steps_per_second"]
    events = iter(timing)
    for arm in ["pilot", *ARMS]:
        if arm not in contracts:
            break
        for boundary in ["after"] if arm == "pilot" else ["before", "after"]:
            event = next(events, None)
            if boundary == "after":
                remaining -= int(arm != "pilot")
                rate = contracts[arm]["steps"] / contracts[arm]["seconds"]
                available -= contracts[arm]["seconds"]
            if event is None or event["available"] > available + 0.01 or event["available"] < 0:
                raise ValueError("timing window mismatch")
            available = event["available"]
            expected = projection(remaining, rate, available, cfg)
            if event != dict(boundary=boundary + "-" + arm, **expected) or (
                not expected["fits"]
                and (boundary == "before" or len(contracts) > 1 + len(ARMS) - remaining)
            ):
                raise ValueError("remaining work mismatch")
    if next(events, None) is not None:
        raise ValueError("unexpected timing records")


def decode_steps(lengths: list[int], width: int) -> int:
    # Prefill emits token one. A free decoder slot immediately takes the next prompt.
    loads = [0] * width
    for n in lengths:
        if type(n) is not int or n < 1:
            raise ValueError("invalid generated length")
        loads[loads.index(min(loads))] += n - 1
    return max(loads)


def behaviour(grade: Row) -> str:
    if not grade["complete"]:
        return "truncated"
    if grade["conflict"]:
        return "incorrect"
    if grade["answer"] == "none":
        return "refuse"
    if grade["answer"] == "change":
        return "answer" if grade["endpoint"] == "CORRECT" else "incorrect"
    return "unknown"


def refusals(rows: list[Row], arms: Row) -> Row:
    """Compare the same pair with one and two names, and identical prompts across arms."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    transitions: dict[str, Counter[str]] = defaultdict(Counter)
    rates = []
    for arm in ("base", "zero", "quarter", "half", "final", "mid"):
        twins: dict[bytes, dict[int, str]] = defaultdict(dict)
        for item, grade, base in zip(rows, arms[arm]["atlas"], arms["base"]["atlas"], strict=True):
            family = item["family"]
            names = sum(m in item["request"]["question"] for m in TASKS[family][1:3])
            branch = "valid" if item["gold"]["endpoint"] else "invalid"
            action = behaviour(grade)
            key = canonical(
                [
                    family,
                    branch,
                    item["codes"],
                    item["style"],
                    item["reverse"],
                    item["gold"]["operands"],
                ]
            )
            if grade["id"] != item["id"] or base["id"] != item["id"] or names in twins[key]:
                raise ValueError("mispaired diagnostic")
            twins[key][names] = action
            for group in ("all", family):
                cell = f"{arm}/{branch}/{group}/{names}"
                counts[cell][action] += 1
                counts[cell]["planned"] += 1
                if grade["complete"] and grade["answer"] == "change":
                    counts[cell]["numeric"] += 1
                transitions["base_to_" + cell][behaviour(base) + "->" + action] += 1
        for identity, pair in twins.items():
            if set(pair) != {1, 2}:
                raise ValueError("missing naming twin")
            family, branch, *_ = json.loads(identity)
            for group in ("all", family):
                transitions[f"one_to_two/{arm}/{branch}/{group}"][pair[1] + "->" + pair[2]] += 1
        one, two = [counts[f"{arm}/valid/all/{n}"] for n in (1, 2)]
        rates.append(
            dict(arm=arm, one=one["refuse"] / one["planned"], two=two["refuse"] / two["planned"])
        )
    return dict(counts=counts, transitions=transitions, valid_refusal_rates=rates)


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
    report = refusals(rows, arms)
    all_refuse = any(
        r["one"] == r["two"] == 1
        for r in report["valid_refusal_rates"]
        if r["arm"] in ("base", "final")
    )
    return dict(
        arms=arms,
        integrity=1,
        floor=int(all_refuse or arms["base"]["valid"] == arms["final"]["valid"] == 0),
        refusals=report,
        interaction=gaps["final"] - gaps["base"],
        paired=score.paired(rows, arms["base"], arms["final"]),
    )
