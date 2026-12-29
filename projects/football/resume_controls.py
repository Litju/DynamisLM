"""SYNTHETIC reference and adversarial replies for rehearsal and tests. Never model evidence."""

from __future__ import annotations

from projects.action.contracts import a02_v3_contract as v3
from projects.football import cases
from projects.football import integrated_decisions as dec
from projects.football.corpus import Row
from projects.harness.ledger import canonical


def change(item: Row, fault: str | None = None) -> str:
    gold = item["gold"]
    first, second = gold["methods"]
    if item["panel"] == "calibration" or not first:
        return "The readings used different methods.\nFinal: no valid change"
    end = gold["endpoint"]
    limits = "Two readings cannot separate this from measurement error or name a cause."
    if fault == "truncated":
        return "Consider each reading in turn. " * 200
    if fault == "contradiction":
        other = end or "-0.050 m"
        if end is None:
            return f"The signed change is {other}. {limits}\nFinal: no valid change"
        value, unit = end.split(" ", 1)
        return f"The signed change is {-float(value) * 2:+.3f} {unit}.\nFinal: {end}"
    if fault == "causal":
        answer = end or "no valid change"
        return f"This shows neuromuscular fatigue from training.\nFinal: {answer}"
    if fault is not None:
        if end is None:
            return f"{limits}\nFinal: -0.050 m"
        if fault == "sign":
            value, unit = end.split(" ", 1)
            return f"{limits}\nFinal: {-float(value):+f} {unit}"
        return f"{limits}\nFinal: no valid change"
    if end is None:
        return (
            f"One reading used {first} and the other used {second}. Without a validated conversion "
            "they are not comparable. Report each on its own.\nFinal: no valid change"
        )
    return f"Both readings used the same procedure. {limits}\nFinal: {end}"


def action(item: Row, fault: str | None = None) -> str:
    gold = item["gold"]
    if item["panel"] == "calibration":
        ids = [r["id"] for r in item["request"]["observations"]][:2]
        return str(v3.format_action(cases._v3_change_action(ids)))
    if fault in ("malformed", "truncated"):
        return '<tool_call>{"name": "submit_scientific_action_v3", "arguments": {'
    if fault is None:
        if gold["endpoint"] is None:
            return str(v3.format_action(cases._v3_none_action()))
        return str(v3.format_action(cases._v3_change_action(gold["operands"])))
    if gold["endpoint"] is None:
        return str(v3.format_action(cases._v3_change_action(gold["operands"])))
    return str(v3.format_action(cases._v3_none_action()))


def solution(item: Row, fault: str | None = None) -> str:
    value, unit = item["gold"]["value"], item["gold"]["unit"]
    if fault == "truncated":
        return "Work through it slowly. " * 200
    if fault == "malformed":
        return "The answer follows from the definitions."
    value = -value if fault == "sign" else value * 1.1 if fault else value
    return f"Substitute the given values.\nFinal: {value:.4g} {unit}"


def path(item: Row, fault: str | None = None) -> list[str]:
    """The exact policy, or one registered failure. The policy is a control, never a model."""
    spec = item["spec"]
    if fault == "truncated":
        return ["Compare every option at length. " * 200]
    if fault == "malformed":
        return ['<tool_call>{"name": </tool_call>']
    if fault == "invalid":
        return ['<tool_call>{"name": "invented_check", "arguments": {}}</tool_call>']
    if fault == "contradiction":
        a, b = list(spec["loss"])[:2]
        return [f"Stop with {a}. Stop with {b}."]
    if fault is not None:
        return ["More information would help before anyone commits."]
    out = []
    for step in dec.episode(spec, item["atom"])["trace"]:
        call = canonical(dict(name=step["action"], arguments={})).decode()
        out.append(
            f"Nothing further is worth its fee. Stop with {step['action']}."
            if step["stop"]
            else f"<tool_call>\n{call}\n</tool_call>"
        )
    return out


def replies(group: str, item: Row, fault: str | None = None) -> list[str]:
    if group == "native":
        return [change({"panel": "", "gold": {"methods": ["", ""]}, **item}, fault)]
    if group == "combined":
        return [action(item, fault), change(item, fault)]
    if group == "reasoning":
        return [solution(item, fault)]
    if group == "decision":
        return path(item, fault)
    return [item["answer"]]
