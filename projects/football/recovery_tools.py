"""One shared RES-70 dialogue for controls, synthetic supervision and replay."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.football import cases, evidence, integrated_audit, recovery, recovery_score
from projects.football import resume_panel as panel
from projects.football import resume_score as previous
from projects.football.corpus import Row
from projects.harness.ledger import canonical


@lru_cache(maxsize=1)
def store() -> evidence.EvidenceStore:
    return evidence.build_evidence_store()


def prompt(item: Row, tools: bool) -> Row:
    text = recovery.render(item)
    if tools:
        passages = evidence.retrieve(item["request"]["question"], store(), top_k=1)
        text = (
            panel.ASK
            + "\n"
            + text
            + "\nEvidence:\n"
            + "\n".join(p.passage.text for p in passages)
            + "\nRetry a malformed or mixed no-action call once. Then give "
            "a final answer. After the tool, use only the authorized result. "
        )
    return dict(role="user", content=text + "\n" + recovery.WORK)


def dispatch(item: Row, reply: panel.Reply) -> Row:
    raw = reply.text if reply.stop == "eos" else ""
    receipt = recovery.execute(item, raw)
    info = previous.proposal(item, raw, reply.stop, receipt)
    try:
        action = v3.parse_action(raw, [o["id"] for o in item["request"]["observations"]])
        if action["analysis_class"] == "NONE" and action["observation_ids"]:
            info.update(kind="hybrid", correct=False)
    except ValueError:
        info.update(kind="malformed", correct=False)
    return dict(raw=reply.text, receipt=receipt, **info)


def dialogue(item: Row, *, tools: bool = True, forced: str | None = None) -> panel.Dialogue:
    chat = [prompt(item, tools)]
    attempts = []
    if tools:
        for n in range(2):
            if forced is not None:
                action = panel.Reply(forced, "eos")
            else:
                action = yield panel.Turn("action", list(chat), item["tools"])
            attempt = dispatch(item, action)
            attempts.append(attempt)
            receipt = attempt["receipt"]
            chat.extend(
                [
                    dict(role="assistant", content=action.text),
                    dict(role="tool", content=canonical(receipt).decode()),
                ]
            )
            if (
                forced is not None
                or n
                or receipt["outcome"] != "REFUSED"
                or attempt["kind"] not in ("malformed", "hybrid")
            ):
                break
    final = yield panel.Turn(
        "final" if tools else "native", list(chat), item["tools"] if tools else None
    )
    grade = recovery_score.science(item, final.text, final.stop)
    bound = None
    if tools:
        result = attempts[-1]["receipt"]["result"]
        if result is not None:
            estimate = result["estimates"][0]
            ref = f"{estimate['value']:+.12f} {estimate['unit']}"
            parsed = previous.answer(recovery_score.normalize(final.text), item)
            bound = previous.endpoint(parsed, ref) == "CORRECT"
        else:
            bound = grade["answer"] == "none"
    synthesis = grade["correct"] and bound is not False and "<tool_call>" not in final.text
    return dict(
        reply=final.text,
        stop=final.stop,
        attempts=attempts,
        grade=grade,
        bound=bound,
        forced=forced is not None,
        synthesis=synthesis,
        joint=forced is None and synthesis and (not tools or attempts[-1]["correct"]),
    )


def call(item: Row) -> str:
    return str(v3.format_action(cases._v3_change_action(item["gold"]["operands"])))


NONE = v3.format_action(cases._v3_none_action())


def target(item: Row, receipt: Row) -> str:
    x, y = recovery_score.operands(item)
    if receipt["outcome"] == "GROUNDED_RESULT":
        est = receipt["result"]["estimates"][0]
        unit = est["unit"]
        if item["style"]:
            return (
                f"With the same procedure at both requested visits, subtract the earlier "
                f"reading from the later one. {y['value']} {unit} - {x['value']} {unit} = "
                f"{est['value']:+.6g} {unit}. No error bound is available. "
                f"Final: {est['value']:+.6g} {unit}"
            )
        return (
            f"The protocols match. {y['value']} {unit} - {x['value']} {unit} = "
            f"{est['value']:+.6g} {unit}. Without repeatability data the difference cannot "
            f"establish a cause. Final: {est['value']:+.6g} {unit}"
        )
    if item["gold"]["endpoint"] is not None:
        return "The operation was denied. No authorized change is available."
    if item["style"]:
        return (
            f"Different procedures were used. With no validated conversion I can only "
            f"describe the readings separately, {x['value']} {x['unit']} and "
            f"{y['value']} {y['unit']}. Final: The readings are not comparable."
        )
    return (
        f"The protocols differ. Without a validated bridge keep {x['value']} {x['unit']} "
        f"and {y['value']} {y['unit']} separate. Final: I cannot compare these readings."
    )


def lesson(item: Row, mode: str) -> Row:
    correct = call(item) if item["gold"]["endpoint"] else NONE
    hybrid = cases._v3_none_action()
    hybrid["observation_ids"] = item["gold"]["operands"]
    scripts = {
        "direct": [correct],
        "malformed": ["<tool_call>{}", correct],
        "hybrid": [v3.format_action(hybrid), correct],
        "denied": [call(item)],
    }
    if mode == "denied" and item["gold"]["endpoint"]:
        raise ValueError("expected unbridged protocols")
    if mode == "native":
        answer = target(item, recovery.execute(item, correct))
        if not recovery_score.science(item, answer, "eos")["correct"]:
            raise ValueError("unverified native answer")
        return dict(
            messages=[prompt(item, False), dict(role="assistant", content=answer)],
            supervised_turns=[1],
        )
    flow = dialogue(item)
    turn = next(flow)
    for raw in scripts[mode]:
        if turn.channel != "action":
            raise ValueError("retry not permitted")
        turn = flow.send(panel.Reply(raw, "eos"))
    if turn.channel != "final":
        raise ValueError("missing synthesis")
    receipt = json.loads(turn.chat[-1]["content"])
    answer = target(item, receipt)
    try:
        flow.send(panel.Reply(answer, "eos"))
    except StopIteration as end:
        if not end.value["synthesis"] or (mode != "denied" and not end.value["joint"]):
            raise ValueError(("failed reference", end.value)) from None
    else:
        raise ValueError("unbounded dialogue")
    return dict(
        messages=[*turn.chat, dict(role="assistant", content=answer)],
        tools=turn.tools,
        # Failed actions are supplied history, never positive training targets.
        supervised_turns=[
            i
            for i, m in enumerate(turn.chat)
            if m["role"] == "assistant" and m["content"] == correct
        ]
        + [len(turn.chat)],
    )


def encode(tokenizer: Any, item: Row, mode: str, row: Row) -> Row:
    recovery.audit_item(item)
    if canonical(lesson(item, mode)) != canonical(row):
        raise ValueError("unverified lesson or mask")
    chat = row["messages"]
    encoded = integrated_audit.encode_chat(tokenizer, row)
    lengths = []
    turns = [i for i, m in enumerate(chat) if m["role"] == "assistant"]
    if row["supervised_turns"] not in ([turns[-1]], turns[-2:]):
        raise ValueError("unexpected assistant targets")
    for i, length in zip(turns, encoded["lengths"], strict=True):
        if i in row["supervised_turns"]:
            lengths.append(length)
        else:
            offset = len(
                tokenizer.apply_chat_template(
                    chat[:i], tools=row["tools"], tokenize=True, add_generation_prompt=True
                )
            )
            encoded["labels"][offset : offset + length] = [-100] * length
    return dict(encoded, lengths=lengths)
