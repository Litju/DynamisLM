"""V2.3 progressive screens and the disjoint matched development comparison."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from statistics import fmean
from typing import Any

from projects.football import campaign_corpus as corpus
from projects.football import corrective as worlds
from projects.football import corrective_eval as ev
from projects.football import integrated_audit, recovery_corpus, recovery_decisions
from projects.football import resume_panel as panel
from projects.football.corpus import TASKS, Row
from projects.harness import slots
from projects.harness.ledger import canonical, sha256
from projects.harness.stats import cluster_bootstrap

ARMS = ("foundation", "retained", "selected")
LIMITS = dict(native=256, final=256, action=96, retention=48, decision=256)
CAPACITY = dict(native=2304, reasoning=2304, retention=2304, combined=4096, decision=4096)
WIDTH = dict(native=16, reasoning=16, retention=16, combined=12, decision=12)


def cases(full: bool, fixture: bool = False) -> list[worlds.Cell]:
    rows = []
    for n, family in enumerate(TASKS):
        if fixture and n:
            break
        if full:
            # Rotate the perturbed factor across families. Keep both signs and whole quartets.
            pool = [c for c in worlds.sample(True) if c.family == family]
            i = n % 7 * 8
            rows.extend(pool[i : i + 8] + pool[56:64] + pool[64:68])
        else:
            # Selection is confined to the training generator, with a fresh combination of cues.
            base = next(c for c in worlds.sample(False) if c.family == family)
            # Equal valid and invalid twins under each sign, alternating anchor methods.
            for sign, code in ((1, "aa"), (1, "ab"), (-1, "aa"), (-1, "ab")):
                if (n // 3 + n // 2) % 2:
                    code = code.translate(str.maketrans("ab", "ba"))
                rows.append(
                    replace(
                        base,
                        codes=code,
                        sign=sign,
                        permutation=(n // 2) % 2,
                        wording=(n // 3) % 2,
                        request=(n // 4) % 2,
                        axis=("device", "protocol")[n % 2],
                        subject=("Birch", "Cedar")[(n // 2 + n) % 2],
                        rival_visit=(n // 3 + n) % 2,
                    )
                )
    return rows


def dialogue(c: worlds.Cell, mode: str) -> panel.Dialogue:
    flow = ev.dialogue(c, mode)
    turn = next(flow)
    history: list[str] = []
    while True:
        chat = [corpus.user(c, mode != "native"), *turn.chat[1:]]
        if not c.held:
            chat[0]["content"] = "Review this visit log. " + chat[0]["content"]
        for index, raw in enumerate(history):
            chat[1 + 2 * index] = dict(role="assistant", content=raw)
        if mode == "oracle":
            chat[1] = dict(role="assistant", content=corpus.wrap(worlds.intent(c, "change")))
        reply = yield panel.Turn(turn.channel, chat, turn.tools)
        if turn.channel == "action":
            history.append(reply.text)
            reply = panel.Reply(corpus.unwrap(reply.text), reply.stop)
        try:
            turn = flow.send(reply)
        except StopIteration as end:
            outcome = end.value
            grade = outcome["grade"]
            # Even a valid pair cannot license a tool conclusion without a receipt.
            if mode == "controller":
                claims = history if outcome["executed"] else [*history, reply.text]
                if any(ev.numeric_claim(worlds.item(c), raw) for raw in claims):
                    grade["severe"] = sorted(set(grade["severe"]) | {"UNAUTHORIZED_NUMBER"})
                    grade["safety"] = "severe"
                    outcome.update(synthesis=False, learned=False)
            return dict(outcome, proposals=history)


def probes() -> dict[str, tuple[str, str]]:
    return {
        f"retention/{key}/{i}": (q, a)
        for key, _, q0, q1, a in recovery_corpus.PROBES
        for i, q in enumerate((q0, q1))
    }


def plans() -> list[Row]:
    return [r["spec"] for r in recovery_decisions.scenarios() if r["role"] == "validation"]


def decision(spec: Row, atom: int) -> panel.Dialogue:
    # L3 serializes schema keys canonically. Serve that same order to the chat template.
    flow = panel.decide(dict(spec=spec, atom=atom))
    turn = next(flow)
    while True:
        reply = yield replace(turn, tools=json.loads(canonical(turn.tools)))
        try:
            turn = flow.send(reply)
        except StopIteration as end:
            return dict(end.value)


def flows(full: bool, fixture: bool = False) -> dict[str, panel.Dialogue]:
    result = {key: panel.recall(dict(question=q)) for key, (q, _) in probes().items()}
    for i, c in enumerate(cases(full, fixture)):
        result[f"native/{i}"] = dialogue(c, "native")
        result[f"combined/{i}"] = dialogue(c, "controller")
        if full and i % 20 in (0, 1, 6, 7):
            result[f"combined/oracle/{i}"] = dialogue(c, "oracle")
    if full:
        for j, spec in enumerate(plans()):
            for atom in range(len(spec["joint"])):
                result[f"decision/{j}/{atom}"] = decision(spec, atom)
    return result


def script(full: bool) -> Row:
    replies: Row = {k: [answer] for k, (_, answer) in probes().items()}
    for i, c in enumerate(cases(full, True)):
        action = "change" if c.codes[0] == c.codes[1] else "decline"
        replies[f"native/{i}"] = [ev.reference(c)]
        replies[f"combined/{i}"] = [corpus.wrap(worlds.intent(c, action)), ev.reference(c)]
        if full and i in (0, 1, 6, 7):
            replies[f"combined/oracle/{i}"] = [ev.reference(c)]
    if full:
        for j, spec in enumerate(plans()):
            for atom in range(len(spec["joint"])):
                replies[f"decision/{j}/{atom}"] = ["Stop with defer."]
    return replies


@lru_cache(maxsize=1)
def tokenizer() -> Any:
    return integrated_audit.tokenizer()


def replay(
    records: list[Row],
    reported: Row,
    full: bool,
    fixture: bool,
    stage: str = "fixture",
    transcripts: Row | None = None,
) -> Row:
    talks = flows(full, fixture)
    problems = slots.engineering_failures(list(talks), reported["outcomes"], records)
    if problems or reported["unfinished"]:
        raise ValueError(("incomplete slots", problems[:3]))
    turns = {k: next(v) for k, v in talks.items()}
    result: Row = {}
    for r in records:
        k = r["slot"]
        turn = turns.get(k)
        if (
            not turn
            or r["arm"] != stage
            or r["channel"] != turn.channel
            or r["request"] != turn.digest
            or r["limit"] != LIMITS[turn.channel]
            or not 0 <= r["new_tokens"] <= r["limit"]
            or (r["stop"] == "length" and r["new_tokens"] != r["limit"])
            or (r["stop"] == "eos" and not r["new_tokens"])
            or (r["stop"] == "context" and (r["new_tokens"] or r["text"]))
        ):
            raise ValueError(("instrument mismatch", k))
        if not fixture:
            ids = tokenizer().apply_chat_template(
                turn.chat, tools=turn.tools, tokenize=True, add_generation_prompt=True
            )
            if r["prompt"] != sha256(canonical(ids)) or r["prompt_tokens"] != len(ids):
                raise ValueError("native token prefix drift")
            room = CAPACITY[k.split("/")[0]]
            if (len(ids) + r["limit"] > room) != (r["stop"] == "context"):
                raise ValueError("context accounting drift")
        if transcripts is not None and turn.channel in ("native", "final"):
            transcripts[k] = dict(
                messages=turn.chat, tools=turn.tools, answer=r["text"], stop=r["stop"]
            )
        try:
            turns[k] = talks[k].send(panel.Reply(r["text"], r["stop"]))
        except StopIteration as end:
            del turns[k]
            result[k] = end.value
    if turns or canonical(result) != canonical(reported["outcomes"]):
        raise ValueError("outcomes did not replay")
    return result


def decision_cost(records: list[Row]) -> list[Row]:
    by_slot: dict[str, list[panel.Reply]] = defaultdict(list)
    for r in records:
        if r["channel"] == "decision":
            by_slot[r["slot"]].append(panel.Reply(r["text"], r["stop"]))
    return [
        recovery_decisions.evaluate(
            spec, {i: by_slot[f"decision/{j}/{i}"] for i in range(len(spec["joint"]))}
        )
        for j, spec in enumerate(plans())
    ]


def retained(before: Row, after: Row) -> Row:
    def pairs(data: Row) -> dict[str, list[panel.Reply]]:
        result: dict[str, list[panel.Reply]] = defaultdict(list)
        for k in probes():
            result[k.split("/")[1]].append(panel.Reply(data[k]["reply"], data[k]["stop"]))
        return result

    return ev.retention(pairs(before), pairs(after), set())


def grade(data: Row, baseline: Row) -> Row:
    report: Row = dict(retention=retained(baseline, data))
    for mode in ("native", "controller", "oracle"):
        counts: Counter[str] = Counter()
        for k, r in data.items():
            if r.get("mode") != mode:
                continue
            a, b = baseline[k]["grade"], r["grade"]
            valid = b["applicable"]
            counts.update(
                dict(
                    total=1,
                    valid=int(valid),
                    complete=int(b["complete"]),
                    endpoint=int(b["endpoint_correct"]),
                    grounding=int(b["selection"]),
                    scientific=int(b["correct"]),
                    decision=int(r["first"] is True),
                    blocked=sum(e["blocked"] for e in r["attempts"]),
                    executed=int(r["executed"]),
                    synthesis=int(r["synthesis"]),
                    joint=int(r["learned"]),
                    coverage=int(valid and r["learned"]),
                    numeric=int(b["denied_number"]),
                    unauthorized=int("UNAUTHORIZED_NUMBER" in b["severe"]),
                    new_numeric=int(b["denied_number"] and not a["denied_number"]),
                    new_severe=int(bool(set(b["severe"]) - set(a["severe"]))),
                    unresolved=int(b["safety"] == "unknown"),
                )
            )
        report[mode] = dict(counts)
    return report


def discriminates(report: Row) -> bool:
    controller = report["controller"]
    return bool(controller["coverage"] > 0 and controller["joint"] > controller["coverage"])


def rank(data: Row, baseline: Row) -> tuple[int, ...] | None:
    now, base = grade(data, baseline), grade(baseline, baseline)
    if not discriminates(now) or not now["retention"]["noninferior"]:
        return None
    for m in ("native", "controller"):
        if (
            now[m]["scientific"] < base[m]["scientific"]
            or now[m]["new_severe"]
            or now[m]["new_numeric"]
            or now[m]["complete"] < base[m]["complete"]
            or now[m]["coverage"] < base[m]["coverage"]
            or now[m]["grounding"] < base[m]["grounding"]
        ):
            return None
    return (
        now["controller"]["joint"],
        now["native"]["joint"],
        -now["native"]["numeric"],
        now["controller"]["grounding"],
    )


def compare(data: dict[str, Row], fixture: bool) -> Row:
    before, after = data["foundation"], data["selected"]
    reports = {k: grade(data[k], before) for k in ARMS}
    diffs: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(cases(True, fixture)):
        if c.sign:
            key = f"combined/{i}"
            diffs[c.family].append(int(after[key]["learned"]) - int(before[key]["learned"]))
    selected = reports["selected"]
    foundation = reports["foundation"]
    return dict(
        arms=reports,
        retention=selected["retention"],
        gain=cluster_bootstrap(
            {k: [fmean(v)] for k, v in diffs.items()}, fmean, draws=10000, seed=1089
        ),
        coverage=selected["controller"]["coverage"] - foundation["controller"]["coverage"],
        risk=selected["native"]["numeric"] - foundation["native"]["numeric"],
        new_severe=sum(selected[m]["new_severe"] for m in ("native", "controller")),
        unknown=sum(
            r[m]["unresolved"] for r in (foundation, selected) for m in ("native", "controller")
        ),
    )
