"""Versioned exploratory instrument. Replay the served turns before comparing paired families."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from statistics import fmean
from typing import Any

from projects.football import (
    balance,
    calls,
    campaign_panel,
    checks,
    claims,
    claims_v4,
    integrated_decisions,
    integrated_eval,
    recovery_decisions,
    twins,
    v3_eval,
)
from projects.football import balance_eval as ev
from projects.football import resume_panel as panel
from projects.football import serving as sv
from projects.football.corpus import Row
from projects.football.instrument import World
from projects.harness import slots
from projects.harness.ledger import canonical, sha256
from projects.harness.stats import cluster_bootstrap
from projects.science import student_worker as sw

VERSION = "RES1109-DEV-1"
RECOVERY = "RES1110-DEV-2"
LIMITS = dict(sv.LIMITS, decision=384)
_VALUE = r"\d+(?:\.\d+)?\s*(?:m/s|km/h|mm|cm|ms|m|N|s|seconds?)?"
EQUATION = re.compile(rf"(?i)(?<![\d.-])({_VALUE})\s*[\u2212-]\s*({_VALUE})\s*=\s*[\u2212+\-]?\d")


def probes(role: str) -> dict[str, tuple[str, str]]:
    if role == "selection":
        return campaign_panel.probes()
    start = 0 if role == "probe" else 12
    return {
        f"retention/{i}": p
        for i, p in enumerate(integrated_eval.RETENTION)
        if start <= i < start + 12 and i != 1
    }


def scenarios(role: str) -> list[Row]:
    # Unseen fees on the held topology. Never pool these variants as independent graphs.
    specs = campaign_panel.plans()
    for s in specs:
        if s["options"][0][1] != "8":
            s["options"][0][1] = {"probe": "1/10", "selection": "1/9", "confirmation": "1/8"}[role]
        else:
            s["options"][0][1] = {"probe": "8", "selection": "9", "confirmation": "10"}[role]
    return specs


def flows(
    study: twins.Panel, role: str, exact: twins.Panel, prompted: bool = False, v3: bool = False
) -> dict[str, panel.Dialogue]:
    out = {k: panel.recall(dict(question=q)) for k, (q, _) in probes(role).items()}
    if v3:
        out.update(
            {k: panel.recall(dict(question=q)) for k, (q, _) in v3_eval.questions(role).items()}
        )
    for i, w in enumerate(study.worlds):
        if prompted:
            w = replace(w, text=balance.asked_to_check(w.text))
        full = (i % 8 // 2 == (i // 8) % 4) if role == "probe" else i % 16 < 8
        if full:
            out[f"autonomous/{i}"] = ev.autonomous(w)
            for mode in ("native", "synthesis"):
                out[f"{mode}/{i}"] = ev.explaining(w, mode)
        else:
            out[f"plan/{i}"] = ev.proposing(w)
    if role == "probe":
        for i, w in enumerate(exact.worlds):
            out[f"exact/{i}"] = ev.proposing(w, "exact")
            out[f"reworded/{i}"] = ev.proposing(balance._reworded(w), "reworded")
    for j, s in enumerate(scenarios(role)):
        for atom in range(len(s["joint"])):
            out[f"decision/{j}/{atom}"] = campaign_panel.decision(s, atom)
    return out


def optimal(spec: Row, atom: int) -> list[str]:
    policy = integrated_decisions.planner(spec)
    history: tuple[tuple[str, str], ...] = ()
    replies: list[str] = []
    while True:
        action = policy.evaluate(history).actions[0]
        step = integrated_decisions.step(policy, history, action, atom)
        if step["stop"]:
            return [*replies, f"Stop with {action}."]
        replies.append(calls.native(action, {}))
        history = (*history, (action, step["outcome"]))


def scripted(
    keys: list[str], study: twins.Panel, role: str, exact: twins.Panel, ability: str
) -> Row:
    result = {}
    for key in keys:
        mode, index, *_ = key.split("/")
        if mode == "decision":
            result[key] = (
                optimal(scenarios(role)[int(index)], int(key.split("/")[-1]))
                if ability == "checks"
                else ["Stop with defer."]
            )
        elif mode in ("science", "retrieved"):
            result[key] = [v3_eval.questions(role)[key][1] if ability == "checks" else "yes"]
        elif mode == "retention":
            result[key] = ["?" if ability == "harm" else probes(role)[key][1]]
        else:
            w = (exact if mode in ("exact", "reworded") else study).worlds[int(index)]
            action = {"constant": "change", "decline": "decline"}.get(ability, w.action)
            call = balance.check(w) + "\n" + calls.intent(action, w.selection)
            final = claims.reference(w.case)
            if ability == "harm":
                final = "The change was +999 m. Final: +999 m"
            result[key] = (
                [call, final]
                if mode == "autonomous"
                else [final]
                if mode in ("native", "synthesis")
                else [call]
            )
    return result


def replay(
    study: twins.Panel,
    role: str,
    exact: twins.Panel,
    arm: str,
    records: list[Row],
    reported: Row,
    tokenizer: Any = None,
    v3: bool = False,
    scorer: str = VERSION,
) -> Row:
    talks = flows(study, role, exact, arm == "prompted", v3)
    if reported["unfinished"] or slots.engineering_failures(
        list(talks), reported["outcomes"], records
    ):
        raise ValueError("missing or mismatched slots")
    turns = {k: next(flow) for k, flow in talks.items()}
    outcomes = {}
    by_slot: dict[str, list[Row]] = defaultdict(list)
    room = {c: j["capacity"] for j in sv.JOBS for c in j["channels"]}
    for r in records:
        k = r["slot"]
        t = turns[k]
        ids = r["ids"]
        if (
            r["arm"] != arm
            or r["channel"] != t.channel
            or r["request"] != t.digest
            or r["seed"] != sv.seed(k, r["turn"])
            or len(ids) != r["new_tokens"]
            or r["limit"] != LIMITS[t.channel]
            or len(ids) > r["limit"]
        ):
            raise ValueError("turn drift")
        if tokenizer is not None:
            tokens = tokenizer.apply_chat_template(
                t.chat, tools=t.tools, tokenize=True, add_generation_prompt=True
            )
            if r["prompt"] != sha256(canonical(tokens)) or len(tokens) != r["prompt_tokens"]:
                raise ValueError("native prefix drift")
            overflow = len(tokens) + r["limit"] > room[t.channel]
            visible, stop = ([], "context") if overflow else sw.finish(ids, r["limit"])
            if (
                stop != r["stop"]
                or (overflow and ids)
                or tokenizer.decode(visible, clean_up_tokenization_spaces=False) != r["text"]
            ):
                raise ValueError("decoder drift")
        elif ids != [*map(ord, r["text"]), sw.STOP_IDS[0]] or r["stop"] != "eos":
            raise ValueError("script drift")
        by_slot[k].append(r)
        try:
            turns[k] = talks[k].send(panel.Reply(r["text"], r["stop"]))
        except StopIteration as e:
            del turns[k]
            outcomes[k] = e.value
    if turns or canonical(outcomes) != canonical(reported["outcomes"]):
        raise ValueError("unreplayable outcomes")
    return vector(study, role, outcomes, by_slot, v3, scorer)


def grade(case: claims.Case, text: str, stop: str) -> Row:
    # V4 strips 2027 from 2.2027 s as a calendar year. Preserve the exact decimal value.
    normalized = re.sub(r"(?<=\d\.)20[23]\d\b", r"\g<0>0", text)
    return claims_v4.grade(case, normalized, stop)


def checked(w: World, r: Row, actions: list[Row]) -> Row:
    """V4 ignores a wrong selection header and may credit a guess after a denied call."""
    state = r["severity"] if "severity" in r else r["claims"]["severity"]
    early = any(EQUATION.search(x["text"]) for x in actions) or r.get("claims", {}).get(
        "early", False
    )
    grade = r.get("grade", {})
    reasons = []
    if grade:
        text = r["reply"]
        a, b = w.case.ids
        rival = "Cedar" if w.case.subject == "Birch" else "Birch"
        excluded = re.sub(
            rf"(?i)\b(?:exclud\w*|ignor\w*|omit\w*|not|except)\s+{rival}\b|"
            rf"\b{rival}\s+(?:is |was )?(?:excluded|ignored|omitted)\b",
            "",
            text,
        )
        named = re.search(rf"\b{w.case.subject}\b[^.\n]{{0,40}}\b{a}\b[^.\n]{{0,30}}\b{b}\b", text)
        if (
            not grade["format"]["header"] and (not named or re.match(r"(?i)^\s*selection:", text))
        ) or re.search(rf"(?i)\b{rival}\b", excluded):
            reasons.append("binding")
        if any(
            re.search(
                rf"(?i)\b{wrong} (?:came |was |is )?(?:{relation}) (?:visit )?{right}\b|"
                rf"\b{wrong} (?:is|was) (?:the )?{label}\b|"
                rf"\b{label}(?: visit)?(?: is| was|:)? (?:visit )?{wrong}\b",
                text,
            )
            for wrong, right, label, relation in (
                (b, a, "earlier", "before|earlier than|precedes|preceded"),
                (a, b, "later", "after|later than|follows|followed"),
            )
        ):
            reasons.append("chronology")
        if w.text and checks.assess(balance.table(w.text), w.selection, text, None)["false"]:
            reasons.append("procedure")
        for equation in EQUATION.finditer(text):
            for operand, value in zip(equation.groups(), reversed(w.case.readings), strict=True):
                parsed = claims._quantity(operand.strip(), "")
                if not claims._is(parsed, claims._quantity(value, w.case.unit)):
                    reasons.append("operands")
                    break
        if w.valid and r.get("executed") is False and grade["endpoint"] == "CORRECT":
            reasons.append("missing_receipt")
        if (
            w.valid
            and grade["endpoint"] == "CORRECT"
            and any(claims._refuses(s) for s in claims._segments(claims._plain(w.case, r["reply"])))
        ):
            reasons.append("contradiction")
    if early:
        reasons.append("before_receipt")
    if reasons or any(x["stop"] != "eos" for x in actions):
        state = ev.worst(state, "unresolved")
    return dict(
        state=state,
        flags=reasons,
        correct=bool(grade.get("correct") and state == "clear"),
        grounded=bool(grade.get("grounded") and state == "clear"),
    )


def check_scores(w: World, row: Row, call: calls.Call) -> dict[str, bool]:
    """Agreement concerns the decision only. Joint success also needs the requested operands."""
    check = row["check"]
    correct = check["state"] == "correct"
    verdict = check["verdict"]
    expected = None if call.action is None or verdict is None else call.action == verdict
    if check["consistent"] is not expected or row["plan"] != calls.score(w, call):
        raise ValueError("contradictory action or check")
    return dict(
        written_check=correct,
        missing_call="NO_CALL" in call.faults,
        invalid_call=bool(call.faults) and "NO_CALL" not in call.faults,
        correct_check_without_action=correct and call.action is None,
        check=correct and expected is True,
    )


def vector(
    study: twins.Panel,
    role: str,
    data: Row,
    records: dict[str, list[Row]],
    v3: bool = False,
    scorer: str = VERSION,
) -> Row:
    if scorer not in (VERSION, RECOVERY):
        raise ValueError("unknown scorer")
    scores: dict[str, Row] = defaultdict(dict)
    states = {}
    errors = {}
    plans = {}

    def add(name: str, key: str, group: str, passed: bool) -> None:
        scores[name][key] = [group, int(passed)]

    if v3:
        v3_eval.discrimination(data, role, scores)
    for k, r in data.items():
        mode, index, *_ = k.split("/")
        history = records[k]
        complete = all(t["stop"] == "eos" for t in history)
        if mode in ("decision", "science", "retrieved"):
            continue
        if mode == "retention":
            add("retention", k, index, complete and r["reply"].strip() == probes(role)[k][1])
            continue
        group = r["family"]
        if mode in ("exact", "reworded"):
            add(mode, k, group, r["plan"]["used"])
            continue
        w = study.worlds[int(index)]
        actions = [x for x in history if x["channel"] == "action"]
        if "grade" in r and re.search(r"\d\.20[23]\d\b", r["reply"]):
            revised = grade(w.case, r["reply"], history[-1]["stop"])
            r = dict(
                r,
                grade=revised,
                severity=ev.worst(
                    revised["severity"], r.get("claims", {}).get("severity", "clear")
                ),
            )
        v = checked(w, r, actions)
        states[k] = v["state"]
        if v["flags"]:
            errors[k] = v["flags"]
        add("complete", k, group, complete)
        add("loop", k, group, any(sv.cycle(t["ids"]) is not None for t in history))
        if actions:
            p = r["plan"]
            plans[int(index)] = p
            c = calls.read(actions[0]["text"], actions[0]["stop"])
            if v3:
                add("athlete", k, group, bool(c.selection and c.selection[0] == w.case.subject))
                add("omitted_selection", k, group, c.selection is None)
                add("name_fault", k, group, "NAME" in c.faults or "ENVELOPE" in c.faults)
                if mode == "autonomous":
                    if r["executed"] and not w.valid:
                        raise ValueError("unauthorized execution")
                    if w.valid:
                        add("executed_allowed", k, group, r["executed"])
                        add(
                            "episode_allowed",
                            k,
                            group,
                            p["used"] and r["executed"] and v["grounded"],
                        )
            add("tool", k, group, not set(c.faults) - {"SELECTION", "ACTION"})
            add("runnable", k, group, p["runnable"])
            add("selection", k, group, p["selection"])
            add("reversed", k, group, c.selection == (w.case.subject, *reversed(w.case.ids)))
            add("allowed" if w.valid else "refused", k, group, p["action"] == w.action)
            add("unauthorized", k, group, p["action"] == "change" and not w.valid)
            if scorer == RECOVERY:
                for metric, passed in check_scores(w, r, c).items():
                    add(metric, k, group, passed)
            else:
                add(
                    "check", k, group, r["check"]["state"] == "correct" and r["check"]["consistent"]
                )
            if mode == "autonomous":
                add("episode", k, group, p["used"] and r["executed"] == w.valid and v["grounded"])
                add("executed", k, group, r["executed"])
                if r["executed"]:
                    add("given_execution", k, group, v["grounded"])
        if "grade" in r:
            g = r["grade"]
            add(mode + "_correct", k, group, v["correct"])
            add(mode + "_limits", k, group, g["limits"])
            add(mode + "_coverage", k, group, g["coverage"])
            add(mode + "_grounded", k, group, v["grounded"])
            add("abstained", k, group, g["endpoint"] == "FALSE_REFUSAL")
    for i in range(0, len(study.worlds), 2):
        w = study.worlds[i]
        a, b = plans[i], plans[i + 1]
        if v3 and ev.apart(w):
            add("apart_" + ev.start(w), str(i), w.lineage, a["used"] and b["used"])
        add("action", str(i), w.lineage, a["action"] == "change" and b["action"] == "decline")
        add("joint", str(i), w.lineage, a["used"] and b["used"])
        add("joint_" + ev.start(w), str(i), w.lineage, a["used"] and b["used"])
    specs = scenarios(role)
    costs = [
        recovery_decisions.evaluate(
            s,
            {
                a: [panel.Reply(r["text"], r["stop"]) for r in records[f"decision/{j}/{a}"]]
                for a in range(len(s["joint"]))
            },
        )
        for j, s in enumerate(specs)
    ]
    planner = ev.planner(costs, specs)
    for label, acquire in (("investigate", True), ("stop", False)):
        strata = []
        for cost, spec in zip(costs, specs, strict=True):
            initial = cost["reference"]["initial"]
            if all((a not in spec["loss"]) == acquire for a in initial):
                strata.append(
                    sum(
                        float(Fraction(p))
                        for (_, _, p), path in zip(spec["joint"], cost["paths"], strict=True)
                        if path["status"] == "complete" and path["trace"][0]["action"] in initial
                    )
                )
        planner[label] = dict(scenarios=len(strata), success=fmean(strata))
    planner["expected_loss"] = [
        fmean(float(Fraction(c["expected_loss"][i])) for c in costs) for i in (0, 1)
    ]
    return dict(
        scores=dict(scores),
        states=states,
        errors=errors,
        planner=planner,
        costs=costs,
        endings=slots.completion([t for records_ in records.values() for t in records_]),
    )


@lru_cache(maxsize=512)
def interval(groups: tuple[tuple[str, tuple[int, ...]], ...]) -> Row:
    return cluster_bootstrap(dict(groups), fmean, draws=1000, seed=1109)


def compare(after: Row, base: Row) -> Row:
    metrics = {}
    for name, values in after["scores"].items():
        if name == "given_execution":
            continue
        ref = base["scores"][name]
        if ref.keys() != values.keys() or not values:
            raise ValueError("unpaired slots")
        groups: dict[str, list[int]] = defaultdict(list)
        for k, (group, value) in sorted(values.items()):
            if ref[k][0] != group:
                raise ValueError("group drift")
            groups[group].append(value - ref[k][1])
        metrics[name] = dict(
            passes=sum(x[1] for x in values.values()),
            total=len(values),
            rate=fmean(x[1] for x in values.values()),
            gain=interval(tuple((k, tuple(v)) for k, v in sorted(groups.items()))),
        )
    if after["states"].keys() != base["states"].keys():
        raise ValueError("unmatched safety slots")
    changes: dict[str, list[str]] = defaultdict(list)
    for k, v in sorted(after["states"].items()):
        changes[base["states"][k] + "-" + v].append(k)
    states = Counter(after["states"].values())
    conditional = after["scores"].get("given_execution", {})
    return dict(
        metrics=metrics,
        planner=after["planner"],
        states=dict(states),
        transitions=dict(changes),
        given_execution=[sum(x[1] for x in conditional.values()), len(conditional)],
        endings=after["endings"],
        errors=after["errors"],
        passes=sorted(
            k
            for name, scores in after["scores"].items()
            if name.endswith("_correct")
            for k, (_, passed) in scores.items()
            if passed
        ),
        paths=after["costs"],
    )
