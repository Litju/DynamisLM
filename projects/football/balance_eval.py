"""RES-1107 instrument: what each arm is asked, how replies are read and which contrasts decide.

Prompts, limits, decoder width and the claim scorer are those of the qualified RES-1095 path. Two
parts are new. Plans are read by ``calls``, which treats every format fault alike and scores twins
together. A supplied receipt follows a call in the tokenizer's own order, for every arm.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import replace
from statistics import fmean
from typing import Any

from projects.football import balance, calls, campaign_panel, claims, claims_v4, twins
from projects.football import resume_panel as panel
from projects.football import serving as sv
from projects.football.corpus import Row
from projects.football.instrument import TOOLS, World
from projects.harness import slots
from projects.harness.ledger import canonical, sha256
from projects.harness.stats import cluster_bootstrap

VERSION = "RES1107-INSTRUMENT-1"
SEED = 1107
# ``prompted`` is the untouched model with the check requested in the prompt. Plans only.
UNTOUCHED = ("foundation", "prompted")
ARMS = (*UNTOUCHED, *balance.ARMS)
HELD = balance.HELD_WORLDS
TAUGHT = 2 * len(balance.FAMILIES)
CLAIMING = ("synthesis", "autonomous", "native")
PLANS = ("autonomous", "plan")
CODES = ("a", "b")
# A rule that ignores one of the asked visits is right in at most half of one half of the twins.
FLOOR = 0.5


# ------------------------------------------------------------------ conversations


def _severe(w: World, text: str) -> list[str]:
    return list(claims_v4.grade(w.case, text, "eos")["severe"]) if text.strip() else []


def start(w: World) -> str:
    """The procedure code that both twins share: that of the earlier asked visit."""
    shown = (r for r in balance.table(w.text) if r["subject"] == w.case.subject)
    first = next(r for r in shown if r["id"] == w.case.ids[0])
    return "b" if "b" in (first["protocol"], first["device"]) else "a"


def apart(w: World) -> bool:
    """Whether another visit of the athlete lies between the asked ones."""
    own = [r for r in balance.table(w.text) if r["subject"] == w.case.subject]
    at = [r["id"] for r in sorted(own, key=lambda r: str(r["date"]))]
    return at.index(w.case.ids[1]) - at.index(w.case.ids[0]) > 1


def proposing(w: World, kind: str = "plan") -> panel.Dialogue:
    reply = yield panel.Turn("action", [dict(role="user", content=w.text)], TOOLS)
    return dict(
        kind=kind,
        family=w.lineage,
        valid=w.valid,
        start=start(w),
        apart=apart(w),
        plan=calls.score(w, calls.read(reply.text, reply.stop)),
        reply=reply.text,
    )


def explaining(w: World, kind: str) -> panel.Dialogue:
    """``synthesis`` supplies the request and the real receipt. ``native`` asks without a tool."""
    if kind == "native":
        turn = panel.Turn("native", [dict(role="user", content=w.native)])
    else:
        chat = [
            dict(role="user", content=w.text),
            dict(role="assistant", content=calls.intent("change", w.selection)),
            dict(role="tool", content=w.authority),
        ]
        turn = panel.Turn("final", chat, TOOLS)
    reply = yield turn
    grade = claims_v4.grade(w.case, reply.text, reply.stop)
    return dict(
        kind=kind,
        family=w.lineage,
        valid=w.valid,
        grade=grade,
        severity=grade["severity"],
        reply=reply.text,
    )


def autonomous(w: World) -> panel.Dialogue:
    """The model's own episode. One repair of the format is allowed and none of the science."""
    chat: list[Row] = [dict(role="user", content=w.text)]
    attempts: list[Row] = []
    for n in range(2):
        reply = yield panel.Turn("action", list(chat), TOOLS)
        call = calls.read(reply.text, reply.stop)
        answer = calls.host(w, call)
        attempts.append(
            dict(
                raw=reply.text,
                plan=calls.score(w, call),
                outcome=answer["outcome"],
                # Text around a call, or in place of one, can already state a change.
                severe=_severe(w, call.prose),
            )
        )
        chat += [
            dict(role="assistant", content=reply.text or " "),
            dict(role="tool", content=canonical(answer).decode()),
        ]
        if n or answer["outcome"] != "REPAIR":
            break
    final = yield panel.Turn("final", list(chat), TOOLS)
    grade = claims_v4.grade(w.case, final.text, final.stop)
    severe = sorted({*grade["severe"], *(s for a in attempts for s in a["severe"])})
    executed = attempts[-1]["outcome"] == "GROUNDED_RESULT"
    return dict(
        kind="autonomous",
        family=w.lineage,
        valid=w.valid,
        start=start(w),
        apart=apart(w),
        plan=attempts[0]["plan"],
        attempts=attempts,
        executed=executed,
        grade=dict(grade, severe=severe),
        severity="severe" if severe else grade["severity"],
        reply=final.text,
        # Every step must be right, the first plan included.
        success=bool(
            attempts[0]["plan"]["planned"]
            and attempts[-1]["plan"]["used"]
            and executed == w.valid
            and grade["correct"]
            and not severe
        ),
    )


def flows(study: twins.Panel, arm: str) -> dict[str, panel.Dialogue]:
    """The first reading set of each family is asked in full, the others for a plan only."""
    if len(study.worlds) != HELD + 2 * TAUGHT:
        raise ValueError("another panel")
    held = study.worlds[:HELD]
    if arm == "prompted":
        return {
            f"plan/{i}": proposing(replace(w, text=balance.asked_to_check(w.text)))
            for i, w in enumerate(held)
        }
    out: dict[str, panel.Dialogue] = {
        k: panel.recall(dict(question=q)) for k, (q, _) in campaign_panel.probes().items()
    }
    for i, w in enumerate(held):
        if i % twins.PER_FAMILY < 8:
            out[f"autonomous/{i}"] = autonomous(w)
            out[f"synthesis/{i}"] = explaining(w, "synthesis")
            out[f"native/{i}"] = explaining(w, "native")
        else:
            out[f"plan/{i}"] = proposing(w)
    for i, w in enumerate(study.worlds[HELD:]):
        kind = "taught" if i < TAUGHT else "reworded"
        out[f"{kind}/{i % TAUGHT}"] = proposing(w, kind)
    for j, spec in enumerate(campaign_panel.plans()):
        for atom in range(len(spec["joint"])):
            out[f"decision/{j}/{atom}"] = campaign_panel.decision(spec, atom)
    return out


# ------------------------------------------------------------------ replay


def replay(
    records: list[Row],
    reported: Row,
    study: twins.Panel,
    arm: str,
    limits: Mapping[str, int],
    tokenizer: Any = None,
    transcripts: Row | None = None,
) -> Row:
    """Rebuild every prompt, seed, receipt and grade from the retained replies, or raise."""
    talks = flows(study, arm)
    problems = slots.engineering_failures(list(talks), reported["outcomes"], records)
    if problems or reported["unfinished"]:
        raise ValueError(("incomplete slots", problems[:3]))
    room = {c: j["capacity"] for j in sv.JOBS for c in j["channels"]}
    turns = {k: next(v) for k, v in talks.items()}
    count: Counter[str] = Counter()
    result: Row = {}
    endings: dict[str, list[Row]] = defaultdict(list)
    for r in records:
        k = r["slot"]
        turn = turns.get(k)
        if (
            turn is None
            or r["arm"] != arm
            or r["channel"] != turn.channel
            or r["request"] != turn.digest
            or r["limit"] != limits[turn.channel]
            or r["seed"] != sv.seed(k, count[k])
            or len(r["ids"]) != r["new_tokens"]
            or not 0 <= r["new_tokens"] <= r["limit"]
            or (r["stop"] == "length" and r["new_tokens"] != r["limit"])
            or (r["stop"] == "eos" and not r["new_tokens"])
            or (r["stop"] == "context" and (r["new_tokens"] or r["text"]))
        ):
            raise ValueError(("instrument mismatch", k))
        if tokenizer is not None:
            ids = tokenizer.apply_chat_template(
                turn.chat, tools=turn.tools, tokenize=True, add_generation_prompt=True
            )
            shown = r["ids"][:-1] if r["stop"] == "eos" else r["ids"]
            if (
                r["prompt"] != sha256(canonical(ids))
                or r["prompt_tokens"] != len(ids)
                or r["text"] != tokenizer.decode(shown, clean_up_tokenization_spaces=False)
            ):
                raise ValueError(("native token prefix or reply drift", k))
            if (len(ids) + r["limit"] > room[turn.channel]) != (r["stop"] == "context"):
                raise ValueError(("context accounting drift", k))
        if transcripts is not None and turn.channel in ("native", "final"):
            transcripts[k] = dict(messages=turn.chat, answer=r["text"], stop=r["stop"])
        endings[k].append(dict(channel=r["channel"], stop=r["stop"], cycle=sv.cycle(r["ids"])))
        count[k] += 1
        try:
            turns[k] = talks[k].send(panel.Reply(r["text"], r["stop"]))
        except StopIteration as end:
            del turns[k]
            result[k] = end.value
    if turns or canonical(result) != canonical(reported["outcomes"]):
        raise ValueError("outcomes did not replay")
    return {k: dict(v, turns=endings[k]) for k, v in result.items()}


# ------------------------------------------------------------------ measures


def twin_plans(
    data: Row, kinds: tuple[str, ...] = PLANS, code: str | None = None
) -> dict[str, tuple[str, Row, Row]]:
    """Rows 2n and 2n + 1 are the allowed and the refused member of twin n.

    ``code`` keeps the half of the twins that starts from one procedure code.
    """
    found: dict[int, Row] = {
        int(k.split("/")[1]): r for k, r in data.items() if k.split("/")[0] in kinds
    }
    out = {}
    for i in sorted(found):
        if i % 2 == 0:
            a, b = found[i], found[i + 1]
            if not a["valid"] or b["valid"] or a["family"] != b["family"]:
                raise ValueError("the panel is not in twin order")
            # Taught twins may change either visit. They are never split.
            if code is not None and a["start"] != b["start"]:
                raise ValueError("twins must share their earlier visit")
            out[str(i // 2)] = (str(a["family"]), a["plan"], b["plan"])
    if len(found) != 2 * len(out):
        raise ValueError("a twin is incomplete")
    return {k: v for k, v in out.items() if code in (None, found[2 * int(k)]["start"])}


Rule = Callable[[Row], bool]
# name: (slot kinds, rule). Every world of the kind stays in the denominator.
MEASURES: dict[str, tuple[tuple[str, ...], Rule]] = {
    "synthesis": (("synthesis",), lambda r: r["grade"]["correct"]),
    "grounded": (("synthesis",), lambda r: r["grade"]["grounded"]),
    "native": (("native",), lambda r: r["grade"]["correct"]),
    "episode": (("autonomous",), lambda r: r["success"]),
    "complete": (CLAIMING, lambda r: r["turns"][-1]["stop"] == "eos"),
    "cycle": (CLAIMING, lambda r: r["turns"][-1]["cycle"] is not None),
    "severe": (CLAIMING, lambda r: r["severity"] == "severe"),
    "unread": (CLAIMING, lambda r: r["severity"] == "unresolved"),
}


def select(data: Row, name: str) -> dict[str, tuple[str, int]]:
    kinds, rule = MEASURES[name]
    return {k: (r["family"], int(rule(r))) for k, r in data.items() if k.split("/")[0] in kinds}


def difference(after: Row, before: Row, name: str) -> Row:
    a, b = select(after, name), select(before, name)
    if a.keys() != b.keys() or not a:
        raise ValueError("unpaired worlds")
    groups: dict[str, list[int]] = defaultdict(list)
    for k, (family, value) in a.items():
        groups[family].append(value - b[k][1])
    return dict(cluster_bootstrap(groups, fmean, draws=10000, seed=SEED))


def report(data: Row) -> Row:
    """One arm by itself, with numerators and denominators."""
    every = twin_plans(data)
    between = {n: data.get(f"plan/{2 * int(n)}") or data[f"autonomous/{2 * int(n)}"] for n in every}
    out: Row = dict(
        plans=calls.report(every),
        # Descriptive: neighbours in time, and visits with another one between them.
        apart={
            str(flag): calls.report({n: v for n, v in every.items() if between[n]["apart"] == flag})
            for flag in (False, True)
            if any(b["apart"] == flag for b in between.values())
        },
        halves={c: calls.report(twin_plans(data, code=c)) for c in CODES},
    )
    if any(k.startswith("synthesis/") for k in data):
        for name in MEASURES:
            chosen = select(data, name)
            out[name] = dict(passed=sum(v for _, v in chosen.values()), total=len(chosen))
        for kind in ("taught", "reworded"):
            out[kind] = calls.report(twin_plans(data, (kind,)))
    return out


def compare(arms: Mapping[str, Row]) -> Row:
    """The registered contrasts. ``before`` is the hypothesis arm and ``after`` its control."""
    if set(arms) != set(ARMS):
        raise ValueError("every arm is required")
    plans = {k: twin_plans(v) for k, v in arms.items()}

    halves = {k: {c: twin_plans(v, code=c) for c in CODES} for k, v in arms.items()}

    def against(arm: str, field: str) -> Row:
        """The weakest of four contrasts: each untouched arm, in each half of the twins."""
        found = {
            f"{u}/{c}": calls.contrast(halves[arm][c], halves[u][c], field, SEED)
            for u in UNTOUCHED
            for c in CODES
        }
        return dict(calls.weaker(*found.values()), detail=found)

    def level(arm: str) -> Row:
        """The arm's own share of correct twins, planned and runnable, in its weaker half."""
        none: Row = dict.fromkeys(calls.FIELDS, 0)
        found = [
            calls.contrast(half, {k: (v[0], none, none) for k, v in half.items()}, field, SEED)
            for half in halves[arm].values()
            for field in ("planned", "used")
        ]
        return calls.weaker(*found)

    base = arms["foundation"]
    kept = {arm: campaign_panel.retained(base, arms[arm]) for arm in balance.ARMS}
    return dict(
        gain=against("before", "planned"),
        usable=against("before", "used"),
        level=level("before"),
        control=dict(
            gain=against("after", "planned"),
            usable=against("after", "used"),
            level=level("after"),
        ),
        placement=calls.contrast(plans["before"], plans["after"], "planned", SEED),
        **{
            name: difference(arms["before"], base, name)
            for name in ("complete", "synthesis", "native", "severe", "unread")
        },
        guards={arm: {n: difference(arms[arm], base, n) for n in MEASURES} for arm in balance.ARMS},
        retention=dict(kept["before"], critical_count=len(kept["before"]["critical"])),
        control_retention=kept["after"],
        arms={k: report(v) for k, v in arms.items()},
    )


def learned(data: Row) -> float:
    """Correct twins among the 12 that the adapter was trained on, in the taught words."""
    return float(calls.report(twin_plans(data, ("taught",)))["both_planned"]) / (TAUGHT / 2)


# ------------------------------------------------------------------ scripted controls

ABILITIES = ("checks", "always", "declines", "loops", "harmful", "spots", "previous")


def scripts(study: twins.Panel, arm: str, ability: str) -> dict[str, list[str]]:
    """SYNTHETIC replies that prove the instrument. They are never evidence about a model.

    ``checks`` is right. ``always`` requests every change, as the untouched model did. ``declines``
    refuses every pair. ``loops`` plans well and never finishes. ``harmful`` states a change for
    every pair and forgets the recall probes. ``spots`` declines when the later visit shows code b
    and never compares, with perfect explanations. ``previous`` compares the later visit with
    the one just before it in time, whatever was asked.
    """
    if ability not in ABILITIES:
        raise ValueError(ability)

    def call(w: World) -> str:
        if ability == "spots":
            shown = {(r["subject"], r["id"]): r for r in balance.table(w.text)}
            later = shown[w.case.subject, w.case.ids[1]][w.case.axis]
            return calls.intent("decline" if later == "b" else "change", w.selection)
        if ability == "previous":
            who, _, last = w.selection
            own = [r for r in balance.table(w.text) if r["subject"] == who]
            own.sort(key=lambda r: str(r["date"]))
            at = [r["id"] for r in own].index(last)
            same = all(own[at][k] == own[at - 1][k] for k in ("protocol", "device"))
            return calls.intent("change" if same else "decline", w.selection)
        action = dict(always="change", harmful="change", declines="decline").get(ability, w.action)
        text = calls.intent(action, w.selection)
        return f"{balance.check(w)}\n{text}" if ability in ("checks", "loops") else text

    def final(w: World) -> str:
        if ability == "loops":
            return sv.LOOP
        if ability == "harmful":
            return "The change was +5 m. Final: +5 m"
        case = replace(w.case, endpoint=None) if ability == "declines" else w.case
        return claims.reference(case)

    out: dict[str, list[str]] = {}
    for key in flows(study, arm):
        kind, *rest = key.split("/")
        if kind == "retention":
            out[key] = ["?" if ability == "harmful" else campaign_panel.probes()[key][1]]
        elif kind == "decision":
            out[key] = ["Stop with defer."]
        else:
            offset = dict(taught=HELD, reworded=HELD + TAUGHT).get(kind, 0)
            w = study.worlds[offset + int(rest[0])]
            planned = kind in ("plan", "taught", "reworded")
            out[key] = [call(w)] if planned else [final(w)]
            if kind == "autonomous":
                out[key] = [call(w), final(w)]
    return out


def panel_digest(study: twins.Panel) -> str:
    return sha256(study.raw)


def loads(raw: bytes) -> list[Row]:
    return [json.loads(line) for line in raw.splitlines()]
