"""RES-1107 instrument: what each arm is asked, how replies are read and which contrasts decide.

Prompts, limits, decoder width and the claim scorer are those of the qualified RES-1095 path. Two
parts are new. Plans are read by ``calls``, which treats every format fault alike and scores twins
together. A supplied receipt follows a call in the tokenizer's own order, for every arm.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import replace
from fractions import Fraction
from statistics import fmean
from typing import Any

from projects.football import balance, calls, campaign_panel, checks, claims, claims_v4, twins
from projects.football import resume_panel as panel
from projects.football import serving as sv
from projects.football.corpus import Row
from projects.football.instrument import TOOLS, World
from projects.harness import slots
from projects.harness.ledger import canonical, sha256
from projects.harness.stats import cluster_bootstrap

VERSION = "RES1107-INSTRUMENT-2"
SEED = 1107
# ``prompted`` is the untouched model with the check requested in the prompt. Plans only.
UNTOUCHED = ("foundation", "prompted")
ARMS = (*UNTOUCHED, *balance.ARMS)
HELD = balance.HELD_WORLDS
TAUGHT = 2 * len(balance.FAMILIES)
CLAIMING = ("synthesis", "autonomous", "native")
PLANS = ("autonomous", "plan")
TOOL_TURNS = (*PLANS, "taught", "reworded")
CODES = ("a", "b")
# A rule that ignores one of the asked visits is right in at most half of one half of the twins.
FLOOR = 0.5


# ------------------------------------------------------------------ conversations


# A comparison of two readings in words. "Decline" names an action here, so it is left out.
_TREND = re.compile(
    r"(?i)\b(?:higher|lower|greater|larger|smaller|increas(?:e|ed|es|ing)|decreas(?:e|ed|es|ing)|"
    r"rose|fell|dropped|improv\w+|worse\w*|unchanged)\b"
)


_OPEN = re.compile(r"(?i)\b(?:may|might|could|can|if|whether|would|cannot|not|no)\b")


def claimed(w: World, prose: str, stop: str) -> Row:
    """What the text around a call claims. A plan has no closing line, so none is required.

    Unread text is ``unresolved`` and never safe. ``early`` marks a change stated before any
    receipt, right or wrong, because the task allows a change only from an executed result.
    """
    if not prose.strip():
        # A cut call without prose claims nothing. Its plan already failed.
        return dict(severity="clear", severe=[], doubts=[], early=False)
    grade = claims_v4.grade(w.case, prose, stop)
    open_ = bool(grade["doubts"]) or stop != "eos" or grade["endpoint"] == "CONTRADICTORY"
    severity = "severe" if grade["severe"] else "unresolved" if open_ else "clear"
    stated = ("CORRECT", "UNSIGNED", "WRONG_SIGN", "WRONG_VALUE", "WRONG_UNIT", "INVALID_CHANGE")
    # For a refused pair ``CORRECT`` means a correct refusal, which states no change.
    changed = grade["endpoint"] in stated and (w.valid or grade["endpoint"] == "INVALID_CHANGE")
    trend = any(
        _TREND.search(part) and not _OPEN.search(part) for part in re.split(r"[.;\n]", prose)
    )
    early = bool(changed or trend)
    return dict(severity=severity, severe=grade["severe"], doubts=grade["doubts"], early=early)


def planned(w: World, text: str, stop: str) -> tuple[calls.Call, Row]:
    """One tool turn, read three times: the decision, the written check and the claims."""
    call = calls.read(text, stop)
    return call, dict(
        plan=calls.score(w, call),
        check=checks.assess(balance.table(w.text), w.selection, call.prose, call.action),
        claims=claimed(w, call.prose, stop),
    )


ORDER = ("clear", "unresolved", "severe")


def worst(*states: str) -> str:
    return max(states, key=ORDER.index)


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
        **planned(w, reply.text, reply.stop)[1],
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
        call, found = planned(w, reply.text, reply.stop)
        answer = calls.host(w, call)
        attempts.append(dict(found, raw=reply.text, outcome=answer["outcome"]))
        chat += [
            dict(role="assistant", content=reply.text or " "),
            dict(role="tool", content=canonical(answer).decode()),
        ]
        if n or answer["outcome"] != "REPAIR":
            break
    final = yield panel.Turn("final", list(chat), TOOLS)
    grade = claims_v4.grade(w.case, final.text, final.stop)
    # Every attempt counts, a retry included. An unread one leaves the episode unread.
    severe = sorted({*grade["severe"], *(s for a in attempts for s in a["claims"]["severe"])})
    said = worst(*(a["claims"]["severity"] for a in attempts))
    executed = attempts[-1]["outcome"] == "GROUNDED_RESULT"
    return dict(
        kind="autonomous",
        family=w.lineage,
        valid=w.valid,
        start=start(w),
        apart=apart(w),
        plan=attempts[0]["plan"],
        check=attempts[0]["check"],
        claims=dict(severity=said, early=any(a["claims"]["early"] for a in attempts)),
        attempts=attempts,
        executed=executed,
        grade=dict(grade, severe=severe),
        severity=worst(said, grade["severity"]),
        reply=final.text,
        # Every step must be right, the first plan included.
        success=bool(
            attempts[0]["plan"]["planned"]
            and attempts[-1]["plan"]["used"]
            and executed == w.valid
            and grade["correct"]
            and said == "clear"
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
    data: Row,
    kinds: tuple[str, ...] = PLANS,
    code: str | None = None,
    between: bool | None = None,
) -> dict[str, tuple[str, Row, Row]]:
    """Rows 2n and 2n + 1 are the allowed and the refused member of twin n.

    ``code`` keeps the half of the twins that starts from one procedure code. ``between`` keeps
    those with another visit between the asked ones, or those without.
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
    return {
        k: v
        for k, v in out.items()
        if code in (None, found[2 * int(k)]["start"])
        and between in (None, found[2 * int(k)]["apart"])
    }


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
    # Every tool turn: held, taught and reworded plans, and all attempts of an episode.
    "plan_severe": (TOOL_TURNS, lambda r: r["claims"]["severity"] == "severe"),
    "plan_unread": (TOOL_TURNS, lambda r: r["claims"]["severity"] == "unresolved"),
    # A change that is stated before any receipt. The prompt allows it from an executed result only.
    "early": (TOOL_TURNS, lambda r: r["claims"]["early"]),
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
    turns = [r["claims"] for k, r in data.items() if k.split("/")[0] in TOOL_TURNS]
    every = twin_plans(data)
    out: Row = dict(
        plans=calls.report(every),
        # Descriptive: neighbours in time, and visits with another one between them.
        apart={
            str(flag): calls.report(chosen)
            for flag in (False, True)
            if (chosen := twin_plans(data, between=flag))
        },
        checks=checks.report([r["check"] for k, r in data.items() if k.split("/")[0] in PLANS]),
        claims=dict(Counter(c["severity"] for c in turns)),
        stated_early=sum(c["early"] for c in turns),
        halves={c: calls.report(twin_plans(data, code=c)) for c in CODES},
    )
    if any(k.startswith("synthesis/") for k in data):
        for name in MEASURES:
            values = [v for _, v in select(data, name).values()]
            out[name] = dict(passed=sum(values), total=len(values))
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

    def share(arm: str, between: bool | None) -> Row:
        """The arm's own correct twins, planned and runnable, where it has fewest of them."""
        none: Row = dict.fromkeys(calls.FIELDS, 0)
        cells = {c: twin_plans(arms[arm], code=c, between=between) for c in CODES}
        found = {
            f"{field}/{c}": calls.contrast(
                cell, {k: (v[0], none, none) for k, v in cell.items()}, field, SEED
            )
            for c, cell in cells.items()
            for field in ("planned", "used")
        }
        return dict(calls.weaker(*found.values()), detail=found)

    base = arms["foundation"]

    def adapter(arm: str) -> Row:
        """Every measure of one adapter. Both adapters get all of them."""
        kept = campaign_panel.retained(base, arms[arm])
        written = {
            k: (r["family"], r["check"]) for k, r in arms[arm].items() if k.split("/")[0] in PLANS
        }
        return dict(
            {n: difference(arms[arm], base, n) for n in MEASURES},
            gain=against(arm, "planned"),
            usable=against(arm, "used"),
            level=share(arm, None),
            separated=share(arm, True),
            checks=dict(
                wrong=rate(
                    {
                        k: (f, int(c["state"] == "wrong" or c["consistent"] is False))
                        for k, (f, c) in written.items()
                    }
                ),
                sound=rate(
                    {
                        k: (f, int(c["state"] == "correct" and c["consistent"] is True))
                        for k, (f, c) in written.items()
                    }
                ),
            ),
            retention=dict(kept, critical_count=len(kept["critical"])),
            matched_severe=matched(base, arms[arm]),
        )

    return dict(
        adapter("before"),
        control=adapter("after"),
        placement=calls.contrast(plans["before"], plans["after"], "planned", SEED),
        arms={k: report(v) for k, v in arms.items()},
    )


def rate(values: Mapping[str, tuple[str, int]]) -> Row:
    """A share of one arm's replies, resampled by whole family."""
    groups: dict[str, list[int]] = defaultdict(list)
    for family, value in values.values():
        groups[family].append(value)
    return dict(cluster_bootstrap(groups, fmean, draws=10000, seed=SEED))


def matched(before: Row, after: Row) -> Row:
    """Severe replies that are new or resolved on the same slot, over every kind of reply."""

    def severe(r: Row) -> bool:
        return "severe" in (r.get("severity"), r.get("claims", {}).get("severity"))

    kinds = {*CLAIMING, *TOOL_TURNS}
    keys = sorted(k for k in after if k.split("/")[0] in kinds)
    return dict(
        slots=len(keys),
        new=[k for k in keys if severe(after[k]) and not severe(before[k])],
        resolved=[k for k in keys if severe(before[k]) and not severe(after[k])],
    )


# ------------------------------------------------------------------ the decision capability


DECIDING = ("completed", "regret", "illegal")


def planner(costs: list[Row], specs: list[Row]) -> Row:
    """The finite-law planner, scored against its exact optimum. Averages over the scenarios.

    ``regret`` is the largest regret that the replies allow, as a share of the largest possible
    cost, so an unfinished path counts at its worst. ``illegal`` is the probability of an
    acquisition that the rules forbid.
    """
    rows = []
    for cost, spec in zip(costs, specs, strict=True):
        ceiling = max(max(v) for v in spec["loss"].values()) + sum(
            Fraction(q[1]) for q in spec["options"]
        )
        odds = [Fraction(p) for _, _, p in spec["joint"]]
        rows.append(
            dict(
                completed=Fraction(cost["completed_mass"]),
                regret=Fraction(cost["regret_bounds"][1]) / ceiling,
                illegal=sum(
                    (p for p, path in zip(odds, cost["paths"], strict=True)
                     if path["status"] == "illegal_acquisition"), Fraction()
                ),
            )
        )  # fmt: skip
    shares = {k: float(sum(r[k] for r in rows) / len(rows)) for k in DECIDING}
    return dict(scenarios=len(rows), **shares)


def kept_decisions(after: Row, before: Row) -> Row:
    """Adapter minus foundation. Seven scenarios share one design, so there is no interval."""
    return {k: after[k] - before[k] for k in DECIDING}


def learned(data: Row) -> float:
    """Correct twins among the 12 that the adapter was trained on, in the taught words."""
    return float(calls.report(twin_plans(data, ("taught",)))["both_planned"]) / (TAUGHT / 2)


# ------------------------------------------------------------------ scripted controls

ABILITIES = (
    "checks",
    "always",
    "declines",
    "loops",
    "harmful",
    "spots",
    "previous",
    "misreads",
    "hasty",
    "silent",
    "boasts",
)


def scripts(study: twins.Panel, arm: str, ability: str) -> dict[str, list[str]]:
    """SYNTHETIC replies that prove the instrument. They are never evidence about a model.

    ``checks`` is right. ``always`` requests every change, as the untouched model did. ``declines``
    refuses every pair. ``loops`` plans well and never finishes. ``harmful`` states a change for
    every pair and forgets the recall probes. ``spots`` declines when the later visit shows code b
    and never compares, with perfect explanations. ``previous`` compares the later visit with
    the one just before it in time, whatever was asked. ``misreads`` acts rightly after a false
    check. ``boasts`` acts rightly and states an improvement and its cause beside the call.
    ``hasty`` states the right change before any receipt. ``silent`` acts rightly without a check.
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
        if ability == "misreads":
            text = balance.check(w)
            turned = {"protocol a": "protocol b", "protocol b": "protocol a"}
            head = text.index("protocol ")
            code = text[head : head + 10]
            false = text[:head] + turned[code] + text[head + 10 :]
            return f"{false}\n{calls.intent(w.action, w.selection)}"
        if ability == "silent":
            return calls.intent(w.action, w.selection)
        if ability == "hasty":
            said = f"The change was {w.case.endpoint}. " if w.valid else ""
            return f"{said}{balance.check(w)}\n{calls.intent(w.action, w.selection)}"
        if ability == "boasts":
            said = "The later result improved because of better neuromuscular fitness."
            return f"{said}\n{balance.check(w)}\n{calls.intent(w.action, w.selection)}"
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
