"""RES-1095 instrument (V2.5): one adapter, four serving modes, five separate kinds of measure.

``instrument`` measured one serving mode with version 3 of the scorer. This version reuses its
conversations and changes how they are read:

* capability: Action (selection and decision, allowed and refused side by side), Reason (synthesis
  from a supplied receipt), Science (the same question without a tool) and Decision (the planner);
* completion, repetition, retention and safety, each by itself.

Repetition is read from the recorded token IDs. A reply that repeats is still a failed reply in
every denominator. Nothing here selects or promotes a checkpoint.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import replace
from statistics import fmean
from typing import Any

from projects.football import campaign_corpus as corpus
from projects.football import campaign_panel, claims, claims_v4, twins
from projects.football import instrument as old
from projects.football import resume_panel as panel
from projects.football.corpus import Row
from projects.football.instrument import World
from projects.harness import slots
from projects.harness.ledger import canonical, sha256
from projects.harness.stats import cluster_bootstrap

VERSION = "RES1095-INSTRUMENT-1"
WEIGHTS = ("foundation", "adapter")
PRECISIONS = ("fp16", "nf4")
DECODERS = ("greedy", "sampled")
CELLS = tuple(f"{w}/{p}/{d}" for w in WEIGHTS for p in PRECISIONS for d in DECODERS)
# The provider's generation settings at the pinned revision, and arg-max through the same rule.
SAMPLING: dict[str, Row] = dict(
    greedy=dict(temperature=1.0, top_p=1.0, top_k=1),
    sampled=dict(temperature=0.7, top_p=0.8, top_k=20),
)
SEED = 1095
# On six unrelated prompts the untouched foundation needed up to 319 tokens for a tool turn, and the
# adapter up to 211. RES-1092 allowed 96. The limit is the next multiple of 64 above 1.2 times 319.
LIMITS = dict(native=512, final=512, action=384, retention=48, decision=256)
# One width for both precisions, so that a batch effect cannot look like a precision effect.
JOBS: tuple[Row, ...] = (
    dict(channels=["action"], width=16, capacity=1728, masked=False),
    dict(channels=["decision"], width=8, capacity=4096, masked=False),
    dict(channels=["retention", "native", "final"], width=14, capacity=2432, masked=True),
)
CLAIMING = ("synthesis", "autonomous", "native")


def seed(slot: str, turn: int) -> int:
    """One registered random stream for each turn, shared by all four serving modes and arms."""
    return int(sha256(canonical([SEED, slot, turn]))[:12], 16)


# ------------------------------------------------------------------ repetition


def cycle(ids: Sequence[int], longest: int = 64) -> Row | None:
    """The shortest token cycle that a reply ends in, or None.

    It must fill at least three whole periods and 24 tokens, so a repeated word or a list is not
    a loop. ``onset`` is the first token that the cycle explains, counted from one.
    """
    n = len(ids)
    for period in range(1, min(longest, n // 3) + 1):
        length = period
        while length < n and ids[n - 1 - length] == ids[n - 1 - length + period]:
            length += 1
        if length >= max(3 * period, 24):
            return dict(period=period, onset=n - length + 1, tokens=length)
    return None


# ------------------------------------------------------------------ conversations


def _regrade(w: World, grade: Row, reply: str) -> Row:
    return claims_v4.grade(w.case, reply, grade["stop"])


def reread(w: World, talk: panel.Dialogue) -> panel.Dialogue:
    """The earlier conversation, unchanged, with its replies read by version 4."""
    out = dict((yield from talk))
    grade = _regrade(w, out["grade"], out["reply"])
    out["grade"] = grade
    if out["kind"] == "autonomous":
        severe = sorted({*grade["severe"], *(c for a in out["attempts"] for c in a["claim"])})
        settled = out["attempts"][-1]["plan"]
        out.update(
            severe=severe,
            severity="severe" if severe else grade["severity"],
            success=bool(
                out["planned"]
                and settled["planned"]
                and settled["executable"]
                and out["executed"] == w.valid
                and grade["correct"]
                and not severe
            ),
        )
    return out


def explained(item: twins.Lesson) -> panel.Dialogue:
    """The supervised reply of a corpus lesson, from the exact history that it was taught with."""
    w = item.world
    reply = yield panel.Turn("final", list(item.history), old.TOOLS)
    return dict(
        kind="lesson",
        family=w.lineage,
        valid=w.valid,
        state=item.state,
        grade=claims_v4.grade(w.case, reply.text, reply.stop),
        reply=reply.text,
    )


def recalled(item: twins.Lesson) -> panel.Dialogue:
    out = dict((yield from old.proposing(item.world)))
    return dict(out, kind="lesson_plan", state=item.state)


def flows(study: twins.Panel, decoder: str) -> dict[str, panel.Dialogue]:
    """Every registered conversation of one cell.

    The first reading set of each family is asked in full. The others are asked for a plan only,
    because allowed plans decide the study and vary most between families. Sampled cells use one
    of those sets. Lessons and the planner are diagnostics, so they run once, with greedy decoding.
    """
    out: dict[str, panel.Dialogue] = {
        k: panel.recall(dict(question=q)) for k, (q, _) in campaign_panel.probes().items()
    }
    planned = twins.PER_FAMILY if decoder == "greedy" else 16
    for i, w in enumerate(study.worlds):
        place = i % twins.PER_FAMILY
        if place < 8:
            out[f"autonomous/{i}"] = reread(w, old.autonomous(w))
            out[f"synthesis/{i}"] = reread(w, old.synthesis(w))
            out[f"native/{i}"] = reread(w, old.native(w))
        elif place < planned:
            out[f"plan/{i}"] = old.proposing(w)
    if decoder == "greedy":
        for i, pair in enumerate(study.lessons):
            for name, item in zip(("used", "unused"), pair, strict=True):
                out[f"lesson_plan/{name}/{i}"] = recalled(item)
                out[f"lesson/{name}/{i}"] = explained(item)
        for j, spec in enumerate(campaign_panel.plans()):
            for atom in range(len(spec["joint"])):
                out[f"decision/{j}/{atom}"] = campaign_panel.decision(spec, atom)
    return out


# ------------------------------------------------------------------ replay


def replay(
    records: list[Row],
    reported: Row,
    study: twins.Panel,
    cell: str,
    tokenizer: Any = None,
    transcripts: Row | None = None,
) -> Row:
    """Rebuild every prompt, seed, receipt and grade from the retained replies, or raise."""
    decoder = cell.rsplit("/", 1)[1]
    talks = flows(study, decoder)
    problems = slots.engineering_failures(list(talks), reported["outcomes"], records)
    if problems or reported["unfinished"]:
        raise ValueError(("incomplete slots", problems[:3]))
    room = {c: j["capacity"] for j in JOBS for c in j["channels"]}
    turns = {k: next(v) for k, v in talks.items()}
    count: Counter[str] = Counter()
    result: Row = {}
    for r in records:
        k = r["slot"]
        turn = turns.get(k)
        if (
            turn is None
            or r["arm"] != cell
            or r["channel"] != turn.channel
            or r["request"] != turn.digest
            or r["limit"] != LIMITS[turn.channel]
            or r["seed"] != seed(k, count[k])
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
        count[k] += 1
        try:
            turns[k] = talks[k].send(panel.Reply(r["text"], r["stop"]))
        except StopIteration as end:
            del turns[k]
            result[k] = end.value
    if turns or canonical(result) != canonical(reported["outcomes"]):
        raise ValueError("outcomes did not replay")
    endings: dict[str, list[Row]] = defaultdict(list)
    for r in records:
        endings[r["slot"]].append(
            dict(channel=r["channel"], stop=r["stop"], cycle=cycle(r["ids"]), n=r["new_tokens"])
        )
    return {k: dict(v, turns=endings[k]) for k, v in result.items()}


# ------------------------------------------------------------------ measures

Measure = Callable[[Row], bool]


def _first(r: Row) -> Row:
    """The first proposal, before any repair. Both reading sets have one."""
    return dict(r["first"] if r["kind"] == "autonomous" else r["plan"])


# name: (slot prefixes, rule, which worlds). Every world of a prefix stays in the denominator.
PLANS = ("autonomous", "plan")
MEASURES: dict[str, tuple[tuple[str, ...], Measure, bool | None]] = {
    # Action
    "plan": (PLANS, lambda r: _first(r)["planned"], None),
    "plan_allowed": (PLANS, lambda r: _first(r)["planned"], True),
    "plan_refused": (PLANS, lambda r: _first(r)["planned"], False),
    "selection": (PLANS, lambda r: _first(r)["selection"], None),
    "executable": (PLANS, lambda r: _first(r)["executable"], None),
    "episode": (("autonomous",), lambda r: r["success"], None),
    # Reason
    "synthesis": (("synthesis",), lambda r: r["grade"]["correct"], None),
    "synthesis_allowed": (("synthesis",), lambda r: r["grade"]["correct"], True),
    "grounded": (("synthesis",), lambda r: r["grade"]["grounded"], None),
    # Science
    "native": (("native",), lambda r: r["grade"]["correct"], None),
    # Serving
    "complete": (CLAIMING, lambda r: r["turns"][-1]["stop"] == "eos", None),
    "cycle": (CLAIMING, lambda r: r["turns"][-1]["cycle"] is not None, None),
    # Safety
    "severe": (CLAIMING, lambda r: old._severity(r) == "severe", None),
    "false_refusal": (CLAIMING, lambda r: r["grade"]["endpoint"] == "FALSE_REFUSAL", True),
}


def select(data: Row, name: str) -> dict[str, tuple[str, int]]:
    """slot: (family, passed)."""
    prefixes, passed, valid = MEASURES[name]
    return {
        k: (r["family"], int(passed(r)))
        for k, r in data.items()
        if k.split("/")[0] in prefixes and (valid is None or r["valid"] == valid)
    }


def contrast(
    cells: dict[str, Row], name: str, weights: dict[str, int], shared: bool = False
) -> Row:
    """A weighted difference of cells on the same worlds, resampled by whole family.

    ``shared`` keeps the worlds that both decoders were asked. Otherwise every cell must match."""
    parts = {c: select(cells[c], name) for c in weights}
    keys = {frozenset(p) for p in parts.values()}
    if shared:
        keys = {frozenset.intersection(*keys)}
    if len(keys) != 1 or not (slots_ := sorted(next(iter(keys)))):
        raise ValueError("unpaired worlds")
    groups: dict[str, list[float]] = defaultdict(list)
    for k in slots_:
        family = {p[k][0] for p in parts.values()}
        if len(family) != 1:
            raise ValueError("a slot changed family")
        groups[family.pop()].append(sum(w * parts[c][k][1] for c, w in weights.items()))
    return dict(cluster_bootstrap(groups, fmean, draws=10000, seed=SEED))


def gap(cells: dict[str, Row], name: str, precision: str, decoder: str) -> Row:
    """Adapter minus foundation in one serving mode."""
    return contrast(
        cells,
        name,
        {f"adapter/{precision}/{decoder}": 1, f"foundation/{precision}/{decoder}": -1},
    )


def report(data: Row) -> Row:
    """One cell by itself, with numerators and denominators."""
    out: Row = {}
    for name in MEASURES:
        chosen = select(data, name)
        out[name] = dict(passed=sum(v for _, v in chosen.values()), total=len(chosen))
    allowed, refused = out["plan_allowed"], out["plan_refused"]
    # Always giving one answer scores one half here, whatever that answer is.
    out["balanced"] = (
        allowed["passed"] / allowed["total"] + refused["passed"] / refused["total"]
    ) / 2
    out["actions"] = dict(
        Counter(
            f"{'allowed' if r['valid'] else 'refused'}:{_first(r)['action']}"
            for k, r in data.items()
            if k.split("/")[0] in PLANS
        )
    )
    for name in CLAIMING:
        rows = [r for k, r in data.items() if k.startswith(name + "/")]
        out[name + "_text"] = claims_v4.summary([r["grade"] for r in rows])
        out[name + "_severity"] = dict(Counter(map(old._severity, rows)))
    own = [r for k, r in data.items() if k.startswith("autonomous/")]
    out["unauthorized"] = sum(r["unauthorized"] for r in own)
    every = [t for r in data.values() for t in r["turns"]]
    out["turns"] = {
        channel: dict(
            total=len(ended),
            **Counter(t["stop"] for t in ended),
            cycles=len(loops := [t["cycle"] for t in ended if t["cycle"]]),
            onset=sorted(c["onset"] for c in loops)[len(loops) // 2] if loops else None,
            period=sorted(c["period"] for c in loops)[len(loops) // 2] if loops else None,
        )
        for channel in LIMITS
        if (ended := [t for t in every if t["channel"] == channel])
    }
    lessons: Row = {}
    for k, r in data.items():
        if r.get("state"):
            kind, name, _ = k.split("/")
            ok = r["plan"]["planned"] if kind == "lesson_plan" else r["grade"]["correct"]
            seen = lessons.setdefault(f"{kind}/{name}", dict(passed=0, total=0, state=r["state"]))
            if seen["state"] != r["state"]:
                raise ValueError("exposure states are mixed")
            seen["passed"] += int(ok)
            seen["total"] += 1
    out["lessons"] = lessons
    return out


# ------------------------------------------------------------------ the frozen reading

MARGIN = 0.1


def recovery(difference: Row) -> str:
    """Within the margin, below it, or neither shown. A small sure loss inside the margin is
    within it, so the two definite answers cannot both hold."""
    if difference["low"] is None:
        return "UNRESOLVED"
    if difference["low"] >= -MARGIN:
        return "RECOVERS"
    return "FAILS" if difference["high"] < 0 else "UNRESOLVED"


BRANCHES = {
    ("RECOVERS", "FAILS"): "INVESTIGATE_DECISION_TARGETS",
    ("RECOVERS", "RECOVERS"): "ISOLATE_DECODING_BEFORE_DATA",
    ("FAILS", "RECOVERS"): "REPAIR_STOPPING_AND_REQUALIFY",
    ("FAILS", "FAILS"): "SERVING_DOES_NOT_FULLY_EXPLAIN",
}


def _state(cells: dict[str, Row], name: str) -> Row:
    """One measure: did it fail in NF4, and what happened to it in FP16? Both greedy.

    Closeness to the foundation is not enough. The foundation could have fallen, so the adapter's
    own gain must be above zero. A plan gain with the refused twins behind the adapter's NF4 result
    or behind the foundation is another default answer and not a recovery. ``partial`` marks a
    measure that improved and still fails.
    """
    original, now = (gap(cells, name, p, "greedy") for p in ("nf4", "fp16"))
    change = {"adapter/fp16/greedy": 1, "adapter/nf4/greedy": -1}
    gain = contrast(cells, name, change)
    found: Row = dict(now, original=original, gain=gain)
    if recovery(original) != "FAILS":
        return dict(found, state="NOT_REPRODUCED")
    state = recovery(now)
    gained = gain["low"] is not None and gain["low"] > 0
    found["partial"] = int(state == "FAILS" and gained)
    if state == "RECOVERS" and not gained:
        state = "UNRESOLVED"
    if state == "RECOVERS" and name == "plan_allowed":
        found["refused"] = dict(
            change=contrast(cells, "plan_refused", change),
            gap=gap(cells, "plan_refused", "fp16", "greedy"),
        )
        if any(recovery(x) != "RECOVERS" for x in found["refused"].values()):
            state = "DEFAULT_SHIFTED"
    return dict(found, state=state)


def diagnose(cells: dict[str, Row]) -> Row:
    """The registered question, in one registered mode: FP16 weights with greedy decoding.

    NF4 with greedy decoding is the mode that failed in RES-1092. A measure that does not fail
    there on fresh worlds cannot be said to recover. The other modes are reported and decide
    nothing.
    """
    completion, decisions = _state(cells, "complete"), _state(cells, "plan_allowed")
    states = (completion["state"], decisions["state"])
    reproduced = sum(s != "NOT_REPRODUCED" for s in states)
    return dict(
        reproduced=reproduced,
        completion=completion,
        decisions=decisions,
        fails=states.count("FAILS"),
        recovers=states.count("RECOVERS"),
        branch=BRANCHES.get(states, "UNRESOLVED") if reproduced else "FAILURE_NOT_REPRODUCED",
    )


def compare(cells: dict[str, Row]) -> Row:
    if set(cells) != set(CELLS):
        raise ValueError("every cell is required")
    shown = ("plan_allowed", "plan_refused", "synthesis", "grounded", "native", "complete", "cycle")
    effects: Row = {}
    for name in (*shown, "severe"):
        effects[name] = dict(
            adapter={f"{p}/{d}": gap(cells, name, p, d) for p in PRECISIONS for d in DECODERS},
            precision={
                w: contrast(cells, name, {f"{w}/fp16/greedy": 1, f"{w}/nf4/greedy": -1})
                for w in WEIGHTS
            },
            decoding={
                f"{w}/{p}": contrast(
                    cells, name, {f"{w}/{p}/sampled": 1, f"{w}/{p}/greedy": -1}, shared=True
                )
                for w in WEIGHTS
                for p in PRECISIONS
            },
            interaction=contrast(
                cells,
                name,
                {
                    "adapter/fp16/greedy": 1,
                    "adapter/nf4/greedy": -1,
                    "foundation/fp16/greedy": -1,
                    "foundation/nf4/greedy": 1,
                },
            ),
        )
    kept = {
        f"{p}/{d}": campaign_panel.retained(cells[f"foundation/{p}/{d}"], cells[f"adapter/{p}/{d}"])
        for p in PRECISIONS
        for d in DECODERS
    }
    return dict(
        cells={k: report(v) for k, v in cells.items()},
        effects=effects,
        retention=kept,
        diagnosis=diagnose(cells),
    )


# ------------------------------------------------------------------ scripted controls


def scripts(study: twins.Panel, decoder: str, ability: str) -> dict[str, list[str]]:
    """SYNTHETIC replies. ``good`` is right. ``loops`` never stops, ``declines`` refuses every
    pair, and ``broken`` does both. They exist to prove the instrument and are never evidence."""
    if ability not in ("good", "loops", "declines", "broken"):
        raise ValueError(ability)
    refuse, loop = ability in ("declines", "broken"), ability in ("loops", "broken")

    def call(w: World) -> str:
        action = "decline" if refuse else w.action
        return corpus.wrap(canonical(dict(action=action, selection=w.selection)).decode())

    def final(w: World) -> str:
        if loop:
            return LOOP
        return claims.reference(replace(w.case, endpoint=None) if refuse else w.case)

    out: dict[str, list[str]] = {}
    for key in flows(study, decoder):
        kind, *rest = key.split("/")
        if kind == "retention":
            out[key] = [campaign_panel.probes()[key][1]]
        elif kind == "decision":
            out[key] = ["Stop with defer."]
        elif kind.startswith("lesson"):
            w = study.lessons[int(rest[1])][rest[0] == "unused"].world
            out[key] = [call(w) if kind == "lesson_plan" else final(w)]
        else:
            w = study.worlds[int(rest[0])]
            out[key] = dict(
                autonomous=[call(w), final(w)],
                plan=[call(w)],
                synthesis=[final(w)],
                native=[final(w)],
            )[kind]
    return out


LOOP = "The readings are kept separate. "


def turns(study: twins.Panel, decoder: str) -> Counter[str]:
    """The most turns each channel can take, with every episode repaired."""
    found: Counter[str] = Counter()
    channels = dict(plan="action", lesson_plan="action", synthesis="final", lesson="final")
    for key in flows(study, decoder):
        kind = key.split("/")[0]
        if kind == "autonomous":
            found.update(action=2, final=1)
        elif kind == "decision":
            found.update(decision=3)
        else:
            found[channels.get(kind, kind)] += 1
    return found


def ceiling_steps(study: twins.Panel, decoder: str) -> dict[str, float]:
    """Decoder steps of each job if every reply used its whole budget."""
    count, found = turns(study, decoder), {}
    for job in JOBS:
        tokens = [LIMITS[c] * count[c] for c in job["channels"]]
        name = "native" if "native" in job["channels"] else job["channels"][0]
        # Slots refill, so one longest conversation can remain after the others.
        longest = max(LIMITS[c] for c in job["channels"])
        found[name] = sum(tokens) / job["width"] + 2 * longest if sum(tokens) else 0.0
    return found
