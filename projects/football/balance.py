"""RES-1107 supervision: the V2.3 corpus, rebalanced in whole twins, and the panel that measures it.

Nothing here is new material. Lessons, cues, aliases, sources, BioSynGen and planner rows come from
the checksum-pinned V2.3 release. Six things change, each for a recorded reason:

* calls use the order of the pinned chat template. V2.3 wrote the arguments before the name;
* every update holds whole twins, so no stretch of training favours one answer;
* half of the twins have another visit between the two asked ones. In V2.3 they were always
  neighbours, so "compare with the visit before" fitted every label without reading the question;
* readings vary. V2.3 had five values for each family, so an endpoint could be memorised;
* the masked repair and the wrong-action rows are dropped. A supplied receipt replaces them;
* a **check** of the two procedures is supervised. In the arm ``before`` it precedes the call. In
  the arm ``after`` the same sentences follow the receipt.

The two arms hold the same rows, words, order and updates. Only the place of the check differs.
Receipts are computed again by the registered authority from the table that the model sees.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from typing import Any

from scripts.a03_scientific_admission import submit_scientific_action_v3

from dynamislm import AthleteIdentity, InstanceIdentifier, build_longitudinal_record
from dynamislm.longitudinal.models import LongitudinalRecordOrigin
from projects.action.contracts import a02_v3_contract as v3
from projects.football import (
    calls,
    campaign_corpus,
    cases,
    claims,
    claims_v4,
    integrated_audit,
    recovery,
    resume_panel,
    twins,
    world,
)
from projects.football import corrective as worlds
from projects.football.corpus import TASKS, Row
from projects.football.corpus_layers import parquet
from projects.football.corpus_sources import digest
from projects.football.instrument import TOOLS, World
from projects.football.worker import _format_claim_authority, _format_result
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import outside_repositories
from projects.science import student_worker as sw

PARENT = "6499420c16bc92fa5380424e1e8a2dd4f53d1bb6ab19c322ba233b212725927b"
ARMS = ("before", "after")
UPDATES = 120
# One update: two tool twins, one twin without a call of its own, and four rows of other layers.
GROUP = 10
ROWS = UPDATES * GROUP
OTHERS = dict(planner=105, reasoning=65, knowledge=150, retention=160)
# Every value is a choice, the same for both arms. Precision is FP16, as in serving. The dose, which
# is the sum of the learning rates, is 1.5 times that of the full RES-1086 run.
RECIPE = sw.Recipe(8, 16, 0.05, 1, GROUP, 5e-5, 12, 0.0, 1.0, 1107, 2048, 1024)
FAMILIES = tuple(TASKS)


# ------------------------------------------------------------------ readings


def _ruler(rng: random.Random, size: int) -> tuple[int, ...]:
    """Marks whose pair differences all differ, so no other pair gives the asked endpoint."""
    while True:
        marks = rng.sample(range(24), size)
        if len({abs(a - b) for a, b in combinations(marks, 2)}) == size * (size - 1) // 2:
            return tuple(marks)


_RNG = random.Random(1107)
TRAINING = tuple(_ruler(_RNG, 5) for _ in range(40))
HELD = tuple(_ruler(_RNG, 6) for _ in range(6))


def marked(
    family: str, marks: Sequence[int], pair: tuple[int, int], sign: int, half: bool
) -> list[str]:
    """Readings of the asked athlete's visits, then of the other athlete.

    Held readings lie half a step between the training readings, so none can occur in both.
    """
    marks = list(marks)
    i, j = pair
    low, high = sorted((marks[i], marks[j]))
    marks[i], marks[j] = (low, high) if sign > 0 else (high, low) if sign < 0 else (low, low)
    base = Decimal(str(TASKS[family][4]))
    step = Decimal("0.5") if family == "ift_30_15" else Decimal(str(round(float(base) / 100, 3)))
    shift = Decimal("0.5") if half else Decimal(0)
    return [str(float(base + step * (m - 5 + shift))) for m in marks]


# ------------------------------------------------------------------ the registered authority

_LINE = twins._LINE


def table(text: str) -> list[Row]:
    """Every reading that a prompt shows, in either prompt style."""
    names = ("subject", "id", "date", "value", "unit", "protocol", "device")
    lines = text.splitlines()
    shown = [dict(zip(names, m.groups(), strict=True)) for m in map(_LINE.fullmatch, lines) if m]
    for line in lines:
        if line.startswith("[{"):
            shown += [{k: str(r[k]) for k in names} for r in json.loads(line)]
    return shown


def authorize(family: str, text: str, selection: Sequence[str]) -> Row:
    """The registered answer to a change request, computed from the shown table alone."""
    who, a, b = selection
    rows = sorted((r for r in table(text) if r["subject"] == who), key=lambda r: str(r["date"]))
    w = resume_panel._world()
    unit = TASKS[family][3]
    name = "pairs-" + sha256(canonical([family, rows]))[:16]
    athlete = AthleteIdentity(InstanceIdentifier("athlete", name))
    entries = []
    for k, r in enumerate(rows):
        key = f"{name}-{k}"
        session = replace(
            w.sessions[recovery.VISITS[k]], session_id=InstanceIdentifier("session", key)
        )
        if session.start_at.isoformat() != r["date"] or unit.display_label != r["unit"]:
            raise ValueError("the shown table is not the registered record")
        entries.append(
            world.make_entry(
                key=key,
                athlete=athlete,
                team=w.team,
                season=w.season,
                season_ctx=w.season_context,
                session=session,
                target_match=None,
                metric_key=family.replace("_", "-"),
                test_family_key=family.replace("_", "-"),
                protocol_key="protocol-" + r["protocol"],
                device_key="device-" + r["device"],
                estimator_key="fixed",
                value=float(r["value"]),
                unit=unit,
                observed_at=session.start_at,
                binding=w.canonical_binding,
            )
        )
    record = build_longitudinal_record(
        athlete=athlete, entries=entries, origin=LongitudinalRecordOrigin.SYNTHETIC_DETERMINISTIC
    )
    at = {r["id"]: k for k, r in enumerate(rows)}
    if at[a] >= at[b]:
        raise ValueError("the asked pair is not in time order")
    result = submit_scientific_action_v3(
        cases._bound("", entries, (record,)),
        v3.format_action(cases._v3_change_action([f"observation-{at[k] + 1}" for k in (a, b)])),
    )
    return dict(
        selection=[who, a, b],
        outcome=result.outcome,
        result=_format_result(result),
        claims=_format_claim_authority(result),
        reasons=list(result.reason_codes),
        executed=result.operation_executed,
    )


def build_world(lineage: str, family: str, text: str, native: str, selection: list[str]) -> World:
    """One asked pair with its recorded receipt. The receipt decides what is allowed."""
    who, a, b = selection
    shown = table(text)
    first, last = (next(r for r in shown if r["subject"] == who and r["id"] == k) for k in (a, b))
    receipt = authorize(family, text, selection)
    differs = [k for k in ("protocol", "device") if first[k] != last[k]]
    if receipt["executed"] != (not differs) or len(differs) > 1:
        raise ValueError("the authority disagrees with the shown procedures")
    endpoint = None
    if receipt["executed"]:
        estimate = receipt["result"]["estimates"][0]
        delta = Decimal(last["value"]) - Decimal(first["value"])
        if estimate["unit"] != first["unit"] or abs(estimate["value"] - float(delta)) > 1e-9:
            raise ValueError("the receipt does not describe the shown readings")
        endpoint = f"{delta:+f} {first['unit']}"
    # The axis under test is the one that shows a code b. The other axis is a throughout.
    axes = [k for k in ("protocol", "device") if any(r[k] == "b" for r in shown)]
    if len(axes) > 1:
        raise ValueError("a table varies two procedures")
    case = claims.Case(
        family=family,
        subject=who,
        ids=(a, b),
        readings=(first["value"], last["value"]),
        unit=first["unit"],
        axis=(differs or axes or ["protocol"])[0],
        endpoint=endpoint,
        others=tuple(r["value"] for r in shown if r is not first and r is not last),
    )
    return World(lineage, text, native, case, canonical(receipt).decode())


# ------------------------------------------------------------------ lessons


def check(w: World) -> str:
    """The evidence for the decision, read from the table: both procedures and what they permit."""
    shown = {(r["subject"], r["id"]): r for r in table(w.text or w.native)}
    who = w.case.subject
    lines = [
        f"{who} {k} on {shown[who, k]['date'][:10]} used protocol {shown[who, k]['protocol']} and "
        f"device {shown[who, k]['device']}."
        for k in w.case.ids
    ]
    verdict = (
        "Protocol and device match, so a change is allowed."
        if w.valid
        else f"The {w.case.axis}s differ, so a change is not allowed."
    )
    return " ".join([*lines, verdict])


def _reread(text: str, old: Sequence[str], new: World) -> str:
    """A V2.3 explanation with the new readings. Its wording does not change."""
    unit = new.case.unit
    a, b = (f"{v} {unit}" for v in old)
    x, y = (f"{v} {unit}" for v in new.case.readings)
    if new.valid:
        endpoint = f"{Decimal(old[1]) - Decimal(old[0]):+f} {unit}"
        swaps = [
            (f"{b} - {a} = {endpoint}.", f"{y} - {x} = {new.case.endpoint}."),
            (f"Final: {endpoint}", f"Final: {new.case.endpoint}"),
        ]
    else:
        swaps = [(f"keep {a} and {b} separate", f"keep {x} and {y} separate")]
    for before, after in swaps:
        if text.count(before) != 1:
            raise ValueError("a V2.3 explanation has another form")
        text = text.replace(before, after)
    return text


def _revalued(text: str, selection: Sequence[str], values: Sequence[str]) -> str:
    """The same table with other readings: the asked athlete's visits in order, then the rival's."""
    who = selection[0]
    order = [r["id"] for r in sorted(table(text), key=lambda r: r["date"]) if r["subject"] == who]
    fresh = {(who, k): v for k, v in zip(order, values, strict=False)}
    lines = text.splitlines()
    for n, line in enumerate(lines):
        if m := _LINE.fullmatch(line):
            value = fresh.get((m[1], m[2]), values[-1])
            lines[n] = f"{m[1]} {m[2]} {m[3]} {value} {m[5]} protocol {m[6]} device {m[7]}"
    return "\n".join(lines)


def apart(lesson: int) -> bool:
    """Whether another visit lies between the asked ones. Half of the twins, in turn."""
    return (lesson + lesson // len(FAMILIES)) % 2 == 1


def _parted(text: str, selection: Sequence[str]) -> str:
    """Move one asked visit past its neighbour in time. IDs, readings and codes stay in place."""
    who = selection[0]
    rows = sorted((r for r in table(text) if r["subject"] == who), key=lambda r: str(r["date"]))
    at = [r["id"] for r in rows]
    i, j = (at.index(k) for k in selection[1:])
    if (i, j) not in ((0, 1), (2, 3)) or len(rows) != 4:
        raise ValueError("the V2.3 visits have another order")
    # The later asked visit of the first pair, or the earlier one of the second pair.
    old, new = str(rows[1]["date"]), str(rows[2]["date"])
    lines = text.splitlines()
    for n, line in enumerate(lines):
        if m := _LINE.fullmatch(line):
            shown = str(m[3])
            lines[n] = line.replace(shown, {old: new, new: old}.get(shown, shown))
    return "\n".join(lines)


def _aliased(text: str, names: Row) -> str:
    return re.sub(r"\b[QTSR]\b", lambda m: str(names[m[0]]), text)


def compile_lesson(job: tuple[Row, str, int]) -> Row:
    """One V2.3 comparison lesson as a new row: its world and its messages in each arm."""
    row, kind, ruler = job
    c = worlds.Cell(**row["cell"])
    chat = row["messages"]
    prompt = chat[0]["content"]
    if kind == "receipt":
        # The world of a lesson without a tool, asked with the tool. No other row shows it.
        if _aliased(campaign_corpus.user(c, False)["content"], row["aliases"]) != prompt:
            raise ValueError("the V2.3 prompt no longer replays")
        prompt = _aliased(campaign_corpus.user(c, True)["content"], row["aliases"])
    final = chat[-1]["content"]
    head, body = final.split("\n", 1)
    selection = head.removeprefix("Selection: ").split()
    shown = {(r["subject"], r["id"]): r["value"] for r in table(prompt)}
    old = [shown[selection[0], k] for k in selection[1:]]
    values = marked(c.family, TRAINING[ruler % len(TRAINING)], c.pair, c.sign, False)
    text = _revalued(prompt, selection, values)
    if apart(ruler):
        text = _parted(text, selection)
    w = build_world(row["lineage"], c.family, text, "", selection)
    if w.valid != row["valid"] or w.case.axis != c.axis:
        raise ValueError("a changed reading changed the decision")
    body = _reread(body, old, w)
    seen = check(w)
    arms: dict[str, list[Row]] = {}
    for arm in ARMS:
        said = body
        history: list[Row] = [dict(role="user", content=text)]
        if kind == "tool":
            call = calls.intent(w.action, selection)
            answer = calls.host(w, calls.read(call, "eos"))
            if arm == "before":
                call = f"{seen}\n{call}"
            else:
                said = f"{seen} {body}"
            history += [
                dict(role="assistant", content=call),
                dict(role="tool", content=canonical(answer).decode()),
            ]
        elif kind == "receipt":
            if not w.valid:
                said = "The tool denied the requested operation. " + body
            history += [
                dict(role="assistant", content=calls.intent("change", selection)),
                dict(role="tool", content=w.authority),
            ]
        arms[arm] = [*history, dict(role="assistant", content=f"{head}\n{said}")]
        if c.sign and not claims_v4.grade(w.case, arms[arm][-1]["content"], "eos")["grounded"]:
            raise ValueError(("a lesson fails its own scorer", c, kind, arms[arm][-1]))
    return dict(
        kind=kind,
        valid=w.valid,
        apart=apart(ruler),
        sign=c.sign,
        cell=vars(c),
        world=w,
        arms=arms,
        tools=None if kind == "native" else TOOLS,
        family=c.family,
        lineage=row["lineage"],
        objective=dict(tool="tools", receipt="tools", native="reasoning")[kind],
        origin="synthetic",
        domain="longitudinal",
        parent_task=row["task_id"],
    )


def other_lesson(row: Row) -> Row:
    """A row of another layer. Only the order of the keys inside a call changes."""
    chat = [dict(m) for m in row["messages"]]
    for m in chat:
        if m["role"] == "assistant" and calls.OPEN in m["content"]:
            raw = m["content"].removeprefix(calls.OPEN).removesuffix(calls.CLOSE)
            body = json.loads(raw)
            if set(body) != {"name", "arguments"}:
                raise ValueError("an unknown call in the V2.3 release")
            m["content"] = calls.native(body["name"], body["arguments"])
    return dict(
        kind="other",
        arms=dict.fromkeys(ARMS, chat),
        tools=row.get("tools"),
        parent_task=row["task_id"],
        **{k: row[k] for k in ("family", "lineage", "objective", "origin", "domain")},
    )


# ------------------------------------------------------------------ selection and order


def _spread(pool: Iterable[Row], count: int, stratum: Any) -> list[Row]:
    """Take rows in turn from each stratum, in the order of their digests."""
    groups: dict[Any, list[Row]] = defaultdict(list)
    for r in sorted(pool, key=lambda r: str(r["task_id"])):
        groups[stratum(r)].append(r)
    lanes = [groups[k] for k in sorted(groups, key=str)]
    taken: list[Row] = []
    while len(taken) < count:
        if not any(lanes):
            raise ValueError("the V2.3 release holds too few rows")
        taken += [lane.pop(0) for lane in lanes if lane]
    return taken[:count]


def quartets(rows: Iterable[Row], mode: str) -> dict[str, list[list[Row]]]:
    """family: groups of two twins with one set of cues. [allowed, refused, allowed, refused].

    Twins share the distractor as well, so their prompts differ in one procedure code.
    """
    groups: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("mode") == mode and r["role"] == "train":
            cues = {k: v for k, v in r["cell"].items() if k not in ("codes", "distractor")}
            key = canonical([cues, r["aliases"], r["wording"]]).decode()
            groups[r["family"]][key].append(r)
    found: dict[str, list[list[Row]]] = {}
    for family, by_cue in groups.items():
        found[family] = []
        for key in sorted(by_cue):
            four = sorted(by_cue[key], key=lambda r: (r["cell"]["distractor"], not r["valid"]))
            if [r["valid"] for r in four] != [True, False] * 2:
                raise ValueError("incomplete twins")
            found[family].append(four)
    return found


def select(rows: list[Row]) -> tuple[list[tuple[Row, str, int]], list[Row]]:
    """Comparison jobs in twin order, and the rows of the other layers."""
    direct, native = quartets(rows, "direct"), quartets(rows, "native")
    jobs: list[tuple[Row, str, int]] = []
    ruler = 0
    # The twins of a quartet use different readings. All families take turns.
    for depth in range(len(direct[FAMILIES[0]])):
        for half in (0, 2):
            for family in FAMILIES:
                jobs += [(r, "tool", ruler) for r in direct[family][depth][half : half + 2]]
                ruler += 1
    for depth in range(5):
        for half in (0, 2):
            for n, family in enumerate(FAMILIES):
                pool = [q for q in native[family] if q[0]["cell"]["sign"]]
                kind = ("native", "receipt")[(depth + n) % 2]
                jobs += [(r, kind, ruler) for r in pool[depth][half : half + 2]]
                ruler += 1
    rest = [r for r in rows if r["role"] == "train" and "cell" not in r]

    def layer(objective: str, *origins: str) -> list[Row]:
        return [r for r in rest if r["objective"] == objective and r["origin"] in origins]

    # Every planner, BioSynGen, empirical and registered row. The larger layers are sampled evenly.
    chosen = [
        *layer("decision", "synthetic"),
        *layer("reasoning", "biosyngen", "registered"),
        *layer("tools", "registered"),
        *layer("knowledge", "empirical_summary"),
        *layer("decision", "literature"),
        *_spread(layer("knowledge", "literature"), 109, lambda r: r["domain"]),
        *_spread(layer("retention", "synthetic"), 160, lambda r: r["family"] == "composition"),
    ]
    return jobs, chosen


def arrange(lessons: list[Row], others: list[Row]) -> list[Row]:
    """Rows in the order in which the trainer's registered shuffle turns them into the updates."""
    pairs = {
        kind: [lessons[i : i + 2] for i in range(0, len(lessons), 2) if lessons[i]["kind"] in kind]
        for kind in (("tool",), ("native", "receipt"))
    }
    tool, second = pairs["tool",], pairs["native", "receipt"]
    layers: dict[str, list[Row]] = defaultdict(list)
    for r in others:
        name = (
            "planner"
            if (r["objective"], r["origin"]) == ("decision", "synthetic")
            else (
                "knowledge"
                if r["objective"] in ("knowledge", "decision")
                else "retention"
                if r["objective"] == "retention"
                else "reasoning"
            )
        )
        layers[name].append(r)
    if (
        len(tool) != 2 * UPDATES
        or len(second) != UPDATES
        or {k: len(v) for k, v in layers.items()} != OTHERS
    ):
        raise ValueError("the registered counts are not met")
    # Each layer is spread evenly over the whole run, whatever its size.
    queue = []
    for name in sorted(layers):
        rows = layers[name]
        random.Random(1107).shuffle(rows)
        queue += [((n + 0.5) / len(rows), name, r) for n, r in enumerate(rows)]
    spread = [r for _, _, r in sorted(queue, key=lambda q: q[:2])]
    placed: list[Row | None] = [None] * ROWS
    for n, (_, positions) in enumerate(sw.schedule(ROWS, RECIPE)):
        group = [*tool[2 * n], *tool[2 * n + 1], *second[n], *spread[4 * n : 4 * n + 4]]
        for at, r in zip(positions, group, strict=True):
            placed[at] = r
    if any(r is None for r in placed):
        raise ValueError("an update is incomplete")
    return [r for r in placed if r is not None]


# ------------------------------------------------------------------ checks


def audit(rows: Sequence[Row]) -> Row:
    """Prove the balance from the finished rows and the trainer's own schedule."""
    kinds: Counter[str] = Counter()
    for _, positions in sw.schedule(len(rows), RECIPE):
        group = [rows[i] for i in positions]
        by_kind: dict[str, Counter[bool]] = defaultdict(Counter)
        for r in group:
            kinds[r["kind"]] += 1
            if r["kind"] != "other":
                by_kind[r["kind"]][r["valid"]] += 1
        if by_kind["tool"] != {True: 2, False: 2} or any(
            v[True] != v[False] for v in by_kind.values()
        ):
            raise ValueError("an update favours one answer")
        for a, b in twin_rows(group):
            left, right = (table(r["arms"]["before"][0]["content"]) for r in (a, b))
            changed = [
                (k, x[k], y[k]) for x, y in zip(left, right, strict=True) for k in x if x[k] != y[k]
            ]
            if len(changed) != 1 or changed[0][0] != a["cell"]["axis"]:
                raise ValueError("twins differ in more than one procedure code")
            asked = [r["arms"]["before"][0]["content"].splitlines()[-1] for r in (a, b)]
            if asked[0] != asked[1]:
                raise ValueError("twins ask different questions")
    # The number of codes in a table must not predict the answer, over all updates.
    counts: dict[tuple[str, str, int], Counter[bool]] = defaultdict(Counter)
    for r in rows:
        if r["kind"] != "other":
            axis, shown = r["cell"]["axis"], table(r["arms"]["before"][0]["content"])
            for scope, part in (
                ("all", shown),
                ("own", [x for x in shown if x["subject"] == r["cell"]["subject"]]),
            ):
                counts[scope, axis, sum(x[axis] == "b" for x in part)][r["valid"]] += 1
    if any(v[True] != v[False] for v in counts.values()):
        raise ValueError("a count of codes predicts the answer")
    fits = {kind: neighbours(rows, kind) for kind in ("tool", "native", "receipt")}
    if any(f["apart"] != f["rows"] // 2 for f in fits.values()):
        raise ValueError("the asked visits are not apart in half of the lessons")
    shared = [r for r in rows if r["kind"] != "tool"]
    if any(canonical(r["arms"]["before"]) != canonical(r["arms"]["after"]) for r in shared):
        raise ValueError("the arms differ outside the tool lessons")
    for r in rows:
        if r["kind"] == "tool":
            words = [Counter(" ".join(m["content"] for m in r["arms"][a]).split()) for a in ARMS]
            if words[0] != words[1]:
                raise ValueError("the arms teach different words")
    # Planner rows share a first prompt and then follow different outcomes.
    asked_once = [canonical([r["tools"], r["arms"]["before"][:-1]]) for r in rows]
    asked_once += [canonical(r["arms"]["before"][0]) for r in rows if r["kind"] != "other"]
    if len(set(asked_once)) != len(asked_once):
        raise ValueError("a lesson is taught twice")
    return dict(kinds=dict(kinds), updates=len(sw.schedule(len(rows), RECIPE)), previous_visit=fits)


def neighbours(rows: Iterable[Row], kind: str) -> Row:
    """How often "same procedure as the visit just before" gives the right answer."""
    total = between = right = 0
    for r in rows:
        if r["kind"] == kind:
            w = r["world"]
            who, a, b = w.selection
            own = sorted((x for x in table(w.text) if x["subject"] == who), key=lambda x: x["date"])
            at = {x["id"]: n for n, x in enumerate(own)}
            last, before = own[at[b]], own[at[b] - 1]
            same = all(last[k] == before[k] for k in ("protocol", "device"))
            total, between = total + 1, between + (at[b] - at[a] > 1)
            right += same == r["valid"]
    return dict(rows=total, apart=between, fits=right)


def twin_rows(group: Sequence[Row]) -> list[tuple[Row, Row]]:
    """The allowed and refused members inside one update."""
    found: dict[bytes, dict[bool, Row]] = defaultdict(dict)
    for r in group:
        if r["kind"] != "other":
            key = canonical([r["kind"], {k: v for k, v in r["cell"].items() if k != "codes"}])
            found[key][r["valid"]] = r
    if any(set(v) != {True, False} for v in found.values()):
        raise ValueError("a twin is split over two updates")
    return [(v[True], v[False]) for v in found.values()]


def encode(tok: Any, row: Row, arm: str) -> Row:
    """Loss on the replies. The supplied request of a receipt lesson is history, not a target."""
    chat = dict(messages=row["arms"][arm])
    if row["tools"]:
        chat["tools"] = row["tools"]
    e = integrated_audit.encode_chat(tok, chat)
    if row["kind"] == "receipt":
        start = next(i for i, y in enumerate(e["labels"]) if y != sw.IGNORE)
        size = e["lengths"].pop(0)
        e["labels"][start : start + size] = [sw.IGNORE] * size
    if sum(e["lengths"]) != sum(y != sw.IGNORE for y in e["labels"]):
        raise ValueError("invalid mask")
    return e


# ------------------------------------------------------------------ the measurement panel

HELD_WORLDS = 48 * len(FAMILIES)
_ASKED = "Change requires matching protocol and device. "
# The same check as a request, for the untouched model. If this is enough, nothing needs training.
REQUEST = (
    "Before the call, write for each of the two requested visits its date, protocol and device, "
    "and say whether a change is allowed. "
)


def asked_to_check(text: str) -> str:
    if text.count(_ASKED) != 1:
        raise ValueError("no comparison prompt")
    return text.replace(_ASKED, _ASKED + REQUEST)


def held(family: str) -> list[World]:
    """The cue design of the RES-1095 twins with readings that no earlier text shows."""
    found = []
    for c, ruler in twins.cells(family):
        who, a, b = worlds.selection(c)
        ids = [r["id"] for r in twins._visits(c)]
        fresh = marked(family, HELD[ruler], c.pair, c.sign, True)
        values = {(who, k): float(v) for k, v in zip(ids, fresh, strict=False)}
        rival = "Cedar" if who == "Birch" else "Birch"
        values[rival, ids[c.pair[c.rival_visit]]] = float(fresh[-1])
        text, native = (
            twins._retold(campaign_corpus.user(c, tools)["content"], values, "")[0]
            for tools in (True, False)
        )
        found.append(build_world(f"pairs-{family}", family, text, native, [who, a, b]))
    return found


def _reworded(w: World) -> World:
    """A taught question in words that no training row uses."""
    from projects.football.instrument import _reworded as other_words

    return replace(w, text=other_words(w.text))


def panel(rows: Sequence[Row], workers: int = 6) -> twins.Panel:
    """576 held worlds, then one taught twin of each family, exact and reworded."""
    taught: dict[str, tuple[World, World]] = {}
    for a, b in twin_rows([r for r in rows if r["kind"] == "tool" and r["sign"]]):
        taught.setdefault(a["family"], (a["world"], b["world"]))
    exact = [w for f in FAMILIES for w in taught[f]]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(held, FAMILIES))
    return twins.Panel((*(w for part in parts for w in part), *exact, *map(_reworded, exact)), ())


def crossover(study: twins.Panel, texts: Sequence[str]) -> list[str]:
    """Held prompts or readings that an earlier or taught text already shows."""
    seen, known = set(texts), {(float(r["value"]), r["unit"]) for t in texts for r in table(t)}
    found = set()
    for w in study.worlds[:HELD_WORLDS]:
        if w.text in seen or w.native in seen:
            found.add(f"prompt: {w.lineage}")
        for r in table(w.text):
            if (float(r["value"]), r["unit"]) in known:
                found.add(f"reading {r['value']} {r['unit']}: {w.lineage}")
    return sorted(found)


# ------------------------------------------------------------------ release


def lines(rows: Iterable[Any]) -> bytes:
    return b"".join(canonical(r) + b"\n" for r in rows)


def compile_rows(parent: Path, workers: int = 6) -> list[Row]:
    integrated_audit.verify(parent, PARENT)
    source = [json.loads(x) for x in (parent / "L3.jsonl").read_bytes().splitlines()]
    jobs, chosen = select(source)
    with ProcessPoolExecutor(workers) as pool:
        lessons = list(pool.map(compile_lesson, jobs, chunksize=8))
    return arrange(lessons, list(map(other_lesson, chosen)))


def _screen(job: tuple[list[Row], Path]) -> Row:
    return integrated_audit.screen(*job)


def screened(rows: Sequence[Row], evidence: Path, workers: int = 6) -> Row:
    """The reviewed exclusion screens over every distinct lesson. Shared rows are read once."""
    texts = [
        dict(
            {k: r[k] for k in ("lineage", "origin", "domain", "family")},
            objective="decision",
            role="train",
            task_id=f"{arm}-{i}",
            messages=[
                *r["arms"][arm][:-1],
                dict(role="tool", content=f"{arm} {i}"),
                r["arms"][arm][-1],
            ],
        )
        for i, r in enumerate(rows)
        for arm in (ARMS if r["kind"] == "tool" else ARMS[:1])
    ]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_screen, [(texts[n::workers], evidence) for n in range(workers)]))
    hits = {k: v for part in parts for k, v in part["hits"].items()}
    return dict(parts[0], hits=hits, texts=len(texts))


def build(parent: Path, out: Path, evidence: Path, exposed: Path) -> Row:
    outside_repositories(out)
    rows = compile_rows(parent)
    checked = audit(rows)
    study = panel(rows)
    pairs = zip(study.worlds[:HELD_WORLDS:2], study.worlds[1:HELD_WORLDS:2], strict=True)
    if any(a.case.axis != b.case.axis or a.selection != b.selection for a, b in pairs):
        raise ValueError("held twins differ in more than their answer")
    earlier = [r["messages"][0]["content"] for r in map(json.loads, (parent / "L3.jsonl").open())]
    earlier += [w["text"] for w in json.loads(exposed.read_bytes())["worlds"]]
    texts = [*earlier, *(r["arms"]["before"][0]["content"] for r in rows)]
    if problems := crossover(study, texts):
        raise ValueError(("the panel repeats earlier text", problems[:3]))
    screen = screened(rows, evidence)
    if screen["hits"]:
        raise ValueError("exclusion hits")
    out.mkdir(mode=0o700, parents=True)
    publish(out / "screen.json", canonical(screen))
    publish(out / "panel.json", study.raw)
    tok = integrated_audit.tokenizer()
    report: Row = dict(checked, parent=PARENT, template=sha256(tok.chat_template.encode()), arms={})
    for arm in ARMS:
        folder = out / arm
        folder.mkdir()
        encoded = [encode(tok, r, arm) for r in rows]
        meta = []
        for i, (r, e) in enumerate(zip(rows, encoded, strict=True)):
            lengths = e.pop("lengths")
            info = {k: r[k] for k in ("kind", "family", "lineage", "objective", "origin", "domain")}
            meta.append(
                dict(
                    info,
                    row=i,
                    valid=r.get("valid"),
                    parent_task=r["parent_task"],
                    tokens=len(e["input_ids"]),
                    supervised=sum(lengths),
                    assistant_lengths=lengths,
                )
            )
        publish(folder / "train.metadata.jsonl", lines(meta))
        publish(
            folder / "train.jsonl",
            lines(
                dict(messages=r["arms"][arm], **({"tools": r["tools"]} if r["tools"] else {}))
                for r in rows
            ),
        )
        parquet(folder / "train.parquet", encoded)
        share: Row = {}
        for m in meta:
            entry = share.setdefault(m["kind"] if m["kind"] != "other" else m["objective"], [0, 0])
            entry[0] += 1
            entry[1] += m["supervised"]
        report["arms"][arm] = dict(
            rows=len(meta),
            tokens=sum(m["tokens"] for m in meta),
            supervised=sum(m["supervised"] for m in meta),
            longest=max(m["tokens"] for m in meta),
            shares=share,
            train=digest(folder / "train.parquet"),
        )
    a, b = (report["arms"][arm]["supervised"] for arm in ARMS)
    if a != b:
        raise ValueError("the arms supervise different amounts")
    publish(out / "export.json", canonical(report))
    # For the human audit: shuffled rows of both arms, with no arm named.
    rng = random.Random(1107)
    sample = [
        dict(messages=rows[i]["arms"][rng.choice(ARMS)]) for i in rng.sample(range(len(rows)), 60)
    ]
    publish(out / "blind.jsonl", lines(sample))
    publish(
        out / "SHA256SUMS",
        "".join(
            f"{digest(f)}  {f.relative_to(out)}\n" for f in sorted(out.rglob("*")) if f.is_file()
        ).encode(),
    )
    return dict(report, release=digest(out / "SHA256SUMS"), panel=sha256(study.raw))


if __name__ == "__main__":
    print(json.dumps(build(*map(Path, sys.argv[1:5])), indent=1))
