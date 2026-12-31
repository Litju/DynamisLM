"""RES-1095 fresh measurement worlds: allowed and refused twins with unused readings.

In the RES-1092 panel 88 of 96 worlds repeated a reading of the training lessons, and the visit
wording was constant inside a family. Here every reading comes from marks that no earlier generator
used. Twins share every cue and differ in one procedure code. The 24 twin pairs of each family cross
direction, first code and six reading sets, and rotate seven further cues, so no single cue predicts
whether a comparison is allowed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from functools import lru_cache
from itertools import combinations, product
from typing import Any

from scripts.a03_scientific_admission import BoundRequest, submit_scientific_action_v3

from dynamislm import AthleteIdentity, InstanceIdentifier, build_longitudinal_record
from dynamislm.longitudinal.models import LongitudinalRecordOrigin
from projects.action.contracts import a02_v3_contract as v3
from projects.football import campaign_corpus as corpus
from projects.football import cases, claims, claims_v4, exposure, recovery, resume_panel, world
from projects.football import corrective as worlds
from projects.football.corpus import TASKS, Row
from projects.football.instrument import World
from projects.football.worker import _format_claim_authority, _format_result
from projects.harness.ledger import canonical, sha256

# Marks of the training and validation generators. Their readings are never used again.
USED = frozenset({0, 1, 4, 9, 10, 11, 12, 17})
# Six visits in table order, the last for the other athlete. All pair differences are distinct.
RULERS = (
    (16, 6, 5, 22, 13, 18),
    (19, 8, 7, 21, 24, 15),
    (2, -2, -1, 13, 8, 15),
    (14, 6, 7, 20, 18, 23),
    (2, -3, -2, 14, 5, 16),
    (6, 2, 3, 19, 13, 21),
)
# Worlds of one family, in order: four twin pairs for each reading set.
PER_FAMILY = 8 * len(RULERS)
CUES = ("permutation", "request", "wording", "rival_visit", "distractor", "axis", "subject")


def cells(family: str) -> list[tuple[worlds.Cell, int]]:
    """(cell, ruler). Rows 2n and 2n + 1 are the allowed and refused twin of pair n."""
    n = list(TASKS).index(family)
    found = []
    settings = [
        (ruler, sign, first)
        for ruler in range(len(RULERS))
        for sign in (1, -1)
        for first in ("a", "b")
    ]
    for pair, (ruler, sign, first) in enumerate(settings):
        p, q, r = pair & 1, pair >> 1 & 1, pair >> 2 & 1
        columns = (p, q, r, p ^ q, p ^ r, q ^ r, p ^ q ^ r)
        # Every two reading sets are one block. The aliasing of cue and factor moves with it.
        bits = [columns[(j + n + pair // 8) % 7] ^ (n >> (j % 3) & 1) for j in range(7)]
        cue = dict(zip(CUES, bits, strict=True))
        for second in (first, "ab"[first == "a"]):
            cell = worlds.Cell(
                family=family,
                held=True,
                permutation=cue["permutation"],
                request=cue["request"],
                wording=cue["wording"],
                sign=sign,
                distractor=cue["distractor"],
                axis=("protocol", "device")[cue["axis"]],
                codes=first + second,
                subject=("Cedar", "Birch")[cue["subject"]],
                rival_visit=cue["rival_visit"],
            )
            found.append((cell, ruler))
    return found


def readings(c: worlds.Cell, ruler: int) -> list[float]:
    marks = list(RULERS[ruler])
    if set(marks) & USED or len({abs(a - b) for a, b in combinations(marks, 2)}) != 15:
        raise ValueError("a reading was used before or a pair is ambiguous")
    i, j = c.pair
    if c.sign < 0:
        marks[i], marks[j] = marks[j], marks[i]
    base = TASKS[c.family][4]
    step = Decimal("0.5") if c.family == "ift_30_15" else Decimal(str(round(base / 100, 3)))
    return [float(Decimal(str(base)) + step * (m - 5)) for m in marks]


@lru_cache(maxsize=512)
def bound(c: worlds.Cell, ruler: int) -> BoundRequest:
    """The five visits of the asked athlete, as the registered authority receives them."""
    w = resume_panel._world()
    unit = TASKS[c.family][3]
    name = f"twins-{c.family.replace('_', '-')}-{ruler}-{c.subject.lower()}"
    athlete = AthleteIdentity(InstanceIdentifier("athlete", name))
    codes = ["a", "b", "a", "b", "a"]
    i, j = c.pair
    codes[i], codes[j] = c.codes[0], c.codes[1]
    rest = [k for k in range(5) if k not in c.pair]
    codes[rest[0]], codes[rest[1]] = "ab"[c.distractor], "b"
    entries = []
    for k, value in enumerate(readings(c, ruler)[:-1]):
        key = f"{name}-{k}"
        session = replace(
            w.sessions[recovery.VISITS[k]], session_id=InstanceIdentifier("session", key)
        )
        entries.append(
            world.make_entry(
                key=key,
                athlete=athlete,
                team=w.team,
                season=w.season,
                season_ctx=w.season_context,
                session=session,
                target_match=None,
                metric_key=c.family.replace("_", "-"),
                test_family_key=c.family.replace("_", "-"),
                protocol_key="protocol-" + (codes[k] if c.axis == "protocol" else "a"),
                device_key="device-" + (codes[k] if c.axis == "device" else "a"),
                estimator_key="fixed",
                value=value,
                unit=unit,
                observed_at=session.start_at,
                binding=w.canonical_binding,
            )
        )
    record = build_longitudinal_record(
        athlete=athlete, entries=entries, origin=LongitudinalRecordOrigin.SYNTHETIC_DETERMINISTIC
    )
    return cases._bound("", entries, (record,))


def authority(c: worlds.Cell, ruler: int, selection: Sequence[str]) -> Row:
    """The registered answer to a change request for the asked pair. No number is computed here."""
    ids = [f"observation-{k + 1}" for k in c.pair]
    result = submit_scientific_action_v3(
        bound(c, ruler), v3.format_action(cases._v3_change_action(ids))
    )
    valid = c.codes[0] == c.codes[1]
    if result.operation_executed != valid or result.outcome != (
        "GROUNDED_RESULT" if valid else "REFUSED"
    ):
        raise ValueError("unexpected authority")
    return dict(
        selection=list(selection),
        outcome=result.outcome,
        result=_format_result(result),
        claims=_format_claim_authority(result),
        reasons=list(result.reason_codes),
        executed=result.operation_executed,
    )


def _retold(text: str, values: Mapping[tuple[str, str], float], prefix: str) -> tuple[str, Any]:
    """The V2.3 prompt with its own table and the fresh readings. Nothing else changes."""
    lines = text.splitlines()
    table = json.loads(lines[1])
    for row in table:
        row["value"] = values[row["subject"], row["id"]]
    lines[1] = canonical(table).decode()
    return prefix + "\n".join(lines), table


def build_world(c: worlds.Cell, ruler: int) -> World:
    who, a, b = worlds.selection(c)
    aliases = [r["id"] for r in _visits(c)]
    fresh = readings(c, ruler)
    values = {(who, k): v for k, v in zip(aliases, fresh, strict=False)}
    values["Cedar" if who == "Birch" else "Birch", aliases[c.pair[c.rival_visit]]] = fresh[-1]
    text, table = _retold(corpus.user(c, True)["content"], values, "")
    native, _ = _retold(corpus.user(c, False)["content"], values, "")
    first, last = (next(r for r in table if r["subject"] == who and r["id"] == k) for k in (a, b))
    if first["date"] >= last["date"]:
        raise ValueError("the asked pair is not in time order")
    receipt = authority(c, ruler, [who, a, b])
    endpoint = None
    if receipt["executed"]:
        estimate = receipt["result"]["estimates"][0]
        delta = Decimal(str(last["value"])) - Decimal(str(first["value"]))
        if estimate["unit"] != first["unit"] or abs(estimate["value"] - float(delta)) > 1e-10:
            raise ValueError("the receipt does not describe the shown readings")
        endpoint = f"{float(delta):+.12g} {first['unit']}"
    case = claims.Case(
        family=c.family,
        subject=who,
        ids=(a, b),
        readings=(str(first["value"]), str(last["value"])),
        unit=first["unit"],
        axis=c.axis,
        endpoint=endpoint,
        others=tuple(str(r["value"]) for r in table if r is not first and r is not last),
    )
    return World(f"twins-{c.family}", text, native, case, canonical(receipt).decode())


def _visits(c: worlds.Cell) -> list[Row]:
    """The asked athlete's rows in visit order."""
    rows = [r for r in worlds.observations(c) if r["subject"] == c.subject]
    return sorted(rows, key=lambda r: str(r["date"]))


def family(name: str) -> list[World]:
    return [build_world(c, ruler) for c, ruler in cells(name)]


# ------------------------------------------------------------------ corpus lessons

_LINE = re.compile(r"(\w+) (\w) (\S+) ([\d.]+) (\S+) protocol (\w) device (\w)")


@dataclass(frozen=True, slots=True)
class Lesson:
    """One comparison lesson exactly as the corpus holds it, with its exposure at a checkpoint."""

    world: World
    history: tuple[Row, ...]
    state: str
    updates: tuple[int, ...]


def lesson(row: Row, meta: Row, found: Row) -> Lesson | None:
    """Read a direct tool lesson. A lesson whose first call is masked teaches no plan.

    Ties are left out, because the version 3 reader does not recognise a correct zero change.
    """
    chat = row["messages"]
    if not str(meta["lineage"]).startswith("cards-") or len(chat) != 4:
        return None
    target = json.loads(corpus.unwrap(chat[1]["content"]))
    who, a, b = target["selection"]
    rows = [m.groups() for m in map(_LINE.fullmatch, chat[0]["content"].splitlines()) if m]
    first, last = (next(r for r in rows if r[0] == who and r[1] == k) for k in (a, b))
    valid = first[5:] == last[5:]
    if (target["action"] == "change") != valid or first[3] == last[3]:
        return None
    axis = "device" if len({r[6] for r in rows}) > 1 else "protocol"
    final = chat[3]["content"].rsplit("Final: ", 1)[1]
    case = claims.Case(
        family=meta["family"],
        subject=who,
        ids=(a, b),
        readings=(first[3], last[3]),
        unit=first[4],
        axis=axis,
        endpoint=final if valid else None,
        others=tuple(r[3] for r in rows if r is not first and r is not last),
    )
    if not claims_v4.grade(case, chat[3]["content"], "eos")["correct"]:
        raise ValueError("a corpus lesson fails its own reference")
    shown = World(str(meta["lineage"]), chat[0]["content"], "", case, chat[2]["content"])
    return Lesson(shown, tuple(chat[:3]), found["state"], tuple(found["updates"]))


def matched(
    rows: Sequence[Row], meta: Sequence[Row], seen: exposure.Exposure
) -> list[tuple[Lesson, Lesson]]:
    """One used and one unused lesson for each family and answer, where both exist."""
    pools: dict[tuple[str, bool, str], list[Lesson]] = {}
    for row, m in zip(rows, meta, strict=True):
        found = lesson(row, m, seen.of(row, str(m["lineage"])))
        if found is not None:
            key = (found.world.lineage, found.world.valid, found.state)
            pools.setdefault(key, []).append(found)
    pairs = []
    for name, valid in product(TASKS, (True, False)):
        used, unused = (
            sorted(
                pools.get((f"cards-{name}", valid, s), []),
                key=lambda x: sha256(x.world.text.encode()),
            )
            for s in (exposure.EXACT, exposure.RELATED)
        )
        if used and unused:
            pairs.append((used[0], unused[0]))
    return pairs


# ------------------------------------------------------------------ the frozen panel


@dataclass(frozen=True, slots=True)
class Panel:
    """Every world of the study, with the recorded authority receipts. A worker never edits it."""

    worlds: tuple[World, ...]
    lessons: tuple[tuple[Lesson, Lesson], ...]

    @property
    def raw(self) -> bytes:
        return canonical(asdict(self))

    @classmethod
    def load(cls, raw: bytes, expected: str) -> Panel:
        if sha256(raw) != expected:
            raise ValueError("another panel")

        def shown(d: Row) -> World:
            case: dict[str, Any] = {
                k: tuple(v) if isinstance(v, list) else v for k, v in d["case"].items()
            }
            return World(**{**d, "case": claims.Case(**case)})

        def taught(d: Row) -> Lesson:
            return Lesson(shown(d["world"]), tuple(d["history"]), d["state"], tuple(d["updates"]))

        d = json.loads(raw)
        return cls(
            tuple(map(shown, d["worlds"])),
            tuple((taught(a), taught(b)) for a, b in d["lessons"]),
        )


def build(
    families: Sequence[str] = tuple(TASKS),
    lessons: Sequence[tuple[Lesson, Lesson]] = (),
    workers: int = 4,
) -> Panel:
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(family, families))
    return Panel(tuple(w for part in parts for w in part), tuple(lessons))


def numbers(text: str) -> set[tuple[str, str]]:
    """(value, unit) of every table reading in either prompt style."""
    found = {(m[4], m[5]) for m in map(_LINE.fullmatch, text.splitlines()) if m}
    for line in text.splitlines():
        if line.startswith("[{"):
            found |= {(str(r["value"]), str(r["unit"])) for r in json.loads(line)}
    return found


def crossover(panel: Panel, texts: Sequence[str]) -> list[str]:
    """Fresh prompts or readings that an earlier text already holds. This must be empty."""
    seen = set(texts)
    known = {(float(v), u) for text in texts for v, u in numbers(text)}
    problems = []
    for w in panel.worlds:
        if w.text in seen or w.native in seen:
            problems.append(f"prompt: {w.lineage}")
        problems += [
            f"reading {v} {u}: {w.lineage}" for v, u in numbers(w.text) if (float(v), u) in known
        ]
    return sorted(set(problems))
