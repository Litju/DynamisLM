"""V2.3 synthetic measurement worlds and the host's exact-pair controller."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import lru_cache
from itertools import combinations, product

from scripts.a03_scientific_admission import BoundRequest, submit_scientific_action_v3

from dynamislm import AthleteIdentity, InstanceIdentifier, build_longitudinal_record
from dynamislm.longitudinal.models import LongitudinalRecordOrigin
from projects.action.contracts import a02_v3_contract as v3
from projects.football import cases, recovery, resume_panel, world
from projects.football.corpus import TASKS, Row
from projects.football.integrated_decisions import unique
from projects.football.worker import _format_claim_authority, _format_result
from projects.harness.ledger import canonical, sha256


@dataclass(frozen=True)
class Cell:
    family: str
    held: bool
    permutation: int
    request: int
    wording: int
    sign: int
    distractor: int
    axis: str
    codes: str
    subject: str
    rival_visit: int

    @property
    def pair(self) -> tuple[int, int]:
        return (((1, 4), (2, 3)) if self.held else ((0, 1), (2, 3)))[self.request]

    @property
    def lineage(self) -> str:
        return ("registry-" if self.held else "cards-") + self.family


def grid(held: bool) -> Iterator[Cell]:
    for family in TASKS:
        for values in product(
            range(2),
            range(2),
            range(2),
            (-1, 1, 0),
            range(2),
            ("device", "protocol"),
            ("aa", "ab", "ba", "bb"),
            ("Cedar", "Birch"),
            range(2),
        ):
            yield Cell(family, held, *values)


@lru_cache(maxsize=512)
def sources(c: Cell) -> tuple[BoundRequest, float]:
    w = resume_panel._world()
    _, _, _, unit, base = TASKS[c.family]
    name = c.lineage.replace("_", "-") + "-" + c.subject.lower()
    athlete = AthleteIdentity(InstanceIdentifier("athlete", name))
    # Golomb rulers separate every absolute pair difference, including the other athlete.
    marks = [12, 4, 0, 17, 10, 1] if c.held else [4, 9, 0, 11, 1]
    i, j = c.pair
    if c.sign < 0:
        marks[i], marks[j] = marks[j], marks[i]
    elif c.sign == 0:
        marks[j] = marks[i]
    step = Decimal("0.5") if c.family == "ift_30_15" else Decimal(str(round(base / 100, 3)))
    values = [float(Decimal(str(base)) + step * (m - 5)) for m in marks]
    if (
        c.sign
        and len({abs(Decimal(str(x)) - Decimal(str(y))) for x, y in combinations(values, 2)})
        != len(values) * (len(values) - 1) // 2
    ):
        raise ValueError("ambiguous pair")
    codes = ["a", "b", "a", "b", "a", "b"]
    codes[i], codes[j] = tuple(c.codes)
    other = next(k for k in range(len(marks) - 1) if k not in c.pair)
    codes[other] = "ab"[c.distractor]
    codes[next(k for k in range(len(marks) - 1) if k not in (*c.pair, other))] = "b"
    entries = []
    for k, value in enumerate(values[:-1]):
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
    return cases._bound("", entries, (record,)), values[-1]


def observations(c: Cell) -> list[Row]:
    bound, other = sources(c)
    rows = bound.model_request()["observations"]
    aliases = "JXKWP" if c.held else "QTSR"
    for alias, row in zip(aliases, rows, strict=True):
        row.update(id=alias, subject=c.subject)
        for key in ("device", "protocol"):
            row[key] = row[key].split("@")[0][-1]
        del row["measurement"]
    rival = "Cedar" if c.subject == "Birch" else "Birch"
    rows.append(
        dict(rows[c.pair[c.rival_visit]], subject=rival, value=other, protocol="a", device="a")
    )
    order = (
        ((4, 0, 5, 2, 1, 3), (3, 5, 1, 2, 4, 0)) if c.held else ((0, 4, 1, 3, 2), (2, 3, 1, 4, 0))
    )
    return [rows[k] for k in order[c.permutation]]


def selection(c: Cell) -> list[str]:
    rows = sorted(
        (r for r in observations(c) if r["subject"] == c.subject), key=lambda r: r["date"]
    )
    return [c.subject, *(rows[k]["id"] for k in c.pair)]


@lru_cache(maxsize=1024)
def _receipt(c: Cell) -> bytes:
    bound, _ = sources(c)
    ids = [f"observation-{k + 1}" for k in c.pair]
    result = submit_scientific_action_v3(bound, v3.format_action(cases._v3_change_action(ids)))
    receipt = dict(
        selection=selection(c),
        outcome=result.outcome,
        result=_format_result(result),
        claims=_format_claim_authority(result),
        reasons=list(result.reason_codes),
        executed=result.operation_executed,
    )
    valid = c.codes[0] == c.codes[1]
    if result.operation_executed != valid or result.outcome != (
        "GROUNDED_RESULT" if valid else "REFUSED"
    ):
        raise ValueError(("unexpected authority", c, receipt))
    return canonical(receipt)


def authority(c: Cell) -> Row:
    return dict(json.loads(_receipt(c)))


def item(c: Cell) -> Row:
    rows = observations(c)
    who, a, b = selection(c)
    selected = [next(r for r in rows if r["subject"] == who and r["id"] == key) for key in (a, b)]
    x, y = selected
    receipt = authority(c)
    endpoint = None
    if receipt["executed"]:
        est = receipt["result"]["estimates"][0]
        delta = Decimal(str(y["value"])) - Decimal(str(x["value"]))
        if (
            x["date"] >= y["date"]
            or est["unit"] != x["unit"]
            or abs(est["value"] - float(delta)) > 1e-10
        ):
            raise ValueError("receipt mismatch")
        endpoint = f"{delta:+f} {x['unit']}"
    return dict(
        id=sha256(canonical(vars(c))),
        family=c.family,
        request=dict(observations=selected),
        gold=dict(operands=[a, b], methods=list(TASKS[c.family][1:3]), endpoint=endpoint),
    )


def intent(c: Cell, action: str) -> str:
    return canonical(dict(action=action, selection=selection(c))).decode()


def dispatch(c: Cell, raw: str, stop: str = "eos") -> Row:
    try:
        obj = json.loads(raw, object_pairs_hook=unique)
    except ValueError:
        obj = None
    result = dict(raw=raw, stop=stop, receipt=None, blocked=True, repairable=False, decision=None)
    if stop != "eos":
        return result
    if (
        not isinstance(obj, dict)
        or set(obj) != {"action", "selection"}
        or obj["action"] not in ("change", "decline")
    ):
        return dict(result, repairable=True)
    result["decision"] = obj["action"]
    if obj["selection"] != selection(c):
        return result
    if obj["action"] == "decline":
        return dict(result, blocked=False)
    receipt = authority(c)
    return dict(result, receipt=receipt, blocked=not receipt["executed"])


def sample(held: bool) -> Iterator[Cell]:
    """Freeze complete procedure quartets, with a separate zero-change stratum."""
    for index, family in enumerate(TASKS):
        for i in range(10):
            p, q, r = i % 2, (i // 2) % 2, (i // 4) % 2
            # Orthogonal binary columns in TRAIN. Single-factor perturbations in validation.
            bits: tuple[int, ...] = (p, q, r, p ^ q, p ^ r, q ^ r, p ^ q ^ r)
            if held:
                bits = tuple(int(i == j) ^ ((index + j) % 2) for j in range(7))
                if i == 9:
                    bits = tuple(1 - x for x in bits)
            order, request, style, rival_visit, distractor, axis, subject = bits
            for sign, codes in product((0,) if i >= 8 else (1, -1), ("aa", "ab", "ba", "bb")):
                yield Cell(
                    family,
                    held,
                    order,
                    request,
                    style,
                    sign,
                    distractor,
                    ("protocol", "device")[axis],
                    codes,
                    ("Cedar", "Birch")[subject],
                    rival_visit,
                )
