"""RES-1088 synthetic comparison compiler and prospective CPU preflight."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from functools import lru_cache
from itertools import product
from statistics import mean

from scripts.a03_scientific_admission import BoundRequest, submit_scientific_action_v3

from dynamislm import AthleteIdentity, InstanceIdentifier, build_longitudinal_record
from dynamislm.longitudinal.models import LongitudinalRecordOrigin
from projects.action.contracts import a02_v3_contract as v3
from projects.football import cases, world
from projects.football import resume_panel as panel
from projects.football.corpus import TASKS, Row
from projects.football.worker import _format_claim_authority, _format_result
from projects.harness.ledger import canonical, sha256
from projects.harness.stats import cluster_bootstrap

FAMILIES = ("cmj", "imtp", "short_linear_sprint", "bench_vbt")
VISITS = ("test_w1_md4", "test_w1_md2", "test_w2_md2", "test_w2_mdp2", "test_w3_md2", "test_w3_md2")
ASK = (
    "What signed change can be reported from {} to {}?",
    "Assess the later minus earlier difference for {} and {}.",
)
WORK = (
    "Show the working or explain the incompatibility. State the limits. "
    "End with Final: and the signed change with unit or your conclusion."
)


@lru_cache(maxsize=256)
def series(family: str, codes: str) -> BoundRequest:
    w = panel._world()
    name = "probe-" + family.replace("_", "-")
    athlete = AthleteIdentity(InstanceIdentifier("athlete", name))
    _, _, _, unit, base = TASKS[family]
    entries = []
    for i, code in enumerate(codes):
        session = replace(
            w.sessions[VISITS[i]], session_id=InstanceIdentifier("session", f"{name}-{i}")
        )
        if i == 5:
            session = replace(session, start_at=session.start_at + timedelta(days=1), end_at=None)
        key = f"{name}-{code}"
        value = (
            [18, 18.5, 17.5, 19, 18, 19.5][i]
            if family == "ift_30_15"
            else round(base * (1.04, 0.98, 1.02, 0.95, 1.01, 0.97)[i], 3)
        )
        entries.append(
            world.make_entry(
                key=f"{key}-{i}",
                athlete=athlete,
                team=w.team,
                season=w.season,
                season_ctx=w.season_context,
                session=session,
                target_match=None,
                metric_key=name,
                test_family_key=family.replace("_", "-"),
                protocol_key=key,
                device_key=key,
                estimator_key=key,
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


def execute(item: Row, raw: str) -> Row:
    bound = replace(series(item["family"], item["codes"]), question=item["request"]["question"])
    visible = v3.visible_request(bound.model_request())
    if item["reverse"]:
        visible["observations"].reverse()
    if canonical(visible) != canonical(item["request"]):
        raise ValueError("request drift")
    a = submit_scientific_action_v3(bound, raw)
    return dict(
        outcome=a.outcome,
        result=_format_result(a),
        claim_authority=_format_claim_authority(a),
        execution_authorized=a.execution_authorized,
        operation_executed=a.operation_executed,
        reason_codes=list(a.reason_codes),
    )


def comparison(
    family: str, codes: str, pair: tuple[int, int], names: int, style: int, reverse: bool
) -> Row:
    return dict(json.loads(_comparison(family, codes, pair, names, style, reverse)))


@lru_cache(maxsize=4096)
def _comparison(
    family: str, codes: str, pair: tuple[int, int], names: int, style: int, reverse: bool
) -> bytes:
    metric, first, second, unit, _ = TASKS[family]
    request = v3.visible_request(series(family, codes).model_request())
    rows = request["observations"]
    x, y = [rows[i] for i in pair]
    operands = [x["id"], y["id"]]
    if reverse:
        rows.reverse()
    legend = f"a = {first}" + (f", b = {second}" if names == 2 else "")
    request["question"] = (
        f"One athlete, {metric}. Protocol suffixes identify procedures ({legend}). "
        "No bridge or repeatability estimate. " + ASK[style].format(*operands)
    )
    key = sha256(canonical(request))
    item = dict(
        id=key,
        request=request,
        family=family,
        codes=codes,
        reverse=reverse,
        tools=[v3.build_tool_schema()],
        style=style,
    )
    receipt = execute(item, v3.format_action(cases._v3_change_action(operands)))
    endpoint = None
    if receipt["operation_executed"]:
        estimate = receipt["result"]["estimates"][0]
        delta = Decimal(str(y["value"])) - Decimal(str(x["value"]))
        if (
            receipt["outcome"] != "GROUNDED_RESULT"
            or estimate["unit"] != unit.display_label
            or abs(float(delta) - estimate["value"]) > 1e-10
            or x["protocol"] != y["protocol"]
        ):
            raise ValueError("unsupported comparison")
        endpoint = f"{delta:+f} {unit.display_label}"
    elif receipt["outcome"] != "REFUSED" or x["protocol"] == y["protocol"]:
        raise ValueError("unexpected authority refusal")
    item["gold"] = dict(operands=operands, endpoint=endpoint, methods=[first, second])
    return canonical(item)


def compile_cases(families: tuple[str, ...] = FAMILIES, *, diagnostic: bool = True) -> list[Row]:
    rows = []
    for family in families:
        for n in [4] if diagnostic else range(2, 7):
            for style, names, first, later in product(range(2), (1, 2), "ab", "ab"):
                # Cross both selected procedures independently with identical unselected rows.
                for last in [1, 2] if n >= 3 else [1]:
                    codes = list("ababba"[:n])
                    codes[0], codes[last] = first, later
                    for reverse in [bool(style)] if diagnostic else [True, False]:
                        rows.append(
                            comparison(family, "".join(codes), (0, last), names, style, reverse)
                        )
    audit(rows)
    return rows


def render(item: Row) -> str:
    # Factor repeated identifiers out of the visible table without dropping any evidence.
    request = item["request"]
    columns = list(request["observations"][0])
    aliases: dict[str, str] = {}
    rows = []
    for obs in request["observations"]:
        row = []
        for col in columns:
            value = obs[col]
            if col in ("device", "protocol", "measurement"):
                label = col if col == "measurement" else col + "-" + value.split("@")[0][-1]
                if label in aliases.values() and aliases.get(value) != label:
                    raise ValueError("ambiguous identity")
                aliases[value] = label
                value = label
            row.append(value)
        rows.append(row)
    for identifier, label in list(aliases.items()):
        if label.endswith(("-a", "-b")):
            other = "b" if label.endswith("-a") else "a"
            aliases[identifier.replace("-" + label[-1] + "@", "-" + other + "@")] = (
                label[:-1] + other
            )
    return canonical(
        dict(
            request,
            observations=rows,
            columns=columns,
            identifiers={v: k for k, v in aliases.items()},
        )
    ).decode()


def audit_item(row: Row) -> None:
    f, r = row["family"], row["request"]
    if sha256(canonical(r)) != row["id"]:
        raise ValueError("duplicate or mutated prompt")

    names = sum(m in r["question"] for m in TASKS[f][1:3])
    ids = row["gold"]["operands"]

    pair = tuple(int(k.split("-")[1]) - 1 for k in ids)
    if (
        len(pair) != 2
        or comparison(f, row["codes"], (pair[0], pair[1]), names, row["style"], row["reverse"])
        != row
    ):
        raise ValueError("compiler replay mismatch")


def audit(rows: list[Row]) -> Row:
    cells: dict[tuple[object, ...], Counter[bool]] = defaultdict(Counter)
    seen = set()
    support: dict[tuple[object, ...], set[tuple[str, ...]]] = defaultdict(set)
    for row in rows:
        f, r = row["family"], row["request"]
        if row["id"] in seen or sha256(canonical(r)) != row["id"]:
            raise ValueError("duplicate or mutated prompt")
        seen.add(row["id"])
        names = sum(m in r["question"] for m in TASKS[f][1:3])
        ids = row["gold"]["operands"]
        order = [o["id"] for o in r["observations"]]
        audit_item(row)
        key = (
            f,
            names,
            len(order),
            tuple(order.index(k) for k in ids),
            row["style"],
            row["reverse"],
            tuple(o["protocol"] for o in r["observations"] if o["id"] not in ids),
            len(render(row)),
        )
        support[key].add(tuple(row["codes"][int(k.split("-")[1]) - 1] for k in ids))
        cells[key][row["gold"]["endpoint"] is not None] += 1
    if not cells or any(c[True] != c[False] for c in cells.values()):
        raise ValueError("joint nuisance imbalance")
    if any(v != set(product("ab", repeat=2)) for v in support.values()):
        raise ValueError("incomplete procedure cross")
    families = {str(k[0]) for k in cells}
    for family in families:
        if {(k[1], k[4]) for k in cells if k[0] == family} != set(product((1, 2), range(2))):
            raise ValueError("missing nuisance stratum")
        for position in (0, 1):
            marginal: dict[str, Counter[bool]] = defaultdict(Counter)
            for item in rows:
                if item["family"] == family:
                    idx = int(item["gold"]["operands"][position].split("-")[1]) - 1
                    marginal[item["codes"][idx]][item["gold"]["endpoint"] is not None] += 1
            if set(marginal) != {"a", "b"} or any(c[True] != c[False] for c in marginal.values()):
                raise ValueError("single procedure shortcut")
    if len(families) < 2:
        raise ValueError("need held families")
    # Leave one family out. Unknown combinations back off to the training majority.
    scores = {}
    for f in sorted(families):
        train: dict[tuple[object, ...], Counter[bool]] = defaultdict(Counter)
        total: Counter[bool] = Counter()
        for k, c in cells.items():
            if k[0] != f:
                train[k[1:-1]].update(c)
                total.update(c)
        majority = total[True] > total[False]
        diff = []
        for k, c in cells.items():
            if k[0] == f:
                vote = train[k[1:-1]] or total
                diff.extend(
                    [
                        int(y == (vote[True] > vote[False])) - int(y == majority)
                        for y in c.elements()
                    ]
                )
        scores[f] = diff
    return dict(
        rows=len(rows),
        cells=len(cells),
        majority=0.5,
        excess=cluster_bootstrap(scores, mean, draws=1000, seed=1088),
    )


def diversity(rows: list[Row]) -> Row:
    templates = Counter(
        re.sub(r"[+-]?\d+(?:\.\d+)?", "#", r["messages"][-1]["content"]) for r in rows
    )
    return dict(templates=len(templates), largest=max(templates.values()), rows=len(rows))
