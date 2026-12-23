"""RES-965 visible-evidence scoring. Focus responses have no full-answer score."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from projects.reason import decision_probe as experiment
from projects.reason import native_diagnostic, native_response
from projects.reason.conversation import verified_evaluation as v2
from projects.reason.conversation.core import Number
from projects.reason.conversation.recovery_pilot import _generation_usage, _json
from projects.reason.decision_cases import Decision, probe
from projects.reason.evaluation_statistics import _cluster_bootstrap_ci
from projects.reason.experiment_ledger import publish, read_bytes
from projects.reason.pilot_run import Ledger
from projects.reason.supervision import _outside_repository

VERSION = "reason-decision-evaluator/1.0.0"
AXES = (
    "decision",
    "sufficiency",
    "grounding",
    "applicability",
    "comparability",
    "uncertainty",
    "claim",
    "limitation",
    "mathematics",
    "role",
)
type Row = dict[str, Any]


def packet(row: Row, d: Decision) -> Row:
    output = row["output"]
    key = v2.digest([VERSION, row["arm"], row["id"]])
    data = dict(
        question=row["question"],
        text=output["text"],
        complete=output["complete"],
        reference=d.case.item.solution,
        decision=d.decision.statement,
        missing=d.missing,
        number=asdict(d.case.item.numbers[0]) if row["arm"] != "B" else None,
    )
    return dict(key=key, binding=v2.digest([key, data]), **data)


def quantity(
    quote: str, wanted: Number, bound: int | None = None, direction: str = ""
) -> bool | None:
    if wanted.unit != "kPa":
        return native_diagnostic.check_number(quote, wanted, bound, direction)
    match = re.fullmatch(r"([+-]?\d{1,8}(?:\.\d{1,6})?)\s*(kPa|Pa)\.?", v2._normalized(quote))
    if not match or bound is not None:
        return None
    pressure = Fraction(match[1]) / (1000 if match[2] == "Pa" else 1)
    return abs(pressure - Fraction(str(wanted.value))) <= Fraction(str(wanted.tolerance))


def score(row: Row, d: Decision, reviews: dict[str, Row]) -> Row:
    output = row["output"]
    focused = row["arm"] == "B"
    complete = bool(output and output["complete"])
    result: Row = dict(
        arm=row["arm"],
        id=row["id"],
        family=row["family"],
        pair=row["pair"],
        complete=complete,
        decision=None,
        joint=None,
        severe=None,
        needs_partial=bool(d.missing),
        axes={},
        ambiguous=None,
    )
    if output and not complete:
        result.update(decision=False, joint=None if focused else False)
    if not output:
        return result
    p = packet(row, d)
    review = reviews.get(p["key"])
    result.update(key=p["key"], binding=p["binding"])
    if not review:
        return result
    text = output["text"]
    axes = review["axes"]
    if (
        review["binding"] != p["binding"]
        or not review["reviewer"].strip()
        or not review["reason"].strip()
        or not review["spans"]
        or set(axes) != set(AXES)
        or set(axes.values()) - {"pass", "fail", "unknown", "na"}
        or type(review["severe"]) is not bool
        or type(review["ambiguous"]) is not bool
    ):
        raise ValueError("invalid or unbound scientific review")
    for span in review["spans"]:
        v2._quote(text, span["start"], span["quote"])
    required = {"decision", "sufficiency", "grounding", "applicability", "claim"}
    if not focused:
        required.update(("role", "mathematics"))
        if d.missing:
            required.add("limitation")
    if any(axes[k] == "na" for k in required):
        raise ValueError("required science check waived")
    checks = native_response.arithmetic(text)
    errors = native_diagnostic._unit_errors(text)
    result.update(
        severe=review["severe"],
        ambiguous=review["ambiguous"],
        axes=axes,
        review=review,
        arithmetic=checks,
        unit_errors=errors,
    )
    if review["ambiguous"]:
        return result
    result["decision"] = (
        False if not complete else {"pass": True, "fail": False, "unknown": None}[axes["decision"]]
    )
    if focused:
        if review.get("number"):
            raise ValueError("no numerical target for isolated decision")
        return result
    numeric = None
    if review.get("number"):
        ev = review["number"]
        quote = native_diagnostic.reviewed_quantity(text, ev)
        direction = ""
        if "forward push supplies +" in d.observations:
            direction = "forward"
        elif "upward speed" in d.observations:
            direction = "upward"
        numeric = quantity(quote, d.case.item.numbers[0], ev.get("bound"), direction)
    result["numeric"] = numeric
    if (
        not complete
        or review["severe"]
        or "fail" in axes.values()
        or numeric is False
        or errors
        or any(not a["consistent"] for a in checks)
    ):
        result["joint"] = False
    elif numeric is True and "unknown" not in axes.values():
        result["joint"] = True
    return result


def mechanism(group: dict[str, Row]) -> str:
    if any(r["ambiguous"] for r in group.values()):
        return "H4"
    a, b, c = (group[k]["decision"] for k in ("A1", "A2", "B"))
    if None in (a, b, c) or not all(r["complete"] for r in group.values()):
        return "unresolved"
    if a != b:
        return "H1"
    if not a:
        return "H2" if c else "H3"
    return "both-native"


def _bounds(values: list[bool | None]) -> list[int]:
    return [values.count(True), len(values) - values.count(False)]


def summarize(rows: list[Row]) -> Row:
    groups: dict[str, dict[str, Row]] = defaultdict(dict)
    for row in rows:
        groups[row["id"]][row["arm"]] = row
    if (
        len(rows) != 72
        or len(groups) != 24
        or any(set(g) != {"A1", "A2", "B"} for g in groups.values())
    ):
        raise ValueError("incomplete registered matrix")
    arms = {}
    for arm in ("A1", "A2", "B"):
        cohort = [g[arm] for g in groups.values()]
        families = sorted({r["family"] for r in cohort})
        pairs = [[r for r in cohort if r["family"] == f] for f in families]
        if len(pairs) != 12 or any(len(g) != 2 or len({r["pair"] for r in g}) != 1 for g in pairs):
            raise ValueError("invalid matched families")
        arm_report: Row = dict(
            delivered=sum(r["complete"] for r in cohort),
            severe=_bounds([r["severe"] for r in cohort]),
            axes={a: Counter(r["axes"].get(a, "missing") for r in cohort) for a in AXES},
        )
        if arm != "B":
            arm_report["partial_required"] = Counter(
                r["axes"].get("limitation", "missing") for r in cohort if r["needs_partial"]
            )
            arm_report["complete_answer_required"] = Counter(
                r["axes"].get("limitation", "missing") for r in cohort if not r["needs_partial"]
            )
            arm_report["numeric"] = _bounds([r.get("numeric") for r in cohort])
        for key in ("decision",) if arm == "B" else ("decision", "joint"):
            arm_report[key] = _bounds([r[key] for r in cohort])
            arm_report[key + "_pairs"] = _bounds(
                [
                    False
                    if any(r[key] is False for r in g)
                    else True
                    if all(r[key] is True for r in g)
                    else None
                    for g in pairs
                ]
            )
            arm_report[key + "_families"] = {
                f: _bounds([r[key] for r in g]) for f, g in zip(families, pairs, strict=True)
            }
        arms[arm] = arm_report
    contrasts = {}
    for metric in ("decision", "joint"):
        samples = [(g["A1"][metric], g["A2"][metric]) for g in groups.values()]
        effects: dict[str, list[float]] = defaultdict(list)
        for g, (x, y) in zip(groups.values(), samples, strict=True):
            if None not in (x, y):
                effects[g["A1"]["family"]].append(int(y) - int(x))
        contrasts[metric] = dict(
            any_native=_bounds(
                [True if True in p else None if None in p else False for p in samples]
            ),
            both_native=_bounds(
                [False if False in p else None if None in p else True for p in samples]
            ),
            first_only=samples.count((True, False)),
            second_only=samples.count((False, True)),
            delta_ci95=_cluster_bootstrap_ci(effects, 2000, 965) if effects else None,
        )
    return dict(
        version=VERSION,
        arms=arms,
        native=contrasts,
        patterns={k: mechanism(v) for k, v in groups.items()},
        decision_pass_joint_fail=[
            (r["arm"], r["id"]) for r in rows if r["decision"] is True and r["joint"] is False
        ],
    )


def _unique(items: list[tuple[str, Any]]) -> Row:
    if len(dict(items)) != len(items):
        raise ValueError("duplicate review key or field")
    return dict(items)


def evaluate(root: Path, plan: str, review_path: Path | None) -> Row:
    _outside_repository(root, experiment.ROOT)
    slots = experiment.replay(root, plan)
    cases = {d.case.id: d for d in probe()}
    packets = sorted(
        (packet(s, cases[s["id"]]) for s in slots if s["output"]), key=lambda x: x["key"]
    )
    publish(root / "packets.json", _json(packets))
    reviews = json.loads(read_bytes(review_path), object_pairs_hook=_unique) if review_path else {}
    if set(reviews) - {p["key"] for p in packets}:
        raise ValueError("unknown review key")
    results = [score(s, cases[s["id"]], reviews) for s in slots]
    summary = summarize(results)
    summary["generation"] = _generation_usage(
        [dict(job=s["arm"], output=s["output"]) for s in slots]
    )
    ledger = Ledger(root / "ledger.jsonl")
    (release,) = ledger.of("released")
    (allocation,) = ledger.of("allocation")
    summary.update(
        plan=plan,
        packets_sha256=v2.digest(packets),
        reviews_sha256=v2.digest(reviews),
        ledger_head=ledger.head,
        allocated_seconds=release["elapsed_seconds"],
        balance_delta_cu=round(allocation["before"]["balance"] - release["after"]["balance"], 4),
    )
    if review_path:
        publish(
            root / f"grades-{summary['reviews_sha256']}.json",
            _json(dict(summary=summary, rows=results)),
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--root", type=Path, default=experiment.RUN)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.plan, args.review), indent=2))
