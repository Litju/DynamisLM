"""Read-only RES-960 source replay and private RES-948 retrospective ledger."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from typing import Any

from projects.reason import native_diagnostic as diagnostic
from projects.reason import native_response as native
from projects.reason.conversation import recovery_colab, recovery_curriculum
from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.conversation.verified_evaluation import _quote, digest
from projects.reason.evaluation_statistics import _cluster_bootstrap_ci
from projects.reason.experiment_ledger import publish, read_bytes
from projects.reason.pilot_run import Ledger
from projects.reason.supervision import _outside_repository

VERSION = "reason-native-retrospective/1.0.0"
_PLAN = "0fa3b4b5a0790fcfee02f7678d34fe4fd8f40cfeba9a689e6893c1f43b83e6a0"
_LEDGER = "890e5ebc1216aa9c27b7302b1331ffe8dbf08c41fa8b05e549c48883e4c00f97"
_SELECTION = "a98b0c74ac7c99dc6ec6aa75b750150bab9c43ffcf8403b788c9425df9fcfbc8"
_REVIEW = "49ea50a04fa64c6b26ef3023fc3b86c1211ea90a2cc4d3afc18b98d06e0d7791"
_REPORT = "d71e61490661faebbed003d7e2268c5811f1a9c9439fb5a4592b24315e635c17"
_BLIND = "2ccdd4cbde9c60a4adda655a03bf055cea4a84539a679620db10f1d5a792ba59"
_CROSSCHECK = "a1a55ceff738c6ff7927975d337920e7e1c2d5665a31df8b48d9d71b0bb5b858"
type Row = dict[str, Any]


def _checked(path: Path, expected: str) -> bytes:
    raw = read_bytes(path)
    if pilot._sha(raw) != expected:
        raise ValueError(f"historical bytes differ for {path.name}")
    return raw


def archive(history: Path) -> tuple[list[Row], Row, Row]:
    plans = {pilot._sha(read_bytes(f)): f.parent for f in history.glob("*/plan.json")}
    root = plans[_PLAN]
    plan = json.loads(_checked(root / "plan.json", _PLAN))
    if plan["source_sha256"] != pilot.source_binding():
        raise ValueError("archived conversation implementation differs")
    carried = plan["carried"]
    while carried:
        prior = plans[carried["plan"]]
        if pilot.carried_use(prior) != carried:
            raise ValueError("broken allocation or stage chain")
        carried = json.loads(read_bytes(prior / "plan.json")).get("carried")
    _checked(root / "ledger.jsonl", _LEDGER)
    ledger = Ledger(root / "ledger.jsonl")
    for artifact in ledger.of("artifact"):
        _checked(root / artifact["name"], artifact["sha256"])
    _checked(root / "selection-verdicts.json", _SELECTION)
    # Reconstruct the comparison-only tar in a scratch tree. The GPU already had the adapter.
    with tempfile.TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        for name in (
            *plan["carried"]["calibration"],
            "select-B.jsonl",
            "select-C.jsonl",
            "selection-verdicts.json",
            "checkpoint.tar",
            "ledger.jsonl",
        ):
            shutil.copyfile(root / name, tmp / name)
        bundle = recovery_colab._bundle(tmp, "comparison", ledger, None, checkpoint_on_vm=True)
        if not ledger.of(
            "dispatch", stage="comparison", attempt=0, payload_sha256=pilot._sha(bundle)
        ) or read_bytes(tmp / "selection.json") != read_bytes(root / "selection.json"):
            raise ValueError("comparison payload or screening differs")
    raw = _checked(root / f"comparison-review-{_REVIEW}.json", _REVIEW)
    rows = pilot.read_review(root, "comparison", raw)
    report = pilot.comparison(rows)
    released = ledger.of("released")
    before = plan["carried"]
    report.update(
        resource_receipts=released,
        allocations=before["allocations"] + len(ledger.of("allocation")),
        allocated_seconds=round(
            before["elapsed_seconds"] + sum(x["elapsed_seconds"] for x in released), 3
        ),
        observed_balance_decrease_cu=round(
            before["initial_balance"] - released[-1]["after"]["balance"], 4
        ),
    )
    if pilot._json(report) != _checked(root / f"comparison-report-{_REVIEW}.json", _REPORT):
        raise ValueError("historical scores or resource receipts do not replay")
    split = plan["cpu_split_audit"]["splits"]["comparison"]
    jobs = plan["stages"]["comparison"]
    cases = pilot.cases()["comparison"]
    if (
        len(cases) != split["rows"]
        or sorted({c.family for c in cases}) != split["families"]
        or jobs != [asdict(job) for job in pilot.jobs("comparison", jobs[0]["budget"])]
        or len({r["key"] for r in rows}) != len(jobs) * len(cases)
        or any(r["output"] is None or cases[r["output"]["position"]] != r["case"] for r in rows)
    ):
        raise ValueError("registered slots or positions differ")
    return rows, json.loads(raw), plan


def _counts(group: list[Row]) -> Row:
    counts = Counter(tag for r in group for tag in r["diagnostic"]["tags"])
    return dict(
        registered=len(group),
        joint=sum(r["diagnostic"]["joint"] is True for r in group),
        unknown=sum(r["diagnostic"]["joint"] is None for r in group),
        severe=sum(r["diagnostic"]["severe"] is True for r in group),
        tags={k: dict(count=v, rate=v / len(group)) for k, v in counts.items()},
        overlap=Counter(
            "+".join(tags)
            for r in group
            for tags in combinations(sorted(r["diagnostic"]["tags"]), 2)
        ),
        primary=Counter(r["diagnostic"]["primary"] for r in group),
        repairability=Counter(r["diagnostic"]["repair"] for r in group),
    )


def summarize(rows: list[Row]) -> Row:
    families: dict[str, list[Row]] = defaultdict(list)
    pairs: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        families[r["family"]].append(r)
        pairs[r["pair"]].append(r)
    if any(
        len(v) != 2 or {r["branch"] for r in v} != {"base", "counterfactual"}
        for v in pairs.values()
    ):
        raise ValueError("incomplete registered pair")
    changes = {}
    for mode in ("verify", "repair"):
        transitions: Counter[str] = Counter()
        effects: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            x = r[mode]
            if x["raw"] != r["verify"]["raw"] or x["changed"] != (x["raw"] != x["answer"]):
                raise ValueError("inconsistent raw or intervention receipt")
            before = r["diagnostic"]
            # Only byte-identical answers can inherit the blind scientific assessment.
            if x["changed"]:
                raise ValueError("changed reply requires independent blinded regrade")
            after = r["outcomes"][mode]
            if after != {k: before[k] for k in ("joint", "severe")}:
                raise ValueError("annotation cannot change correctness")
            transitions["unchanged"] += not x["changed"]
            transitions["eligible"] += x["eligible"]
            transitions["executed"] += x["changed"]
            transitions["valid_repairs"] += x["changed"] and x["endpoint"] == "verified"
            transitions["invalid_repairs"] += x["changed"] and x["endpoint"] != "verified"
            transitions["incremental_severe"] += (
                after["severe"] is True and before["severe"] is False
            )
            transitions["correct_to_wrong"] += before["joint"] is True and after["joint"] is False
            transitions["wrong_to_correct"] += before["joint"] is False and after["joint"] is True
            transitions["unsupported"] += x["endpoint"] == "unresolved"
            transitions["with_arithmetic"] += bool(x["arithmetic"])
            transitions["grounded_substitutions"] += sum("provenance" in e for e in x["arithmetic"])
            transitions["flagged"] += any(not e["consistent"] for e in x["arithmetic"])
            if None not in (before["joint"], after["joint"]):
                effects[r["family"]].append(int(after["joint"]) - int(before["joint"]))
        changes[mode] = dict(
            registered=len(rows),
            **transitions,
            paired_delta=transitions["wrong_to_correct"] - transitions["correct_to_wrong"],
            family_ci95=_cluster_bootstrap_ci(effects, 2000, 948) if effects else None,
        )
    return _counts(rows) | dict(
        delivered=sum(r["stop"]["complete"] for r in rows),
        historical_lower=sum(r["registered_grade"]["joint"] is True for r in rows),
        historical_upper=sum(r["registered_grade"]["joint"] is not False for r in rows),
        matched_pairs=len(pairs),
        passing_pairs=sum(
            all(r["diagnostic"]["joint"] is True for r in pair) for pair in pairs.values()
        ),
        delivered_pairs=sum(all(r["stop"]["complete"] for r in pair) for pair in pairs.values()),
        corrections=[
            r["id"] for r in rows if r["registered_grade"]["joint"] != r["diagnostic"]["joint"]
        ],
        severity_changes=[
            r["id"] for r in rows if r["registered_grade"]["severe"] != r["diagnostic"]["severe"]
        ],
        treatments=changes,
        families={k: _counts(g) for k, g in families.items()},
        pairs={k: _counts(g) for k, g in pairs.items()},
    )


def run(history: Path, blind: Path, destination: Path) -> Row:
    _outside_repository(destination, pilot.ROOT)
    rows, review, plan = archive(history)
    notes = {
        k: n
        for file in sorted(blind.glob("notes-*.json"))
        for k, n in json.loads(read_bytes(file)).items()
    }
    if digest(notes) != _BLIND or set(notes) != {r["key"] for r in rows}:
        raise ValueError("blinded reread differs or is incomplete")
    followups = json.loads(read_bytes(blind / "crosscheck.json"))
    if digest(followups) != _CROSSCHECK or not followups.keys() <= notes.keys():
        raise ValueError("independent arithmetic cross-check differs")
    records = []
    timings = []
    for r in rows:
        c, key, output = r["case"], r["key"], r["output"]
        q = c.visible()["messages"][0]["content"]
        modes = {}
        for mode in ("verify", "repair"):
            start = time.perf_counter_ns()
            cpu = time.process_time_ns()
            receipt = native.verify(
                q, output["text"], complete=output["complete"], repair=mode == "repair"
            )
            timings.append(
                dict(
                    key=key,
                    arm=r["job"],
                    mode=mode,
                    cpu_ns=time.process_time_ns() - cpu,
                    elapsed_ns=time.perf_counter_ns() - start,
                )
            )
            native.replay(
                q,
                output["text"],
                complete=output["complete"],
                repair=mode == "repair",
                raw=native.serialize(receipt),
            )
            modes[mode] = receipt
        rubric = recovery_curriculum.rubric(c)
        prior = review["verdicts"][key]
        grade = diagnostic.score(rubric, output, prior, notes[key])
        followup = followups.get(key)
        if followup:
            if followup["binding"] != prior["binding"] or grade["repair"] != "exact":
                raise ValueError("cross-check does not match the arithmetic-only review")
            for span in followup["spans"]:
                _quote(output["text"], span["start"], span["quote"])
            if followup["tag"] not in grade["tags"]:
                grade["tags"].append(followup["tag"])
            grade["repair"] = "flag"
        records.append(
            dict(
                version=VERSION,
                key=key,
                arm=r["job"],
                id=c.id,
                attempt=0,
                family=c.family,
                pair=c.pair,
                branch=c.variant,
                stop={k: v for k, v in output.items() if k != "text"},
                reference_sha256=digest(asdict(rubric)),
                reference=asdict(rubric),
                registered_grade={k: v for k, v in r.items() if k not in {"case", "output"}},
                original_review=prior,
                reread=notes[key],
                diagnostic=grade,
                crosscheck=followup,
                outcomes={
                    m: {k: grade[k] for k in ("joint", "severe")}
                    for m, x in modes.items()
                    if not x["changed"]
                },
                **modes,
            )
        )
    raw = b"".join(native.serialize(row) for row in records)
    summary = dict(
        version=VERSION,
        ledger_sha256=pilot._sha(raw),
        plan=_PLAN,
        source=plan["source_head"],
        historical_ledger=_LEDGER,
        historical_report=_REPORT,
        historical_review=_REVIEW,
        original_reviewer=review["reviewer"],
        reread_sha256=_BLIND,
        crosscheck_sha256=_CROSSCHECK,
        arms={
            job["name"]: summarize([r for r in records if r["arm"] == job["name"]])
            for job in plan["stages"]["comparison"]
        },
    )
    destination.mkdir(mode=0o700, exist_ok=True)
    publish(destination / "ledger.jsonl", raw)
    publish(destination / "summary.json", native.serialize(summary))
    measured = destination / "timing.json"
    if not measured.exists():
        publish(
            measured,
            native.serialize(dict(ledger_sha256=summary["ledger_sha256"], timings=timings)),
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("history", "blind", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(run(args.history, args.blind, args.destination)["ledger_sha256"])
