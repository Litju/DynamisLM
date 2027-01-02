"""Post hoc RES-1110 control diagnostics. The original gate and decision remain closed."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from projects.football import balance_eval, recipe_eval, recipes, twins
from projects.football.corpus import Row
from projects.harness import slots
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import Run, outside_repositories

CHARTER = "28d5cedc93db144235e8d89ae578539f60d87e55d1c4b8dd59754492fb7cae7f"
LEDGER = "01334c9d994489cca06c44f96136c413b4a1927782acb70bb3fdbf21d96c2346"


def scoring_view(row: Row) -> Row:
    """A correct written check earns joint credit only with an agreeing action."""
    if "check" not in row or row["check"]["state"] != "correct":
        return row
    check = row["check"]
    action = row["plan"]["action"]
    if (check["consistent"] is None) != (action is None):
        raise ValueError("consistency and action availability disagree")
    if action is None:
        return dict(row, check=dict(check, consistent=False))
    if type(check["consistent"]) is not bool:
        raise ValueError("invalid consistency")
    return row


def control(run: Run, arm: str) -> Row:
    # Both controls passed the turn and outcome equality checks before vector aggregation.
    study = recipes.panel_of(run, "selection")
    records = balance_eval.loads(run.artifact(arm, "records.jsonl"))
    report = json.loads(run.artifact(arm, "outcomes.json"))
    outcomes = report["outcomes"]
    talks = recipe_eval.flows(study, "selection", twins.Panel((), ()), arm == "prompted", v3=True)
    if report["unfinished"] or slots.engineering_failures(list(talks), outcomes, records):
        raise ValueError("incomplete control")
    by_slot: dict[str, list[Row]] = defaultdict(list)
    for r in records:
        by_slot[r["slot"]].append(r)
    view = {k: scoring_view(r) for k, r in outcomes.items()}
    result = recipe_eval.vector(study, "selection", view, by_slot, v3=True)
    result["scores"]["correct_check_without_action"] = {
        k: [r["family"], int(r["check"]["state"] == "correct" and r["plan"]["action"] is None)]
        for k, r in outcomes.items()
        if "check" in r
    }
    return result


def audit(directory: Path, output: Path) -> None:
    outside_repositories(output)
    if output.resolve().is_relative_to(directory.resolve()):
        raise ValueError("write diagnostics outside the closed run")
    if sha256((directory / "ledger.jsonl").read_bytes()) != LEDGER:
        raise ValueError("different execution ledger")
    run = Run.open(directory, CHARTER)
    base = control(run, "foundation")
    rows = {
        "foundation": recipe_eval.compare(base, base),
        "prompted": recipe_eval.compare(control(run, "prompted"), base),
    }
    raw = canonical(dict(version="RES1110-CONTROLS-2", post_hoc=True, ledger=LEDGER, rows=rows))
    publish(output, raw)
    print(sha256(raw))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
