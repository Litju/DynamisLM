"""Read-only historical diagnostics. Only the new private destination is writable."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from projects.football import (
    balance,
    balance_eval,
    balance_study,
    calls,
    campaign_panel,
    exposure,
    integrated_audit,
    recipe_corpus,
    recipe_eval,
    recipes,
    serving,
    twins,
)
from projects.football.corpus import Row
from projects.harness.ledger import canonical, publish
from projects.harness.runner import Run, outside_repositories

PREVIOUS = "1b2d3f4a5480ca9bc5f0683ac7b8d875d41091492b3a4d271ddae69e4e39d404"


def audit(parent: Path, anchor: Path, previous: Path, run: Run, out: Path) -> Row:
    outside_repositories(out)
    out.mkdir(mode=0o700, parents=True)
    integrated_audit.verify(parent, balance_study.RELEASE)
    recipes.plan(anchor, True)
    meta = balance_eval.loads((anchor / "manifest.jsonl").read_bytes())
    tok = integrated_audit.tokenizer()
    study = twins.Panel.load(run.attached("panel.json"), run.charter["generation"]["panel"])
    summary: Row = {}
    for arm in balance.ARMS:
        folder = parent / arm
        chats = balance_eval.loads((folder / "train.jsonl").read_bytes())
        labels = balance_eval.loads((folder / "train.metadata.jsonl").read_bytes())
        _, _ = balance_study.trained(run, arm)
        history = json.loads(run.artifact("fit-" + arm, "receipts.json"))
        joined = exposure.join(history, chats, labels, balance.RECIPE)
        made = []
        for chat, old, new, (ids, targets) in zip(
            chats, labels, meta, balance_study.import_rows(folder), strict=True
        ):
            if old["parent_task"] != new["parent_task"]:
                raise ValueError("different parent")
            m = dict(new, repair=False)
            e = recipe_corpus.encode(tok, chat, m)
            if (
                e["input_ids"] != ids
                or e["labels"] != targets
                or joined.of(chat, m["lineage"])["updates"] != [m["update"] + 1]
            ):
                raise ValueError("exposure mismatch")
            made.append(m)
        publish(out / (arm + ".jsonl"), balance.lines(made))
        summary["fit-" + arm] = dict(
            clipped=sum(r["gradient_norm"] > 1 for r in history),
            retries=sum(r["overflow_retries"] for r in history),
            median_final=median(m["assistant_lengths"][-1] for m in made),
            forward=sum(m["tokens"] for m in made),
            targets=sum(m["supervised"] for m in made),
        )
    prior = Run.open(previous, PREVIOUS)
    records = balance_eval.loads(prior.artifact("adapter-fp16", "greedy.records.jsonl"))
    summary["v25_names"] = dict(
        Counter(
            "missing" if "NAME" in calls.read(r["text"], r["stop"]).faults else "other"
            for r in records
            if r["channel"] == "action"
            and not r["turn"]
            and r["slot"].split("/")[0] in ("plan", "autonomous")
        )
    )
    for arm in balance_eval.ARMS:
        rows = json.loads(run.artifact(arm, "outcomes.json"))["outcomes"]
        counts: Counter[str] = Counter()
        errors = {}
        turns: dict[str, list[Row]] = defaultdict(list)
        for t in balance_eval.loads(run.artifact(arm, "records.jsonl")):
            turns[t["slot"]].append(t)
            counts["cut"] += t["stop"] != "eos"
            counts["cycle"] += bool(serving.cycle(t["ids"]))
        for key, r in rows.items():
            mode, index, *_ = key.split("/")
            if mode == "decision":
                counts[f"{index}-{r['status']}"] += 1
                continue
            if mode == "retention":
                counts["recall"] += (
                    r["reply"].strip() == campaign_panel.probes()[key][1] and r["stop"] == "eos"
                )
                continue
            if mode not in ("plan", "autonomous", "synthesis", "native"):
                continue
            w = study.worlds[int(index)]
            actions = [t for t in turns[key] if t["channel"] == "action"]
            v = recipe_eval.checked(w, r, actions)
            if v["flags"]:
                errors[key] = v["flags"]
            counts["missed_equation"] += int(
                "before_receipt" in v["flags"] and not r["claims"]["early"]
            )
            if not actions:
                continue
            call = calls.read(actions[0]["text"], actions[0]["stop"])
            counts[str(call.action)] += 1
            if r["check"]["state"] == "correct" and r["check"]["consistent"]:
                counts["consistent"] += 1
                if call.selection == (w.case.subject, *reversed(w.case.ids)):
                    counts["reversed"] += 1
        summary[arm] = dict(counts)
        publish(out / (arm + "-flags.json"), canonical(errors))
    publish(out / "audit.json", canonical(summary))
    return summary


if __name__ == "__main__":
    parent, anchor, previous, current, out = map(Path, sys.argv[1:])
    print(audit(parent, anchor, previous, Run.open(current, recipes.CONTROL), out))
