"""Private projections of harness metrics, regenerated only from a concluded study."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from projects.football import balance_eval, recipe_eval, resume_panel, twins, v3_eval
from projects.football.corpus import Row
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import Run


def curves(folder: Path, rows: list[Row], label: str) -> None:
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="860" height="460" '
        'font-family="sans-serif" font-size="14" fill="#162a45">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="28" y="28" font-size="19">{label} · checkpoint screens</text>',
    ]
    arms = tuple(dict.fromkeys(r["recipe"] for r in rows if r["quarter"]))
    colors = ["#006c76", "#9a4600", "#5944ba"]
    for j, (axis, title) in enumerate(
        [
            ("joint", "Runnable pairs by exposure"),
            ("retention", "Retention vs runnable pairs"),
            ("severe", "Severe flags vs runnable pairs"),
        ]
    ):
        x = 45 + 280 * j
        svg.append(f'<text x="{x}" y="74">{title}</text>')
        for t in (0, 50, 100):
            y = 335 - 2 * t
            svg.append(
                f'<path d="M{x} {y}h205" stroke="#d2dae0"/>'
                f'<text x="{x - 33}" y="{y + 4}">{t}%</text>'
                f'<text x="{x + 2 * t - 9}" y="358">{t}%</text>'
            )
        for z, arm in enumerate(arms):
            points = []
            for r in rows:
                if r["recipe"] != arm or not r["quarter"]:
                    continue
                a = x + 200 * (r["quarter"] / 4 if not j else r["joint"])
                b = 335 - 200 * r[axis]
                points.append(f"{a},{b}")
                svg.append(f'<circle cx="{a}" cy="{b}" r="{6 - z}" fill="{colors[z]}"/>')
            if points:
                svg.append(
                    f'<polyline points="{" ".join(points)}" fill="none" '
                    f'stroke="{colors[z]}" stroke-width="2"/>'
                )
            if not j:
                svg.append(f'<text x="{45 + z * 132}" y="407" fill="{colors[z]}">{arm}</text>')
    publish(folder / "curves.svg", "".join([*svg, "</svg>"]).encode())


def blind(run: Run, table: Row) -> None:
    """Stratify confirmation transcripts for adjudication without exposing arm or grade."""
    packets = {}
    sample = (
        v3_eval.sample(run)
        if "redesigned" in run.charter["training"] and run.completed("confirm-best")
        else {}
    )
    for arm in ("confirm-base", "confirm-best"):
        if not run.completed(arm) or arm in run.skipped():
            continue
        raw = run.attached("confirmation.json")
        study = twins.Panel.load(raw, run.charter["generation"]["panels"]["confirmation"])
        talks = recipe_eval.flows(study, "confirmation", twins.Panel((), ()))
        groups: dict[str, list[str]] = defaultdict(list)
        turns: dict[str, list[Row]] = defaultdict(list)
        for t in balance_eval.loads(run.artifact(arm, "records.jsonl")):
            turns[t["slot"]].append(t)
        outputs = json.loads(run.artifact(arm, "outcomes.json"))["outcomes"]
        if sample:
            groups["paired"] = [k for a, k in sample.values() if a == arm]
        for change, keys in ({} if sample else table[arm]["transitions"]).items():
            for k in keys:
                if k.split("/")[0] in balance_eval.CLAIMING:
                    state = change.split("-")[1]
                    groups[state + str(k in table[arm]["passes"])].append(k)
        rng = random.Random(run.charter.digest + arm)
        for keys in groups.values():
            for k in keys if sample else rng.sample(keys, min(8, len(keys))):
                turn = next(talks[k])
                r = outputs[k]
                messages = turn.chat
                for t in turns[k][:-1]:
                    turn = talks[k].send(resume_panel.Reply(t["text"], t["stop"]))
                    messages = turn.chat
                key = sha256(canonical([run.charter.digest, arm, k]))
                packets[key] = dict(messages=messages, reply=r["reply"], stop=turns[k][-1]["stop"])
    if packets:
        publish(run.directory / "blind.json", canonical(packets))
        if sample:
            publish(
                run.directory / "blank.json",
                canonical(
                    dict(
                        reviewer="",
                        charter=run.charter.digest,
                        grades={key: dict(scientific=None, severe=None) for key in packets},
                    )
                ),
            )


def export(run: Run, metrics: Row) -> None:
    rows = []
    for stage in run.charter["stages"][1:]:
        name = stage["name"]
        item = metrics["table"][name]
        q = int(name[-1]) if name[-1].isdigit() else 0
        arm = name[:-1] if q else metrics["confirmation"] if name == "confirm-best" else name
        config = run.charter["training"].get(arm, {})
        row = dict(
            stage=name,
            recipe=arm,
            quarter=q,
            simulated=metrics["simulated"],
            stop=item["stop"],
            rate=config.get("fit", {}).get("learning_rate"),
            seed=config.get("fit", {}).get("seed"),
        )
        if "metrics" in item:
            row.update({k: m["rate"] for k, m in item["metrics"].items()})
            if "science" in item["metrics"]:
                row["concepts"] = item["metrics"]["science"]["rate"]
            trained = item.get("training", {})
            row.update(
                severe=item["states"].get("severe", 0) / sum(item["states"].values()),
                seconds=item["seconds"] + trained.get("seconds", 0),
                illegal=item["planner"]["illegal"],
                vram=max(item["peak_bytes"], trained.get("peak_bytes", 0)),
                pareto=item["front"],
                forward=trained.get("forward"),
                targets=trained.get("targets"),
                excluded=item.get("excluded"),
                nll=trained.get("quarter_nll"),
            )
        else:
            row["quarter"] = 0
        rows.append(row)
    publish(run.directory / "comparison.json", canonical(rows))
    curves(run.directory, rows, "Synthetic" if metrics["simulated"] else "Development")
    blind(run, metrics["table"])
