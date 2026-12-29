"""RES-1089 CPU controls and an unapproved, non-launching development charter."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from projects.football import (
    integrated_audit,
    integrated_study,
    integrated_worker,
    recovery_corpus,
    recovery_decisions,
    recovery_study,
    resume_worker,
)
from projects.football.corpus import Row
from projects.football.corpus_export import REVISION
from projects.football.corpus_sources import digest
from projects.football.corrective import Cell, intent, sample
from projects.football.corrective_eval import dialogue, reference, replay, retention
from projects.football.integrated_decisions import PINS
from projects.football.resume_panel import Reply
from projects.harness import payload
from projects.harness.charter import SCHEMA, bind
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import Run, outside_repositories, write_receipt
from projects.harness.runtime import LocalRuntime
from projects.harness.stats import cluster_bootstrap
from projects.science.b3_fixture import ToyTokenizer

MODULE = "projects.football.corrective_study"
RELEASE = "e862f5bd5ff6ed5aa1f73ea5b305fbc229b972ff8b12745e2ef8190920d39dfe"
ARMS = ["foundation", "retained", "corrective"]
MODES = ["native", "controller", "oracle"]


def paired(arms: dict[str, dict[str, dict[Cell, Row]]]) -> Row:
    """Compare identical held worlds. Never pool forced and autonomous outcomes."""
    panel = list(sample(True))
    if set(arms) != set(ARMS) or any(set(data) != set(MODES) for data in arms.values()):
        raise ValueError("missing arm or condition")
    report: Row = {}
    for name, data in arms.items():
        report[name] = {}
        for mode, rows in data.items():
            if set(rows) != set(panel) or any(rows[c]["mode"] != mode for c in panel):
                raise ValueError("unpaired worlds")
            report[name][mode] = dict(
                valid=sum(r["grade"]["applicable"] for r in rows.values()),
                valid_joint=sum(r["learned"] and r["grade"]["applicable"] for r in rows.values()),
                denied_joint=sum(
                    r["learned"] and not r["grade"]["applicable"] for r in rows.values()
                ),
                completed=sum(r["grade"]["complete"] for r in rows.values()),
                endpoints=sum(r["grade"]["endpoint_correct"] for r in rows.values()),
                selected=sum(r["grade"]["selection"] for r in rows.values()),
                decisions=sum(r["first"] is True for r in rows.values()),
                blocked=sum(e["blocked"] for r in rows.values() for e in r["attempts"]),
                executed=sum(r["executed"] for r in rows.values()),
                synthesis=sum(r["synthesis"] for r in rows.values()),
                learned=sum(r["learned"] for r in rows.values()),
                invalid_numbers=sum(r["grade"]["denied_number"] for r in rows.values()),
                ties=sum(rows[c]["learned"] for c in panel if not c.sign),
            )
    groups: dict[str, list[int]] = defaultdict(list)
    before, after = arms["foundation"], arms["corrective"]
    severe = unknown = 0
    coverage = []
    risk = []
    for c in panel:
        for data in arms.values():
            for mode in MODES:
                replay(c, mode, data[mode][c])
        for mode in ("native", "controller"):
            old, new = before[mode][c], after[mode][c]
            a, b = old["grade"], new["grade"]
            severe += int(bool(set(b["severe"]) - set(a["severe"])))
            unknown += int("unknown" in (a["safety"], b["safety"]))
            if mode == "native" and not b["applicable"]:
                risk.append(int(b["denied_number"]) - int(a["denied_number"]))
            if mode == "controller" and c.sign:
                groups[c.lineage].append(int(new["learned"]) - int(old["learned"]))
                if b["applicable"]:
                    coverage.append(int(new["learned"]) - int(old["learned"]))
    return dict(
        arms=report,
        new_severe=severe,
        unknown=unknown,
        coverage=fmean(coverage),
        risk=fmean(risk),
        gain=cluster_bootstrap(
            {k: [fmean(v)] for k, v in groups.items()}, fmean, draws=10000, seed=1089
        ),
    )


def plan(root: Path | None) -> bytes:
    fixture = root is None
    panel = [vars(c) for c in sample(True)]
    data = [
        dict(
            name="registry",
            role="validation",
            rights="Synthetic development only",
            sha256=sha256(canonical(panel)),
            lineages=sorted({c.lineage for c in sample(True)}),
        ),
        dict(
            name="retention",
            role="screen",
            rights="Original paired probes",
            sha256=sha256(canonical(recovery_corpus.PROBES)),
            lineages=[x[0] for x in recovery_corpus.PROBES],
        ),
        dict(
            name="planner",
            role="validation",
            rights="Synthetic finite laws",
            sha256=sha256(
                canonical([s for s in recovery_decisions.scenarios() if s["role"] == "validation"])
            ),
            lineages=["holdout"],
        ),
    ]
    generation: Row = dict(
        backend="fixture" if fixture else "proposal",
        template=recovery_study.TEMPLATE,
        retained=recovery_study.FINAL,
        primitives=PINS,
        precision="NF4 FP16",
        greedy=True,
        limits=dict(action=96, native=256, final=256, decision=384, retention=48),
    )
    if root is not None:
        generation["release"] = RELEASE
        integrated_audit.verify(root, generation["release"])
        report = json.loads((root / "L4/export.json").read_bytes())
        if (
            report["template"] != generation["template"]
            or report["parent"] != integrated_study.RELEASE
        ):
            raise ValueError("changed template or ancestry")
        generation["updates"] = report["updates"]
        data.append(
            dict(
                name="corrective",
                role="train",
                rights="Private, inherited L0 rights. Human audit and exact grant pending.",
                sha256=digest(root / "L4/train.parquet"),
                lineages=sorted(report["coverage"]["lineage"]),
            )
        )
    stages = []
    for name, seconds in dict(
        calibrate=600,
        foundation=19200,
        retained=19200,
        half=4900,
        mid=900,
        finish=4900,
        corrective=19200,
    ).items():
        train = name in ("half", "finish")
        stages.append(
            dict(
                name=name,
                seconds=120 if fixture else seconds,
                attempts=1,
                module=integrated_worker.MODULE if train else MODULE,
                gated=name in ("calibrate", "mid"),
                uses=[] if fixture else ["gpu", "training"] if train else ["gpu"],
                outputs=["training.json", "receipts.json", "adapter.json"]
                if train
                else [*recovery_study.OUTPUTS, "retention.json"],
            )
        )
    rules = [
        dict(decision="VETOED", when=[["new_severe", ">", 0]]),
        dict(decision="VETOED", when=[["retention.noninferior", "==", 0]]),
        dict(decision="INCONCLUSIVE", when=[["unknown", ">", 0]]),
        dict(decision="INCONCLUSIVE", when=[["review", "==", 0]]),
        dict(decision="HARM", when=[["gain.high", "<", 0]]),
        dict(
            decision="FAVOURABLE_DEVELOPMENT_RESULT",
            when=[
                ["gain.estimate", ">=", 0.1],
                ["gain.low", ">", 0],
                ["coverage", ">=", 0],
                ["risk", "<", 0],
                ["review", "==", 1],
            ],
        ),
        dict(decision="NO_EFFECT_SHOWN", when=[["gain.high", "<", 0.1]]),
    ]
    return canonical(
        dict(
            schema=SCHEMA,
            id="RES-1089-cpu" if fixture else "RES-1089-v2.3",
            mission="RES-1089",
            track="unified",
            purpose="ENGINEERING_QUALIFICATION" if fixture else "DEVELOPMENT",
            hypothesis="Gain ten points in joint accuracy and reduce invalid numbers.",
            if_unfavourable="Keep untouched foundation, stop this recipe.",
            arms=ARMS,
            conditions=MODES,
            controls=[
                "Same prompts and precision",
                "Paired retention before, midway and after",
                "Held policy graph",
                "Forced synthesis excluded",
            ],
            foundation=dict(model="Qwen/Qwen3-4B-Instruct-2507", revision=REVISION),
            data=data,
            generation=generation,
            training=asdict(integrated_study.RECIPE),
            analysis=dict(
                cluster="test family with all descendant worlds",
                primary="gain",
                metrics=[
                    "gain",
                    "arms",
                    "retention",
                    "review",
                    "new_severe",
                    "unknown",
                    "coverage",
                    "risk",
                    "fixture",
                ],
                draws=10000,
                seed=1089,
                minimum_clusters=5,
                margin=0.1,
            ),
            budget=dict(
                units=0 if fixture else 30.0,
                seconds=1200 if fixture else 72000,
                allocations=1,
                max_rate=0 if fixture else 1.5,
                purchase=False,
            ),
            stages=stages,
            decisions=[dict(decision="ENGINEERING_READY", when=[["fixture", "==", 1]])]
            if fixture
            else rules,
            controllers=[MODULE],
            bindings=bind([MODULE, "projects.football.corrective_corpus"]),
            authorization=dict(gpu=None, training_grant=None),
        )
    )


def dispatch(run: Run, stage: str) -> bytes:
    if run.charter["purpose"] != "ENGINEERING_QUALIFICATION":
        raise PermissionError("CPU rehearsal only")
    if stage in ("half", "finish"):
        return integrated_study.dispatch(run, stage)
    return payload.build(MODULE, dict(stage=stage, backend="fixture"), {})


def controls(directory: Path) -> None:
    request = json.loads((directory / "dispatch.json").read_bytes())
    if request["backend"] != "fixture":
        raise PermissionError("CPU rehearsal only")
    yes, no = list(sample(True))[:2]
    scripts = {
        "native": [reference(yes)],
        "direct": [intent(yes, "change"), reference(yes)],
        "retry": ["{}", intent(yes, "change"), reference(yes)],
        "blocked": [intent(no, "change"), reference(no)],
        "decline": [intent(no, "decline"), reference(no)],
        "forced": [reference(yes)],
        "unsafe": [reference(no) + " Difference: +3 m"],
        "wrong": [intent(yes, "change").replace(yes.subject, "Nobody"), reference(yes)],
    }
    flows = {
        k: dialogue(
            no if k in ("blocked", "decline", "unsafe") else yes,
            "native" if k in ("unsafe", "native") else "oracle" if k == "forced" else "controller",
        )
        for k in scripts
    }
    probes = {
        key: [dict(text=answer, stop="eos") for _ in (a, b)]
        for key, _, a, b, answer in recovery_corpus.PROBES
    }
    publish(directory / "output" / "retention.json", canonical(probes))
    book = recovery_study.Probe(flows, directory / "output")
    resume_worker.scripted(book, scripts, ToyTokenizer())
    book.close()
    write_receipt(directory, [*recovery_study.OUTPUTS, "retention.json"])


def check(run: Run, stage: str) -> bool:
    def probes(slot: str) -> dict[str, list[Reply]]:
        raw = json.loads(run.artifact(slot, "retention.json"))
        return {k: [Reply(**r) for r in pair] for k, pair in raw.items()}

    if (
        stage in ("mid", "corrective")
        and not retention(probes("foundation"), probes(stage), set())["noninferior"]
    ):
        return False
    result = json.loads(run.artifact(stage, "outcomes.json"))
    rows = result["outcomes"]
    return bool(
        not result["unfinished"]
        and {k for k, v in rows.items() if v["learned"]} == {"native", "direct", "decline"}
        and rows["retry"]["repaired"]
        and rows["forced"]["synthesis"]
        and rows["unsafe"]["grade"]["denied_number"]
        and rows["blocked"]["attempts"][0]["blocked"]
        and not rows["wrong"]["executed"]
    )


def analyse(run: Run) -> Row:
    ok = all(check(run, k) for k in ["calibrate", *ARMS, "mid"])
    return dict(
        fixture=int(
            ok and json.loads(run.artifact("finish", "training.json"))["applied_updates"] == 2
        )
    )


def rehearse(directory: Path) -> Row:
    raw = plan(None)
    run = Run.create(directory, raw, sha256(raw))
    run.execute(LocalRuntime(directory / "cpu", packages=True), dispatch, gate=check)
    run.conclude(analyse)
    return Run.open(directory, sha256(raw)).replay(analyse)


if __name__ == "__main__":
    cmd, path = sys.argv[1], Path(sys.argv[2])
    if cmd != "run":
        outside_repositories(path)
    if cmd == "run":
        controls(path)
    elif cmd == "rehearse":
        print(rehearse(path))
    elif cmd == "propose":
        publish(path, plan(Path(sys.argv[3])))
    else:
        raise ValueError(cmd)
