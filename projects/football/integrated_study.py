"""RES-1086 prospective study. Rehearsal has a separate synthetic charter."""

import json
import sys
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from dynamislm.training_data.admission import (
    Purpose,
    Request,
    Source,
    SourceClass,
    authorize_training_bytes,
)
from projects.football import integrated_audit as audit
from projects.football import integrated_eval as ev
from projects.football.corpus import Row
from projects.football.corpus_export import REVISION
from projects.football.corpus_layers import archive_tasks
from projects.football.integrated_decisions import PINS, primitives
from projects.football.integrated_worker import MODULE
from projects.harness import payload
from projects.harness.charter import SCHEMA, bind
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import Run, outside_repositories
from projects.harness.runtime import LocalRuntime
from projects.science import student_worker as sw

RELEASE = "51f3450dfaec806e79a6dde1a4ad1a79bd7a313cb8e2961783072f6ca315edde"
RECIPE = sw.Recipe(8, 16, 0.05, 1, 8, 2e-5, 6, 0.0, 1.0, 1086, 2048, 1024)
CONTROLLER = "projects.football.integrated_study"
WINDOWS = dict(base=5500, half=2300, mid=1500, finish=2300, adapted=5800)


def plan(root: Path | None) -> bytes:
    native = root is not None
    panel = ev.panel(archive_tasks({}))
    data = [
        dict(
            name="archive",
            role="validation",
            lineages=["outer-visits"],
            sha256=sha256(canonical(panel)),
            rights="Synthetic V3 with internal retrieved evidence",
        ),
        dict(
            name="retention",
            role="screen",
            lineages=["fresh-1086"],
            sha256=sha256(canonical(ev.RETENTION)),
            rights="Original",
        ),
        dict(
            name="decision",
            role="validation",
            lineages=["packet-deferral"],
            sha256=sha256(canonical(ev.development())),
            rights="Original simulated joint law",
        ),
    ]
    template = ""
    if root is not None:
        audit.verify(root, RELEASE)
        manifest = json.loads((root / "L4/export.json").read_bytes())
        template = manifest["chat_template"]
        train = manifest["splits"]["train"]
        data.append(
            dict(
                name="integrated-v1.1",
                role="train",
                lineages=sorted(train["coverage"]["lineage"]),
                sha256=train["files"]["train.parquet"],
                rights="Private. L0 and parent rights, human audit and RES-416 required.",
            )
        )
    stages = []
    for name, seconds in WINDOWS.items():
        training = name in ("half", "finish")
        stages.append(
            dict(
                name=name,
                module=MODULE,
                attempts=1,
                seconds=seconds if native else 60,
                gated=name == "mid",
                uses=(["gpu", "training"] if training else ["gpu"]) if native else [],
                outputs=["adapter.json", "receipts.json", "training.json"]
                if training
                else ["replies.json"],
            )
        )
    rules = [
        dict(decision="VETOED", when=[["veto", ">", 0]]),
        dict(decision="INCONCLUSIVE", when=[["unresolved", ">", 0]]),
        dict(decision="HARM", when=[["gain.high", "<", 0]]),
        dict(
            decision="FAVOURABLE_DEVELOPMENT_RESULT",
            when=[["gain.estimate", ">=", 0.1], ["gain.low", ">", 0]],
        ),
        dict(decision="NO_EFFECT_SHOWN", when=[["gain.high", "<", 0.1]]),
    ]
    if not native:
        rules = [dict(decision="ENGINEERING_READY", when=[["fixture", "==", 1]])]
    return canonical(
        dict(
            schema=SCHEMA,
            id="RES-1086-v1.1" if native else "RES-1086-rehearsal",
            mission="RES-1086",
            track="unified",
            purpose="DEVELOPMENT" if native else "ENGINEERING_QUALIFICATION",
            hypothesis="Gain ten points on pairs without retention loss or new severe errors.",
            if_unfavourable="Retain untouched weights. Stop this recipe.",
            arms=["base", "adapted"],
            conditions=["native", "combined"],
            controls=["untouched foundation", "retention pre/mid/post", "exact decision policy"],
            foundation=dict(model="Qwen/Qwen3-4B-Instruct-2507", revision=REVISION),
            data=data,
            generation=dict(
                backend="native" if native else "fixture",
                template=template,
                greedy=True,
                release=RELEASE if native else None,
                primitives=PINS,
                limits=[32, 256, 192, 256, 48],
            ),
            training=asdict(RECIPE),
            analysis=dict(
                cluster="test family",
                primary="gain",
                metrics=[
                    "gain",
                    "veto",
                    "unresolved",
                    "fixture",
                    "retention",
                    "decisions",
                    "science",
                ],
                draws=10000,
                seed=1086,
                minimum_clusters=12,
                margin=0.1,
            ),
            budget=dict(
                units=7.5 if native else 0.0,
                seconds=18000 if native else 600,
                allocations=1,
                max_rate=1.5 if native else 0.0,
                purchase=False,
            ),
            stages=stages,
            decisions=rules,
            controllers=[CONTROLLER],
            bindings=bind(
                [CONTROLLER, MODULE, "projects.harness.colab", "projects.football.integrated"]
            ),
            authorization=dict(gpu=None, training_grant=None),
        )
    )


def admit(root: Path, grant: bytes) -> bytes:
    audit.verify(root, RELEASE)
    raw = (root / "L4/train.parquet").read_bytes()
    source = Source("integrated-v1.1", "1.1", f"sha256:{sha256(raw)}", SourceClass.INSTRUCTION)
    return authorize_training_bytes(
        Request(source, Purpose.SFT, ("pretokenized assistant-only SFT",)), raw, grant
    )


def dispatch(run: Run, stage: str, root: Path | None = None, grant: bytes | None = None) -> bytes:
    charter = run.charter
    gen = charter["generation"]
    request = dict(
        stage=stage,
        backend=gen["backend"],
        foundation=charter["foundation"],
        template=gen["template"],
        recipe=charter["training"],
    )
    files = {}
    if stage in ("base", "adapted"):
        panel = ev.panel(archive_tasks({}))
        if sha256(canonical(panel)) != charter["data"][0]["sha256"]:
            raise ValueError("evaluation drift")
        request["panel"] = panel
        for name, module in zip(PINS, primitives(), strict=True):
            files[name.replace(".", "/") + ".py"] = Path(module.__file__).read_bytes()
    if stage in ("half", "finish") and gen["backend"] == "native":
        if (
            root is None
            or grant is None
            or sha256(grant) != charter["authorization"]["training_grant"]
        ):
            raise PermissionError("exact grant required")
        files["train.parquet"] = admit(root, grant)
        request["train_digest"] = charter["data"][-1]["sha256"]
    if stage in ("mid", "finish", "adapted"):
        prior = "finish" if stage == "adapted" else "half"
        files["checkpoint"] = sw.join_parts(
            run.artifact(prior, "adapter.json"), lambda name: run.artifact(prior, name)
        )
        if stage == "finish":
            files["receipts.json"] = run.artifact(prior, "receipts.json")
            request["frozen"] = json.loads(run.artifact(prior, "training.json"))["frozen"]
    return payload.build(MODULE, request, files)


def execute(run: Run, root: Path, grant: bytes) -> Row:
    """Before allocation, verify the frozen plan and the same grant used at both dispatches."""
    from projects.harness.colab import ColabRuntime

    expected = json.loads(plan(root))
    auth = run.charter["authorization"]
    expected["authorization"] = auth
    if run.charter.body != expected or auth["training_grant"] != sha256(grant):
        raise PermissionError("unauthorized plan or grant")
    admit(root, grant)
    return run.execute(
        ColabRuntime(run.directory), lambda r, s: dispatch(r, s, root, grant), gate=gate
    )


def retention(run: Run, stage: str) -> list[bool]:
    answers = json.loads(run.artifact(stage, "replies.json"))["retention"]
    return [
        a.strip().casefold() == gold.casefold()
        for a, (_, gold) in zip(answers, ev.RETENTION, strict=True)
    ]


def gate(run: Run, stage: str) -> bool:
    if run.charter["generation"]["backend"] == "native":
        baseline = json.loads(run.artifact("base", "replies.json"))["calls"]
        current = json.loads(run.artifact(stage, "replies.json"))["calls"]
        n = len(ev.RETENTION)
        if len(baseline) < n or len(current) < n or (stage == "mid" and len(current) != n):
            raise ValueError("incomplete screen")
        for a, b in zip(baseline[:n], current[:n], strict=True):
            if a["prompt"] != b["prompt"] or a["stop"] != "eos" or b["stop"] != "eos":
                raise ValueError("unmatched or truncated screen")
    return all(
        not old or new
        for old, new in zip(retention(run, "base"), retention(run, stage), strict=True)
    )


def analyse(run: Run) -> Row:
    if run.charter["generation"]["backend"] != "native":
        raise ValueError("fixture outcomes are ineligible")
    if not gate(run, "mid"):
        return dict(veto=True, retention={s: retention(run, s) for s in ("base", "mid")})
    arms = {s: json.loads(run.artifact(s, "replies.json")) for s in ("base", "adapted")}
    panel = ev.panel(archive_tasks({}))
    human = (
        json.loads(run.attached("human.json")) if run.ledger.of("review", name="human.json") else {}
    )
    result = ev.score(panel, arms, human, run.charter.digest)
    result["retention"] = {s: retention(run, s) for s in ("base", "mid", "adapted")}
    result["veto"] |= not gate(run, "adapted")
    result["decisions"] = {}
    for i in range(96):
        if i < 24 or (i - 24) % 3 != 2:
            if arms["base"]["calls"][i]["prompt"] != arms["adapted"]["calls"][i]["prompt"]:
                raise ValueError("unmatched input")

    for arm, outputs in arms.items():
        records = outputs["decisions"]
        units = [(s, i) for s in ev.development() for i in range(len(s["joint"]))]
        for (spec, atom), record in zip(units, records, strict=True):
            replies = iter(record["replies"])
            if ev.decision_trial(spec, atom, lambda chat: next(replies)) != record:  # noqa: B023
                raise ValueError("decision replay mismatch")
            result["unresolved"] |= record["status"] != "complete"
        if len(outputs["calls"]) != 96 + sum(len(r["replies"]) for r in records):
            raise ValueError("generation denominator differs")
        expected: list[dict[str, str] | None] = []
        for i, spec in enumerate(ev.development()):
            group = records[4 * i : 4 * i + 4]
            masses = [Fraction(row[2]) for row in spec["joint"]]
            if all(r["status"] == "complete" for r in group):
                expected.append(
                    {
                        k: str(sum(p * Fraction(r[k]) for p, r in zip(masses, group, strict=True)))
                        for k in ("cost", "regret", "realized_loss")
                    }
                )
            else:
                expected.append(None)
        result["decisions"][arm] = dict(paths=records, expectations=expected)
        result["unresolved"] |= any(c["stop"] != "eos" for c in outputs["calls"])
    return result


def fixture_metrics(run: Run) -> Row:
    if run.charter["purpose"] != "ENGINEERING_QUALIFICATION":
        raise ValueError("wrong study")
    for stage in ("base", "adapted"):
        result = json.loads(run.artifact(stage, "replies.json"))
        if (
            len(result["science"]) != 24
            or len(result["decisions"]) != 8
            or not all(retention(run, stage))
        ):
            raise ValueError("missing fixture slots")
    return dict(
        fixture=int(json.loads(run.artifact("finish", "training.json"))["applied_updates"] == 2)
    )


def rehearse(directory: Path) -> None:
    raw = plan(None)
    run = Run.create(directory, raw, sha256(raw))
    print(
        run.execute(LocalRuntime(directory / "cpu", packages=True), dispatch, gate=gate), flush=True
    )
    run.conclude(fixture_metrics)
    print(Run.open(directory, sha256(raw)).replay(fixture_metrics))


if __name__ == "__main__":
    target = Path(sys.argv[2])
    outside_repositories(target)
    if sys.argv[1] == "rehearse":
        rehearse(target)
    else:
        publish(target, plan(Path(sys.argv[1])))
