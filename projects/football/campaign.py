"""RES-1089 V2.3. One fresh fit, four frozen screens, one matched comparison."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

from dynamislm.training_data.admission import (
    Purpose,
    Request,
    Source,
    SourceClass,
    authorize_training_bytes,
)
from projects.football import campaign_panel as panel
from projects.football import campaign_worker as worker
from projects.football import (
    corrective_study,
    integrated_audit,
    integrated_decisions,
    recovery_probe,
    recovery_study,
    resume_worker,
)
from projects.football.corpus import Row
from projects.football.corpus_sources import digest
from projects.football.integrated_study import RECIPE
from projects.football.resume_study import review_key
from projects.harness import payload
from projects.harness.charter import bind
from projects.harness.colab import ColabRuntime
from projects.harness.ledger import Ledger, canonical, publish, sha256
from projects.harness.runner import Run, Verdict, outside_repositories
from projects.harness.runtime import LocalRuntime
from projects.science import student_worker as sw

MODULE = "projects.football.campaign"
RELEASE = "6499420c16bc92fa5380424e1e8a2dd4f53d1bb6ab19c322ba233b212725927b"
QUARTERS = range(1, 5)


def plan(root: Path | None) -> bytes:
    fixture = root is None
    base = json.loads(corrective_study.plan(None))
    base.update(
        id="RES-1089-progressive" + ("-cpu" if fixture else ""),
        purpose="ENGINEERING_QUALIFICATION" if fixture else "DEVELOPMENT",
        arms=list(panel.ARMS),
        controllers=[MODULE],
        bindings=bind([MODULE, worker.MODULE]),
    )
    data = base["data"]
    cells = panel.cases(True, fixture)
    data[0].update(
        sha256=sha256(canonical([vars(c) for c in cells])),
        lineages=sorted({c.lineage for c in cells}),
    )
    count = 32
    if root is not None:
        integrated_audit.verify(root, RELEASE)
        report = json.loads((root / "L4/export.json").read_bytes())
        count = report["rows"]
        if (
            report["parent"] != corrective_study.RELEASE
            or report["template"] != recovery_study.TEMPLATE
        ):
            raise ValueError("wrong parent or tokenizer")
        data.append(
            dict(
                name="integrated-v2.3",
                role="train",
                lineages=sorted(report["coverage"]["lineage"]),
                rights="Private SFT. Keep L0 and parent cards. Live RES416 grant required.",
                sha256=digest(root / "L4/train.parquet"),
            )
        )
    base["generation"].update(
        backend="fixture" if fixture else "native",
        release=None if fixture else RELEASE,
        cuts=worker.boundaries(count, RECIPE),
        limits=panel.LIMITS,
        capacity=panel.CAPACITY,
        width=panel.WIDTH,
        screen=sha256(canonical([vars(c) for c in panel.cases(False, fixture)])),
        selection="Max joint, native joint, fewer denials with numbers, grounding, earliest",
        retained_weights=recovery_probe.FINAL_WEIGHTS,
    )
    base["controls"] += [
        "Same training-generator screen at 0/25/50/75/100 percent",
        "Independent held registry after selection",
        "Paired retention and severe controls",
    ]
    stages = {"baseline": 1600}
    for i in QUARTERS:
        stages[f"fit{i}"] = 2850
        stages[f"screen{i}"] = 1350
    stages.update(dict.fromkeys(panel.ARMS, 5400))
    base["stages"] = []
    for name, seconds in stages.items():
        fit = name.startswith("fit")
        base["stages"].append(
            dict(
                name=name,
                module=worker.MODULE,
                seconds=120 if fixture else seconds,
                attempts=1,
                uses=[] if fixture else ["gpu", "training"] if fit else ["gpu"],
                outputs=(worker.TRAIN if fit else resume_worker.OUTPUTS)
                + ([] if fixture else ["runtime.json"]),
                gated=True,
            )
        )
    base["budget"].update(
        units=0 if fixture else 15,
        seconds=1800 if fixture else 36000,
        max_rate=0 if fixture else 1.5,
    )
    base["analysis"]["metrics"] += [
        "screens",
        "chosen",
        "engineering",
        "veto",
        "timing",
        "decisions",
    ]
    if not fixture:
        base["decisions"] = [
            dict(decision="INCONCLUSIVE", when=[["engineering", ">", 0]]),
            dict(decision="VETOED", when=[["veto", ">", 0]]),
            dict(decision="VETOED", when=[["new_severe", ">", 0]]),
            dict(decision="VETOED", when=[["retention.noninferior", "==", 0]]),
            dict(decision="INCONCLUSIVE", when=[["unknown", ">", 0]]),
            dict(decision="HARM", when=[["gain.high", "<", 0]]),
            dict(decision="NO_EFFECT_SHOWN", when=[["gain.high", "<", 0.1]]),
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
        ]
    return canonical(base)


def admit(root: Path, grant: bytes) -> bytes:
    integrated_audit.verify(root, RELEASE)
    raw = (root / "L4/train.parquet").read_bytes()
    source = Source("integrated-v2.3", "2.3", "sha256:" + sha256(raw), SourceClass.INSTRUCTION)
    return authorize_training_bytes(
        Request(source, Purpose.SFT, ("pretokenized assistant-only SFT",)), raw, grant
    )


def historical(directory: Path) -> bytes:
    ledger = Ledger(directory / "ledger.jsonl")
    raw = sw.join_parts(
        ledger.artifact(directory, "finish", "adapter.json"),
        lambda name: ledger.artifact(directory, "finish", name),
    )
    if sha256(raw) != recovery_study.FINAL:
        raise ValueError("wrong historical adapter")
    return raw


def outcomes(run: Run, stage: str) -> Row:
    records = list(map(json.loads, run.artifact(stage, "records.jsonl").splitlines()))
    claimed = json.loads(run.artifact(stage, "outcomes.json"))
    return panel.replay(
        records,
        claimed,
        stage in panel.ARMS,
        run.charter["generation"]["backend"] == "fixture",
        stage,
    )


def selection(run: Run) -> int:
    baseline = outcomes(run, "baseline")
    ranked = []
    for i in QUARTERS:
        score = panel.rank(outcomes(run, f"screen{i}"), baseline)
        if score is not None:
            ranked.append((score, -i))
    return -max(ranked)[1] if ranked else 0


def checkpoint(run: Run, index: int) -> tuple[Row, bytes]:
    stage = f"fit{index}"
    report = json.loads(run.artifact(stage, "training.json"))
    raw = sw.join_parts(run.artifact(stage, "adapter.json"), lambda name: run.artifact(stage, name))
    if (
        report["checkpoint"] != sha256(raw)
        or report["cuts"] != run.charter["generation"]["cuts"]
        or report["end"] != report["cuts"][index - 1]
        or report["receipts"] != sha256(run.artifact(stage, "receipts.json"))
        or (
            run.charter["generation"]["backend"] == "native"
            and report["train_digest"] != run.charter["data"][-1]["sha256"]
        )
    ):
        raise ValueError("wrong checkpoint")
    receipts = json.loads(run.artifact(stage, "receipts.json"))
    if len(receipts) != report["end"] or receipts[-1]["weights"] != report["weights"]:
        raise ValueError("checkpoint receipts differ")
    if index > 1:
        previous = f"fit{index - 1}"
        prev = json.loads(run.artifact(previous, "training.json"))
        if prev["frozen"] != report["frozen"] or canonical(receipts[: prev["end"]]) != run.artifact(
            previous, "receipts.json"
        ):
            raise ValueError("recovery history drift")
    return report, raw


def dispatch(
    run: Run,
    stage: str,
    root: Path | None = None,
    grant: bytes | None = None,
    retained: bytes | None = None,
) -> bytes:
    began = time.time()
    charter = run.charter
    cfg = charter["generation"]
    fixture = cfg["backend"] == "fixture"
    files: dict[str, bytes] = {}
    req: Row = dict(
        stage=stage,
        recipe=charter["training"],
        backend=cfg["backend"],
        template=cfg["template"],
        foundation=charter["foundation"],
        cuts=cfg["cuts"],
        weights=None,
    )
    if not fixture:
        if not root or not grant or sha256(grant) != charter["authorization"]["training_grant"]:
            raise PermissionError("exact grant required")
        window = run.ledger.of("window", slot=stage)[-1]["seconds"]
        req.update(window=window, expires_at=began + window - 1)
    if stage in panel.ARMS:
        for name, mod in zip(
            integrated_decisions.PINS, integrated_decisions.primitives(), strict=True
        ):
            files[name.replace(".", "/") + ".py"] = Path(mod.__file__).read_bytes()
    prior = 0
    if stage.startswith("fit"):
        req["quarter"] = int(stage[-1])
        prior = req["quarter"] - 1
        req["train_digest"] = sha256(b"synthetic")
        if root is not None and grant is not None and not fixture:
            files["train.parquet"] = admit(root, grant)
            req["train_digest"] = charter["data"][-1]["sha256"]
        if prior:
            files["receipts.json"] = run.artifact(f"fit{prior}", "receipts.json")
    elif stage.startswith("screen"):
        prior = int(stage[-1])
    elif stage == "selected":
        prior = selection(run)
        if not prior:
            raise ValueError("no eligible checkpoint")
    elif stage == "retained" and not fixture:
        if retained is None or sha256(retained) != cfg["retained"]:
            raise ValueError("missing retained adapter")
        files["checkpoint"] = retained
        req.update(weights=cfg["retained_weights"], checkpoint=cfg["retained"])
    if prior:
        report, files["checkpoint"] = checkpoint(run, prior)
        req.update({k: report[k] for k in ("weights", "checkpoint", "receipts", "frozen")})
        if "quarter" in req and report["train_digest"] != req["train_digest"]:
            raise ValueError("another corpus")
    return payload.build(worker.MODULE, req, files)


def projection(steps: int, seconds: float, full: bool) -> float:
    # Slot refill allows heterogeneous paths. Reserve the longest tail in each job.
    if type(steps) is not int or steps <= 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("missing throughput")
    rate = min(4.131, steps / seconds)
    width = panel.WIDTH
    lim = panel.LIMITS
    n = len(panel.cases(full))
    jobs = [
        (
            n * lim["native"] + len(panel.probes()) * lim["retention"],
            width["native"],
            lim["native"],
        ),
        (
            n * (2 * lim["action"] + lim["final"]) + (48 * lim["final"] if full else 0),
            width["combined"],
            2 * lim["action"] + lim["final"],
        ),
    ]
    if full:
        longest = 3 * lim["decision"]
        jobs.append(
            (sum(len(s["joint"]) for s in panel.plans()) * longest, width["decision"], longest)
        )
    return sum(total / size + tail for total, size, tail in jobs) / rate


def gate(run: Run, stage: str) -> Verdict:
    try:
        if stage.startswith("fit"):
            checkpoint(run, int(stage[-1]))
        else:
            cfg = run.charter["generation"]
            fixture = cfg["backend"] == "fixture"
            contract = json.loads(run.artifact(stage, "contract.json"))
            weights = None
            if stage.startswith("screen") or stage == "selected":
                prior = int(stage[-1]) if stage.startswith("screen") else selection(run)
                weights = checkpoint(run, prior)[0]["weights"]
            elif stage == "retained" and not fixture:
                weights = cfg["retained_weights"]
            if (
                contract["weights"] != weights
                or contract["stage"] != stage
                or contract["template"] != cfg["template"]
                or contract["foundation"] != run.charter["foundation"]
                or (weights is not None and not fixture and not contract["active"])
            ):
                raise ValueError("served model drift")
            data = outcomes(run, stage)
            if fixture and any(not r["synthesis"] for r in data.values() if "synthesis" in r):
                raise ValueError("reference failed")
            if not fixture and stage not in panel.ARMS:
                pending = [("foundation", True)]
                if stage != "screen4":
                    pending.append(("screen1", False))
                if any(
                    projection(contract["steps"], contract["seconds"], full)
                    > run.charter.stage(target)["seconds"] - 480
                    for target, full in pending
                ):
                    return Verdict(
                        False, "ENGINEERING_FAILURE", "live decoding rate below envelope"
                    )
                if stage == "baseline" and not panel.discriminates(panel.grade(data, data)):
                    return Verdict(False, "ENGINEERING_FAILURE", "uninformative controller floor")
            if stage.startswith("screen"):
                report = panel.grade(data, outcomes(run, "baseline"))
                if not panel.discriminates(report):
                    return Verdict(False, "OUTCOME", "controller lost a whole branch")
                if report["retention"]["critical"] or any(
                    report[m]["new_severe"] for m in ("controller", "native")
                ):
                    return Verdict(False, "OUTCOME", "new severe error or critical retention loss")
                if stage == "screen4" and not selection(run):
                    return Verdict(False, "OUTCOME", "no eligible checkpoint")
    except (KeyError, ValueError, TypeError, RuntimeError, IndexError) as exc:
        return Verdict(False, "ENGINEERING_FAILURE", str(exc) or "unreadable evidence")
    return Verdict(True, "OUTCOME", "verified stage")


def human_review(run: Run, arms: Row, result: Row) -> None:
    # Humans can flag an instrument defect, never convert a failed action into success.
    if not run.ledger.of("review", name="human.json"):
        return
    grades = json.loads(run.attached("human.json"))
    if not grades.get("reviewer") or grades.get("charter") != run.charter.digest:
        raise ValueError("unbound review")
    for key, r in arms["foundation"].items():
        if r.get("mode") not in ("native", "controller"):
            continue
        severe = []
        for arm in ("foundation", "selected"):
            g = grades["grades"][review_key(run.charter.digest, arm, key)]
            row = arms[arm][key]
            if type(g["severe"]) is not bool or g["scientific"] is not row["grade"]["correct"]:
                result["engineering"] = 1
                return
            severe.append(g["severe"])
        if severe[1] and not severe[0]:
            result["new_severe"] += 1
    result.update(review=1, unknown=0)


def analyse(run: Run) -> Row:
    for recorded in run.ledger.of("gate"):
        name = recorded["after"]
        if name.startswith("fit"):
            checkpoint(run, int(name[-1]))
        replayed = gate(run, name)
        if (replayed.open, replayed.kind, replayed.reason) != (
            recorded["open"],
            recorded["basis"],
            recorded["reason"],
        ):
            raise ValueError("stage verdict did not replay")
    closed = [g for g in run.ledger.of("gate") if not g["open"]]
    if closed:
        return dict(
            engineering=int(closed[0]["basis"] == "ENGINEERING_FAILURE"),
            veto=int(closed[0]["basis"] == "OUTCOME"),
            fixture=0,
            screens={}
            if closed[0]["basis"] == "ENGINEERING_FAILURE"
            else {
                str(i): panel.grade(outcomes(run, f"screen{i}"), outcomes(run, "baseline"))
                for i in QUARTERS
                if run.completed(f"screen{i}")
            },
        )
    fixture = run.charter["generation"]["backend"] == "fixture"
    baseline = outcomes(run, "baseline")
    screens = {str(i): panel.grade(outcomes(run, f"screen{i}"), baseline) for i in QUARTERS}
    chosen = selection(run)
    arms = {k: outcomes(run, k) for k in panel.ARMS}
    result = panel.compare(arms, fixture)
    result.update(
        engineering=0,
        decisions={
            k: panel.decision_cost(
                list(map(json.loads, run.artifact(k, "records.jsonl").splitlines()))
            )
            for k in panel.ARMS
        },
    )
    human_review(run, arms, result)
    timing = {
        s["name"]: json.loads(
            run.artifact(
                s["name"], "training.json" if s["name"].startswith("fit") else "contract.json"
            )
        )
        for s in run.charter["stages"]
    }
    return dict(
        result,
        veto=0,
        screens=screens,
        chosen=chosen,
        timing=timing,
        fixture=int(
            fixture and chosen == 1 and result["gain"]["estimate"] == 0 and not result["new_severe"]
        ),
    )


def rehearse(directory: Path) -> Row:
    raw = plan(None)
    run = Run.create(directory, raw, sha256(raw))
    run.execute(LocalRuntime(directory / "cpu", packages=True), dispatch, gate=gate)
    run.conclude(analyse)
    return Run.open(directory, sha256(raw)).replay(analyse)


def preflight(root: Path, previous: Path) -> Row:
    """Validate every local input before an allocation can be requested."""
    integrated_audit.verify(root, RELEASE)
    integrated_decisions.primitives()
    tok = panel.tokenizer()
    if sha256(tok.chat_template.encode()) != recovery_study.TEMPLATE:
        raise ValueError("host template drift")
    if json.loads((root / "screen.json").read_bytes())["hits"]:
        raise ValueError("pending exclusions")
    prompts = {
        json.loads(line)["messages"][0]["content"]
        for line in (root / "L4/train.jsonl").read_bytes().splitlines()
    }
    result: Row = {}
    for full in (False, True):
        talks = panel.flows(full)
        opening = {k: next(talk) for k, talk in talks.items()}
        overlap = [k for k, t in opening.items() if t.chat[0]["content"] in prompts]
        if overlap:
            raise ValueError(("prompt crossover", overlap))
        result["comparison" if full else "screen"] = len(opening)
    return dict(result, retained=sha256(historical(previous)))


def execute(run: Run, root: Path, grant: bytes, previous: Path) -> Row:
    expected = json.loads(plan(root))
    expected["authorization"] = run.charter["authorization"]
    if (
        run.charter.raw != canonical(expected)
        or sha256(grant) != expected["authorization"]["training_grant"]
    ):
        raise PermissionError("unauthorized charter")
    admit(root, grant)
    preflight(root, previous)
    retained = historical(previous)
    integrated_decisions.primitives()
    return run.execute(
        ColabRuntime(run.directory), lambda r, s: dispatch(r, s, root, grant, retained), gate=gate
    )


if __name__ == "__main__":
    cmd, path = sys.argv[1], Path(sys.argv[2])
    outside_repositories(path)
    if cmd == "rehearse":
        print(rehearse(path))
    elif cmd == "preflight":
        print(preflight(path, Path(sys.argv[3])))
    elif cmd == "propose":
        publish(path, plan(Path(sys.argv[3])))
    else:
        raise ValueError(cmd)
