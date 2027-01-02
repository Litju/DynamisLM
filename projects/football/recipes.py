"""RES-1109 bounded integrated development search. The harness owns all state and billing."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dynamislm.training_data.admission import (
    Purpose,
    Request,
    Source,
    SourceClass,
    authorize_training_bytes,
)
from projects.football import (
    balance,
    balance_eval,
    balance_study,
    balance_worker,
    campaign_panel,
    campaign_worker,
    claims,
    integrated_audit,
    integrated_decisions,
    recipe_corpus,
    recipe_worker,
    recovery_study,
    serving,
    serving_study,
    twins,
    v3_corpus,
    v3_eval,
)
from projects.football import recipe_eval as ev
from projects.football.corpus import Row
from projects.football.corpus_export import REVISION
from projects.football.corpus_sources import digest
from projects.harness import charter, payload
from projects.harness.colab import ColabRuntime
from projects.harness.ledger import Ledger, canonical, exclusive, publish, sha256
from projects.harness.runner import Run, Verdict, outside_repositories
from projects.harness.runtime import LocalRuntime
from projects.science import student_worker as sw

MODULE = "projects.football.recipes"
RATES = {"anchor": 5e-5, "low": 2e-5, "high": 1e-4}
SOURCE = "integrated-res1109"
MATCHED = ("anchor", "redesigned")
B_SOURCE = "integrated-res1110"
B_RELEASE = "761daa4d65b3d7f30c09d91efaf427da9fd7d7d18941d8a4099d51f147ed28b4"
RETAINED = "a32b1bd31c59bdcef534f922cf5865121af43354a36c04dfde84e02260d78eda"
CONTROL = "4bb29a7dbf204d5d5cd99438821e619fbf59055d6fa72cbaed805ae46a99879a"
CONFIRM = ("confirm-base", "confirm-best")
AXES = ("joint", "native_grounded", "synthesis_grounded", "episode", "complete", "retention")
ROLES = recipe_corpus.ROLES
BUDGET = dict(units=15, seconds=36000, allocations=1, max_rate=1.5, purchase=False)


@dataclass(frozen=True)
class RecipeConfig:
    fit: sw.Recipe
    corpus: str
    forward: int
    targets: int
    base: str = "Qwen/Qwen3-4B-Instruct-2507"
    revision: str = REVISION
    tokenizer: str = REVISION
    template: str = recovery_study.TEMPLATE
    modules: str = "all-linear"
    optimizer: str = "AdamW"
    schedule: str = "linear warmup, cosine over all 120 updates"
    precision: str = "FP16 base, FP32 LoRA"
    order: str = "student_worker.schedule"
    seconds: int = 4 * 1750 + 1400
    instrument: str = ev.VERSION


def quarter(stage: str) -> int:
    return int(stage[-1]) if stage[:-1] in (*RATES, "redesigned") else 0


def role_of(stage: str) -> str:
    if stage in CONFIRM:
        return "confirmation"
    return "probe" if quarter(stage) or stage == "baseline" else "selection"


def stages(cpu: bool, matched: bool = False) -> list[Row]:
    arms = MATCHED if matched else tuple(RATES)
    names = ["qualify", "baseline", "foundation", "prompted"]
    names.extend(f"{arm}{i}" for i in range(1, 5) for arm in arms)
    names.extend([*arms, *([] if matched else ["retained"]), *CONFIRM])
    out = []
    for name in names:
        fit = quarter(name)
        train = bool(fit or name == "qualify")
        files = balance_worker.QUALIFIED if name == "qualify" else balance_worker.MEASURED
        s = dict(
            name=name,
            module=recipe_worker.MODULE,
            attempts=1,
            gated=True,
            seconds=180 if cpu else 1750 if fit else 1400,
            uses=[] if cpu else ["gpu", "training"] if train else ["gpu"],
            outputs=[
                *files,
                *(balance_worker.TRAIN if fit else []),
                *([] if cpu else ["runtime.json"]),
            ],
        )
        if fit >= 3 or name in arms or name in CONFIRM:
            s["optional"] = "confirmation" if name in CONFIRM else name.rstrip("34")
        out.append(s)
    return out


def plan(
    root: Path, cpu: bool, package_b: Path | None = None, controls: Run | None = None
) -> bytes:
    release = v3_corpus.ANCHOR
    integrated_audit.verify(root, release)
    report = json.loads((root / "export.json").read_bytes())
    meta = balance_eval.loads((root / "manifest.jsonl").read_bytes())
    if (
        report["parent"] != balance_study.RELEASE
        or report["train"] != digest(root / "train.parquet")
        or json.loads((root / "screen.json").read_bytes())["hits"]
        or len(meta) != balance.ROWS
    ):
        raise ValueError("unverified export")
    lengths = [3 if cpu else m["tokens"] for m in meta]
    targets = [2 if cpu else m["supervised"] for m in meta]
    train = sha256(b"synthetic") if cpu else report["train"]
    configs = {
        k: asdict(
            RecipeConfig(
                replace(balance.RECIPE, learning_rate=v), train, sum(lengths), sum(targets)
            )
        )
        for k, v in RATES.items()
    }
    panels = {k: digest(root / f"{k}.json") for k in (*ROLES, "exact")}
    data = [
        dict(
            name=SOURCE,
            role="train",
            rights="Synthetic toy rows"
            if cpu
            else "V2.6 rights inherited. Blind audit and live RES-416 required.",
            sha256=train,
            lineages=sorted({m["lineage"] for m in meta}),
        )
    ]
    for role in ROLES:
        study = twins.Panel.load((root / f"{role}.json").read_bytes(), panels[role])
        data.append(
            dict(
                name=role,
                role=dict(probe="screen", selection="validation", confirmation="test")[role],
                rights="Synthetic development only",
                sha256=panels[role],
                lineages=sorted({w.lineage for w in study.worlds}),
            )
        )
    stages_ = stages(cpu, package_b is not None)
    body: Row = dict(
        schema=charter.SCHEMA,
        id="RES-1109-" + ("cpu" if cpu else "lr"),
        mission="RES-1109",
        track="integrated",
        purpose="ENGINEERING_QUALIFICATION" if cpu else "DEVELOPMENT",
        hypothesis="LR improves matched runnable pairs by ten points without harm.",
        if_unfavourable="Keep the foundation. No automatic second search.",
        arms=["foundation", "prompted", "retained", *RATES],
        conditions=list(AXES),
        controls=[
            "untouched FP16",
            "prompted check",
            "supplied registered receipt",
            "V2.6 before diagnostic",
        ],
        foundation=dict(model=configs["anchor"]["base"], revision=REVISION),
        training=configs,
        data=data,
        generation=dict(
            backend="fixture" if cpu else "native",
            release=release,
            panels=panels,
            lengths=lengths,
            targets=targets,
            objectives=[m["capability"] for m in meta],
            exact=report["exact"],
            retained=RETAINED,
            decoder="greedy",
            limits=ev.LIMITS,
            jobs=serving.JOBS,
            primitives=integrated_decisions.PINS,
            policy="prune persistent harm at half, Pareto then joint, confirm once",
            probes={r: [ev.probes(r), ev.scenarios(r)] for r in ROLES},
        ),
        analysis=dict(
            cluster="family",
            metrics=["engineering", "simulated", "selected", "front", "table", "confirmation"],
            primary="selected",
            draws=1000,
            seed=1109,
            minimum_clusters=5,
            margin=0.10,
        ),
        budget=dict(BUDGET, units=0, max_rate=0, seconds=5000) if cpu else BUDGET,
        stages=stages_,
        controllers=[MODULE],
        decisions=[
            dict(decision="INCONCLUSIVE", when=[["engineering", "==", 0]]),
            dict(decision="ENGINEERING_READY", when=[["simulated", "==", 1]]),
            dict(decision="NO_EFFECT_SHOWN", when=[["selected", "==", 0]]),
        ],
        bindings=charter.bind([MODULE, recipe_worker.MODULE]),
        authorization=dict(gpu=None, training_grant=None),
    )
    if package_b is not None:
        body["generation"]["anchor_isolation"] = v3_eval.isolation(
            balance_eval.loads((root / "train.jsonl").read_bytes())
        )
        matched_plan(body, package_b, cpu)
    if controls is not None:
        recovery_plan(body, controls, cpu)
    return canonical(body)


def recovery_plan(body: Row, source: Run, cpu: bool) -> None:
    from projects.football import v3_controls

    old = source.charter
    cfg = body["generation"]
    if (
        old.digest != v3_controls.CHARTER
        or digest(source.directory / "ledger.jsonl") != v3_controls.LEDGER
    ):
        raise ValueError("unverified control provenance")
    if "redesigned" not in cfg or body["foundation"] != old["foundation"]:
        raise ValueError("different foundation or study")
    for key in (
        "panels",
        "exact",
        "decoder",
        "limits",
        "jobs",
        "primitives",
        "probes",
        "frozen_parameters",
    ):
        if canonical(cfg[key]) != canonical(old["generation"][key]):
            raise ValueError(f"control mismatch: {key}")
    if not cpu and (
        canonical(body["training"]) != canonical(old["training"])
        or canonical(body["data"]) != canonical(old["data"])
    ):
        raise ValueError("different training or evaluation inputs")
    for path, pin in old["bindings"].items():
        if (
            path
            not in {
                "projects/football/recipe_eval.py",
                "projects/football/recipes.py",
                "src/dynamislm/training_data/admission.py",
            }
            and body["bindings"].get(path) != pin
        ):
            raise ValueError(f"control dependency drift: {path}")
    qualified(json.loads(source.artifact("qualify", "qualification.json")), old["generation"])
    retained = {}
    for name in ("foundation", "prompted"):
        files = old.stage(name)["outputs"]
        retained[name] = {file: sha256(source.artifact(name, file)) for file in files}
        receipt = json.loads(source.artifact(name, "finished.json"))
        if receipt["outputs"] != retained[name]:
            raise ValueError("control receipt mismatch")
    (release,) = source.ledger.of("released")
    cfg.update(
        scorer=ev.RECOVERY,
        retained_controls=retained,
        source_charter=old.digest,
        source_ledger=v3_controls.LEDGER,
        prior_seconds=release["elapsed_seconds"],
        prior_balance_change=round(release["settled_units"], 2),
        prior_units=round(source.status()["spent"]["units"], 5),
    )
    body["id"] += "-recovery"
    body["stages"] = [s for s in body["stages"] if s["name"] not in retained]
    if not cpu:
        body["budget"].update(seconds=23600, units=9.84)


def evaluation_file(run: Run, name: str, file: str) -> bytes:
    retained = run.charter["generation"].get("retained_controls", {})
    if name not in retained:
        return run.artifact(name, file)
    raw = run.attached(name + "-" + file)
    if sha256(raw) != retained[name][file]:
        raise ValueError("retained control drift")
    return raw


def matched_plan(body: Row, root: Path, cpu: bool) -> None:
    integrated_audit.verify(root, B_RELEASE)
    cfg = body["generation"]
    info = json.loads((root / "export.json").read_bytes())
    meta = balance_eval.loads((root / "manifest.jsonl").read_bytes())
    if (
        info["parent"] != v3_corpus.ANCHOR
        or info["exact"] != cfg["exact"]
        or any(digest(root / f"{role}.json") != val for role, val in cfg["panels"].items())
        or info["train"] != digest(root / "train.parquet")
        or len(meta) != balance.ROWS
        or json.loads((root / "screen.json").read_bytes())["hits"]
    ):
        raise ValueError("unverified package B")
    lengths = [3 if cpu else m["tokens"] for m in meta]
    targets = [2 if cpu else m["supervised"] for m in meta]
    for axis, values, tolerance in (("lengths", lengths, 0.10), ("targets", targets, 0.05)):
        for i in range(1, 5):
            exposed = sum(map(sum, quarters(values)[:i]))
            control = sum(map(sum, quarters(cfg[axis])[:i]))
            if abs(exposed - control) > tolerance * control:
                raise ValueError(f"unmatched {axis} at {30 * i}: {exposed} vs {control}")
    train = sha256(b"synthetic") if cpu else info["train"]
    body["data"].append(
        dict(
            name=B_SOURCE,
            role="train",
            sha256=train,
            lineages=sorted({m["lineage"] for m in meta}),
            rights="Toy"
            if cpu
            else "Private anchor derivative. Independent rights and blind review required.",
        )
    )
    for role, items in v3_eval.ITEMS.items():
        body["data"].append(
            dict(
                name="science-" + role,
                role=dict(probe="screen", selection="validation", confirmation="test")[role],
                sha256=sha256(canonical(v3_eval.questions(role))),
                lineages=[k for k, *_ in items],
                rights="Original synthetic DEV and repository summaries",
            )
        )
    anchor = body["training"]["anchor"]
    cfg["review"] = dict(
        paired_slots=24, maximum_net_losses=2, allowed_severe=0, maximum_disagreements=2
    )
    cfg["isolation"] = v3_eval.isolation(balance_eval.loads((root / "train.jsonl").read_bytes()))
    cfg.pop("retained")
    cfg.update(
        redesigned=dict(
            lengths=lengths,
            targets=targets,
            objectives=[m["capability"] for m in meta],
            release=B_RELEASE,
        ),
        policy=(
            "RES-1110 paired development and independent fresh compositions. Full dose "
            "only. Human reading before favourable result."
        ),
        calibration="Two discarded updates on the 20 longest anchor TRAIN rows.",
    )
    body.update(
        mission="RES-1110",
        id="RES-1110-v3" + ("-cpu" if cpu else ""),
        hypothesis=(
            "Does integrated supervision improve runnable pairs and scientific transfer "
            "over the action-heavy anchor?"
        ),
        arms=["foundation", "prompted", *MATCHED],
        conditions=[*AXES, "science", "retrieved"],
        controls=[*body["controls"][:-1], "BM25 V2 summaries", "exact planner"],
        training=dict(
            anchor=anchor,
            redesigned=dict(anchor, corpus=train, forward=sum(lengths), targets=sum(targets)),
        ),
    )
    body["generation"]["frozen_parameters"] = recipe_worker.FROZEN
    if not cpu:
        body["budget"] = dict(BUDGET, seconds=26400, units=11)
    body["analysis"]["metrics"].extend(["paired", "candidate", "review"])
    body["analysis"]["primary"] = "candidate"
    body["decisions"][-1:] = [
        dict(decision="NO_EFFECT_SHOWN", when=[["candidate", "==", 0]]),
        dict(
            decision="FAVOURABLE_DEVELOPMENT_RESULT",
            when=[["candidate", "==", 1], ["review", "==", 1]],
        ),
    ]


def exposure(run: Run, name: str) -> Row:
    cfg: Row = run.charter["generation"]
    return cfg["redesigned"] if name.startswith("redesigned") else cfg


def admit(root: Path, grant: bytes, expected: str, source_id: str = SOURCE) -> bytes:
    raw = (root / "train.parquet").read_bytes()
    if sha256(raw) != expected:
        raise PermissionError("changed training file")
    source = Source(source_id, "1", "sha256:" + expected, SourceClass.INSTRUCTION)
    return authorize_training_bytes(
        Request(source, Purpose.SFT, ("pretokenized assistant-only SFT",)), raw, grant
    )


def checkpoint(run: Run, name: str) -> tuple[Row, bytes, bytes]:
    cfg = run.charter["generation"]
    dose = exposure(run, name)
    info = json.loads(run.artifact(name, "training.json"))
    raw = sw.join_parts(run.artifact(name, "adapter.json"), lambda part: run.artifact(name, part))
    receipts = run.artifact(name, "receipts.json")
    history = json.loads(receipts)
    config = run.charter["training"][name[:-1]]
    recipe = sw.Recipe(**config["fit"])
    rows: Any = [SimpleNamespace(id=str(i), supervised=n) for i, n in enumerate(dose["targets"])]
    cuts = campaign_worker.boundaries(len(rows), recipe)
    q = quarter(name)
    campaign_worker.verify_receipts(history, rows, recipe, cuts[q - 1])
    start = cuts[q - 2] if q > 1 else 0
    if cfg["backend"] == "native":
        if "redesigned" in cfg and info["frozen"] != recipe_worker.FROZEN:
            raise ValueError("unexpected FP16 foundation")
        for update in history[start:]:
            nll = sum(info["summed_nll"][i] for i in update["rows"]) / update["supervised_tokens"]
            if not abs(nll - update["loss"]) < 1e-6:
                raise ValueError("loss accounting drift")
    if start:
        previous = name[:-1] + str(q - 1)
        if (
            canonical(history[:start]) != run.artifact(previous, "receipts.json")
            or info["frozen"] != json.loads(run.artifact(previous, "training.json"))["frozen"]
        ):
            raise ValueError("prefix drift")
    if (
        info["checkpoint"] != sha256(raw)
        or info["receipts"] != sha256(receipts)
        or info["train_digest"] != config["corpus"]
        or info["weights"] != history[-1]["weights"]
        or info["end"] != len(history)
        or info["cuts"] != cuts
        or info["tokens"]
        != sum(campaign_worker.workload(dose["lengths"], recipe)[start : len(history)])
        or info["targets"] != sum(r["supervised_tokens"] for r in history[start:])
        or not set(map(str, cfg["exact"])) <= {i for r in history for i in r["rows"]}
    ):
        raise ValueError("checkpoint drift")
    return info, raw, receipts


def dispatch(
    run: Run,
    name: str,
    root: Path,
    grant: bytes,
    previous: Path,
    package_b: Path | None = None,
    grant_b: bytes = b"",
) -> bytes:
    cfg = run.charter["generation"]
    cpu = cfg["backend"] == "fixture"
    q = quarter(name)
    role = role_of(name)
    arm = name[:-1] if q else name
    if name == "confirm-best":
        arm = selection(run)[1]
        if not arm:
            raise ValueError("no eligible recipe")
    config = run.charter["training"][arm if arm in run.charter["training"] else "anchor"]
    window = run.ledger.of("window", slot=name)[-1]["seconds"]
    req: Row = dict(
        stage=name,
        backend=cfg["backend"],
        quarter=q,
        role=role,
        recipe=config["fit"],
        foundation=run.charter["foundation"],
        template=config["template"],
        weights=None,
        window=window,
        expires_at=time.time() + window - 1,
        served=balance_study.SERVED,
        panel=cfg["panels"][role],
        exact=cfg["panels"]["exact"],
    )
    files = {}
    req["v3"] = "redesigned" in cfg
    if req["v3"] and run.ledger.of("lapsed"):
        raise RuntimeError("stop after failed optional stage")
    if q or name == "qualify":
        dose = exposure(run, name)
        req.update(
            train_digest=config["corpus"],
            lengths=dose["lengths"],
            cuts=campaign_worker.boundaries(len(dose["lengths"]), sw.Recipe(**config["fit"])),
            later=sum(
                s["seconds"]
                for s in run.charter["stages"]
                if s["name"] != name and not run.completed(s["name"])
            ),
        )
        if not cpu:
            if (
                req["v3"]
                and grants_digest(grant, grant_b) != run.charter["authorization"]["training_grant"]
            ):
                raise PermissionError("grant bundle drift")
            if arm == "redesigned":
                if not package_b:
                    raise PermissionError("missing package B")
                files["train.parquet"] = admit(package_b, grant_b, config["corpus"], B_SOURCE)
            else:
                files["train.parquet"] = admit(root, grant, config["corpus"])
    if name != "qualify":
        files["panel.json"] = run.attached(role + ".json")
        if role == "probe":
            files["exact.json"] = run.attached("exact.json")
        for key, mod in zip(
            integrated_decisions.PINS, integrated_decisions.primitives(), strict=True
        ):
            files[key.replace(".", "/") + ".py"] = Path(mod.__file__).read_bytes()
    if arm in run.charter["training"] and q != 1:
        info, files["checkpoint"], files["receipts.json"] = checkpoint(
            run, arm + str(q - 1 if q else 4)
        )
        req.update(
            {k: info.get(k) for k in ("weights", "frozen", "receipts", "checkpoint", "identity")}
        )
    if name == "retained" and not cpu:
        old = Run.open(previous, CONTROL)
        info, files["checkpoint"] = balance_study.trained(old, "before")
        if sha256(files["checkpoint"]) != RETAINED:
            raise ValueError("wrong diagnostic")
        req.update({k: info[k] for k in ("weights", "checkpoint", "identity")})
    if cpu:
        req["ability"] = {"high": "harm", "low": "decline", "anchor": "checks"}.get(arm, "constant")
    if cpu and req["v3"]:
        req["ability"] = "checks" if arm == "redesigned" else "constant"
    return payload.build(recipe_worker.MODULE, req, files)


def panel_of(run: Run, key: str) -> twins.Panel:
    return twins.Panel.load(run.attached(key + ".json"), run.charter["generation"]["panels"][key])


@lru_cache(maxsize=32)
def results(run: Run, name: str) -> Row:
    cfg = run.charter["generation"]
    role = role_of(name)
    c = json.loads(evaluation_file(run, name, "contract.json"))
    if (
        c["version"] != ev.VERSION
        or c["arm"] != name
        or c["limits"] != ev.LIMITS
        or c["panel"] != cfg["panels"][role]
    ):
        raise ValueError("instrument drift")
    cpu = cfg["backend"] == "fixture" and name not in cfg.get("retained_controls", {})
    stage = name
    if name in run.charter["training"]:
        stage = name + "4"
    if name == "confirm-best":
        stage = selection(run)[1] + "4"
    expected = None
    if quarter(stage):
        expected = json.loads(run.artifact(stage, "training.json"))["weights"]
    elif name == "retained" and not cpu:
        expected = "86217af0b89a8b98d19d3286568f0ab48b0181aac6f111d25c3add00a05db9c0"
    if c["weights"] != expected:
        raise ValueError("wrong evaluated adapter")
    if not cpu:
        audits = c["audits"]
        bound = serving_study.TOLERANCE["greedy"]
        if (
            not {"action", "native", "final"}
            <= {a["channel"] for a in audits.values() if a["tokens"] > 0}
            or max(a["regret"] for a in audits.values()) > bound["regret"]
            or sum(a["differs"] for a in audits.values())
            > max(1, bound["share"] * sum(a["tokens"] for a in audits.values()))
        ):
            raise ValueError("decoder parity")
        if "redesigned" in cfg and role == "probe" and not 0 <= c["validation_call_nll"] < math.inf:
            raise ValueError("invalid validation NLL")
        if role == "probe" and len(c["forced"]) != len(cfg["exact"]):
            raise ValueError("incomplete forced probes")
        if name not in ("foundation", "prompted", "baseline", "confirm-base"):
            for key in ("adapter", "disabled"):
                if not c[key]["choices"] or not c[key]["largest"] <= balance_study.SERVED:
                    raise ValueError("serving parity")
    return ev.replay(
        panel_of(run, role),
        role,
        panel_of(run, "exact") if role == "probe" else twins.Panel((), ()),
        name,
        balance_eval.loads(evaluation_file(run, name, "records.jsonl")),
        json.loads(evaluation_file(run, name, "outcomes.json")),
        None if cpu else campaign_panel.tokenizer(),
        v3="redesigned" in cfg,
        scorer=cfg.get("scorer", ev.VERSION),
    )


def harm(row: Row) -> set[str]:
    return {
        k
        for k in ("native_grounded", "synthesis_grounded", "retention", "complete")
        if row["metrics"][k]["gain"]["high"] < -0.20
    }


def exclusion(row: Row, base: Row) -> str:
    m = row["metrics"]
    if any(row["transitions"].get(k) for k in ("clear-severe", "unresolved-severe")):
        return "new severe flag"
    if row["states"].get("unresolved", 0) > Counter(base["states"].values())["unresolved"]:
        return "increased uncertainty"
    p, b = row["planner"], base["planner"]
    if not all(p[k]["success"] > 0 for k in ("investigate", "stop")):
        return "constant stop or acquisition"
    if p["illegal"] or p["completed"] < b["completed"] - 0.1 or p["regret"] > b["regret"] + 0.1:
        return "decision risk"
    if m["unauthorized"]["gain"]["estimate"] > 0.1:
        return "more unauthorized requests"
    if any(m[k]["gain"]["estimate"] < -0.1 for k in AXES):
        return "capability regression"
    if (
        min(m[k]["rate"] for k in ("joint_a", "joint_b")) == 0
        or m["joint"]["gain"]["estimate"] < 0.1
    ):
        return "no discrimination gain"
    return ""


def pareto(rows: Row) -> list[str]:
    def dominates(a: Row, b: Row) -> bool:
        return all(a[k] >= b[k] for k in a) and any(a[k] > b[k] for k in a)

    return sorted(k for k, v in rows.items() if not any(dominates(u, v) for u in rows.values()))


def excluded(run: Run, name: str, row: Row, base: Row) -> str:
    reason = exclusion(row, base)
    if reason or "redesigned" not in run.charter["training"]:
        return reason
    if name == "confirm-best" and row["metrics"]["science"]["rate"] <= 0.5:
        return "fresh compositions"
    return v3_eval.guard(row, results(run, name), base)


def selection(run: Run) -> tuple[list[str], str]:
    base = results(run, "foundation")
    eligible = {}
    for arm in run.charter["training"]:
        if arm in run.skipped() or not run.completed(arm):
            continue
        row = ev.compare(results(run, arm), base)
        if not excluded(run, arm, row, base):
            eligible[arm] = {k: row["metrics"][k]["rate"] for k in AXES}
            if "science" in row["metrics"]:
                eligible[arm]["science"] = row["metrics"]["science"]["rate"]
            eligible[arm].update(
                regret=-row["planner"]["regret"],
                completed=row["planner"]["completed"],
                cost=-sum(
                    json.loads(run.artifact(arm + str(q), "training.json"))["seconds"]
                    for q in range(1, 5)
                ),
            )
    front = pareto(eligible)
    return front, max(front, key=lambda k: (eligible[k]["joint"], k == "anchor"), default="")


def qualified(info: Row, cfg: Row) -> None:
    if info["problems"] or not 0 < info["seconds"] < math.inf or info["updates"] != 2:
        raise ValueError("qualification failed")
    if cfg["backend"] == "fixture":
        return
    bound = serving_study.TOLERANCE["greedy"]
    for channel in ("action", "native"):
        check = info["calibration"][channel]
        if (
            not 0 < check["tokens"] == len(check["ids"])
            or not 0 <= check["regret"] <= bound["regret"]
            or check["differs"] > max(1, bound["share"] * check["tokens"])
        ):
            raise ValueError("calibration parity")
    lengths = cfg["lengths"]
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])[:20]
    examples: Any = [SimpleNamespace(id=str(i), supervised=cfg["targets"][i]) for i in order]
    campaign_worker.verify_receipts(info["receipts"], examples, balance.RECIPE, 2)
    tokens = campaign_worker.workload([lengths[i] for i in order], balance.RECIPE)[1]
    if (
        info["rows"] != list(map(str, order))
        or info["longest"] != max(lengths)
        or not 0 < info["peak_bytes"] <= info["total_bytes"]
        or info["tokens"] != tokens
        or any(
            info[k]["choices"] is not True or not 0 <= info[k]["largest"] <= balance_study.SERVED
            for k in ("disabled", "reload")
        )
        or max(sum(x) for x in quarters(lengths)) * info["seconds"] / tokens + 800 > 1750
    ):
        raise ValueError("qualification or time projection failed")


def gate(run: Run, name: str) -> Verdict:
    try:
        if name == "qualify":
            info = json.loads(run.artifact(name, "qualification.json"))
            qualified(info, run.charter["generation"])
        else:
            if quarter(name):
                checkpoint(run, name)
            found = results(run, name)
            if quarter(name) == 2:
                base = results(run, "baseline")
                if harm(ev.compare(found, base)) & harm(
                    ev.compare(results(run, name[:-1] + "1"), base)
                ):
                    arm = name[:-1]
                    skip = (arm + "3", arm + "4", arm)
                    if arm == "redesigned" and "anchor" in run.skipped():
                        return Verdict(True, "OUTCOME", "both arms harmed", (*skip, *CONFIRM))
                    return Verdict(True, "OUTCOME", "persistent harm", skip)
            if (
                name in ("retained", "redesigned")
                or (name == "anchor" and "redesigned" in run.skipped())
            ) and not selection(run)[1]:
                return Verdict(True, "OUTCOME", "no eligible recipe", CONFIRM)
        return Verdict(True, "OUTCOME", "verified")
    except (ValueError, KeyError, RuntimeError, TypeError, ArithmeticError, IndexError) as error:
        return Verdict(False, "ENGINEERING_FAILURE", str(error))


def quarters(lengths: list[int]) -> list[list[int]]:
    tokens = campaign_worker.workload(lengths, balance.RECIPE)
    return [tokens[i : i + 30] for i in range(0, len(tokens), 30)]


def training(run: Run, name: str) -> Row:
    cfg = exposure(run, name)
    info, raw, receipts = checkpoint(run, name)
    history = json.loads(receipts)
    updates = history[-30:]
    rows = [int(i) for r in history for i in r["rows"]]
    objective: Counter[str] = Counter()
    losses: Counter[str] = Counter()
    for i in rows:
        objective[cfg["objectives"][i]] += cfg["targets"][i]
    for i, nll in info.get("summed_nll", {}).items():
        losses[cfg["objectives"][int(i)]] += nll
    counts: Counter[str] = Counter()
    for r in updates:
        for key in r["rows"]:
            counts[cfg["objectives"][int(key)]] += cfg["targets"][int(key)]
    return dict(
        updates=info["end"],
        rows=len(rows),
        dropped=0,
        forward=sum(cfg["lengths"][i] for i in rows),
        targets=sum(objective.values()),
        objective=dict(objective),
        quarter_nll={k: v / counts[k] for k, v in losses.items()},
        clipped=sum(r["gradient_norm"] > 1 for r in updates),
        retries=sum(r["overflow_retries"] for r in updates),
        trainable=info.get("trainable"),
        optimizer_bytes=info.get("optimizer_bytes"),
        state_bytes=len(raw),
        seconds=info["seconds"],
        peak_bytes=info["peak_bytes"],
    )


def analyse(run: Run) -> Row:
    results.cache_clear()
    cpu = run.charter["generation"]["backend"] == "fixture"
    if any(not g["open"] for g in run.ledger.of("gate")):
        return dict(engineering=0, simulated=int(cpu))
    for recorded in run.ledger.of("gate"):
        verdict = gate(run, recorded["after"])
        if not verdict.open or list(verdict.skip) != recorded.get("skip", []):
            raise ValueError("gate did not replay")
    table = {}
    front, winner = selection(run)
    bases: Row = {}
    retained = run.charter["generation"].get("retained_controls", {})
    names = [s["name"] for s in run.charter["stages"][1:]]
    names[1:1] = list(retained)
    for name in names:
        if name in run.skipped() or (name not in retained and not run.completed(name)):
            cause = next(
                (r["reason"] for r in run.ledger.of("gate") if name in r.get("skip", [])),
                "engineering failure",
            )
            table[name] = dict(stop=cause)
            continue
        role = role_of(name)
        data = results(run, name)
        base = bases.setdefault(role, data)
        row = ev.compare(data, base)
        contract = json.loads(evaluation_file(run, name, "contract.json"))
        row.update(
            seconds=contract["seconds"],
            peak_bytes=contract["peak_bytes"],
            forced=contract.get("forced", []),
            front=name in front,
            stop="retained" if name in retained else "completed",
        )
        if "redesigned" in run.charter["training"]:
            row["validation_call_nll"] = contract.get("validation_call_nll")
            row["reliability"] = {
                axis: v3_eval.level(data["scores"], axis)
                for axis in ("joint_a", "joint_b", "apart_a", "apart_b")
            }
        if quarter(name):
            row["training"] = training(run, name)
            row["rate"] = run.charter["training"][name[:-1]]["fit"]["learning_rate"]
            row["seed"] = balance.RECIPE.seed
        if name in run.charter["training"] or name == "confirm-best":
            row["excluded"] = excluded(run, name, row, base)
        table[name] = row
    extra: Row = {}
    if "redesigned" in run.charter["training"]:
        paired = {}
        for suffix in ("1", "2", "3", "4", ""):
            a, b = (arm + suffix for arm in MATCHED)
            if all(k not in run.skipped() and run.completed(k) for k in (a, b)):
                paired[suffix or "selection"] = ev.compare(results(run, b), results(run, a))
        passed = bool(winner and table["confirm-best"].get("excluded") == "")
        review = (
            v3_eval.review(run, run.attached("human.json"), {a: results(run, a) for a in CONFIRM})
            if passed and not cpu
            else False
        )
        if "selection" in paired:
            paired["selection"]["exclusion_vs_anchor"] = excluded(
                run, "redesigned", paired["selection"], results(run, "anchor")
            )
        extra = dict(paired=paired, candidate=int(passed and review), review=int(review))
        if cpu and (winner != "redesigned" or not passed):
            raise ValueError("synthetic V3 comparison failed")
    elif cpu and (
        winner != "anchor" or "high3" not in run.skipped() or not run.completed("confirm-best")
    ):
        raise ValueError("synthetic search did not exercise prune, continue and confirmation")
    missing = any(
        not run.completed(s["name"]) and s["name"] not in run.skipped()
        for s in run.charter["stages"]
    )
    return dict(
        engineering=int(not run.ledger.of("lapsed") and not missing),
        simulated=int(cpu),
        selected=int(bool(winner)),
        table=table,
        front=front,
        confirmation=winner,
        **extra,
    )


def preflight(root: Path, v3: bool = False) -> None:
    tok = campaign_panel.tokenizer()
    if sha256(tok.chat_template.encode()) != recovery_study.TEMPLATE:
        raise ValueError("template drift")
    rows = balance_eval.loads((root / "train.jsonl").read_bytes())
    meta = balance_eval.loads((root / "manifest.jsonl").read_bytes())
    for chat, m, (ids, labels) in zip(rows, meta, balance_study.import_rows(root), strict=True):
        rebuilt = dict(m)
        e = recipe_corpus.encode(tok, chat, rebuilt)
        if e["input_ids"] != ids or e["labels"] != labels or m != rebuilt:
            raise ValueError("export drift")
    exact_raw = (root / "exact.json").read_bytes()
    exact = twins.Panel.load(exact_raw, sha256(exact_raw))
    indices = json.loads((root / "export.json").read_bytes())["exact"]
    for i, w in zip(indices, exact.worlds, strict=True):
        if (
            rows[i]["messages"][0]["content"] != w.text
            or meta[i]["update"] >= 30
            or meta[i]["repair"]
            or meta[i]["kind"] != "tool"
        ):
            raise ValueError("unconsumed lesson")
    rooms = {c: j["capacity"] for j in serving.JOBS for c in j["channels"]}
    for role in ROLES:
        raw = (root / f"{role}.json").read_bytes()
        study = twins.Panel.load(raw, sha256(raw))
        for w in study.worlds:
            reference = claims.reference(w.case)
            grade = ev.grade(w.case, reference, "eos")
            outcome = dict(reply=reference, grade=grade, severity=grade["severity"])
            if not ev.checked(w, outcome, [])["grounded"]:
                raise ValueError("reference failed")
        for flow in ev.flows(study, role, exact, role == "selection", v3).values():
            t = next(flow)
            ids = tok.apply_chat_template(
                t.chat, tools=t.tools, tokenize=True, add_generation_prompt=True
            )
            if len(ids) + ev.LIMITS[t.channel] > rooms[t.channel]:
                raise ValueError("prompt overflow")
    integrated_decisions.primitives()


def compare(run: Run) -> None:
    from projects.football import recipe_report

    raw = (run.directory / "metrics.json").read_bytes()
    (decision,) = run.ledger.of("decision")
    if sha256(raw) != decision["metrics_sha256"]:
        raise ValueError("stored metrics differ from decision")
    metrics = json.loads(raw)
    if metrics.get("table"):
        recipe_report.export(run, metrics)
    lines = [
        "# "
        + (
            "Synthetic rehearsal"
            if run.charter["generation"]["backend"] == "fixture"
            else "Development"
        ),
        "Science and Reason count grounded native and supplied-receipt answers.",
        "![Checkpoint curves](curves.svg)" if metrics.get("table") else "Incomplete evidence.",
        "",
        "Stage | Rows | Science | Reason | Joint | Episode | Retention | Illegal | Severe | Status",
        "---|---:|---:|---:|---:|---:|---:|---:|---:|---",
    ]
    for name, row in metrics.get("table", {}).items():
        if "metrics" not in row:
            lines.append(f"{name} | | | | | | | | | {row['stop']}")
            continue
        values = []
        for k in ("native_grounded", "synthesis_grounded", "joint", "episode", "retention"):
            m = row["metrics"][k]
            values.append(f"{m['passes']}/{m['total']}")
        lines.append(
            " | ".join(
                [
                    name,
                    str(row.get("training", {}).get("rows", "")),
                    *values,
                    f"{row['planner']['illegal']:.2%}",
                    str(row["states"].get("severe", 0)),
                    "Pareto" if row["front"] else row.get("excluded") or row["stop"],
                ]
            )
        )
    publish(run.directory / "comparison.md", ("\n".join(lines) + "\n").encode())


def finish(run: Run, human: Path | None = None) -> None:
    if run.ledger.unreleased():
        raise RuntimeError("verify teardown before analysis")
    if not run.ledger.of("decision"):
        with exclusive(run.directory):
            run.ledger = Ledger(run.directory / "ledger.jsonl")
            run.reconcile()
            for stage in run.charter["stages"]:
                if run.completed(stage["name"]) and not run._gate(stage, gate):
                    break
        if (
            "redesigned" in run.charter["training"]
            and run.charter["generation"]["backend"] == "native"
            and run.completed("confirm-best")
            and not run.ledger.of("lapsed")
            and all(g["open"] for g in run.ledger.of("gate"))
        ):
            from projects.football import recipe_report

            recipe_report.blind(run, {})
            base = results(run, "confirm-base")
            row = ev.compare(results(run, "confirm-best"), base)
            if not excluded(run, "confirm-best", row, base) and not run.ledger.of(
                "review", name="human.json"
            ):
                if human is None:
                    print("Awaiting independent human grades for blind.json. Resume with --human.")
                    return
                grades = human.read_bytes()
                v3_eval.validate_grades(run, grades)
                run.attach("human.json", grades)
        print(run.conclude(analyse))
    print(Run.open(run.directory, run.charter.digest).replay(analyse))
    compare(run)


def grants_digest(a: bytes, b: bytes) -> str:
    return sha256(balance_study.bundle({"before": a, "after": b}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("plan", "dry-run", "fit-resume", "replay", "compare"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--digest")
    parser.add_argument("--grant", type=Path)
    parser.add_argument("--package-b", type=Path)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--grant-b", type=Path)
    parser.add_argument("--human", type=Path)
    parser.add_argument("--authorized", type=Path)
    parser.add_argument("--previous", type=Path, default=Path.home() / "data/v26/run")
    a = parser.parse_args()
    outside_repositories(a.path)
    if a.task in ("replay", "compare"):
        if not a.digest:
            parser.error("supply the frozen --digest")
        run = Run.open(a.path, a.digest)
        print(run.replay(analyse))
        compare(run)
        return
    if a.task == "fit-resume" and a.path.exists() and a.digest:
        retained = Run.open(a.path, a.digest)
        if retained.ledger.of("released"):
            finish(retained, a.human)
            return
    if not a.root:
        parser.error("supply the private --root")
    cpu = a.task == "dry-run"
    controls = None
    if a.controls:
        from projects.football import v3_controls

        controls = Run.open(a.controls, v3_controls.CHARTER)
    raw = plan(a.root, cpu, a.package_b, controls)
    grant_b = b""
    grant = b""
    if a.package_b and not cpu:
        preflight(a.package_b, True)
    if a.task == "plan":
        preflight(a.root)
        publish(a.path, raw)
        print(sha256(raw))
        return
    if not cpu:
        if not (a.grant and a.authorized and a.digest):
            parser.error("supply --authorized charter, --digest and --grant")
        grant = a.grant.read_bytes()
        auth = charter.load(a.authorized.read_bytes(), a.digest)
        raw = canonical(dict(json.loads(raw), authorization=auth["authorization"]))
        if a.package_b:
            if not a.grant_b:
                parser.error("supply --grant-b")
            grant_b = a.grant_b.read_bytes()
        expected_grant = grants_digest(grant, grant_b) if a.package_b else sha256(grant)
        if raw != auth.raw or expected_grant != auth["authorization"]["training_grant"]:
            raise PermissionError("authorization drift")
        admit(a.root, grant, auth["training"]["anchor"]["corpus"])
        preflight(a.root)
        if a.package_b:
            admit(a.package_b, grant_b, auth["training"]["redesigned"]["corpus"], B_SOURCE)
        else:
            balance_study.trained(Run.open(a.previous, CONTROL), "before")
    expected = sha256(raw)
    run = Run.open(a.path, expected) if a.path.exists() else Run.create(a.path, raw, expected)
    if run.ledger.of("released"):
        finish(run)
        return
    for key in (*ROLES, "exact"):
        run.attach(key + ".json", (a.root / (key + ".json")).read_bytes())
    if controls:
        for name, files in run.charter["generation"]["retained_controls"].items():
            for file in files:
                run.attach(name + "-" + file, controls.artifact(name, file))
            row = ev.compare(results(run, name), results(run, "foundation"))
            metric = row["metrics"]["correct_check_without_action"]
            if (metric["total"], metric["passes"]) != (192, 82 if name == "prompted" else 0):
                raise ValueError("retained control regression")
    print(expected, flush=True)
    runtime = LocalRuntime(a.path / "cpu", packages=True) if cpu else ColabRuntime(a.path)
    print(
        run.execute(
            runtime,
            lambda r, s: dispatch(r, s, a.root, grant, a.previous, a.package_b, grant_b),
            gate=gate,
        )
    )
    finish(run)


if __name__ == "__main__":
    main()
