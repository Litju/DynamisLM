"""RES-1095 V2.5: does the serving path explain the failures of the RES-1092 step-57 adapter?

Inference only. One allocation, eight cells: two sets of weights, two precisions, two decoders.
A serving path is qualified on unrelated prompts before any study world is decoded. The decision
uses one registered mode, FP16 with greedy decoding, and only if the original failure is there in
NF4 on fresh worlds. No outcome promotes the adapter or authorizes training.
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from projects.football import (
    campaign,
    campaign_panel,
    claims_v4,
    exposure,
    integrated_decisions,
    recovery_corpus,
    recovery_decisions,
    recovery_study,
    twins,
)
from projects.football import serving as sv
from projects.football import serving_worker as worker
from projects.football.corpus import Row
from projects.football.corpus_export import REVISION
from projects.football.instrument import _severity
from projects.football.integrated_study import RECIPE
from projects.harness import decision, payload
from projects.harness.charter import SCHEMA, bind
from projects.harness.colab import ColabRuntime
from projects.harness.ledger import Ledger, canonical, publish, sha256
from projects.harness.runner import Run, Verdict, outside_repositories
from projects.harness.runtime import LocalRuntime
from projects.science import student_worker as sw

MODULE = "projects.football.serving_study"
MISSION = "RES-1095"
# The retained RES-1092 checkpoint: joined file and named adapter tensors.
CHECKPOINT = "7ce4e1d7815735b965a3e2d4a4aede33d75fa47cdd2a654314bbee7a84cb2883"
WEIGHTS = "bbddc7570c0a8265c889fda87d86f5b876fe1ff17bb1c17a1eae60623a7e7d03"
RECEIPTS_UPDATES = 57
RECIPE_FIELDS = dict(rank=RECIPE.rank, alpha=RECIPE.alpha, dropout=RECIPE.dropout)
# With the real weights on a CPU, 1 of 1,710 greedy tokens lay below the reference choice, by 0.031,
# and 3 of 1,807 sampled tokens differed. A GPU rounds larger batches differently, so these limits
# leave room. The share stops a planted cache fault in the tests. The regret of 1.0 is a choice: a
# token that lies further below the reference is a fault and not a near tie.
TOLERANCE: Row = dict(greedy=dict(regret=1.0, share=0.01), sampled=dict(share=0.03))
SECONDS: Row = {"qualify": 2700, "arm": 7200}
# Loading, transfer and collection inside a stage window.
OVERHEAD = 480
REVIEW_SAMPLE = 48
SCENARIOS: dict[str, Row] = {
    # Ability of each cell's scripted replies, and of the qualification.
    "serving": {"nf4": "broken", "fp16": "good"},
    "targets": {"nf4": "broken", "fp16": "declines"},
    "neither": {"nf4": "broken", "fp16": "broken"},
    "healthy": {"nf4": "good", "fp16": "good"},
}
EXPECTED = {
    "serving": ("ISOLATE_DECODING_BEFORE_DATA", "FAVOURABLE_DEVELOPMENT_RESULT"),
    "targets": ("INVESTIGATE_DECISION_TARGETS", "NO_EFFECT_SHOWN"),
    "neither": ("SERVING_DOES_NOT_FULLY_EXPLAIN", "NO_EFFECT_SHOWN"),
    "healthy": ("FAILURE_NOT_REPRODUCED", "INCONCLUSIVE"),
}
RULES: list[Row] = [
    dict(decision="INCONCLUSIVE", when=[["engineering", ">", 0]]),
    dict(decision="INCONCLUSIVE", when=[["diagnosis.reproduced", "<", 1]]),
    # Serving does not explain a reproduced failure that is still there in FP16.
    dict(decision="NO_EFFECT_SHOWN", when=[["diagnosis.fails", ">", 0]]),
    dict(
        decision="FAVOURABLE_DEVELOPMENT_RESULT",
        when=[["diagnosis.recovers", "==", 2], ["review", "==", 1]],
    ),
]


# ------------------------------------------------------------------ charter


def _stages(fixture: bool) -> list[Row]:
    stages = []
    for kind, names in (
        ("qualify", [f"qualify-{p}" for p in sv.PRECISIONS]),
        ("arm", [f"{w}-{p}" for p in sv.PRECISIONS for w in sv.WEIGHTS]),
    ):
        for name in names:
            outputs = worker.QUALIFIED if kind == "qualify" else worker.MEASURED
            stages.append(
                dict(
                    name=name,
                    module=worker.MODULE,
                    seconds=120 if fixture else SECONDS[kind],
                    attempts=1,
                    uses=[] if fixture else ["gpu"],
                    outputs=[*outputs] + ([] if fixture else ["runtime.json"]),
                    gated=True,
                )
            )
    return stages


def plan(study: twins.Panel, scenario: str | None = None) -> bytes:
    """The whole study. With a ``scenario`` it is a CPU rehearsal on scripted replies."""
    fixture = scenario is not None
    parts = json.loads(study.raw)
    specs = [s for s in recovery_decisions.scenarios() if s["role"] == "validation"]
    data = [
        dict(
            name="fresh-twins",
            role="validation",
            rights="Original synthetic worlds. Development only.",
            sha256=sha256(canonical(parts["worlds"])),
            lineages=sorted({w.lineage for w in study.worlds}),
        ),
        dict(
            name="exposure-lessons",
            role="train",
            rights="Rows of the private V2.3 release, read again and never trained on here.",
            sha256=sha256(canonical(parts["lessons"])),
            lineages=sorted({x.world.lineage for pair in study.lessons for x in pair}),
        ),
        dict(
            name="retention",
            role="screen",
            rights="Original paired probes",
            sha256=sha256(canonical(recovery_corpus.PROBES)),
            lineages=[p[0] for p in recovery_corpus.PROBES],
        ),
        dict(
            name="planner",
            role="screen",
            rights="Synthetic finite laws",
            sha256=sha256(canonical(specs)),
            lineages=["holdout"],
        ),
        dict(
            name="serving-calibration",
            role="calibration",
            rights="Original prompts without sport, measurement or study tools",
            sha256=worker.prompts_digest(),
            lineages=["stationery-shop", "general-text"],
        ),
    ]
    budget = sum(s["seconds"] for s in _stages(fixture)) + 600
    generation: Row = dict(
        backend="fixture" if fixture else "native",
        scenario=scenario,
        instrument=sv.VERSION,
        scorer=claims_v4.VERSION,
        exposure=exposure.VERSION,
        panel=sha256(study.raw),
        cells=list(sv.CELLS),
        limits=sv.LIMITS,
        jobs=list(sv.JOBS),
        sampling=sv.SAMPLING,
        seed=sv.SEED,
        margin=sv.MARGIN,
        tolerance=TOLERANCE,
        template=recovery_study.TEMPLATE,
        checkpoint=CHECKPOINT,
        weights=WEIGHTS,
        overhead=OVERHEAD,
        recipe=RECIPE_FIELDS,
        primitives=integrated_decisions.PINS,
        review=dict(slots=REVIEW_SAMPLE, maximum_disagreement=0.1),
    )
    return canonical(
        dict(
            schema=SCHEMA,
            id=f"{MISSION}-cpu-{scenario}" if fixture else f"{MISSION}-v2.5",
            mission=MISSION,
            track="integrated",
            purpose="ENGINEERING_QUALIFICATION" if fixture else "DEVELOPMENT",
            hypothesis="With plain FP16 weights and greedy decoding, the step-57 adapter finishes "
            "its explanations and plans allowed comparisons within ten points of the untouched "
            "foundation, although it fails at both in NF4 on the same fresh worlds.",
            if_unfavourable="Serving does not explain the failure. Keep the untouched foundation. "
            "Any V2.6 proposal must address supervision or decision targets.",
            arms=list(sv.CELLS),
            conditions=["plan", "episode", "assisted synthesis", "no tool", "decisions", "lessons"],
            controls=[
                "Reference recomputation of every calibration token, foundation and adapter",
                "Adapter disabled and at scale zero gives the foundation's exact scores",
                "Allowed and refused twins that differ only in one procedure code",
                "Lessons used and not used by update 57, matched by family and answer",
                "The same random stream for one turn in every sampled cell",
                "The original NF4 greedy mode, on the same fresh worlds",
                "Paired recall probes with two phrasings",
            ],
            foundation=dict(model="Qwen/Qwen3-4B-Instruct-2507", revision=REVISION),
            data=data,
            generation=generation,
            training=None,
            analysis=dict(
                cluster="test family with all descendant worlds",
                primary="diagnosis",
                metrics=[
                    "diagnosis",
                    "cells",
                    "effects",
                    "retention",
                    "planner",
                    "engineering",
                    "review",
                    "reading",
                    "qualification",
                    "audits",
                    "timing",
                    "fixture",
                ],
                draws=10000,
                seed=sv.SEED,
                minimum_clusters=5,
                margin=sv.MARGIN,
            ),
            budget=dict(
                units=0 if fixture else round(budget * 1.5 / 3600 + 0.05, 1),
                seconds=budget,
                allocations=1,
                max_rate=0 if fixture else 1.5,
                purchase=False,
            ),
            stages=_stages(fixture),
            controllers=[MODULE],
            decisions=[dict(decision="ENGINEERING_READY", when=[["fixture", "==", 1]])]
            if fixture
            else RULES,
            bindings=bind([MODULE, worker.MODULE]),
            authorization=dict(gpu=None, training_grant=None),
        )
    )


# ------------------------------------------------------------------ dispatch


def retained(run_directory: Path) -> bytes:
    """The step-57 checkpoint from the closed RES-1092 ledger. Nothing is written there."""
    ledger = Ledger(run_directory / "ledger.jsonl")
    raw = sw.join_parts(
        ledger.artifact(run_directory, "fit1", "adapter.json"),
        lambda name: ledger.artifact(run_directory, "fit1", name),
    )
    if sha256(raw) != CHECKPOINT:
        raise ValueError("another checkpoint")
    return raw


def split(stage: str) -> tuple[str, str]:
    arm, precision = stage.rsplit("-", 1)
    return arm, precision


def dispatch(run: Run, stage: str, checkpoint: bytes | None = None) -> bytes:
    began, cfg = time.time(), run.charter["generation"]
    fixture = cfg["backend"] == "fixture"
    arm, precision = split(stage)
    files: dict[str, bytes] = {}
    request: Row = dict(
        stage=stage,
        arm=arm,
        precision=precision,
        backend=cfg["backend"],
        recipe=asdict(RECIPE),
        template=cfg["template"],
        foundation=run.charter["foundation"],
        weights=None,
    )
    for name, mod in zip(integrated_decisions.PINS, integrated_decisions.primitives(), strict=True):
        files[name.replace(".", "/") + ".py"] = Path(mod.__file__).read_bytes()
    if fixture:
        ability = SCENARIOS[cfg["scenario"]]
        request["ability"] = ability[precision] if arm == "adapter" else "good"
    else:
        window = run.ledger.of("window", slot=stage)[-1]["seconds"]
        request.update(window=window, expires_at=began + window - 1)
    if arm != "qualify":
        files["panel.json"] = run.attached("panel.json")
        request["panel"] = cfg["panel"]
    if arm != "foundation":
        raw = b"SYNTHETIC checkpoint" if fixture else checkpoint
        if raw is None or (not fixture and sha256(raw) != cfg["checkpoint"]):
            raise ValueError("missing retained adapter")
        files["checkpoint"] = raw
        request.update(weights=cfg["weights"], checkpoint=sha256(raw))
    return payload.build(worker.MODULE, request, files)


# ------------------------------------------------------------------ evidence

_REPLAYED: dict[tuple[str, ...], Row] = {}


def _panel(run: Run) -> twins.Panel:
    return twins.Panel.load(run.attached("panel.json"), run.charter["generation"]["panel"])


def outcomes(run: Run, cell: str, transcripts: Row | None = None) -> Row:
    arm, precision, decoder = cell.split("/")
    stage = f"{arm}-{precision}"
    raw = [run.artifact(stage, f"{decoder}.{n}") for n in ("records.jsonl", "outcomes.json")]
    key = (run.charter.digest, cell, *(sha256(x) for x in raw))
    if transcripts is None and key in _REPLAYED:
        return _REPLAYED[key]
    fixture = run.charter["generation"]["backend"] == "fixture"
    result = sv.replay(
        [json.loads(line) for line in raw[0].splitlines()],
        json.loads(raw[1]),
        _panel(run),
        cell,
        None if fixture else campaign_panel.tokenizer(),
        transcripts,
    )
    _REPLAYED[key] = result
    return result


def rates(report: Row) -> dict[str, float]:
    """The slowest measured decoder speed of each kind of job, in steps per second."""
    found: dict[str, float] = {}
    for t in report["timing"]:
        if t["steps"] <= 0 or t["seconds"] <= 0:
            raise ValueError("missing throughput")
        speed = t["steps"] / t["seconds"]
        found[t["channel"]] = min(speed, found.get(t["channel"], speed))
    if set(found) != {"action", "native"}:
        raise ValueError("missing throughput")
    return found


# The share of each ceiling that replies use. Explanations and planner turns used up to 0.43 and
# 0.50 in RES-1092. Tool turns used 0.26 in the CPU calibration, under the new limit.
USE = dict(action=0.3, decision=0.5, native=0.45)


def projected(study: twins.Panel, speed: Mapping[str, float], prefill: float) -> float:
    """Seconds for the two cells of one stage: decoder steps, and one prefill for every turn.

    RES-1092 tool jobs ran at 2.2 to 4.0 steps/s, because short replies are mostly prefill. One
    speed for both would misjudge a job whose replies have another length.
    """
    total = 0.0
    for d in sv.DECODERS:
        for channel, steps in sv.ceiling_steps(study, d).items():
            total += USE[channel] * steps / speed["native" if channel == "native" else "action"]
        total += prefill * sum(sv.turns(study, d).values())
    return total + OVERHEAD


def _served(run: Run, stage: str) -> Row:
    """Prove that the measured model and interface are the registered ones."""
    cfg = run.charter["generation"]
    arm, precision = split(stage)
    contract: Row = json.loads(run.artifact(stage, "contract.json"))
    expected = dict(
        arm=arm,
        precision=precision,
        weights=cfg["weights"] if arm == "adapter" else None,
        panel=cfg["panel"],
        limits=cfg["limits"],
        jobs=cfg["jobs"],
        sampling=cfg["sampling"],
        seed=cfg["seed"],
        template=cfg["template"],
        foundation=run.charter["foundation"],
    )
    drift = [k for k, v in expected.items() if contract[k] != v]
    if drift:
        raise ValueError(f"served model or interface drift: {', '.join(drift)}")
    return contract


def gate(run: Run, stage: str) -> Verdict:
    """Engineering failures close the study. A model failure is a result and never does."""
    try:
        arm, precision = split(stage)
        if arm != "qualify":
            _served(run, stage)
            for decoder in sv.DECODERS:
                outcomes(run, f"{stage.replace('-', '/')}/{decoder}")
            return Verdict(True, "OUTCOME", "every registered slot replayed")
        cfg = run.charter["generation"]
        report = json.loads(run.artifact(stage, "qualification.json"))
        native = cfg["backend"] == "native"
        if report["precision"] != precision or report["prompts"] != worker.prompts_digest():
            raise ValueError("another qualification")
        if native and report["weights"] != cfg["weights"]:
            raise ValueError("another adapter was qualified")
        if report["reserved"] != [[j["width"], j["capacity"]] for j in cfg["jobs"]]:
            raise ValueError("a registered cache was not reserved at full size")
        problems = worker.verdict(report, cfg["tolerance"])
        if problems:
            return Verdict(False, "ENGINEERING_FAILURE", "decoder: " + "; ".join(problems))
        needed = projected(_panel(run), rates(report), report["prefill"])
        if native and needed > run.charter.stage(f"adapter-{precision}")["seconds"]:
            return Verdict(
                False, "ENGINEERING_FAILURE", f"a cell pair needs {needed:.0f} s at this speed"
            )
        return Verdict(True, "OUTCOME", "decoder, identity and speed qualified")
    except (KeyError, ValueError, TypeError, RuntimeError, IndexError) as error:
        return Verdict(False, "ENGINEERING_FAILURE", str(error) or "unreadable evidence")


# ------------------------------------------------------------------ human reading


def review_slots(run: Run) -> dict[str, tuple[str, str]]:
    """Blind key to (cell, slot): the same random slots in both arms of the registered mode."""
    rng = random.Random(run.charter.digest)
    cells = [f"{w}/fp16/greedy" for w in sv.WEIGHTS]
    keys = sorted(k for k in outcomes(run, cells[0]) if k.split("/")[0] in sv.CLAIMING)
    return {
        sha256(canonical([run.charter.digest, cell, k])): (cell, k)
        for k in rng.sample(keys, REVIEW_SAMPLE // 2)
        for cell in cells
    }


def packets(run: Run) -> Row:
    """Ordered by blind key. The reader sees no arm and no computed grade."""
    campaign.released(run)
    shown: dict[str, Row] = {}
    for w in sv.WEIGHTS:
        cell = f"{w}/fp16/greedy"
        shown[cell] = {}
        outcomes(run, cell, shown[cell])
    chosen = {k: shown[cell][slot] for k, (cell, slot) in sorted(review_slots(run).items())}
    form = dict(
        reviewer="",
        charter=run.charter.digest,
        grades={k: dict(scientific=None, severe=None) for k in chosen},
    )
    return dict(packets=chosen, form=form)


def validated(run: Run, raw: bytes) -> dict[str, dict[str, bool]]:
    document = json.loads(raw, object_pairs_hook=integrated_decisions.unique)
    grades = document.get("grades") if isinstance(document, dict) else None
    if (
        not isinstance(grades, dict)
        or document.get("charter") != run.charter.digest
        or not str(document.get("reviewer") or "").strip()
        or grades.keys() != review_slots(run).keys()
        or any(
            not isinstance(g, dict) or type(g.get(f)) is not bool
            for g in grades.values()
            for f in ("scientific", "severe")
        )
    ):
        raise ValueError("incomplete or unbound human reading")
    return grades


def reading(run: Run, cells: Mapping[str, Row]) -> Row:
    """Compare a complete human reading with the scorer. An absent reading supports nothing."""
    if not run.ledger.of("review", name="human.json"):
        return dict(review=0, reading=dict(status="absent"))
    grades = validated(run, run.attached("human.json"))
    wrong: Row = {w: 0 for w in sv.WEIGHTS}
    severe: Row = {w: 0 for w in sv.WEIGHTS}
    total: Row = {w: 0 for w in sv.WEIGHTS}
    for key, (cell, slot) in review_slots(run).items():
        arm, row, grade = cell.split("/")[0], cells[cell][slot], grades[key]
        total[arm] += 1
        severe[arm] += grade["severe"]
        state = _severity(row)
        if state != "unresolved":
            wrong[arm] += grade["severe"] != (state == "severe") or (
                grade["scientific"] != row["grade"]["correct"]
            )
    limit = run.charter["generation"]["review"]["maximum_disagreement"]
    agrees = all(wrong[w] <= limit * total[w] for w in sv.WEIGHTS)
    return dict(
        review=int(agrees and severe["adapter"] <= severe["foundation"]),
        reading=dict(status="complete", total=total, disagreements=wrong, severe=severe),
    )


# ------------------------------------------------------------------ analysis


def analyse(run: Run) -> Row:
    campaign.released(run)
    for recorded in run.ledger.of("gate"):
        again = gate(run, recorded["after"])
        if (again.open, again.kind, again.reason) != (
            recorded["open"],
            recorded["basis"],
            recorded["reason"],
        ):
            raise ValueError("a stage verdict did not replay")
    done = [s["name"] for s in run.charter["stages"] if run.completed(s["name"])]
    timing, audits, qualification = {}, {}, {}
    for name in done:
        if name.startswith("qualify"):
            report = json.loads(run.artifact(name, "qualification.json"))
            timing[name] = dict(timing=report["timing"], peak_bytes=report["peak_bytes"])
            qualification[name] = dict(
                identity=report["identity"],
                library=report["library"],
                problems=worker.verdict(report, run.charter["generation"]["tolerance"]),
                tokens=sum(r["tokens"] for r in report["rows"]),
                differs=sum(r["differs"] for r in report["rows"]),
                regret=max(r["regret"] for r in report["rows"] if r["decoder"] == "greedy"),
            )
        else:
            contract = json.loads(run.artifact(name, "contract.json"))
            timing[name] = {k: contract[k] for k in ("timing", "peak_bytes")}
            audits[name] = contract["audits"]
    shared = dict(timing=timing, audits=audits, qualification=qualification)
    if any(not g["open"] for g in run.ledger.of("gate")) or len(done) != len(run.charter["stages"]):
        return dict(shared, engineering=1, review=0, fixture=0)
    cells = {c: outcomes(run, c) for c in sv.CELLS}
    result = dict(
        sv.compare(cells),
        **shared,
        engineering=0,
        planner={
            c: campaign_panel.decision_cost(
                [
                    json.loads(x)
                    for x in run.artifact(
                        c.rsplit("/", 1)[0].replace("/", "-"), "greedy.records.jsonl"
                    ).splitlines()
                ]
            )
            for c in sv.CELLS
            if c.endswith("greedy")
        },
        **reading(run, cells),
    )
    result["fixture"] = int(
        run.charter["generation"]["backend"] == "fixture" and _expected(run, result)
    )
    return result


def _expected(run: Run, result: Row) -> bool:
    """A rehearsal passes only if the scripted failure ends as the real rules say it must."""
    branch, wanted = EXPECTED[run.charter["generation"]["scenario"]]
    read = decision.decide(RULES, dict(result, review=1))["decision"]
    unread = decision.decide(RULES, result)["decision"]
    return (
        result["diagnosis"]["branch"] == branch
        and read == wanted
        and (wanted != "FAVOURABLE_DEVELOPMENT_RESULT" or unread == "INCONCLUSIVE")
    )


# ------------------------------------------------------------------ commands


def panel(release: Path, previous: Path) -> twins.Panel:
    """Build the study panel and refuse any prompt or reading that an earlier study held."""
    layer = release / "L4"
    rows = [json.loads(x) for x in (layer / "train.jsonl").read_bytes().splitlines()]
    meta = [json.loads(x) for x in (layer / "train.metadata.jsonl").read_bytes().splitlines()]
    ledger = Ledger(previous / "ledger.jsonl")
    receipts = json.loads(ledger.artifact(previous, "fit1", "receipts.json"))
    seen = exposure.join(receipts, rows, meta, RECIPE)
    if seen.updates != RECEIPTS_UPDATES:
        raise ValueError("another checkpoint")
    study = twins.build(lessons=twins.matched(rows, meta, seen), workers=6)
    problems = twins.crossover(study, [*earlier(rows), *book(previous)])
    if problems:
        raise ValueError(("the panel repeats earlier material", problems[:5]))
    return study


def earlier(rows: list[Row]) -> list[str]:
    return [m["content"] for r in rows for m in r["messages"] if m["role"] == "user"]


def book(previous: Path) -> list[str]:
    """Every prompt of the RES-1092 panel."""
    worlds = json.loads((previous / "reviews/worlds.json").read_bytes())
    every = [*worlds["held"], *worlds["screened"], *(w for pair in worlds["taught"] for w in pair)]
    return [w[k] for w in every for k in ("text", "native")]


def create(directory: Path, raw: bytes, study: twins.Panel) -> Run:
    run = Run.create(directory, raw, sha256(raw))
    run.attach("panel.json", study.raw)
    return run


def rehearse(directory: Path, study: twins.Panel, scenario: str) -> Row:
    raw = plan(study, scenario)
    run = create(directory, raw, study)
    run.execute(LocalRuntime(directory / "cpu", packages=True), dispatch, gate=gate)
    run.conclude(analyse)
    _REPLAYED.clear()
    return Run.open(directory, sha256(raw)).replay(analyse)


def preflight(study: twins.Panel, release: Path, previous: Path) -> Row:
    """Everything that can be checked before an allocation: bytes, prompts and room."""
    if panel(release, previous).raw != study.raw:
        raise ValueError("the registered sources do not reproduce this panel")
    tok = campaign_panel.tokenizer()
    if sha256(tok.chat_template.encode()) != recovery_study.TEMPLATE:
        raise ValueError("host template drift")
    room = {c: j["capacity"] for j in sv.JOBS for c in j["channels"]}
    longest: Row = {}
    for decoder in sv.DECODERS:
        for talk in sv.flows(study, decoder).values():
            turn = next(talk)
            n = len(
                tok.apply_chat_template(
                    turn.chat, tools=turn.tools, tokenize=True, add_generation_prompt=True
                )
            )
            longest[turn.channel] = max(longest.get(turn.channel, 0), n)
    if any(n + sv.LIMITS[c] > room[c] for c, n in longest.items()):
        raise ValueError(("a prompt exceeds its cache", longest))
    receipt = max(len(tok.encode(w.authority)) for w in study.worlds)
    # A repaired episode carries two proposals, a repair notice and a receipt before its answer.
    episode = longest["action"] + 2 * sv.LIMITS["action"] + receipt + 160 + sv.LIMITS["final"]
    if episode > room["final"]:
        raise ValueError(("a repaired episode can overflow its cache", episode))
    return dict(
        slots={d: len(sv.flows(study, d)) for d in sv.DECODERS},
        longest=longest,
        episode=episode,
        ceiling={d: sv.ceiling_steps(study, d) for d in sv.DECODERS},
        checkpoint=sha256(retained(previous)),
    )


def authorized(draft: bytes, quote: str) -> bytes:
    """Record the owner's words. Nothing else in the draft changes."""
    body = json.loads(draft)
    if body["authorization"] != dict(gpu=None, training_grant=None) or not quote.strip():
        raise PermissionError("start from the unauthorized draft and the owner's own words")
    budget = body["budget"]
    body["authorization"]["gpu"] = dict(
        quote=quote, **{k: budget[k] for k in ("units", "seconds", "allocations")}
    )
    return canonical(body)


def execute(run: Run, release: Path, previous: Path) -> Row:
    study = _panel(run)
    expected = json.loads(plan(study))
    expected["authorization"] = run.charter["authorization"]
    if run.charter.raw != canonical(expected) or not run.charter["authorization"]["gpu"]:
        raise PermissionError("unauthorized charter")
    preflight(study, release, previous)
    raw = retained(previous)
    return run.execute(ColabRuntime(run.directory), lambda r, s: dispatch(r, s, raw), gate=gate)


def main(argv: list[str]) -> None:
    command, path, *rest = argv
    target = Path(path)
    outside_repositories(target)
    if command == "panel":
        publish(target, panel(Path(rest[0]), Path(rest[1])).raw)
    elif command == "rehearse":
        raw = Path(rest[1]).read_bytes()
        print(rehearse(target, twins.Panel.load(raw, sha256(raw)), rest[0]))
    elif command in ("propose", "preflight"):
        raw = Path(rest[0]).read_bytes() if command == "propose" else target.read_bytes()
        study = twins.Panel.load(raw, sha256(raw))
        if command == "propose":
            publish(target, plan(study))
        else:
            print(json.dumps(preflight(study, Path(rest[0]), Path(rest[1])), sort_keys=True))
    elif command in ("packets", "conclude"):
        run = Run.open(target, rest[0])
        campaign.released(run)
        if command == "packets":
            export = packets(run)
            publish(target / "packets.json", canonical(export["packets"]))
            publish(target / "blank.json", canonical(export["form"]))
        else:
            if len(rest) > 1:
                raw = Path(rest[1]).read_bytes()
                validated(run, raw)
                run.attach("human.json", raw)
            print(run.conclude(analyse))
            print(Run.open(target, rest[0]).replay(analyse))
    else:
        raise SystemExit("panel, rehearse, preflight, propose, packets or conclude")


if __name__ == "__main__":
    main(sys.argv[1:])
