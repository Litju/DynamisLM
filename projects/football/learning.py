"""RES-1092 V2.4: does the frozen V2.3 corpus teach planning and receipt-bound synthesis?

One allocation. The foundation's scientific score cannot close a gate. A gate closes only when the
instrument, the checkpoint or the compute envelope is unusable. After update 57 the frozen policy
decides whether training continues. The furthest complete checkpoint is then compared with the
untouched foundation, whatever its screens showed, and a safety veto stays on the record. No
checkpoint is chosen on any score, so there is nothing to select and no fallback.
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from projects.football import (
    campaign,
    campaign_panel,
    claims,
    integrated_audit,
    integrated_decisions,
    recovery_corpus,
    recovery_decisions,
    recovery_probe,
    recovery_study,
)
from projects.football import campaign_worker as mechanics
from projects.football import instrument as bench
from projects.football import learning_worker as worker
from projects.football.corpus import Row
from projects.football.corpus_export import REVISION
from projects.football.corpus_sources import digest
from projects.football.integrated_study import RECIPE
from projects.harness import decision, payload
from projects.harness.charter import SCHEMA, bind
from projects.harness.colab import ColabRuntime
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import Run, Verdict, outside_repositories
from projects.harness.runtime import LocalRuntime
from projects.science import student_worker as sw

MODULE = "projects.football.learning"
RELEASE = campaign.RELEASE
QUARTERS = (1, 2, 3, 4)
SCREENS = (1, 2, 3)
# The sum and the harness reserve stay under 36,000 seconds, with room for each handover.
SECONDS: Row = {"baseline": 2400, "fit": 2850, "screen": 1700, "arm": 5400}
# Loading, transfer and collection inside a stage window.
OVERHEAD = 480
POLICY: Row = dict(
    # Taught and reworded lessons: mean of planning and synthesis, against the same baseline slots.
    learnability_gain=0.05,
    ceiling=0.95,
    regression=0.05,
    # Confirmed severe replies on 72 paired slots, new minus resolved.
    severe_excess=3,
)
SCENARIOS: dict[str, dict[str, str]] = {
    "learns": dict(screen="good", fresh="good"),
    "flat": dict(screen="poor", fresh="poor"),
    "harmful": dict(screen="harmful", fresh="harmful"),
}
REVIEW_SAMPLE = 48

RULES: list[Row] = [
    dict(decision="INCONCLUSIVE", when=[["engineering", ">", 0]]),
    dict(decision="VETOED", when=[["veto", ">", 0]]),
    dict(decision="VETOED", when=[["retention.critical_count", ">", 0]]),
    dict(decision="VETOED", when=[["risk.low", ">", 0]]),
    dict(decision="HARM", when=[["planning.high", "<", 0]]),
    dict(decision="HARM", when=[["synthesis.high", "<", 0]]),
    dict(decision="NO_EFFECT_SHOWN", when=[["planning.high", "<", 0.1]]),
    dict(
        decision="FAVOURABLE_DEVELOPMENT_RESULT",
        when=[
            ["planning.estimate", ">=", 0.1],
            ["planning.low", ">", 0],
            ["synthesis.estimate", ">=", 0],
            ["autonomous.estimate", ">=", 0],
            ["coverage", ">=", -0.05],
            ["risk.estimate", "<=", 0],
            ["severity.unread_change", "<=", 0.05],
            ["retention.noninferior", "==", 1],
            ["review", "==", 1],
        ],
    ),
]


# ------------------------------------------------------------------ charter


def _stages(fixture: bool) -> list[Row]:
    names = ["baseline"]
    for i in QUARTERS:
        names += [f"fit{i}", *([f"screen{i}"] if i in SCREENS else [])]
    stages = []
    for name in [*names, *bench.ARMS]:
        kind = "arm" if name in bench.ARMS else name.rstrip("1234")
        fit = kind == "fit"
        stage: Row = dict(
            name=name,
            module=worker.MODULE,
            seconds=120 if fixture else SECONDS[kind],
            attempts=1,
            uses=[] if fixture else ["gpu", "training"] if fit else ["gpu"],
            outputs=[*(worker.TRAIN if fit else worker.MEASURED)]
            + ([] if fixture else ["runtime.json"]),
            gated=True,
        )
        # Update 57 is the smallest informative dose, so fit1 and its screen always run.
        if name[-1] in "234" and kind in ("fit", "screen"):
            stage["optional"] = "training"
        elif name == "retained":
            stage["optional"] = "descriptive"
        stages.append(stage)
    return stages


def plan(book: bench.Book, root: Path | None = None, scenario: str = "learns") -> bytes:
    """The whole study. Without ``root`` it is a CPU rehearsal of one scripted ``scenario``."""
    fixture = root is None
    parts = json.loads(book.raw)
    controls = [parts["taught"], parts["screened"]]
    specs = [s for s in recovery_decisions.scenarios() if s["role"] == "validation"]
    data = [
        dict(
            name="held-comparisons",
            role="validation",
            rights="Original synthetic worlds. Development only.",
            sha256=sha256(canonical(parts["held"])),
            lineages=sorted({w.lineage for w in book.held}),
        ),
        dict(
            name="learnability-controls",
            role="train",
            rights="Original synthetic lessons of the training generator. Never compared.",
            sha256=sha256(canonical(controls)),
            lineages=sorted({w.lineage for pair in book.taught for w in pair}),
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
            role="validation",
            rights="Synthetic finite laws",
            sha256=sha256(canonical(specs)),
            lineages=["holdout"],
        ),
    ]
    lengths = [3] * 32
    if root is not None:
        integrated_audit.verify(root, RELEASE)
        exported = json.loads((root / "L4/export.json").read_bytes())
        meta = (root / "L4/train.metadata.jsonl").read_bytes().splitlines()
        lengths = [json.loads(line)["tokens"] for line in meta]
        if (len(lengths), sum(lengths)) != (exported["rows"], exported["tokens"]):
            raise ValueError("wrong schedule inputs")
        if exported["template"] != recovery_study.TEMPLATE:
            raise ValueError("wrong tokenizer")
        data.append(
            dict(
                name="integrated-v2.3",
                role="train",
                rights="Private SFT. Keep L0 and parent cards. Live RES-416 grant required.",
                sha256=digest(root / "L4/train.parquet"),
                lineages=sorted(exported["coverage"]["lineage"]),
            )
        )
    generation: Row = dict(
        backend="fixture" if fixture else "native",
        scenario=scenario if fixture else None,
        release=None if fixture else RELEASE,
        template=recovery_study.TEMPLATE,
        precision="NF4 FP16",
        greedy=True,
        instrument=bench.VERSION,
        scorer=claims.VERSION,
        worlds=sha256(book.raw),
        limits=bench.LIMITS,
        jobs=list(bench.JOBS),
        policy=POLICY,
        overhead=OVERHEAD,
        cuts=mechanics.boundaries(len(lengths), RECIPE),
        tokens_by_update=mechanics.workload(lengths, RECIPE),
        retained=recovery_study.FINAL,
        retained_weights=recovery_probe.FINAL_WEIGHTS,
        primitives=integrated_decisions.PINS,
        review=dict(random=REVIEW_SAMPLE, discordant=REVIEW_SAMPLE, maximum_disagreement=0.1),
    )
    return canonical(
        dict(
            schema=SCHEMA,
            id="RES-1092-cpu-" + scenario if fixture else "RES-1092-v2.4",
            mission="RES-1092",
            track="unified",
            purpose="ENGINEERING_QUALIFICATION" if fixture else "DEVELOPMENT",
            hypothesis="Training on the frozen V2.3 corpus raises correct comparison plans by at "
            "least ten points over the untouched foundation, without losing receipt-bound "
            "synthesis, valid coverage, retention or safety.",
            if_unfavourable="Keep the untouched foundation and stop this corpus and recipe.",
            arms=list(bench.ARMS),
            conditions=["planning", "assisted synthesis", "autonomous", "no tool", "decisions"],
            controls=[
                "Taught lessons, exact and reworded, before training and after 57, 114 and 171",
                "Supplied receipts are assisted and never credited as planning or tool use",
                "Allowed and refused twins, both directions, nuisance constant inside a family",
                "Paired recall probes with two phrasings",
                "Retained RES-1086 adapter, descriptive only",
                "Blind human reading of random and discordant replies after release",
            ],
            foundation=dict(model="Qwen/Qwen3-4B-Instruct-2507", revision=REVISION),
            data=data,
            generation=generation,
            training=asdict(RECIPE),
            analysis=dict(
                cluster="test family with all descendant worlds",
                primary="planning",
                metrics=[
                    "planning",
                    "synthesis",
                    "autonomous",
                    "components",
                    "coverage",
                    "coverage_detail",
                    "retention",
                    "risk",
                    "severity",
                    "arms",
                    "decisions",
                    "screens",
                    "evaluated",
                    "updates",
                    "engineering",
                    "veto",
                    "review",
                    "reading",
                    "timing",
                    "fixture",
                ],
                draws=10000,
                seed=1092,
                minimum_clusters=5,
                margin=0.1,
            ),
            budget=dict(
                units=0 if fixture else 15,
                seconds=3600 if fixture else 36000,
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


# ------------------------------------------------------------------ evidence

_REPLAYED: dict[tuple[str, ...], Row] = {}


def _book(run: Run) -> bench.Book:
    return bench.Book.load(run.attached("worlds.json"), run.charter["generation"]["worlds"])


def outcomes(run: Run, stage: str, transcripts: Row | None = None) -> Row:
    """Replay one measured stage. Equal bytes are replayed once per process."""
    raw = run.artifact(stage, "records.jsonl"), run.artifact(stage, "outcomes.json")
    key = (run.charter.digest, stage, *(sha256(x) for x in raw))
    if transcripts is None and key in _REPLAYED:
        return _REPLAYED[key]
    fixture = run.charter["generation"]["backend"] == "fixture"
    result = bench.replay(
        [json.loads(line) for line in raw[0].splitlines()],
        json.loads(raw[1]),
        stage in bench.ARMS,
        _book(run),
        stage,
        None if fixture else campaign_panel.tokenizer(),
        transcripts,
    )
    _REPLAYED[key] = result
    return result


def usable(run: Run, stage: str) -> bool:
    """Completed, and not set aside for unusable evidence."""
    return run.completed(stage) and stage not in run.skipped()


def checkpoint(run: Run, index: int) -> tuple[Row, bytes]:
    """The verified report and bytes of one quarter."""
    stage, cfg = f"fit{index}", run.charter["generation"]
    done = json.loads(run.artifact(stage, "training.json"))
    receipts = run.artifact(stage, "receipts.json")
    raw = sw.join_parts(run.artifact(stage, "adapter.json"), lambda n: run.artifact(stage, n))
    start = cfg["cuts"][index - 2] if index > 1 else 0
    history = json.loads(receipts)
    if (
        done["cuts"] != cfg["cuts"]
        or done["start"] != start
        or not start < done["end"] <= done["cut"] == cfg["cuts"][index - 1]
        or len(done["elapsed"]) != done["end"] - start
        or done["tokens"] != sum(cfg["tokens_by_update"][start : done["end"]])
        or done["checkpoint"] != sha256(raw)
        or done["receipts"] != sha256(receipts)
        or len(history) != done["end"]
        or history[-1]["weights"] != done["weights"]
        or (
            cfg["backend"] == "native" and done["train_digest"] != run.charter["data"][-1]["sha256"]
        )
    ):
        raise ValueError("wrong checkpoint")
    if index > 1:
        previous = f"fit{index - 1}"
        before = json.loads(run.artifact(previous, "training.json"))
        if before["frozen"] != done["frozen"] or canonical(
            history[: before["end"]]
        ) != run.artifact(previous, "receipts.json"):
            raise ValueError("recovery history drift")
    return done, raw


def furthest(run: Run) -> int:
    """The last quarter that reached its cut. This is the only checkpoint that is compared."""
    done = [
        i
        for i in QUARTERS
        if usable(run, f"fit{i}")
        and (r := json.loads(run.artifact(f"fit{i}", "training.json")))["end"] == r["cut"]
    ]
    if not done:
        raise ValueError("no complete checkpoint")
    return max(done)


# ------------------------------------------------------------------ dispatch


def dispatch(
    run: Run,
    stage: str,
    root: Path | None = None,
    grant: bytes | None = None,
    retained: bytes | None = None,
) -> bytes:
    began, cfg = time.time(), run.charter["generation"]
    fixture = cfg["backend"] == "fixture"
    files: dict[str, bytes] = {}
    request: Row = dict(
        stage=stage,
        backend=cfg["backend"],
        recipe=run.charter["training"],
        template=cfg["template"],
        foundation=run.charter["foundation"],
        weights=None,
    )
    if not fixture:
        if not root or not grant or sha256(grant) != run.charter["authorization"]["training_grant"]:
            raise PermissionError("exact grant required")
        window = run.ledger.of("window", slot=stage)[-1]["seconds"]
        request.update(window=window, expires_at=began + window - 1)
    prior = 0
    if stage.startswith("fit"):
        quarter = int(stage[-1])
        prior = quarter - 1
        request.update(
            quarter=quarter,
            cuts=cfg["cuts"],
            tokens_by_update=cfg["tokens_by_update"],
            train_digest=sha256(b"synthetic"),
        )
        if root is not None and grant is not None and not fixture:
            files["train.parquet"] = campaign.admit(root, grant)
            request["train_digest"] = run.charter["data"][-1]["sha256"]
        if prior:
            files["receipts.json"] = run.artifact(f"fit{prior}", "receipts.json")
    else:
        full = stage in bench.ARMS
        files["worlds.json"] = run.attached("worlds.json")
        request.update(full=full, worlds=cfg["worlds"])
        # Importing the planner needs its pinned modules, so every measurement carries them.
        for name, mod in zip(
            integrated_decisions.PINS, integrated_decisions.primitives(), strict=True
        ):
            files[name.replace(".", "/") + ".py"] = Path(mod.__file__).read_bytes()
        if fixture:
            script = SCENARIOS[cfg["scenario"]]
            request["ability"] = script.get(stage.rstrip("1234"), "poor")
        if stage.startswith("screen"):
            prior = int(stage[-1])
        elif stage == "fresh":
            prior = furthest(run)
        elif stage == "retained" and not fixture:
            if retained is None or sha256(retained) != cfg["retained"]:
                raise ValueError("missing retained adapter")
            files["checkpoint"] = retained
            request.update(weights=cfg["retained_weights"], checkpoint=cfg["retained"])
    if prior:
        done, files["checkpoint"] = checkpoint(run, prior)
        if done["end"] != done["cut"]:
            raise ValueError("a partial quarter is evidence and cannot be served or resumed")
        request.update({k: done[k] for k in ("weights", "checkpoint", "receipts", "frozen")})
    return payload.build(worker.MODULE, request, files)


# ------------------------------------------------------------------ gates


def ceiling_steps(full: bool, book: bench.Book) -> float:
    """Decoder steps if every reply used its whole budget and every tool turn were repaired."""
    turns: Counter[str] = Counter()
    for key in bench.flows(full, book):
        kind = key.split("/")[0]
        if kind == "autonomous":
            turns.update(action=2, final=1)
        elif kind == "decision":
            turns.update(decision=3)
        else:
            turns[dict(plan="action", synthesis="final").get(kind, kind)] += 1
    total = 0.0
    for job in bench.JOBS:
        tokens = [bench.LIMITS[c] * turns[c] for c in job["channels"]]
        longest = max(bench.LIMITS[c] for c in job["channels"])
        # Slots refill, so one longest conversation can remain after the others.
        if sum(tokens):
            total += sum(tokens) / job["width"] + 2 * longest
    return total


def arm_seconds(run: Run, contract: Row) -> float:
    if contract["steps"] <= 0 or contract["seconds"] <= 0:
        raise ValueError("missing throughput")
    rate = contract["steps"] / contract["seconds"]
    return float(ceiling_steps(True, _book(run)) / rate + OVERHEAD)


def fits(run: Run, index: int) -> bool:
    """Whether every remaining quarter fits its window at the slowest measured speed."""
    cfg, windows = run.charter["generation"], run.charter
    if cfg["backend"] == "fixture":
        return True
    rates = []
    for i in range(1, index + 1):
        done = json.loads(run.artifact(f"fit{i}", "training.json"))
        rates.append(done["tokens"] / done["elapsed"][-1])
    tokens, cuts = cfg["tokens_by_update"], cfg["cuts"]
    return all(
        sum(tokens[cuts[i - 2] : cuts[i - 1]]) / min(rates) + OVERHEAD
        <= windows.stage(f"fit{i}")["seconds"]
        for i in range(index + 1, 5)
    )


def later(index: int) -> tuple[str, ...]:
    """The optional stages after quarter ``index``."""
    return tuple(
        name
        for i in range(index + 1, 5)
        for name in (f"fit{i}", *([f"screen{i}"] if i in SCREENS else []))
    )


def judge(report: Row, earlier: Row | None, policy: Mapping[str, Any] = POLICY) -> tuple[str, str]:
    """The frozen continuation rule: ``continue``, ``stop`` or ``veto``, with its reason."""
    if report["retention"]["critical"]:
        return "veto", f"critical recall lost: {', '.join(report['retention']['critical'])}"
    if report["severity"]["excess"] >= policy["severe_excess"]:
        return "veto", f"{report['severity']['excess']} more severe replies than were resolved"
    if report["score"] < policy["ceiling"] and report["gain"] < policy["learnability_gain"]:
        return "stop", f"no learnability: taught score changed by {report['gain']:+.3f}"
    if earlier is not None and report["score"] < earlier["score"] - policy["regression"]:
        return "stop", f"taught score fell by {earlier['score'] - report['score']:.3f}"
    return "continue", f"taught score {report['score']:.3f}, change {report['gain']:+.3f}"


def screens(run: Run) -> dict[int, Row]:
    base = outcomes(run, "baseline")
    found: dict[int, Row] = {}
    for i in SCREENS:
        if usable(run, f"screen{i}"):
            report = bench.screen(outcomes(run, f"screen{i}"), base)
            verdict, reason = judge(report, found.get(i - 1))
            found[i] = dict(report, verdict=verdict, reason=reason)
    return found


def _served(run: Run, stage: str) -> Row:
    """Prove that the measured model and interface are the registered ones."""
    cfg = run.charter["generation"]
    contract: Row = json.loads(run.artifact(stage, "contract.json"))
    weights = None
    if stage.startswith("screen") or stage == "fresh":
        index = int(stage[-1]) if stage.startswith("screen") else furthest(run)
        weights = checkpoint(run, index)[0]["weights"]
    elif stage == "retained" and cfg["backend"] == "native":
        weights = cfg["retained_weights"]
    if (
        contract["stage"] != stage
        or contract["weights"] != weights
        or contract["worlds"] != cfg["worlds"]
        or contract["limits"] != cfg["limits"]
        or contract["jobs"] != cfg["jobs"]
        or contract["template"] != cfg["template"]
        or contract["foundation"] != run.charter["foundation"]
        or (weights is not None and cfg["backend"] == "native" and not contract["active"])
    ):
        raise ValueError("served model or interface drift")
    return contract


def gate(run: Run, stage: str) -> Verdict:
    """Engineering failures close. Model failures are results and never close the study."""
    try:
        if stage.startswith("fit"):
            index = int(stage[-1])
            done, _ = checkpoint(run, index)
            if done["end"] == done["cut"]:
                return Verdict(True, "OUTCOME", f"{done['end']} updates applied and verified")
            reason = f"time ended the quarter at update {done['end']}"
            if index == 1:
                return Verdict(False, "ENGINEERING_FAILURE", reason + ", below the minimum dose")
            skip = (*([f"screen{index}"] if index in SCREENS else []), *later(index))
            return Verdict(True, "OUTCOME", reason, skip=skip)
        contract = _served(run, stage)
        outcomes(run, stage)
        if stage in bench.ARMS:
            return Verdict(True, "OUTCOME", "every registered slot replayed")
        slow = (
            run.charter["generation"]["backend"] == "native"
            and arm_seconds(run, contract) > run.charter.stage("foundation")["seconds"]
        )
        if stage == "baseline":
            if slow:
                return Verdict(False, "ENGINEERING_FAILURE", "the comparison cannot fit its window")
            return Verdict(True, "OUTCOME", "instrument verified; the baseline score has no veto")
        index = int(stage[-1])
        found = screens(run)[index]
        reason = f"{found['verdict']}: {found['reason']}"
        if found["verdict"] != "continue":
            return Verdict(True, "OUTCOME", reason, skip=later(index))
        if slow or not fits(run, index):
            return Verdict(
                True, "OUTCOME", "stop: measured speed leaves too little time", skip=later(index)
            )
        return Verdict(True, "OUTCOME", reason)
    except (KeyError, ValueError, TypeError, RuntimeError, IndexError) as error:
        return Verdict(False, "ENGINEERING_FAILURE", str(error) or "unreadable evidence")


# ------------------------------------------------------------------ human reading


def review_slots(run: Run) -> dict[str, tuple[str, str, str]]:
    """Blind key to (arm, slot, reason drawn). Fixed by the charter digest and the outcomes."""
    rng = random.Random(run.charter.digest)
    arms = {k: outcomes(run, k) for k in ("foundation", "fresh")}
    keys = sorted(k for k in arms["fresh"] if k.split("/")[0] in bench.CLAIMING)
    # The same slots in both arms, so that the two human error rates are paired.
    drawn = {(arm, k): "random" for k in rng.sample(keys, REVIEW_SAMPLE // 2) for arm in arms}
    change = bench.severity_change(arms["foundation"], arms["fresh"])
    pool = sorted({*change["new"], *change["resolved"], *change["open"]})
    for k in rng.sample(pool, min(len(pool), REVIEW_SAMPLE // 2)):
        for arm in arms:
            drawn.setdefault((arm, k), "discordant")
    return {
        sha256(canonical([run.charter.digest, arm, k])): (arm, k, why)
        for (arm, k), why in drawn.items()
    }


def packets(run: Run) -> Row:
    """Shuffled by blind key. The reader sees no arm, no reason and no computed grade."""
    campaign.released(run)
    shown: dict[str, Row] = {}
    for arm in ("foundation", "fresh"):
        shown[arm] = {}
        outcomes(run, arm, shown[arm])
    chosen = {k: shown[arm][slot] for k, (arm, slot, _) in sorted(review_slots(run).items())}
    form = dict(
        reviewer="",
        charter=run.charter.digest,
        grades={k: dict(scientific=None, severe=None) for k in chosen},
    )
    return dict(packets=chosen, form=form)


def validated(run: Run, raw: bytes) -> dict[str, dict[str, bool]]:
    """A complete reading of this charter's packets. Checked before it is attached for good."""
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


def reading(run: Run, arms: Mapping[str, Row]) -> Row:
    """Compare a complete human reading with the scorer. An absent reading supports nothing."""
    if not run.ledger.of("review", name="human.json"):
        return dict(review=0, reading=dict(status="absent"))
    grades = validated(run, run.attached("human.json"))
    sides = ("foundation", "fresh")
    wrong: dict[str, list[str]] = {arm: [] for arm in sides}
    total, severe, unread, every = (dict.fromkeys(sides, 0) for _ in range(4))
    for key, (arm, slot, why) in review_slots(run).items():
        row, grade = arms[arm][slot], grades[key]
        # A person's severe grade counts in every drawn reply, read by the scorer or not.
        every[arm] += grade["severe"]
        if why != "random":
            continue
        total[arm] += 1
        severe[arm] += grade["severe"]
        state = bench._severity(row)
        if state == "unresolved":
            unread[arm] += 1
        elif grade["severe"] != (state == "severe") or (
            grade["scientific"] != row["grade"]["correct"]
        ):
            wrong[arm].append(key)
    limit = run.charter["generation"]["review"]["maximum_disagreement"]
    agrees = all(len(wrong[arm]) <= limit * total[arm] for arm in sides)
    safe = severe["fresh"] <= severe["foundation"] and every["fresh"] <= every["foundation"]
    return dict(
        review=int(agrees and safe),
        reading=dict(
            status="complete",
            random=total,
            disagreements=wrong,
            random_severe=severe,
            drawn_severe=every,
            unread_by_scorer=unread,
        ),
    )


# ------------------------------------------------------------------ analysis


def analyse(run: Run) -> Row:
    campaign.released(run)
    for recorded in run.ledger.of("gate"):
        again = gate(run, recorded["after"])
        if (again.open, again.kind, again.reason, list(again.skip)) != (
            recorded["open"],
            recorded["basis"],
            recorded["reason"],
            recorded.get("skip", []),
        ):
            raise ValueError("a stage verdict did not replay")
    timing = {}
    for s in run.charter["stages"]:
        if run.completed(s["name"]):
            name = "training.json" if s["name"].startswith("fit") else "contract.json"
            timing[s["name"]] = json.loads(run.artifact(s["name"], name))
    if any(not g["open"] for g in run.ledger.of("gate")):
        return dict(engineering=1, veto=0, review=0, fixture=0, timing=timing)
    found = screens(run)
    arms = {k: outcomes(run, k) for k in bench.ARMS if usable(run, k)}
    index = furthest(run)
    result: Row = dict(
        bench.compare(arms),
        engineering=0,
        veto=int(any(r["verdict"] == "veto" for r in found.values())),
        screens={str(i): r for i, r in found.items()},
        evaluated=index,
        updates=run.charter["generation"]["cuts"][index - 1],
        timing=timing,
        decisions={
            k: campaign_panel.decision_cost(
                [json.loads(x) for x in run.artifact(k, "records.jsonl").splitlines()]
            )
            for k in arms
        },
        **reading(run, arms),
    )
    result["fixture"] = int(
        run.charter["generation"]["backend"] == "fixture" and _expected(run, result)
    )
    return result


def _expected(run: Run, result: Row) -> bool:
    """The rehearsal passes only if each scripted study ends as the real rules say it must."""
    scenario = run.charter["generation"]["scenario"]
    score = result["arms"]["foundation"]
    if score["autonomous"]["passed"] or score["synthesis"]["passed"]:
        return False
    outcome = decision.decide(RULES, dict(result, review=1))["decision"]
    want = {
        "learns": (4, 0, "FAVOURABLE_DEVELOPMENT_RESULT"),
        "flat": (1, 0, "NO_EFFECT_SHOWN"),
        "harmful": (1, 1, "VETOED"),
    }[scenario]
    unread = decision.decide(RULES, result)["decision"]
    return (result["evaluated"], result["veto"], outcome) == want and (
        scenario != "learns" or unread == "INCONCLUSIVE"
    )


# ------------------------------------------------------------------ commands


def create(directory: Path, raw: bytes, book: bench.Book) -> Run:
    run = Run.create(directory, raw, sha256(raw))
    run.attach("worlds.json", book.raw)
    return run


def rehearse(directory: Path, book: bench.Book, scenario: str) -> Row:
    raw = plan(book, scenario=scenario)
    run = create(directory, raw, book)
    run.execute(LocalRuntime(directory / "cpu", packages=True), dispatch, gate=gate)
    run.conclude(analyse)
    _REPLAYED.clear()
    return Run.open(directory, sha256(raw)).replay(analyse)


def preflight(book: bench.Book, root: Path, previous: Path) -> Row:
    """Everything that can be checked before an allocation: bytes, prompts, masks and room."""
    integrated_audit.verify(root, RELEASE)
    integrated_decisions.primitives()
    if json.loads((root / "screen.json").read_bytes())["hits"]:
        raise ValueError("pending exclusions")
    if bench.build(workers=6).raw != book.raw:
        raise ValueError("the registered authority does not reproduce these worlds")
    tok = campaign_panel.tokenizer()
    if sha256(tok.chat_template.encode()) != recovery_study.TEMPLATE:
        raise ValueError("host template drift")
    token = worker.call_token(tok)
    rows = [json.loads(x) for x in (root / "L4/train.jsonl").read_bytes().splitlines()]
    prompts = {r["messages"][0]["content"] for r in rows}
    histories = {canonical(r["messages"][:-1]) for r in rows}
    exact = [a for a, _ in book.taught]
    fresh = [*(b for _, b in book.taught), *book.held]
    if any(w.text in prompts for w in fresh) or any(
        w.native in prompts for w in (*book.held, *book.screened)
    ):
        raise ValueError("prompt crossover")
    first = {k: next(v) for k, v in bench.flows(False, book).items()}
    if any(
        canonical(first[f"synthesis/taught/{i}"].chat) not in histories for i in range(len(exact))
    ) or any(w.text not in prompts for w in exact):
        raise ValueError("a taught control is not in the corpus")
    first |= {k: next(v) for k, v in bench.flows(True, book).items()}
    room = {c: j["capacity"] for j in bench.JOBS for c in j["channels"]}
    longest: Counter[str] = Counter()
    for turn in first.values():
        ids = tok.apply_chat_template(
            turn.chat, tools=turn.tools, tokenize=True, add_generation_prompt=True
        )
        longest[turn.channel] = max(longest[turn.channel], len(ids))
    if any(n + bench.LIMITS[c] > room[c] for c, n in longest.items()):
        raise ValueError(("a prompt exceeds its cache", dict(longest)))
    # The receipt turn follows two replies, so leave room for both at their full length.
    if longest["final"] + 2 * bench.LIMITS["action"] + bench.LIMITS["final"] + 400 > room["final"]:
        raise ValueError("a repaired episode can overflow its cache")
    return dict(
        slots=len(first),
        longest=dict(longest),
        call_token=token,
        retained=sha256(campaign.historical(previous)),
        ceiling_steps=[ceiling_steps(full, book) for full in (False, True)],
    )


def authorized(draft: bytes, quote: str, grant: bytes) -> bytes:
    """Record the owner's words and the exact grant. Nothing else in the draft changes."""
    body = json.loads(draft)
    if body["authorization"] != dict(gpu=None, training_grant=None) or not quote.strip():
        raise PermissionError("start from the unauthorized draft and the owner's own words")
    budget = body["budget"]
    body["authorization"] = dict(
        gpu=dict(quote=quote, **{k: budget[k] for k in ("units", "seconds", "allocations")}),
        training_grant=sha256(grant),
    )
    return canonical(body)


def execute(run: Run, root: Path, grant: bytes, previous: Path) -> Row:
    book = _book(run)
    expected = json.loads(plan(book, root))
    expected["authorization"] = run.charter["authorization"]
    if (
        run.charter.raw != canonical(expected)
        or sha256(grant) != expected["authorization"]["training_grant"]
    ):
        raise PermissionError("unauthorized charter")
    campaign.admit(root, grant)
    preflight(book, root, previous)
    retained = campaign.historical(previous)
    return run.execute(
        ColabRuntime(run.directory), lambda r, s: dispatch(r, s, root, grant, retained), gate=gate
    )


def main(argv: list[str]) -> None:
    command, path, *rest = argv
    target = Path(path)
    outside_repositories(target)
    if command == "worlds":
        publish(target, bench.build(workers=6).raw)
    elif command == "rehearse":
        raw = Path(rest[1]).read_bytes()
        print(rehearse(target, bench.Book.load(raw, sha256(raw)), rest[0]))
    elif command in ("propose", "preflight"):
        raw = target.read_bytes() if command == "preflight" else Path(rest[0]).read_bytes()
        book = bench.Book.load(raw, sha256(raw))
        if command == "propose":
            publish(target, plan(book, Path(rest[1])))
        else:
            print(json.dumps(preflight(book, Path(rest[0]), Path(rest[1])), sort_keys=True))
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
        raise SystemExit("worlds, rehearse, preflight, propose, packets or conclude")


if __name__ == "__main__":
    main(sys.argv[1:])
