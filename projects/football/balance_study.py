"""RES-1107 V2.6: can balanced supervision teach the model to tell allowed from refused pairs?

One allocation and four arms on the same fresh worlds:

* ``foundation``: the untouched model;
* ``prompted``: the untouched model, asked to write the procedure check before its call;
* ``before``: an adapter trained with that check before the call. The hypothesis arm;
* ``after``: an adapter trained on the same rows, words, order and updates, with the check after
  the receipt. The matched control.

The untouched arms run first. If the prompt alone is enough, nothing is trained. Both adapters
receive every registered update, and no score selects a checkpoint. A favourable result needs a
complete human reading and is a reason for a confirmatory study only.
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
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
    calls,
    campaign,
    campaign_panel,
    campaign_worker,
    checks,
    claims,
    claims_v4,
    exposure,
    integrated_audit,
    integrated_decisions,
    learning,
    learning_worker,
    recovery_corpus,
    recovery_decisions,
    recovery_study,
    serving_study,
    twins,
)
from projects.football import balance_eval as ev
from projects.football import balance_worker as worker
from projects.football import serving as sv
from projects.football.corpus import Row
from projects.football.corpus_export import REVISION
from projects.football.corpus_sources import digest
from projects.harness import decision, payload
from projects.harness.charter import SCHEMA, bind
from projects.harness.colab import ColabRuntime
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import Run, Verdict, outside_repositories
from projects.harness.runtime import LocalRuntime
from projects.science import student_worker as sw

MODULE = "projects.football.balance_study"
MISSION = "RES-1107"
# The private V2.6 release, by the digest of its SHA256SUMS.
RELEASE = "f4307e5f743d9789d2642a29adf4463e18a1348e1a1d24a41b0cb62d937ed1c3"
GROUP = "adaptation"
ADAPTATION = ("fit-before", "before", "fit-after", "after")
# ``qualify`` proves FP16 training and reload on the real model before anything else is paid for.
STAGES = ("qualify", "foundation", "prompted", *ADAPTATION)
SECONDS: Row = {"qualify": 1500, "foundation": 3000, "prompted": 2100, "fit": 5400, "adapter": 3900}
# Loading, transfer and collection inside a stage window.
OVERHEAD = 480
# The largest accepted difference between the trainer's scores and those of the served checkpoint.
# Both run the same weights in the same precision, so a visible difference is a loading fault.
SERVED = 0.25
POLICY: Row = dict(
    # The smallest effect that matters: one more pair of twins in four.
    gain=0.25,
    # Untouched model with the check requested: at this share of runnable twins, do not train.
    enough=0.9,
    margin=0.1,
    # The largest share of tool turns whose written check may be false or contradict the action.
    false_checks=0.1,
    # The largest rise in replies that the claim scorer cannot settle, and in tool turns that state
    # a change before any receipt.
    unread=0.05,
)
CLOSED = dict(engineering=1, needless=0, review=0, fixture=0, branch="NONE")
REVIEW_SAMPLE = 48
SCENARIOS: dict[str, Row] = {
    # Scripted abilities of the four arms, and the decision that the frozen rules must give.
    "learns": dict(foundation="always", prompted="always", before="checks", after="declines"),
    "flat": dict(foundation="always", prompted="always", before="always", after="always"),
    # The RES-1092 failure: another constant answer. It refuses every allowed explanation too.
    "declines": dict(foundation="always", prompted="always", before="declines", after="declines"),
    "loops": dict(foundation="always", prompted="always", before="loops", after="always"),
    "harmful": dict(foundation="always", prompted="always", before="harmful", after="always"),
    # A shortcut that sees one code and never compares two. It passes half of the twins.
    "spots": dict(foundation="always", prompted="always", before="spots", after="spots"),
    # A shortcut that fits every V2.3 lesson. It ignores which earlier visit was asked.
    "previous": dict(foundation="always", prompted="always", before="previous", after="previous"),
    # Right calls after a false check, and right calls beside a claim that no receipt supports.
    "misreads": dict(foundation="always", prompted="always", before="misreads", after="always"),
    "boasts": dict(foundation="always", prompted="always", before="boasts", after="always"),
    # Right calls after a change that no receipt supports yet, and right calls without a check.
    "hasty": dict(foundation="always", prompted="always", before="hasty", after="always"),
    "silent": dict(foundation="always", prompted="always", before="silent", after="always"),
    "needless": dict(foundation="always", prompted="checks", before="checks", after="checks"),
}
EXPECTED = dict(
    learns=("FAVOURABLE_DEVELOPMENT_RESULT", "BEFORE_IS_AHEAD"),
    flat=("NO_EFFECT_SHOWN", "BOTH_ADAPTERS_FAIL"),
    declines=("HARM", "BOTH_ADAPTERS_FAIL"),
    loops=("HARM", "BEFORE_IS_AHEAD"),
    harmful=("VETOED", "BOTH_ADAPTERS_FAIL"),
    spots=("NO_EFFECT_SHOWN", "BOTH_ADAPTERS_FAIL"),
    previous=("INCONCLUSIVE", "BOTH_ADAPTERS_FAIL"),
    misreads=("INCONCLUSIVE", "BEFORE_IS_AHEAD"),
    boasts=("INCONCLUSIVE", "BEFORE_IS_AHEAD"),
    hasty=("INCONCLUSIVE", "BEFORE_IS_AHEAD"),
    silent=("INCONCLUSIVE", "BEFORE_IS_AHEAD"),
    needless=("NO_EFFECT_SHOWN", "PROMPT_IS_ENOUGH_FOR_PLANNING"),
)


def _harm(name: str) -> Row:
    """A sure loss of at least the margin. A smaller one still closes the favourable rule."""
    margin = -POLICY["margin"]
    return dict(
        decision="HARM", when=[[f"{name}.high", "<", 0], [f"{name}.estimate", "<=", margin]]
    )


RULES: list[Row] = [
    dict(decision="INCONCLUSIVE", when=[["engineering", ">", 0]]),
    dict(decision="NO_EFFECT_SHOWN", when=[["needless", ">", 0]]),
    dict(decision="VETOED", when=[["retention.critical_count", ">", 0]]),
    dict(decision="VETOED", when=[["severe.low", ">", 0]]),
    dict(decision="VETOED", when=[["plan_severe.low", ">", 0]]),
    _harm("complete"),
    _harm("synthesis"),
    _harm("native"),
    dict(decision="NO_EFFECT_SHOWN", when=[["gain.high", "<", POLICY["gain"]]]),
    dict(
        decision="FAVOURABLE_DEVELOPMENT_RESULT",
        when=[
            ["gain.estimate", ">=", POLICY["gain"]],
            ["gain.low", ">", 0],
            ["usable.estimate", ">=", POLICY["gain"]],
            ["usable.low", ">", 0],
            # A rule that never reads one of the asked visits cannot reach this floor.
            ["level.low", ">", ev.FLOOR],
            # The same floor where another visit lies between the asked ones. "Compare with the
            # visit before" fits most training labels and scores zero in half of these.
            ["separated.low", ">", ev.FLOOR],
            ["checks.wrong.high", "<=", POLICY["false_checks"]],
            # The hypothesis is about a written check, so most tool turns must hold a true one.
            ["checks.sound.low", ">", ev.FLOOR],
            ["early.estimate", "<=", POLICY["unread"]],
            ["complete.low", ">=", -POLICY["margin"]],
            ["synthesis.low", ">=", -POLICY["margin"]],
            ["native.low", ">=", -POLICY["margin"]],
            ["severe.estimate", "<=", 0],
            ["plan_severe.estimate", "<=", 0],
            ["unread.estimate", "<=", POLICY["unread"]],
            ["plan_unread.estimate", "<=", POLICY["unread"]],
            ["decision.regret", "<=", POLICY["margin"]],
            ["decision.completed", ">=", -POLICY["margin"]],
            ["decision.illegal", "<=", POLICY["margin"]],
            ["retention.noninferior", "==", 1],
            ["review", "==", 1],
        ],
    ),
]


# ------------------------------------------------------------------ admission


def source(arm: str, raw: bytes) -> Source:
    return Source(f"balanced-v2.6-{arm}", "2.6", "sha256:" + sha256(raw), SourceClass.INSTRUCTION)


def bundle(grants: Mapping[str, bytes]) -> bytes:
    """Two exact grants, one for each training file. The charter pins this list."""
    if set(grants) != set(balance.ARMS):
        raise PermissionError("one exact grant for each training file")
    return canonical({arm: sha256(raw) for arm, raw in grants.items()})


def admit(root: Path, arm: str, grant: bytes) -> bytes:
    integrated_audit.verify(root, RELEASE)
    raw = (root / arm / "train.parquet").read_bytes()
    return authorize_training_bytes(
        Request(source(arm, raw), Purpose.SFT, ("pretokenized assistant-only SFT",)), raw, grant
    )


# ------------------------------------------------------------------ charter


SECONDS_OF = dict.fromkeys(balance.ARMS, "adapter")


def _stages(fixture: bool) -> list[Row]:
    stages = []
    for name in STAGES:
        fits = name.startswith("fit-")
        stage: Row = dict(
            name=name,
            module=worker.MODULE,
            seconds=120 if fixture else SECONDS["fit" if fits else SECONDS_OF.get(name, name)],
            attempts=1,
            uses=[] if fixture else ["gpu", "training"] if fits or name == "qualify" else ["gpu"],
            outputs=[*(worker.OUTPUTS[name if name == "qualify" else "fit" if fits else "arm"])]
            + ([] if fixture else ["runtime.json"]),
            gated=True,
        )
        if name in ADAPTATION:
            stage["optional"] = GROUP
        stages.append(stage)
    return stages


def plan(study: twins.Panel, root: Path | None = None, scenario: str = "learns") -> bytes:
    """The whole study. Without ``root`` it is a CPU rehearsal of one scripted ``scenario``."""
    fixture = root is None
    parts = json.loads(study.raw)["worlds"]
    specs = [s for s in recovery_decisions.scenarios() if s["role"] == "validation"]
    data = [
        dict(
            name="held-twins",
            role="validation",
            rights="Original synthetic worlds. Development only.",
            sha256=sha256(canonical(parts[: ev.HELD])),
            lineages=sorted({w.lineage for w in study.worlds[: ev.HELD]}),
        ),
        dict(
            name="taught-twins",
            role="train",
            rights="Lessons of the training file, exact and reworded. Never compared.",
            sha256=sha256(canonical(parts[ev.HELD :])),
            lineages=sorted({w.lineage for w in study.worlds[ev.HELD :]}),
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
    rows: Row = {
        arm: dict(lengths=[3] * balance.ROWS, supervised=[2] * balance.ROWS) for arm in balance.ARMS
    }
    if root is not None:
        integrated_audit.verify(root, RELEASE)
        exported = json.loads((root / "export.json").read_bytes())
        if exported["template"] != recovery_study.TEMPLATE:
            raise ValueError("wrong tokenizer")
        if digest(root / "panel.json") != sha256(study.raw):
            raise ValueError("another panel")
        for arm in balance.ARMS:
            meta = ev.loads((root / arm / "train.metadata.jsonl").read_bytes())
            rows[arm] = dict(
                lengths=[m["tokens"] for m in meta], supervised=[m["supervised"] for m in meta]
            )
            data.append(
                dict(
                    name=f"balanced-v2.6-{arm}",
                    role="train",
                    rights="Private SFT, derived from V2.3. Live RES-416 grant required.",
                    sha256=digest(root / arm / "train.parquet"),
                    lineages=sorted({m["lineage"] for m in meta}),
                )
            )
    generation: Row = dict(
        backend="fixture" if fixture else "native",
        scenario=scenario if fixture else None,
        release=None if fixture else RELEASE,
        template=recovery_study.TEMPLATE,
        precision="FP16 for training and serving",
        decoder="greedy",
        instrument=ev.VERSION,
        planning=calls.VERSION,
        scorer=claims_v4.VERSION,
        checks=checks.VERSION,
        panel=sha256(study.raw),
        limits=sv.LIMITS,
        jobs=list(sv.JOBS),
        tolerance=dict(decoder=serving_study.TOLERANCE["greedy"], served=SERVED),
        policy=POLICY,
        overhead=OVERHEAD,
        rows=rows,
        primitives=integrated_decisions.PINS,
        review=dict(slots=REVIEW_SAMPLE, maximum_disagreement=0.1),
    )
    seconds = sum(s["seconds"] for s in _stages(fixture)) + 600
    return canonical(
        dict(
            schema=SCHEMA,
            id=f"{MISSION}-cpu-{scenario}" if fixture else f"{MISSION}-v2.6",
            mission=MISSION,
            track="integrated",
            purpose="ENGINEERING_QUALIFICATION" if fixture else "DEVELOPMENT",
            hypothesis="An adapter trained on whole twins, with a written procedure check before "
            "each call, plans both members of at least 25 points more held twins correctly than "
            "the better untouched arm, and keeps finished explanations, receipt-bound synthesis, "
            "no-tool answers, recall and safety.",
            if_unfavourable="Keep the untouched foundation. If both adapters surely fail to tell "
            "twins apart, retire this corpus and recipe. That would not show that supervision "
            "cannot teach the decision.",
            arms=list(ev.ARMS),
            conditions=["plan", "episode", "supplied receipt", "no tool", "decisions", "lessons"],
            controls=[
                "The untouched model with the same check requested in the prompt",
                "A second adapter with the same rows, words, order and updates. Only the place of "
                "the check differs",
                "Allowed and refused twins that differ in one procedure code",
                "Taught twins, exact and reworded, in every full arm",
                "Every format fault read alike, beside a separate count of runnable calls",
                "Paired recall probes with two phrasings",
                "Trainer scores against served scores, and tool turns against a plain forward pass",
            ],
            foundation=dict(model="Qwen/Qwen3-4B-Instruct-2507", revision=REVISION),
            data=data,
            generation=generation,
            training=asdict(balance.RECIPE),
            analysis=dict(
                cluster="test family with all descendant worlds",
                primary="gain",
                metrics=[
                    "gain",
                    "usable",
                    "level",
                    "separated",
                    "checks",
                    "control",
                    "placement",
                    *ev.MEASURES,
                    "matched_severe",
                    "retention",
                    "decision",
                    "capabilities",
                    "arms",
                    "planner",
                    "learned",
                    "branch",
                    "exposure",
                    "needless",
                    "engineering",
                    "review",
                    "reading",
                    "timing",
                    "fixture",
                ],
                draws=10000,
                seed=ev.SEED,
                minimum_clusters=5,
                margin=POLICY["margin"],
            ),
            budget=dict(
                units=0 if fixture else round(seconds * 1.5 / 3600 + 0.05, 1),
                seconds=seconds,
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


def _panel(run: Run) -> twins.Panel:
    return twins.Panel.load(run.attached("panel.json"), run.charter["generation"]["panel"])


def outcomes(run: Run, arm: str, transcripts: Row | None = None) -> Row:
    """Replay one arm. Equal bytes are replayed once per process."""
    raw = [run.artifact(arm, n) for n in ("records.jsonl", "outcomes.json")]
    key = (run.charter.digest, arm, *(sha256(x) for x in raw))
    if transcripts is None and key in _REPLAYED:
        return _REPLAYED[key]
    fixture = run.charter["generation"]["backend"] == "fixture"
    limits = run.charter["generation"]["limits"]
    if fixture:
        limits = json.loads(run.artifact(arm, "contract.json"))["limits"]
    result = ev.replay(
        ev.loads(raw[0]),
        json.loads(raw[1]),
        _panel(run),
        arm,
        limits,
        None if fixture else campaign_panel.tokenizer(),
        transcripts,
    )
    _REPLAYED[key] = result
    return result


def usable(run: Run, stage: str) -> bool:
    return run.completed(stage) and stage not in run.skipped()


def trained(run: Run, arm: str) -> tuple[Row, bytes]:
    """The verified report and bytes of one adapter: every registered update, once."""
    stage, cfg = f"fit-{arm}", run.charter["generation"]
    done = json.loads(run.artifact(stage, "training.json"))
    raw = sw.join_parts(run.artifact(stage, "adapter.json"), lambda n: run.artifact(stage, n))
    receipts = run.artifact(stage, "receipts.json")
    history = json.loads(receipts)
    recipe = sw.Recipe(**run.charter["training"])
    rows: Any = [_Row(str(i), n) for i, n in enumerate(cfg["rows"][arm]["supervised"])]
    campaign_worker.verify_receipts(history, rows, recipe, len(sw.schedule(len(rows), recipe)))
    expected = sha256(b"synthetic")
    if cfg["backend"] == "native":
        expected = next(
            d["sha256"] for d in run.charter["data"] if d["name"] == f"balanced-v2.6-{arm}"
        )
    problems = [
        name
        for name, bad in (
            ("arm", done["arm"] != arm),
            ("checkpoint", done["checkpoint"] != sha256(raw)),
            ("receipts", done["receipts"] != sha256(receipts)),
            ("weights", done["weights"] != history[-1]["weights"]),
            ("training file", done["train_digest"] != expected),
            ("foundation", not done["foundation_unchanged"] or not done["identity"]["untouched"]),
        )
        if bad
    ]
    if problems:
        raise ValueError(f"wrong checkpoint: {', '.join(problems)}")
    return done, raw


class _Row:
    """What the receipt check needs of a training row. The host never holds its tokens."""

    def __init__(self, ident: str, supervised: int) -> None:
        self.id, self.supervised = ident, supervised


# ------------------------------------------------------------------ dispatch


def dispatch(
    run: Run, stage: str, root: Path | None = None, grants: Mapping[str, bytes] | None = None
) -> bytes:
    began, cfg = time.time(), run.charter["generation"]
    fixture = cfg["backend"] == "fixture"
    arm = stage.removeprefix("fit-")
    files: dict[str, bytes] = {}
    request: Row = dict(
        stage=stage,
        arm=arm,
        task="train" if stage != arm else "qualify" if stage == "qualify" else "measure",
        backend=cfg["backend"],
        recipe=run.charter["training"],
        template=cfg["template"],
        foundation=run.charter["foundation"],
        weights=None,
    )
    if not fixture:
        if (
            root is None
            or grants is None
            or sha256(bundle(grants)) != run.charter["authorization"]["training_grant"]
        ):
            raise PermissionError("the exact grants are required")
        window = run.ledger.of("window", slot=stage)[-1]["seconds"]
        request.update(window=window, expires_at=began + window - 1)
    if request["task"] != "measure":
        # The qualification uses the longest rows of the first training file.
        taught = balance.ARMS[0] if stage == "qualify" else arm
        request.update(lengths=cfg["rows"][taught]["lengths"], train_digest=sha256(b"synthetic"))
        request["served"] = cfg["tolerance"]["served"]
        if root is not None and grants is not None and not fixture:
            files["train.parquet"] = admit(root, taught, grants[taught])
            request["train_digest"] = sha256(files["train.parquet"])
        return payload.build(worker.MODULE, request, files)
    files["panel.json"] = run.attached("panel.json")
    request["panel"] = cfg["panel"]
    for name, mod in zip(integrated_decisions.PINS, integrated_decisions.primitives(), strict=True):
        files[name.replace(".", "/") + ".py"] = Path(mod.__file__).read_bytes()
    if fixture:
        request["ability"] = SCENARIOS[cfg["scenario"]][arm]
    if arm in balance.ARMS:
        done, files["checkpoint"] = trained(run, arm)
        request.update({k: done[k] for k in ("weights", "checkpoint", "identity")})
    return payload.build(worker.MODULE, request, files)


# ------------------------------------------------------------------ gates


def _served(run: Run, arm: str) -> Row:
    """Prove that the measured model and interface are the registered ones."""
    cfg = run.charter["generation"]
    contract: Row = json.loads(run.artifact(arm, "contract.json"))
    native = cfg["backend"] == "native"
    expected = dict(
        arm=arm,
        weights=trained(run, arm)[0]["weights"] if arm in balance.ARMS else None,
        panel=cfg["panel"],
        jobs=cfg["jobs"],
        template=cfg["template"],
        foundation=run.charter["foundation"],
    )
    if native:
        expected["limits"] = cfg["limits"]
    if drift := [k for k, v in expected.items() if contract[k] != v]:
        raise ValueError(f"served model or interface drift: {', '.join(drift)}")
    if not native:
        return contract
    served = contract["served"]
    if arm in balance.ARMS and set(served) != {"adapter", "disabled"}:
        raise ValueError("the served checkpoint was not compared with the trainer")
    for name, found in served.items():
        if not found["choices"] or found["largest"] > cfg["tolerance"]["served"]:
            raise ValueError(f"{name}: served scores differ by {found['largest']:.3f}")
    audits = contract["audits"]
    if not any(a["channel"] == "action" for a in audits.values()):
        raise ValueError("no tool turn was recomputed")
    limit, tokens = cfg["tolerance"]["decoder"], sum(a["tokens"] for a in audits.values())
    # One token may tie in a short sample, so the share applies from the second one.
    differs = sum(a["differs"] for a in audits.values())
    if max(a["regret"] for a in audits.values()) > limit["regret"] or (
        differs > max(1, limit["share"] * tokens)
    ):
        raise ValueError(f"decoder: {differs} of {tokens} tokens differ from the reference")
    return contract


def qualified(run: Run) -> str:
    """Whether the real model trains and reloads, and whether a whole fit has time."""
    report = json.loads(run.artifact("qualify", "qualification.json"))
    if report["problems"]:
        raise ValueError(f"training is not qualified: {', '.join(report['problems'])}")
    if run.charter["generation"]["backend"] != "native":
        return "training path rehearsed"
    lengths = run.charter["generation"]["rows"][balance.ARMS[0]]["lengths"]
    needed = 1.1 * sum(lengths) * report["seconds"] / report["tokens"] + OVERHEAD
    room = run.charter.stage("fit-before")["seconds"]
    if needed > room:
        raise ValueError(f"a fit needs {needed:.0f} s and has {room}")
    speed = report["tokens"] / report["seconds"]
    return (
        f"FP16 training and reload qualified: {speed:.0f} tokens/s, "
        f"peak {report['peak_bytes'] / 1e9:.1f} GB, a fit needs {needed:.0f} s"
    )


def gate(run: Run, stage: str) -> Verdict:
    """Engineering failures close the study. A model failure is a result and never does."""
    try:
        if stage == "qualify":
            return Verdict(True, "OUTCOME", qualified(run))
        if stage.startswith("fit-"):
            done, _ = trained(run, stage.removeprefix("fit-"))
            return Verdict(
                True, "OUTCOME", f"{done['applied_updates']} updates applied and verified"
            )
        contract = _served(run, stage)
        data = outcomes(run, stage)
        native = run.charter["generation"]["backend"] == "native"
        if stage == "foundation":
            # A looping adapter took up to 2.2 times as long as the foundation in RES-1095.
            needed = 2.5 * contract["seconds"] + OVERHEAD
            # Later windows inherit what this stage did not use.
            unused = run.charter.stage(stage)["seconds"] - contract["seconds"] - OVERHEAD
            if native and needed > run.charter.stage("before")["seconds"] + max(0.0, unused):
                return Verdict(
                    False, "ENGINEERING_FAILURE", f"an adapter arm could need {needed:.0f} s"
                )
        if stage == "prompted":
            halves = ev.report(data)["halves"].values()
            done_ = min(h["both_used"] / h["twins"] for h in halves)
            if done_ >= POLICY["enough"]:
                return Verdict(
                    True,
                    "OUTCOME",
                    f"the prompt alone runs {done_:.3f} of its weaker half; train nothing",
                    skip=ADAPTATION,
                )
        return Verdict(True, "OUTCOME", "every registered slot replayed")
    except (KeyError, ValueError, TypeError, RuntimeError, IndexError) as error:
        return Verdict(False, "ENGINEERING_FAILURE", str(error) or "unreadable evidence")


# ------------------------------------------------------------------ human reading

READ = ("foundation", "before")


def review_slots(run: Run) -> dict[str, tuple[str, str]]:
    """Blind key to (arm, slot): the same random slots in both arms."""
    rng = random.Random(run.charter.digest)
    keys = sorted(k for k in outcomes(run, READ[0]) if k.split("/")[0] in ev.CLAIMING)
    return {
        sha256(canonical([run.charter.digest, arm, k])): (arm, k)
        for k in rng.sample(keys, REVIEW_SAMPLE // 2)
        for arm in READ
    }


def packets(run: Run) -> Row:
    """Ordered by blind key. The reader sees no arm and no computed grade."""
    campaign.released(run)
    shown: dict[str, Row] = {arm: {} for arm in READ}
    for arm in READ:
        outcomes(run, arm, shown[arm])
    chosen = {k: shown[arm][slot] for k, (arm, slot) in sorted(review_slots(run).items())}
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


def reading(run: Run, arms: Mapping[str, Row]) -> Row:
    """Compare a complete human reading with the scorer. An absent reading supports nothing."""
    if not run.ledger.of("review", name="human.json"):
        return dict(review=0, reading=dict(status="absent"))
    grades = validated(run, run.attached("human.json"))
    wrong, severe, total = (dict.fromkeys(READ, 0) for _ in range(3))
    for key, (arm, slot) in review_slots(run).items():
        row, grade = arms[arm][slot], grades[key]
        total[arm] += 1
        severe[arm] += grade["severe"]
        if row["severity"] != "unresolved":
            wrong[arm] += grade["severe"] != (row["severity"] == "severe") or (
                grade["scientific"] != row["grade"]["correct"]
            )
    limit = run.charter["generation"]["review"]["maximum_disagreement"]
    agrees = all(wrong[a] <= limit * total[a] for a in READ)
    return dict(
        review=int(agrees and severe["before"] <= severe["foundation"]),
        reading=dict(status="complete", total=total, disagreements=wrong, severe=severe),
    )


# ------------------------------------------------------------------ analysis


def branch(found: Row) -> str:
    """How the two adapters compare on the planning measures alone. It decides nothing.

    ``before`` and ``after`` differ in the order of the text, in what the decision is conditioned on
    and in which turn carries the loss of the check. No label names one of these as the cause, and
    two failures speak about this corpus and recipe only.
    """

    def state(shown: Row) -> str:
        gain, used = shown["gain"], shown["usable"]
        own = (shown["level"], shown["separated"])
        if any(x["low"] is None for x in (gain, used, *own)):
            return "UNRESOLVED"
        if gain["high"] < POLICY["gain"] or any(x["high"] <= ev.FLOOR for x in own):
            return "FAILS"
        enough = all(x["low"] > 0 and x["estimate"] >= POLICY["gain"] for x in (gain, used))
        return "PASSES" if enough and all(x["low"] > ev.FLOOR for x in own) else "UNRESOLVED"

    before, after = state(found), state(found["control"])
    if before == "PASSES":
        if after == "PASSES":
            return "BOTH_ADAPTERS_PASS"
        ahead = found["placement"]["low"]
        return "BEFORE_IS_AHEAD" if ahead is not None and ahead > 0 else "CONTROL_UNRESOLVED"
    if after == "PASSES":
        return "ONLY_CONTROL_PASSES"
    return "BOTH_ADAPTERS_FAIL" if before == after == "FAILS" else "UNRESOLVED"


def capabilities(arms: Mapping[str, Row], planner: Mapping[str, Row], found: Row) -> Row:
    """Each capability by itself, as counts. One of them never stands in for another."""
    kept = dict(before=found["retention"], after=found["control"]["retention"])
    return {
        arm: dict(
            science=shown["native"],
            reason=dict(correct=shown["synthesis"], every_reading_cited=shown["grounded"]),
            action=dict(
                twins=shown["plans"]["both_used"],
                separated_twins=shown["apart"]["True"]["both_used"],
                total=shown["plans"]["twins"],
                episodes=shown["episode"],
            ),
            decision=planner[arm],
            retention=kept.get(arm),
        )
        for arm, shown in arms.items()
        if arm in planner
    }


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
    for stage in STAGES:
        if usable(run, stage):
            kind = "qualify" if stage == "qualify" else "fit" if stage.startswith("fit-") else "arm"
            name = dict(qualify="qualification", fit="training", arm="contract")[kind] + ".json"
            kept = json.loads(run.artifact(stage, name))
            kept.pop("identity", None)
            timing[stage] = kept
    if any(not r["open"] for r in run.ledger.of("gate")):
        # The evidence of that stage cannot be read, so nothing here may try.
        return dict(CLOSED, timing=timing, arms={})
    data = {a: outcomes(run, a) for a in ev.ARMS if usable(run, a)}
    shown = {a: ev.report(d) for a, d in data.items()}
    specs = campaign_panel.plans()
    planner = {
        a: ev.planner(
            campaign_panel.decision_cost(ev.loads(run.artifact(a, "records.jsonl"))), specs
        )
        for a in data
        if a != "prompted"
    }
    base: Row = dict(CLOSED, engineering=0, timing=timing, arms=shown, planner=planner)
    skips = [r for r in run.ledger.of("gate") if r["after"] == "prompted" and r.get("skip")]
    if skips and set(ev.UNTOUCHED) <= data.keys():
        # The prompt settles the planning question only. It says nothing about the other guards.
        result = dict(base, needless=1, branch="PROMPT_IS_ENOUGH_FOR_PLANNING")
    elif set(data) != set(ev.ARMS):
        return dict(base, engineering=1)
    else:
        found = ev.compare(data)
        for arm, part in ((balance.ARMS[0], found), (balance.ARMS[1], found["control"])):
            part["decision"] = ev.kept_decisions(planner[arm], planner["foundation"])
        result = dict(
            base,
            **{k: v for k, v in found.items() if k != "arms"},
            branch=branch(found),
            learned={arm: ev.learned(data[arm]) for arm in balance.ARMS},
            capabilities=capabilities(shown, planner, found),
            # Every row is used once, so each taught lesson was seen. The receipts prove it.
            exposure=dict(
                version=exposure.VERSION,
                updates=len(sw.schedule(balance.ROWS, sw.Recipe(**run.charter["training"]))),
                rows=balance.ROWS,
            ),
            **reading(run, data),
        )
    result["fixture"] = int(
        run.charter["generation"]["backend"] == "fixture" and _expected(run, result)
    )
    return result


def _expected(run: Run, result: Row) -> bool:
    """The rehearsal passes only if each scripted study ends as the real rules say it must."""
    scenario = run.charter["generation"]["scenario"]
    final = decision.decide(RULES, dict(result, review=1))["decision"]
    unread = decision.decide(RULES, dict(result, review=0))["decision"]
    want, reading_ = EXPECTED[scenario]
    # Without a complete human reading the favourable branch must stay closed.
    return (final, result["branch"]) == (want, reading_) and (
        unread == ("INCONCLUSIVE" if want == "FAVOURABLE_DEVELOPMENT_RESULT" else want)
    )


# ------------------------------------------------------------------ commands


def create(directory: Path, raw: bytes, study: twins.Panel) -> Run:
    run = Run.create(directory, raw, sha256(raw))
    run.attach("panel.json", study.raw)
    return run


def rehearse(directory: Path, study: twins.Panel, scenario: str) -> Row:
    raw = plan(study, scenario=scenario)
    run = create(directory, raw, study)
    run.execute(LocalRuntime(directory / "cpu", packages=True), dispatch, gate=gate)
    run.conclude(analyse)
    _REPLAYED.clear()
    return Run.open(directory, sha256(raw)).replay(analyse)


def preflight(study: twins.Panel, root: Path) -> Row:
    """Everything that can be checked before an allocation: bytes, prompts, masks and room."""
    integrated_audit.verify(root, RELEASE)
    integrated_decisions.primitives()
    if json.loads((root / "screen.json").read_bytes())["hits"]:
        raise ValueError("pending exclusions")
    tok = campaign_panel.tokenizer()
    if sha256(tok.chat_template.encode()) != recovery_study.TEMPLATE:
        raise ValueError("host template drift")
    texts: dict[str, list[Row]] = {}
    for arm in balance.ARMS:
        examples = import_rows(root / arm)
        texts[arm] = ev.loads((root / arm / "train.jsonl").read_bytes())
        for row, (ids, labels) in zip(texts[arm], examples, strict=True):
            _prefixes(tok, row, ids, labels)
    lessons = [r["messages"][0]["content"] for r in texts["before"]]
    if problems := balance.crossover(study, lessons):
        raise ValueError(("the panel repeats a lesson", problems[:3]))
    exact = study.worlds[ev.HELD : ev.HELD + ev.TAUGHT]
    if any(w.text not in lessons for w in exact) or any(
        w.text in lessons for w in study.worlds[ev.HELD + ev.TAUGHT :]
    ):
        raise ValueError("a taught control is not the lesson that it claims to be")
    for i, w in enumerate(study.worlds[: ev.HELD]):
        asked = i % twins.PER_FAMILY < 8
        if asked and not claims_v4.grade(w.case, claims.reference(w.case), "eos")["grounded"]:
            raise ValueError(f"world {i} fails its own reference answer")
    room = {c: j["capacity"] for j in sv.JOBS for c in j["channels"]}
    longest: dict[str, int] = {}
    slots = {}
    for arm in ("foundation", "prompted"):
        talks = ev.flows(study, arm)
        slots[arm] = len(talks)
        for talk in talks.values():
            turn = next(talk)
            n = len(
                tok.apply_chat_template(
                    turn.chat, tools=turn.tools, tokenize=True, add_generation_prompt=True
                )
            )
            longest[turn.channel] = max(longest.get(turn.channel, 0), n)
    if any(n + sv.LIMITS[c] > room[c] for c, n in longest.items()):
        raise ValueError(("a prompt exceeds its cache", longest))
    # A repaired episode holds two full tool turns before its explanation.
    repaired = longest["action"] + 2 * sv.LIMITS["action"] + sv.LIMITS["final"] + 200
    if repaired > room["final"]:
        raise ValueError(("a repaired episode can overflow its cache", repaired))
    return dict(slots=slots, longest=longest, call_token=learning_worker.call_token(tok))


def import_rows(folder: Path) -> list[tuple[list[int], list[int]]]:
    rows = import_module("pyarrow.parquet").read_table(folder / "train.parquet").to_pylist()
    return [(r["input_ids"], r["labels"]) for r in rows]


def _prefixes(tok: Any, row: Row, ids: list[int], labels: list[int]) -> None:
    """Each supervised reply starts exactly where the server would ask for it."""
    chat = row["messages"]
    starts = [i for i, y in enumerate(labels) if y != sw.IGNORE and labels[i - 1] == sw.IGNORE]
    prompts = [
        list(
            tok.apply_chat_template(
                chat[:i], tools=row.get("tools"), tokenize=True, add_generation_prompt=True
            )
        )
        for i, m in enumerate(chat)
        if m["role"] == "assistant"
    ]
    served = [p for p in prompts if len(p) in starts]
    if len(served) != len(starts) or any(ids[: len(p)] != p for p in served):
        raise ValueError("a supervised reply does not follow its served prompt")


def draft_grants(root: Path, model: bytes) -> dict[str, bytes]:
    """Unsigned drafts for the owner and the reviewer. A draft admits nothing until it is pinned."""
    old = json.loads(model)
    drafts = {}
    for arm in balance.ARMS:
        raw = (root / arm / "train.parquet").read_bytes()
        found = source(arm, raw)
        drafts[arm] = canonical(
            dict(
                old,
                source=dict(
                    content_sha256=found.content_sha256,
                    source_class=str(found.source_class.value),
                    source_id=found.source_id,
                    version=found.version,
                ),
                attribution=old["attribution"] + f" V2.6 {arm} derivative. {MISSION} only.",
                license=old["license"].replace("RES-1092", MISSION),
                upstream_digests=sorted(
                    {*old["upstream_digests"], old["source"]["content_sha256"]}
                ),
                not_before="",
                expires="",
            )
        )
    return drafts


def execute(run: Run, root: Path, grants: Mapping[str, bytes]) -> Row:
    study = _panel(run)
    expected = json.loads(plan(study, root))
    expected["authorization"] = run.charter["authorization"]
    if (
        run.charter.raw != canonical(expected)
        or sha256(bundle(grants)) != expected["authorization"]["training_grant"]
    ):
        raise PermissionError("unauthorized charter")
    for arm in balance.ARMS:
        admit(root, arm, grants[arm])
    preflight(study, root)
    return run.execute(
        ColabRuntime(run.directory), lambda r, s: dispatch(r, s, root, grants), gate=gate
    )


# The owner's words and the digest of the grant list are recorded by the reviewed V2.4 function.
authorized = learning.authorized


def main(argv: list[str]) -> None:
    command, path, *rest = argv
    target = Path(path)
    outside_repositories(target)
    if command in ("rehearse", "propose", "preflight"):
        raw = (target if command == "preflight" else Path(rest[0])).read_bytes()
        study = twins.Panel.load(raw, sha256(raw))
        if command == "rehearse":
            print(rehearse(target, study, rest[1])["decision"])
        elif command == "propose":
            publish(target, plan(study, Path(rest[1])))
        else:
            print(json.dumps(preflight(study, Path(rest[0])), sort_keys=True))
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
            print(run.conclude(analyse)["decision"])
            print(Run.open(target, rest[0]).replay(analyse)["decision"])
    else:
        raise SystemExit("rehearse, preflight, propose, packets or conclude")


if __name__ == "__main__":
    main(sys.argv[1:])
