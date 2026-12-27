"""B3: the matched comparison of adaptation and evidence, on the shared harness (F-10, F-13).

Two arms (the untouched foundation and the adapted student) answer the same prompts closed book
and with evidence, from the same random streams, in the same campaign. B1's sealed replies stay a
historical reference and are not reused as an arm, because their items are already exposed.

The study has four stages: base replies, training, the deterministic screen, and the adapted
replies. The screen's verdict decides whether the last stage is due.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dynamislm.training_data.admission import (
    Purpose,
    Request,
    Source,
    SourceClass,
    authorize_training_bytes,
)
from projects.harness import payload as archive
from projects.harness import stats
from projects.harness.charter import ROOT, SCHEMA, bind
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import Run
from projects.science import (
    benchmark,
    checkpoint_screen,
    endpoints,
    scoring,
    scoring_v2,
    student_worker,
)

WORKER = "projects.science.b3_worker"
CONTROLLERS = ("projects.science.b3_run", "projects.harness.colab")
CONDITIONS = ("screen", "retention", "closed_book", "evidence", "taught")
MAIN = ("closed_book", "evidence", "taught")
STAGES = ("base", "train", "screen", "adapted")
# RES-1030 keeps this floor: a net gain of 8 in 96 closed-book questions, with a positive
# lower bound over concept groups and no newly introduced severe error.
REGISTERED_GAIN = 8 / 96
# The share of taught questions that must be won before a null result speaks about transfer.
TAUGHT_GAIN = 0.25
# Fewer human-graded pairs than this cannot support an interval worth reporting.
MINIMUM_ANCHORS = 12


@dataclass(frozen=True, slots=True)
class Case:
    """One question. Only cases with evidence enter the two-by-two comparison."""

    id: str
    cluster: str
    question: str
    with_evidence: str | None = None
    # A new wording of a taught problem: did training store anything at all?
    taught: bool = False
    # The registered problem behind a taught question. Python then grades it, without a judge.
    problem: checkpoint_screen.Item | None = None


@dataclass(frozen=True, slots=True)
class Study:
    cases: tuple[Case, ...]
    screen: tuple[checkpoint_screen.Item, ...]
    retention: tuple[Mapping[str, Any], ...]
    limits: checkpoint_screen.Limits

    def slots(self) -> list[student_worker.Slot]:
        """Both arms use this one list, so a prompt keeps its random stream across arms."""
        prompts: list[tuple[str, str]] = [
            *((f"screen/{i.id}", i.question) for i in self.screen),
            *((f"retention/{p['id']}", str(p["prompt"])) for p in self.retention),
        ]
        for case in self.cases:
            if case.taught:
                prompts.append((f"taught/{case.id}", case.question))
                continue
            prompts.append((f"closed_book/{case.id}", case.question))
            if case.with_evidence is not None:
                prompts.append((f"evidence/{case.id}", case.with_evidence))
        return [student_worker.Slot(key, n, text) for n, (key, text) in enumerate(prompts)]

    def digest(self) -> str:
        """Identity of the questions and of everything the graders use."""
        return sha256(
            canonical(
                {
                    "slots": [asdict(s) for s in self.slots()],
                    "clusters": {c.id: c.cluster for c in self.cases},
                    "problems": {
                        c.id: c.problem.record.source_sha256
                        for c in self.cases
                        if c.problem is not None
                    },
                    "screen": {i.id: [i.pair, i.record.source_sha256] for i in self.screen},
                    "retention": [dict(p) for p in self.retention],
                    "limits": asdict(self.limits),
                }
            )
        )


def bank_cases(bank: benchmark.Bank) -> tuple[Case, ...]:
    """The B0 prompts with the exact text B1 used, clustered by concept group."""
    closed = {
        r["id"]: r["messages"][0]["content"]
        for r in benchmark.render(bank, "closed_book")
        if r["condition"] == "closed_book"
    }
    evidence = {r["id"]: r["messages"][0]["content"] for r in benchmark.render(bank, "evidence")}
    return tuple(
        Case(item.id, item.group, closed[item.id], evidence.get(item.id)) for item in bank.items
    )


def bank_digest(bank: benchmark.Bank) -> str:
    """Identity of every key point, reference and probe the judges and controls rely on."""
    return sha256(
        canonical(
            {
                "items": [asdict(i) for i in bank.items],
                "retention": [dict(p) for p in bank.retention],
                "evidence": dict(bank.evidence_text),
            }
        )
    )


def _lineages(train: bytes) -> list[str]:
    """Lineages as the exported rows state them, never as a caller claims."""
    rows = [json.loads(line) for line in train.splitlines()]
    if not rows or any(not str(r.get("lineage") or "").strip() for r in rows):
        raise ValueError("every training row must carry its lineage; use training_export")
    return sorted({str(r["lineage"]) for r in rows})


def check_study(run: Run, study: Study, bank: benchmark.Bank | None = None) -> None:
    """The questions, clusters, limits and references must be the ones the charter froze."""
    frozen = {d["name"]: d["sha256"] for d in run.charter["data"]}
    if frozen["questions"] != study.digest() or frozen["screen"] != study.digest():
        raise ValueError("the study differs from the one in the charter")
    if bank is not None and frozen["references"] != bank_digest(bank):
        raise ValueError("the reference answers differ from the ones in the charter")


def _floor(analysis: Mapping[str, Any]) -> float:
    """The registered gain. A charter can raise it and cannot lower it."""
    return max(REGISTERED_GAIN, float(analysis["margin"]))


def _executed_by_name() -> list[str]:
    """Files that run without a visible import: the operation inventory loads the whole package."""
    package = [p.relative_to(ROOT).as_posix() for p in (ROOT / "src/dynamislm").rglob("*.py")]
    return [*package, *(p.relative_to(ROOT).as_posix() for p in benchmark.DATA.glob("*.json"))]


def charter(
    study: Study,
    *,
    identity: str,
    purpose: str,
    backend: str,
    train: bytes,
    bank: benchmark.Bank,
    train_rights: str,
    recipe: student_worker.Recipe,
    generation: Mapping[str, Any],
    judge_gates: Mapping[str, float],
    foundation: Mapping[str, str],
    budget: Mapping[str, Any],
    stage_seconds: Mapping[str, float],
    analysis: Mapping[str, Any],
    authorization: Mapping[str, Any],
    overflow_above: float | None = None,
    notes: Sequence[str] = (),
) -> bytes:
    """The canonical charter bytes. Counts come from the study; none is assumed."""
    if set(judge_gates) != {
        "youden",
        "severe_sensitivity",
        "severe_specificity",
        "controls_per_kind",
        "human_anchors",
    }:
        raise ValueError("name every judge gate")
    # Fail before any compute is spent if the bank cannot supply the registered controls.
    scoring_v2.controls(bank, "0" * 64, per_kind=int(judge_gates["controls_per_kind"]))
    if (
        not MINIMUM_ANCHORS
        <= judge_gates["human_anchors"]
        <= sum(not c.taught for c in study.cases)
    ):
        raise ValueError("the number of human anchors is too small or exceeds the questions")
    native = backend == "native"
    main = [c for c in study.cases if not c.taught]
    return canonical(
        {
            "schema": SCHEMA,
            "id": identity,
            "mission": "RES-1030",
            "track": "science",
            "purpose": purpose,
            "hypothesis": (
                "Supervision built from verified fact records raises fully correct answers on "
                "matched benchmark questions."
            ),
            "if_unfavourable": (
                f"With a taught gain of at least {TAUGHT_GAIN}, coverage or transfer is the limit. "
                "Below it, the recipe stored too little to say anything about the domain. If the "
                f"foundation already answers more than {1 - TAUGHT_GAIN:.0%} of the taught "
                "questions, that control says nothing either way. No "
                "effect shown is not evidence of no effect. Neither result starts another recipe."
            ),
            "arms": ["base", "adapted"],
            "conditions": list(CONDITIONS),
            "controls": [
                "untouched foundation generated in the same campaign from the same streams",
                "taught questions in new wording",
                "retention prompts unrelated to the domain",
                "planted severe errors for each judge",
                "an evidence question that one arm does not finish in time leaves both arms; "
                "long replies are more likely to be lost, so the loss is not random",
                *notes,
            ],
            "foundation": dict(foundation),
            "data": [
                {
                    "name": "train",
                    "sha256": sha256(train),
                    "role": "train",
                    "rights": train_rights,
                    "lineages": _lineages(train),
                },
                {
                    "name": "screen",
                    "sha256": study.digest(),
                    "role": "screen",
                    "rights": "registered engine problems",
                    "lineages": sorted({i.record.lineage_group for i in study.screen}),
                },
                {
                    "name": "questions",
                    "sha256": study.digest(),
                    "role": "exposed_benchmark",
                    "rights": "repository benchmark",
                    # Bank concepts, not source lineages. Overlap between training text and these
                    # questions is the exclusion screen's job, not this list's.
                    "lineages": sorted({f"question:{c.cluster}" for c in main}),
                },
                {
                    "name": "references",
                    "sha256": bank_digest(bank),
                    "role": "exposed_benchmark",
                    "rights": "repository benchmark, never sent to a worker",
                    "lineages": sorted({f"question:{i.group}" for i in bank.items}),
                },
            ],
            "generation": {"backend": backend, "overflow_above": overflow_above, **generation},
            "training": asdict(recipe),
            "analysis": {
                "cluster": "concept group",
                "metrics": [
                    "vetoed",
                    "judges_passed",
                    *stats.CONTRASTS,
                    "all_closed_book",
                    "all_closed_book_adverse",
                    "taught_gain",
                    "taught_share",
                    "new_severe_errors",
                    "new_severe_unresolved",
                    "unresolved",
                    "endpoints",
                    "evidence_dropped",
                    "preliminary_gain",
                    "human_check",
                    "validation_loss",
                ],
                "primary": "all_closed_book",
                **analysis,
            },
            "budget": dict(budget),
            "stages": [
                {
                    "name": name,
                    "module": WORKER,
                    "outputs": ["adapter.json", "receipts.json", "training.json"]
                    if name == "train"
                    else ["replies.jsonl"],
                    "seconds": stage_seconds[name],
                    "attempts": 2,
                    "gated": name == "screen",
                    "uses": (["gpu", "training"] if name == "train" else ["gpu"]) if native else [],
                }
                for name in STAGES
            ],
            "decisions": [
                {"decision": "VETOED", "when": [["vetoed", "==", 1]]},
                {"decision": "INCONCLUSIVE", "when": [["judges_passed", "==", 0]]},
                {"decision": "HARM", "when": [["new_severe_errors", ">", 0]]},
                {"decision": "HARM", "when": [["all_closed_book.high", "<", 0]]},
                {"decision": "NO_EFFECT_SHOWN", "when": [["all_closed_book.low", "<=", 0]]},
                # A possible new severe error is neither harm nor its absence.
                {"decision": "INCONCLUSIVE", "when": [["new_severe_unresolved", ">", 0]]},
                {
                    # Favourable only if it survives every disputed grade going against the student
                    # and human grades of a random sample show the registered gain too. Without
                    # those grades it is not measured, and the study ends INCONCLUSIVE.
                    "decision": "FAVOURABLE_DEVELOPMENT_RESULT",
                    "when": [
                        ["all_closed_book.estimate", ">=", _floor(analysis)],
                        ["all_closed_book.low", ">", 0],
                        ["all_closed_book_adverse.low", ">", 0],
                        # The corrected estimate sums fractions, so allow for its rounding.
                        ["human_check.estimate", ">=", _floor(analysis) - 1e-9],
                        ["human_check.low", ">", 0],
                    ],
                },
            ],
            "controllers": list(CONTROLLERS),
            # What the worker, controller and scorers import, the scientific package and the bank.
            # An edit to a report or to an unrelated helper leaves the charter valid.
            "bindings": bind([WORKER, *CONTROLLERS], _executed_by_name()),
            "authorization": {**authorization, "judge_gates": dict(judge_gates)},
        }
    )


def admit(raw: bytes, backend: str, grant: bytes | None) -> bytes:
    """Release training bytes. Real weights always need the live RES-416 grant for these bytes."""
    if backend == "fixture":
        return raw
    if grant is None:
        raise PermissionError("training real weights needs a live RES-416 grant")
    request = Request(
        Source("science-b3-fact-records", "3.1", f"sha256:{sha256(raw)}", SourceClass.INSTRUCTION),
        Purpose.SFT,
        ("render verified ScientificFactRecords as chat supervision",),
    )
    return authorize_training_bytes(request, raw, grant)


def payloads(
    study: Study, train: bytes, *, script: bytes | None = None, grant: bytes | None = None
) -> Callable[[Run, str], bytes]:
    """What each stage receives. No reference, key point or grade is ever sent to a worker."""

    def build(run: Run, stage: str) -> bytes:
        generation = run.charter["generation"]
        backend = generation["backend"]
        expected = {d["name"]: d["sha256"] for d in run.charter["data"]}
        check_study(run, study)
        if expected["train"] != sha256(train):
            raise ValueError("the training bytes differ from the charter")
        request: dict[str, Any] = {
            **generation,
            "charter": run.charter.digest,
            "stage": stage,
            "task": "train" if stage == "train" else "generate",
            "recipe": run.charter["training"],
            "foundation": run.charter["foundation"],
        }
        files: dict[str, bytes] = {}
        if stage == "train":
            audit = str(run.charter["authorization"].get("human_audit") or "")
            if backend == "native" and not audit.strip():
                raise PermissionError("training real weights needs the human audit of the corpus")
            if backend == "native" and grant is not None:
                recorded = run.charter["authorization"]["training_grant"]
                if sha256(grant) != recorded:
                    raise PermissionError("the grant is not the one in the charter")
            files["train.jsonl"] = admit(train, backend, grant)
        else:
            request["arm"] = "base" if stage == "base" else "adapted"
            files["slots.json"] = canonical([asdict(s) for s in stage_slots(study, stage)])
            if window := run.ledger.of("window", slot=stage):
                request["window"] = window[-1]["seconds"]
            if stage != "base":
                files["adapter.bin"] = _adapter(run)
            if backend == "fixture":
                files["script.json"] = script or b"{}"
        return archive.build(WORKER, request, files)

    return build


def stage_slots(study: Study, stage: str) -> list[student_worker.Slot]:
    """Base answers everything once. The adapted student answers the main part only if cleared."""
    first = ("screen", "retention")
    slots = study.slots()
    if stage == "screen":
        return [s for s in slots if s.key.partition("/")[0] in first]
    if stage == "adapted":
        return [s for s in slots if s.key.partition("/")[0] not in first]
    return slots


def validators(study: Study, seed: int) -> dict[str, Callable[[Mapping[str, bytes]], None]]:
    def replies(stage: str) -> Callable[[Mapping[str, bytes]], None]:
        def check(files: Mapping[str, bytes]) -> None:
            found = student_worker.read_replies(
                files["replies.jsonl"], stage_slots(study, stage), seed=seed
            )
            # The long prompts run last. They are evidence questions, and only these may be missed.
            missed = [k for k, r in found.items() if r["finish"] == student_worker.UNFINISHED]
            if any(k.partition("/")[0] != "evidence" for k in missed):
                raise ValueError(f"{stage}: {len(missed)} replies did not finish in time")

        return check

    def training(files: Mapping[str, bytes]) -> None:
        student_worker.join_parts(files["adapter.json"], files.__getitem__)
        metrics = json.loads(files["training.json"])
        receipts = json.loads(files["receipts.json"])
        if (
            metrics["skipped_updates"]
            or not metrics["foundation_unchanged"]
            or not metrics["applied_updates"] == metrics["planned_updates"] == len(receipts)
            or receipts[-1]["weights"] != metrics["adapter_sha256"]
        ):
            raise ValueError("the training receipts do not show the registered updates")

    return {
        **{stage: replies(stage) for stage in STAGES if stage != "train"},
        "train": training,
    }


def _replies(run: Run, study: Study, stage: str) -> dict[str, dict[str, Any]]:
    return student_worker.read_replies(
        run.artifact(stage, "replies.jsonl"),
        stage_slots(study, stage),
        seed=run.charter["generation"]["seed"],
    )


def _adapter(run: Run) -> bytes:
    return student_worker.join_parts(
        run.artifact("train", "adapter.json"), lambda name: run.artifact("train", name)
    )


def screen_verdict(run: Run, study: Study) -> dict[str, Any]:
    """Recomputed from retained bytes each time, by the gate and again by the analysis."""
    check_study(run, study)
    base, adapted = _replies(run, study, "base"), _replies(run, study, "screen")

    def held(replies: Mapping[str, Mapping[str, Any]], probe: Mapping[str, Any]) -> bool:
        reply = replies[f"retention/{probe['id']}"]
        return reply["finish"] == "eos" and scoring.check_retention(probe, reply["text"])

    return checkpoint_screen.verdict(
        study.screen,
        {i.id: base[f"screen/{i.id}"] for i in study.screen},
        {i.id: adapted[f"screen/{i.id}"] for i in study.screen},
        [(held(base, p), held(adapted, p)) for p in study.retention],
        study.limits,
    )


def gate(study: Study) -> Callable[[Run, str], bool]:
    return lambda run, stage: not screen_verdict(run, study)["vetoed"]


def _label(run: Run, arm: str, key: str) -> str:
    return sha256(f"{run.charter.digest}|{arm}|{key}".encode())[:16]


def dropped(run: Run, study: Study) -> set[str]:
    """Evidence questions that one arm did not reach in time. They leave both arms as a pair."""
    return {
        key
        for stage in ("base", "adapted")
        for key, reply in _replies(run, study, stage).items()
        if reply["finish"] == student_worker.UNFINISHED
    }


def _judged(study: Study) -> list[str]:
    """The replies that need a judge. A registered problem is graded by Python."""
    mechanical = {f"taught/{c.id}" for c in study.cases if c.problem is not None}
    return [
        s.key for s in study.slots() if s.key.partition("/")[0] in MAIN and s.key not in mechanical
    ]


def judge_packets(run: Run, study: Study, bank: benchmark.Bank) -> list[dict[str, Any]]:
    """Blind material: an opaque id, the question, its reference and the reply. No arm is named."""
    arms = {"base": _replies(run, study, "base"), "adapted": _replies(run, study, "adapted")}
    prompts = {s.key: s.prompt for s in study.slots()}
    items = {i.id: i for i in bank.items}
    packets = []
    gone = dropped(run, study)
    for arm, replies in arms.items():
        for key in [k for k in _judged(study) if k not in gone]:
            item = items.get(key.partition("/")[2])
            packets.append(
                {
                    "id": _label(run, arm, key),
                    "question": prompts[key],
                    "key_points": list(item.key_points) if item else [],
                    "severe_errors": list(item.severe_errors) if item else [],
                    "reply": replies[key]["text"],
                }
            )
    return sorted(packets, key=lambda p: str(p["id"]))


def _material(run: Run, study: Study, bank: benchmark.Bank) -> dict[str, dict[str, Any]]:
    """Every main reply a person may rule on, including those that Python graded."""
    found = {p["id"]: p for p in judge_packets(run, study, bank)}
    judged = set(_judged(study))
    for arm in ("base", "adapted"):
        replies = _replies(run, study, arm)
        for slot in study.slots():
            if slot.key.partition("/")[0] in MAIN and slot.key not in judged:
                name = _label(run, arm, slot.key)
                found[name] = {
                    "id": name,
                    "question": slot.prompt,
                    "key_points": [],
                    "severe_errors": [],
                    "reply": replies[slot.key]["text"],
                }
    return found


def control_packets(run: Run, bank: benchmark.Bank) -> list[dict[str, Any]]:
    """The calibration controls, laid out exactly like the replies."""
    count = int(run.charter["authorization"]["judge_gates"]["controls_per_kind"])
    questions = {c.id: c.question for c in bank_cases(bank)}
    return [
        {
            "id": c["id"],
            "question": questions[c["item"]],
            "key_points": list(bank.item(c["item"]).key_points),
            "severe_errors": list(bank.item(c["item"]).severe_errors),
            "reply": c["text"],
        }
        for c in scoring_v2.blind(scoring_v2.controls(bank, run.charter.digest, per_kind=count))
    ]


def anchor_items(run: Run, study: Study) -> list[str]:
    """The closed-book questions a human grades. The charter digest draws them, before any reply."""
    main = sorted(c.id for c in study.cases if not c.taught)
    count = int(run.charter["authorization"]["judge_gates"]["human_anchors"])
    rng = random.Random(f"RES1048-anchors|{run.charter.digest}")
    return sorted(rng.sample(main, min(count, len(main))))


def human_packets(run: Run, study: Study, bank: benchmark.Bank) -> list[dict[str, Any]]:
    """Both arms' replies to the anchor questions, blind and in an order that shows no pairing."""
    wanted = {
        _label(run, arm, f"closed_book/{item}")
        for item in anchor_items(run, study)
        for arm in ("base", "adapted")
    }
    return [p for p in judge_packets(run, study, bank) if p["id"] in wanted]


def open_severity(run: Run, study: Study, bank: benchmark.Bank) -> list[dict[str, Any]]:
    """Replies whose severity a person must settle in ``human.json`` before the conclusion.

    The conclusion is recorded once. Attach the judges, list these, then attach the human review.
    """
    material = _material(run, study, bank)
    points = {p["id"]: len(p["key_points"]) for p in judge_packets(run, study, bank)}
    reviews = json.loads(run.attached("judges.json"))
    combined = scoring_v2.outcome_bounds(
        sorted(points),
        [
            scoring_v2.reply_grades(j["grades"], j["grades"][0]["reviewer"], points)
            for j in reviews["judges"]
        ],
    )
    arms = {arm: _replies(run, study, arm) for arm in ("base", "adapted")}
    nobody: dict[str, Any] = {"grades": {}, "rulings": {}}
    outcomes = _outcomes(run, study, bank, combined, arms, nobody)
    found = set()
    for key in sorted({key for _, key in outcomes}):
        states = {arm: outcomes[arm, key]["severity"] for arm in arms}
        if scoring_v2.new_severe(states["base"], states["adapted"]) == scoring_v2.UNRESOLVED:
            found |= {
                _label(run, arm, key)
                for arm, state in states.items()
                if state == scoring_v2.UNRESOLVED
            }
    return [material[name] for name in sorted(found)]


def _human(run: Run, study: Study, bank: benchmark.Bank, judges: set[str]) -> dict[str, Any]:
    """The attached human review: one named person, every anchor reply, and any rulings."""
    empty: dict[str, Any] = {"grades": {}, "rulings": {}}
    if not run.ledger.of("review", name="human.json"):
        return empty
    review = json.loads(run.attached("human.json"))
    name = str(review.get("reviewer") or "").strip()
    if not name or name in judges or review.get("kind") != "human":
        raise ValueError("the human review needs one named person who is not a judge")
    packets = human_packets(run, study, bank)
    if review["packets_sha256"] != sha256(canonical(packets)):
        raise ValueError("the human graded other packets than the registered sample")
    # A person gives a verdict and may add a mark for each key point. Marks that are given must fit.
    marked = {str(g.get("id")) for g in review["grades"] if g.get("key_points")}
    grades = scoring_v2.reply_grades(
        review["grades"],
        name,
        {p["id"]: len(p["key_points"]) if p["id"] in marked else 0 for p in packets},
    )
    known = set(_material(run, study, bank))
    rulings = {str(r["id"]): r["severe"] for r in review.get("rulings", [])}
    if (
        len(rulings) != len(review.get("rulings", []))
        or not set(rulings) <= known
        or any(type(v) is not bool for v in rulings.values())
    ):
        raise ValueError("a ruling says true or false about one graded reply")
    if any(r in grades and grades[r]["severe"] is (not v) for r, v in rulings.items()):
        raise ValueError("a ruling contradicts the same person's grade")
    return {"grades": grades, "rulings": rulings}


def _outcomes(
    run: Run,
    study: Study,
    bank: benchmark.Bank,
    combined: Mapping[str, Mapping[str, Any]],
    arms: Mapping[str, Mapping[str, Mapping[str, Any]]],
    human: Mapping[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    """One outcome per arm and question: judges, then registered numbers, then human rulings."""
    items = {i.id: i for i in bank.items}
    cases = {c.id: c for c in study.cases}
    if run.charter["generation"]["backend"] == "native" and any(
        c.id not in items for c in study.cases if not c.taught
    ):
        raise ValueError("a main question has no registered reference")
    judged, gone = set(_judged(study)), dropped(run, study)
    out = {}
    for arm, replies in arms.items():
        for slot in study.slots():
            part, _, name = slot.key.partition("/")
            if part not in MAIN or slot.key in gone:
                continue
            reply, case, item = replies[slot.key], cases[name], items.get(name)
            if slot.key in judged:
                label = _label(run, arm, slot.key)
                row = dict(combined[label])
                if not case.taught and item is not None and item.references:
                    verdict = endpoints.check(reply["text"], item)
                    row = scoring_v2.with_endpoint(row, verdict.status, verdict.reason)
                if label in human["rulings"] or label in human["grades"]:
                    view = human["rulings"].get(label)
                    if view is None:
                        view = human["grades"][label]["severe"]
                    row["severity"] = scoring_v2.with_person(
                        row["severity"], view, adapted=arm == "adapted"
                    )
            else:
                assert case.problem is not None
                result = checkpoint_screen.grade(case.problem, reply)
                right = float(result == "CORRECT")
                row = {
                    "low": right,
                    "high": right,
                    "resolved": True,
                    # The mechanical reading knows few wordings. It can raise a severe error, and
                    # a person confirms or clears it.
                    "severity": scoring_v2.UNRESOLVED if result == "SEVERE" else scoring_v2.CLEAR,
                }
                ruling = human["rulings"].get(_label(run, arm, slot.key))
                if ruling is not None:
                    row["severity"] = scoring_v2.with_person(
                        row["severity"], ruling, adapted=arm == "adapted"
                    )
            if reply["finish"] != "eos":
                # An unfinished reply is not correct, whatever its visible part says.
                row |= {"low": 0.0, "high": 0.0, "resolved": True}
            out[arm, slot.key] = row
    return out


def analyse(study: Study, bank: benchmark.Bank) -> Callable[[Run], dict[str, Any]]:
    """Every registered metric, from retained bytes and the attached reviews."""

    def compute(run: Run) -> dict[str, Any]:
        check_study(run, study, bank)
        verdict = screen_verdict(run, study)
        training = json.loads(run.artifact("train", "training.json"))
        _adapter(run)  # The retained weights must still be the ones that were evaluated.
        metrics: dict[str, Any] = {
            "vetoed": verdict["vetoed"],
            # A diagnostic. The decision rules cannot use it in favour of the student.
            "validation_loss": training["final_epoch_loss"],
        }
        if not run.completed("adapted"):
            return metrics
        gates = run.charter["authorization"]["judge_gates"]
        planted = scoring_v2.controls(
            bank, run.charter.digest, per_kind=int(gates["controls_per_kind"])
        )
        reviews = json.loads(run.attached("judges.json"))
        calibrations = [
            scoring_v2.calibrate(
                planted,
                judge["calibration"],
                bank,
                minimum_youden=gates["youden"],
                minimum_severe_sensitivity=gates["severe_sensitivity"],
                minimum_severe_specificity=gates["severe_specificity"],
            )
            for judge in reviews["judges"]
        ]
        if len({c["reviewer"] for c in calibrations}) != len(calibrations):
            raise ValueError("the judges must be different")
        metrics["judges_passed"] = all(c["passed"] for c in calibrations)

        material = judge_packets(run, study, bank)
        if reviews["packets_sha256"] != sha256(canonical(material)):
            raise ValueError("the judges graded other packets than the retained replies")
        packets = {p["id"]: len(p["key_points"]) for p in material}
        grades = [
            scoring_v2.reply_grades(judge["grades"], calibration["reviewer"], packets)
            for judge, calibration in zip(reviews["judges"], calibrations, strict=True)
        ]
        human = _human(run, study, bank, {c["reviewer"] for c in calibrations})
        combined = scoring_v2.outcome_bounds(sorted(packets), grades)
        arms = {"base": _replies(run, study, "base"), "adapted": _replies(run, study, "adapted")}
        outcomes = _outcomes(run, study, bank, combined, arms, human)

        def outcome(arm: str, key: str) -> dict[str, Any]:
            return outcomes[arm, key]

        options = {k: run.charter["analysis"][k] for k in ("draws", "seed", "minimum_clusters")}
        cluster = {c.id: c.cluster for c in study.cases}
        gone = dropped(run, study)
        metrics["evidence_dropped"] = len(gone)
        matched = [
            c.id
            for c in study.cases
            if c.with_evidence is not None and not c.taught and f"evidence/{c.id}" not in gone
        ]
        cells = {
            "base": ("base", "closed_book"),
            "adapted": ("adapted", "closed_book"),
            "base_evidence": ("base", "evidence"),
            "adapted_evidence": ("adapted", "evidence"),
        }

        if matched:
            factorial = stats.factorial(
                {
                    cell: {i: outcome(arm, f"{condition}/{i}")["low"] for i in matched}
                    for cell, (arm, condition) in cells.items()
                },
                cluster,
                **options,
            )
            metrics |= {name: factorial[name] for name in stats.CONTRASTS}

        def paired(cases: Sequence[Case], condition: str, base: str = "low") -> dict[str, Any]:
            groups: dict[str, list[float]] = {}
            for case in cases:
                key = f"{condition}/{case.id}"
                change = outcome("adapted", key)["low"] - outcome("base", key)[base]
                groups.setdefault(case.cluster, []).append(change)
            return stats.cluster_bootstrap(groups, lambda v: sum(v) / len(v), **options)

        main = [c for c in study.cases if not c.taught]
        taught = [c for c in study.cases if c.taught]
        metrics["all_closed_book"] = paired(main, "closed_book")
        # Disputed replies count for the foundation and against the student.
        metrics["all_closed_book_adverse"] = paired(main, "closed_book", "high")
        # Matched and never netted: a severe error that disappears does not excuse a new one.
        severe = [
            f"{condition}/{c.id}"
            for c in main
            for condition in ("closed_book", "evidence")
            if condition == "closed_book"
            or (c.with_evidence is not None and f"evidence/{c.id}" not in gone)
        ]
        severe += [f"taught/{c.id}" for c in taught]
        states = [
            scoring_v2.new_severe(outcome("base", k)["severity"], outcome("adapted", k)["severity"])
            for k in severe
        ]
        metrics["new_severe_errors"] = states.count(scoring_v2.SEVERE)
        metrics["new_severe_unresolved"] = states.count(scoring_v2.UNRESOLVED)
        if taught:
            metrics["taught_gain"] = paired(taught, "taught")
            metrics["taught_share"] = {
                arm: sum(outcome(arm, f"taught/{c.id}")["low"] for c in taught) / len(taught)
                for arm in arms
            }
        metrics["unresolved"] = sum(not o["resolved"] for o in outcomes.values()) / len(outcomes)
        metrics["endpoints"] = {
            arm: dict(
                sorted(
                    Counter(
                        o["endpoint"]
                        for (a, _), o in outcomes.items()
                        if a == arm and "endpoint" in o
                    ).items()
                )
            )
            for arm in arms
        }
        # What the judges and the endpoint checks show alone. It decides nothing by itself.
        gain, adverse = metrics["all_closed_book"], metrics["all_closed_book_adverse"]
        metrics["preliminary_gain"] = bool(
            gain["low"] is not None
            and gain["estimate"] >= _floor(run.charter["analysis"])
            and gain["low"] > 0
            and adverse["low"] > 0
        )

        def seen(arm: str, item: str) -> bool:
            """The human grade. An undecided one counts against the student in either arm."""
            verdict = human["grades"][_label(run, arm, f"closed_book/{item}")]["verdict"]
            if verdict in ("UNKNOWN", "AMBIGUOUS"):
                return arm == "base"
            return bool(
                verdict == "CORRECT" and arms[arm][f"closed_book/{item}"]["finish"] == "eos"
            )

        anchors = anchor_items(run, study) if human["grades"] else []
        metrics["human_check"] = scoring_v2.anchored_difference(
            {
                c.id: (
                    outcome("base", f"closed_book/{c.id}")["low"],
                    outcome("adapted", f"closed_book/{c.id}")["low"],
                )
                for c in main
            },
            {i: (seen("base", i), seen("adapted", i)) for i in anchors},
            cluster,
            draws=options["draws"],
            seed=options["seed"],
            minimum_anchors=int(gates["human_anchors"]),
        )
        return metrics

    return compute


def replay(directory: Path, expected: str, study: Study, bank: benchmark.Bank) -> dict[str, Any]:
    return Run.open(directory, expected).replay(analyse(study, bank))
