"""B3: the matched comparison of adaptation and evidence, on the shared harness (F-10, F-13).

Two arms (the untouched foundation and the adapted student) answer the same prompts closed book
and with evidence, from the same random streams, in the same campaign. B1's sealed replies stay a
historical reference and are not reused as an arm, because their items are already exposed.

The study has four stages: base replies, training, the deterministic screen, and the adapted
replies. The screen's verdict decides whether the last stage is due.
"""

from __future__ import annotations

import json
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
from projects.science import benchmark, checkpoint_screen, scoring, scoring_v2, student_worker

WORKER = "projects.science.b3_worker"
CONTROLLERS = ("projects.science.b3_run", "projects.harness.colab")
CONDITIONS = ("screen", "retention", "closed_book", "evidence", "taught")
MAIN = ("closed_book", "evidence", "taught")
STAGES = ("base", "train", "screen", "adapted")
# RES-1030 keeps this floor: a net gain of 8 in 96 closed-book questions, with a positive
# lower bound over concept groups and no newly introduced severe error.
REGISTERED_GAIN = 8 / 96


@dataclass(frozen=True, slots=True)
class Case:
    """One question. Only cases with evidence enter the two-by-two comparison."""

    id: str
    cluster: str
    question: str
    with_evidence: str | None = None
    # A new wording of a taught problem: did training store anything at all?
    taught: bool = False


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
) -> bytes:
    """The canonical charter bytes. Counts come from the study; none is assumed."""
    if set(judge_gates) != {"youden", "severe_sensitivity", "controls_per_kind", "human_anchors"}:
        raise ValueError("name every judge gate")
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
                "matched questions whose concepts were not used in training."
            ),
            "if_unfavourable": (
                "With taught questions passed, coverage or transfer is the limit. With them "
                "failed, the recipe stored nothing and says nothing about the domain. Neither "
                "result starts another recipe."
            ),
            "arms": ["base", "adapted"],
            "conditions": list(CONDITIONS),
            "controls": [
                "untouched foundation generated in the same campaign from the same streams",
                "taught questions in new wording",
                "retention prompts unrelated to the domain",
                "planted severe errors for each judge",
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
                    "new_severe_errors",
                    "unresolved",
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
                {
                    # Favourable only if it survives every disputed grade going against the student.
                    "decision": "FAVOURABLE_DEVELOPMENT_RESULT",
                    "when": [
                        [
                            "all_closed_book.estimate",
                            ">=",
                            max(REGISTERED_GAIN, float(analysis["margin"])),
                        ],
                        ["all_closed_book.low", ">", 0],
                        ["all_closed_book_adverse.low", ">", 0],
                    ],
                },
                {"decision": "NO_EFFECT_SHOWN", "when": [["all_closed_book.low", "<=", 0]]},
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
        Source("science-b3-fact-records", "1", f"sha256:{sha256(raw)}", SourceClass.INSTRUCTION),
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
            student_worker.read_replies(
                files["replies.jsonl"], stage_slots(study, stage), seed=seed
            )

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


def judge_packets(run: Run, study: Study) -> list[dict[str, str]]:
    """Blind material: a random-looking id, the question and the reply. No arm, no condition."""
    arms = {"base": _replies(run, study, "base"), "adapted": _replies(run, study, "adapted")}
    prompts = {s.key: s.prompt for s in study.slots()}
    packets = []
    for arm, replies in arms.items():
        for key, reply in replies.items():
            if key.partition("/")[0] in MAIN:
                label = sha256(f"{run.charter.digest}|{arm}|{key}".encode())[:16]
                packets.append({"id": label, "question": prompts[key], "reply": reply["text"]})
    return sorted(packets, key=lambda p: p["id"])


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
            )
            for judge in reviews["judges"]
        ]
        if len({c["reviewer"] for c in calibrations}) != len(calibrations):
            raise ValueError("the judges must be different")
        metrics["judges_passed"] = all(c["passed"] for c in calibrations)

        packets = {p["id"] for p in judge_packets(run, study)}
        grades = [
            scoring_v2.reply_grades(judge["grades"], calibration["reviewer"], packets)
            for judge, calibration in zip(reviews["judges"], calibrations, strict=True)
        ]
        bounds = scoring_v2.outcome_bounds(sorted(packets), grades)
        arms = {"base": _replies(run, study, "base"), "adapted": _replies(run, study, "adapted")}

        def outcome(arm: str, key: str) -> dict[str, Any]:
            row = bounds[sha256(f"{run.charter.digest}|{arm}|{key}".encode())[:16]]
            if arms[arm][key]["finish"] == "eos":
                return row
            # An unfinished reply is not correct, whatever its visible part says.
            return {**row, "low": 0.0, "high": 0.0}

        options = {k: run.charter["analysis"][k] for k in ("draws", "seed", "minimum_clusters")}
        cluster = {c.id: c.cluster for c in study.cases}
        matched = [c.id for c in study.cases if c.with_evidence is not None and not c.taught]
        cells = {
            "base": ("base", "closed_book"),
            "adapted": ("adapted", "closed_book"),
            "base_evidence": ("base", "evidence"),
            "adapted_evidence": ("adapted", "evidence"),
        }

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
            if condition == "closed_book" or c.with_evidence is not None
        ]
        metrics["new_severe_errors"] = sum(
            outcome("adapted", key)["severe"] and not outcome("base", key)["severe"]
            for key in severe
        )
        if taught:
            metrics["taught_gain"] = paired(taught, "taught")
        metrics["unresolved"] = sum(not b["resolved"] for b in bounds.values()) / len(bounds)
        human = {k: (bool(a), bool(b)) for k, (a, b) in reviews.get("human", {}).items()}
        metrics["human_check"] = scoring_v2.anchored_difference(
            {
                c.id: (
                    outcome("base", f"closed_book/{c.id}")["low"],
                    outcome("adapted", f"closed_book/{c.id}")["low"],
                )
                for c in main
            },
            human,
            cluster,
            draws=options["draws"],
            seed=options["seed"],
            minimum_anchors=int(gates["human_anchors"]),
        )
        return metrics

    return compute


def replay(directory: Path, expected: str, study: Study, bank: benchmark.Bank) -> dict[str, Any]:
    return Run.open(directory, expected).replay(analyse(study, bank))
