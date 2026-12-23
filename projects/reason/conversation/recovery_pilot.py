"""Prepare, review and report the bounded RES-960 experiment outside Git."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dynamislm.training_data import Purpose, Request, Source, SourceClass, authorize_training_bytes
from projects.reason.conversation import recovery_curriculum as data
from projects.reason.conversation import recovery_worker as native
from projects.reason.conversation import verified_evaluation as evaluator
from projects.reason.conversation.core import Case
from projects.reason.conversation.corpus import diagnostic_dev, structural_dev
from projects.reason.conversation.worker import MODEL, REVISION
from projects.reason.evaluation_statistics import EvaluationRow, summarize_paired
from projects.reason.experiment_ledger import publish, read_bytes
from projects.reason.pilot_run import Ledger
from projects.reason.supervision import _digest, _outside_repository

ROOT = Path(__file__).resolve().parents[3]
# The monthly balance has settlement lag. The ceiling below is the proposed owner limit.
MINUTES = {"budget": 20, "teacher": 65, "selection": 40, "comparison": 90}
CU_CEILING = 5.5
ALLOCATIONS = 4
_CALIBRATION = ("budget-2048.jsonl", "budget-4096.jsonl", "budget-verdicts.json", "budget.json")
_TEACHER = (
    *(f"teacher-{seed}.jsonl" for seed in native.SEEDS),
    "teacher-verdicts.json",
    "teacher-report.json",
    "train.jsonl",
)
RETENTION = frozenset({"position-during-flight", "coefficient-units", "sum-of-terms"})


@dataclass(frozen=True)
class Job:
    name: str
    split: str
    targeted: bool
    seed: int
    budget: int
    adapter: bool = False


def cases() -> dict[str, tuple[Case, ...]]:
    result = data.curriculum()
    historical = {c.id: c for c in (*structural_dev(), *diagnostic_dev())}
    result["budget"] = tuple(
        historical[key]
        for key in (
            "8246658debbc",
            "69d8cdabb17f",
            "5e22c3d18647",
            "4c954b911296",
            "15125213845c",
            "0f035f0cb5f9",
            "25d8271e2653",
            "24134363d3ce",
        )
    )
    return result


def jobs(stage: str, budget: int) -> tuple[Job, ...]:
    if stage == "budget":
        return tuple(Job(f"budget-{b}", stage, False, 960, b) for b in native.BUDGETS)
    if stage == "teacher":
        return tuple(Job(f"teacher-{seed}", stage, False, seed, budget) for seed in native.SEEDS)
    if stage == "selection":
        return (
            Job("select-B", stage, True, 960, budget),
            Job("select-C", stage, True, 960, budget, True),
        )
    if stage == "comparison":
        return (
            Job("A", stage, False, 960, budget),
            Job("B", stage, True, 960, budget),
            Job("C", stage, True, 960, budget, True),
        )
    raise ValueError("unregistered stage")


def _json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def source_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def source_binding() -> str:
    paths = sorted((ROOT / "projects/reason/conversation").glob("*.py"))
    return evaluator.digest({p.name: _sha(p.read_bytes()) for p in paths})


def changed_since(head: str) -> set[str]:
    """Paths whose committed bytes differ from the frozen source, across squash merges."""
    raw = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", head, "HEAD"], cwd=ROOT, text=True
    )
    return set(raw.splitlines())


def carried_use(prior: Path | None) -> dict[str, Any]:
    """Charge a closed earlier run to this one. Its files are only read."""
    if prior is None:
        return {"allocations": 0, "elapsed_seconds": 0.0, "initial_balance": None}
    raw = read_bytes(prior / "ledger.jsonl")
    ledger = Ledger(prior / "ledger.jsonl")
    allocations, released = ledger.of("allocation"), ledger.of("released")
    if not allocations:
        dispatches, finished = ledger.of("dispatch"), ledger.of("finished")
        if len(dispatches) != len(finished) or ledger.of("artifact"):
            raise ValueError("only a sealed attempt without results can be carried")
        return {
            "allocations": len(dispatches),
            "elapsed_seconds": sum(item["elapsed_seconds"] for item in finished),
            "initial_balance": dispatches[0]["before"]["balance"],
            "plan": dispatches[0]["plan"],
            "ledger_sha256": _sha(raw),
        }
    if len(allocations) != len(released) or not all(item["verified"] for item in released):
        raise ValueError("an open or unverified allocation cannot be carried")
    plan = read_bytes(prior / "plan.json")
    before = json.loads(plan)["carried"]
    reviewed = (prior / "teacher-report.json").is_file()
    later = {
        path.name
        for stage in (() if reviewed else ("teacher",)) + ("selection", "comparison")
        for job in jobs(stage, max(native.BUDGETS))
        for pattern in ("", "live/*/")
        for path in (
            *prior.glob(f"{pattern}{job.name}.jsonl"),
            *prior.glob(f"{pattern}{job.name}.r*.jsonl"),
        )
        if path.stat().st_size
    }
    if later or any(item["plan"] != _sha(plan) for item in allocations):
        raise ValueError("only completed reviewed stages can be carried")
    initial = before["initial_balance"]
    return {
        "allocations": before["allocations"] + len(allocations),
        "elapsed_seconds": round(
            before["elapsed_seconds"] + sum(item["elapsed_seconds"] for item in released), 3
        ),
        "initial_balance": allocations[0]["before"]["balance"] if initial is None else initial,
        "plan": _sha(plan),
        "ledger_sha256": _sha(raw),
        "calibration": {name: _sha(read_bytes(prior / name)) for name in _CALIBRATION},
        **(
            {"teacher": {name: _sha(read_bytes(prior / name)) for name in _TEACHER}}
            if reviewed
            else {}
        ),
    }


def _carry(root: Path, prior: Path, stage: str, digests: dict[str, str]) -> None:
    """Keep a completed stage, its review and its decision without a second dispatch."""
    source, ledger = Ledger(prior / "ledger.jsonl"), Ledger(root / "ledger.jsonl")
    generated = {f"{job.name}.jsonl" for job in jobs(stage, max(native.BUDGETS))}
    for name, digest in digests.items():
        raw = read_bytes(prior / name)
        if _sha(raw) != digest or (
            name in generated and not source.of("artifact", name=name, sha256=digest)
        ):
            raise ValueError(f"{stage} evidence differs: {name}")
        publish(root / name, raw)
        ledger.append("artifact", stage=stage, name=name, sha256=digest, carried=True)
    if any(missing(root, stage).values()):
        raise ValueError(f"{stage} is incomplete and cannot be carried")
    # Replays the review of every reply. A different decision cannot replace the carried one.
    if stage == "budget":
        choose_budget(root, read_review(root, stage, read_bytes(root / "budget-verdicts.json")))
    else:
        verified_train(root)


def freeze(root: Path, prior: Path | None = None) -> dict[str, Any]:
    splits = cases()
    carried = carried_use(prior)
    audit = data.split_audit({key: value for key, value in splits.items() if key != "budget"})
    root.mkdir(mode=0o700)
    manifest = {
        "schema": data.VERSION,
        "source_sha256": source_binding(),
        "source_head": source_head(),
        "run_binding": _sha(str(root.resolve()).encode()),
        "evaluator": evaluator.VERSION,
        "model": MODEL,
        "revision": REVISION,
        "batch": native.BATCH,
        "decoder": "slots/1",
        "budget_candidates": native.BUDGETS,
        "reserve": native.RESERVE,
        "train_limit": native.TRAIN_LIMIT,
        "epochs": 1,
        "train_batch": 1,
        "lr": 5e-5,
        "train_seed": native.TRAIN_SEED,
        "max_update_count": len(splits["teacher"]),
        "registered_slots": sum(
            len(splits[job.split]) for stage in MINUTES for job in jobs(stage, max(native.BUDGETS))
        ),
        "generated_token_ceiling": sum(
            len(splits[job.split]) * job.budget
            for stage in MINUTES
            for job in jobs(stage, max(native.BUDGETS))
        ),
        "allocations": ALLOCATIONS,
        "minutes": MINUTES,
        "cu_ceiling": CU_CEILING,
        "carried": carried,
        "history_for_budget_only": [case.id for case in splits["budget"]],
        "retention_families": sorted(RETENTION),
        "decision": {
            "net_cases": 4,
            "net_cases_over_native": 1,
            "net_pairs": 2,
            "improving_families": 3,
            "extra_severe": 0,
            "max_retention_losses_net": 1,
        },
        "stages": {
            stage: [asdict(job) for job in jobs(stage, max(native.BUDGETS))] for stage in MINUTES
        },
        "cpu_split_audit": audit,
    }
    publish(root / "plan.json", _json(manifest))
    if prior is not None and "calibration" in carried:
        _carry(root, prior, "budget", carried["calibration"])
        if "teacher" in carried:
            _carry(root, prior, "teacher", carried["teacher"])
    return manifest


def output_name(job: str, attempt: int) -> str:
    return f"{job}.jsonl" if not attempt else f"{job}.r{attempt}.jsonl"


def _output_rows(root: Path, job: Job, cohort: tuple[Case, ...]) -> dict[str, Any]:
    paths = [root / f"{job.name}.jsonl", *sorted(root.glob(f"{job.name}.r*.jsonl"))]
    rows = []
    for path in paths:
        if not path.is_file():
            continue
        # The ledger binds any retrieved file, including a prefix recovered after interruption.
        raw = read_bytes(path)
        if not Ledger(root / "ledger.jsonl").of("artifact", name=path.name, sha256=_sha(raw)):
            raise ValueError(f"unbound generation artifact: {path.name}")
        # A killed runtime can leave one torn final line. Keep its bytes in the receipt.
        rows += [json.loads(line) for line in raw.splitlines(keepends=True) if line[-1:] == b"\n"]
    by_case = {case.id: case for case in cohort}
    result = {}
    for row in rows:
        case = by_case.get(row["id"])
        if case is None or case.id in result or row["label"] != job.name:
            raise ValueError("duplicate or unregistered output")
        expected = data.prompt(case, job.targeted)["messages"][0]["content"]
        if (
            row["prompt_sha256"] != _sha(expected.encode())
            or row["seed"] != job.seed
            or row["budget"] != job.budget
        ):
            raise ValueError("output differs from the frozen dispatch")
        work, final = row["work_stop"], row["final_stop"]
        if (
            work not in {"chat_end", "end_of_text", "limit"}
            or final not in {None, "chat_end", "end_of_text", "limit"}
            or not 0 < row["work_tokens"] <= job.budget - native.RESERVE
            or not 0 <= row["final_tokens"] <= native.RESERVE
            or (work == "limit") != (final is not None)
            or (final is not None) != (row["final_tokens"] > 0)
            or (work == "limit" and row["work_tokens"] != job.budget - native.RESERVE)
            or (final == "limit" and row["final_tokens"] != native.RESERVE)
            or (row["complete"] and final == "limit")
        ):
            raise ValueError("dispatch stop evidence is inconsistent")
        result[case.id] = row
    return result


def _budget(root: Path, stage: str) -> int:
    if stage == "budget":
        return max(native.BUDGETS)
    return int(json.loads(read_bytes(root / "budget.json"))["budget"])


def missing(root: Path, stage: str) -> dict[str, tuple[str, ...]]:
    """Registered slots without a retained reply, by job. A resumed stage sends only these."""
    cohort = cases()[stage]
    result = {}
    for job in jobs(stage, _budget(root, stage)):
        done = _output_rows(root, job, cohort)
        result[job.name] = tuple(case.id for case in cohort if case.id not in done)
    return result


def evaluate(
    root: Path,
    stage: str,
    reviews: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Review packets omit arm, seed and adapter. Reviews are scoped to this stage's keys."""
    cohort = cases()[stage]
    packets, results, keys = [], [], set()
    for job in jobs(stage, _budget(root, stage)):
        outputs = _output_rows(root, job, cohort)
        for case in cohort:
            rub = data.rubric(case)
            output = outputs.get(case.id)
            key = evaluator.digest([stage, job.name, case.id])
            if output is not None and output["text"].strip():
                binding = evaluator.digest(
                    [
                        evaluator.VERSION,
                        rub.case_id,
                        rub.question,
                        output["text"],
                        output["complete"],
                    ]
                )
                packet = {
                    "key": key,
                    "binding": binding,
                    "question": rub.question,
                    "rubric": asdict(rub),
                    "complete": output["complete"],
                    "reply": output["text"],
                }
                del packet["rubric"]["case_id"]
                packets.append(packet)
                keys.add(key)
            grade = evaluator.score(rub, output, reviews.get(key) if key in keys else None)
            results.append(
                {
                    "case": case,
                    "job": job.name,
                    "key": key,
                    "output": output,
                    **grade,
                }
            )
    if set(reviews) - keys:
        raise ValueError("review refers to a missing or unregistered answer")
    return sorted(packets, key=lambda p: p["key"]), results


def read_review(root: Path, stage: str, raw: bytes) -> list[dict[str, Any]]:
    def unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
        if len(dict(items)) != len(items):
            raise ValueError("duplicate review field")
        return dict(items)

    document = json.loads(raw, object_pairs_hook=unique)
    if any(
        not isinstance(document.get(key), str) or not document[key].strip()
        for key in ("reviewer", "reviewer_authority")
    ):
        raise ValueError("an independently authorized reviewer must be recorded")
    packets, results = evaluate(root, stage, document["verdicts"])
    if document.get("packet_sha256") != evaluator.digest(packets):
        raise ValueError("review does not bind the exact blinded packet")
    return results


def _generation_usage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_job: dict[str, list[dict[str, Any] | None]] = defaultdict(list)
    for row in rows:
        by_job[row["job"]].append(row["output"])
    usage = {}
    for job, slots in by_job.items():
        receipts = [r for r in slots if r is not None]
        # A slot-decoded row carries its job's running time. The carried calibration rows
        # instead repeat their batch's two timings.
        clocks: dict[Any, float] = {}
        for r in receipts:
            key, seconds = (
                (r["job_started"], r["job_seconds"])
                if "job_started" in r
                else (r["batch"], r["batch_seconds"] + r["final_batch_seconds"])
            )
            clocks[key] = max(seconds, clocks.get(key, 0.0))
        usage[job] = {
            "outputs_retained": len(receipts),
            "terminated": sum(r["complete"] for r in receipts),
            "used_generated_tokens": sum(r["work_tokens"] + r["final_tokens"] for r in receipts),
            "observed_generation_seconds": round(sum(clocks.values()), 3) if receipts else None,
        }
    return usage


def choose_budget(root: Path, results: list[dict[str, Any]]) -> dict[str, Any]:
    paired = _paired(results, "budget-2048", "budget-4096")
    if any(row["joint"] is None or row["severe"] is None for pair in paired for row in pair):
        raise ValueError("budget choice needs the registered completed scientific review")
    better = sum(int(right["joint"]) - int(left["joint"]) for left, right in paired)
    safe = not any(right["severe"] and not left["severe"] for left, right in paired)
    budget = 4096 if better > 0 and safe else 2048
    outcome = {
        "budget": budget,
        "net_joint_4096": better,
        "no_new_severe": safe,
        "generation": _generation_usage(results),
    }
    publish(root / "budget.json", _json(outcome))
    return outcome


def _training_rows(results: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Use the first verified complete answer by registered seed. Preserve rejected attempts."""
    accepted: dict[str, dict[str, Any]] = {}
    for row in results:
        if row["joint"] is True and row["severe"] is False:
            accepted.setdefault(row["case"].id, row)
    teacher = cases()["teacher"]
    groups: dict[str, list[Case]] = defaultdict(list)
    for case in teacher:
        groups[case.pair].append(case)
    kept = [c for c in teacher if all(o.id in accepted for o in groups[c.pair])]
    report = {
        "proposals": len(results),
        "joint": sum(r["joint"] is True for r in results),
        "missing_or_unknown": sum(r["joint"] is None for r in results),
        "families": {
            family: {
                "verified": sum(c.id in accepted for c in teacher if c.family == family),
                "paired_admitted": sum(c.family == family for c in kept),
            }
            for family in sorted({c.family for c in teacher})
        },
        "retained": [
            {
                "case": c.id,
                "source": accepted[c.id]["key"],
                "answer_sha256": _sha(accepted[c.id]["output"]["text"].encode()),
            }
            for c in kept
        ],
    }
    if len(kept) < 24 or {case.domain for case in kept} != set(range(1, 9)):
        report["status"] = "INSUFFICIENT_VERIFIED_COVERAGE"
        return [], report
    rows = [
        {
            "id": c.id,
            "messages": [
                *data.prompt(c, True)["messages"],
                {"role": "assistant", "content": accepted[c.id]["output"]["text"]},
            ],
        }
        for c in kept
    ]
    return rows, report


def select_training(root: Path, results: list[dict[str, Any]], tokenizer: Path) -> dict[str, Any]:
    rows, report = _training_rows(results)
    if not rows:
        return report
    report["tokens"] = native.audit_targets(native.tokenizer_audit(tokenizer), rows)
    raw = b"".join(_json(row) for row in rows)
    report["status"] = "READY_FOR_RIGHTS_ADMISSION"
    report["train_sha256"] = _sha(raw)
    publish(root / "train.jsonl", raw)
    publish(root / "teacher-report.json", _json(report))
    return report


def verified_train(root: Path) -> bytes:
    """The TRAIN export, only if it still replays from the reviewed teacher replies."""
    raw = read_bytes(root / "train.jsonl")
    report = json.loads(read_bytes(root / "teacher-report.json"))
    if report["status"] != "READY_FOR_RIGHTS_ADMISSION" or _sha(raw) != report["train_sha256"]:
        raise ValueError("TRAIN bytes differ from the verified supervision")
    results = read_review(root, "teacher", read_bytes(root / "teacher-verdicts.json"))
    rows, _ = _training_rows(results)
    if not rows or raw != b"".join(_json(row) for row in rows):
        raise ValueError("TRAIN export no longer replays from verified answers")
    return raw


def admit_train(root: Path, grant: Path) -> bytes:
    raw = verified_train(root)
    request = Request(
        Source(
            "reason-res960-verified-answer-blind",
            data.VERSION,
            _digest(raw),
            SourceClass.INSTRUCTION,
        ),
        Purpose.SFT,
        ("select verified answer-blind Qwen completions for original synthetic prompts",),
    )
    return authorize_training_bytes(request, raw, read_bytes(grant))


def _paired(
    rows: list[dict[str, Any]], control: str, treatment: str
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    left = {r["case"].id: r for r in rows if r["job"] == control}
    right = {r["case"].id: r for r in rows if r["job"] == treatment}
    if not left or set(left) != set(right):
        raise ValueError("mismatched registered slots")
    return [(row, right[key]) for key, row in left.items()]


def selection_gate(root: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    paired = _paired(rows, "select-B", "select-C")
    all_known = all(
        row["joint"] is not None and row["severe"] is not None for pair in paired for row in pair
    )
    safe = all(
        right["completion"] == "complete" and not (right["severe"] and not left["severe"])
        for left, right in paired
    )
    outcome = {"ready": all_known and safe}
    if outcome["ready"]:
        publish(root / "selection.json", _json(outcome))
    return outcome


def _bounds(values: list[tuple[bool | None, bool | None]]) -> tuple[int, int]:
    return (
        sum(int(right is True) - int(left is not False) for left, right in values),
        sum(int(right is not False) - int(left is True) for left, right in values),
    )


def comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answers: dict[tuple[str, str], list[bool | None]] = defaultdict(list)
    for r in rows:
        answers[(r["job"], r["case"].pair)].append(r["joint"])
    if any(len(group) != 2 for group in answers.values()):
        raise ValueError("counterfactual group is incomplete in the registration")
    pairs = {
        key: False if False in group else None if None in group else True
        for key, group in answers.items()
    }
    table = []
    for row in rows:
        c = row["case"]
        dimensions = {
            axis: True
            if row["axes"].get(axis) == "pass"
            else False
            if row["axes"].get(axis) == "fail"
            else None
            for axis in evaluator.AXES
        }
        metrics = {
            **dimensions,
            "numeric": row["numeric"],
            "severe": row["severe"],
            "complete": row["completion"] == "complete",
            "joint_scientific_correctness": row["joint"],
        }
        table.append(
            EvaluationRow(
                c.id,
                c.family,
                row["job"],
                (("domain", str(c.domain)),),
                c.pair,
                "reason-conversation-pair/2.0.0",
                2,
                pairs[row["job"], c.pair],
                "",
                0,
                None,
                tuple(
                    (k, (int(v), 1) if v is not None else None) for k, v in sorted(metrics.items())
                ),
                outcome_status=row["correctness"],
                completed=row["completion"] == "complete",
            )
        )
    verified = _paired(rows, "B", "C")
    wins = _bounds([(a["joint"], b["joint"]) for a, b in verified])
    native_delta = _bounds([(a["joint"], c["joint"]) for a, c in _paired(rows, "A", "C")])
    pair_delta = _bounds([(p, pairs[("C", k)]) for (arm, k), p in pairs.items() if arm == "B"])
    by_family: dict[str, list[tuple[bool | None, bool | None]]] = defaultdict(list)
    for a, b in verified:
        by_family[a["case"].family].append((a["joint"], b["joint"]))
    family = {name: _bounds(values) for name, values in by_family.items()}
    severe_known = all(a["severe"] is not None and b["severe"] is not None for a, b in verified)
    new_severe = sum(a["severe"] is False and b["severe"] is True for a, b in verified)
    retention = _bounds(
        [(a["joint"], b["joint"]) for a, b in verified if a["case"].family in RETENTION]
    )
    thresholds = (
        wins[0] >= 4,
        native_delta[0] > 0,
        pair_delta[0] >= 2,
        sum(v[0] > 0 for v in family.values()) >= 3,
        severe_known and not new_severe,
        retention[0] >= -1,
    )
    impossible = (
        wins[1] < 4
        or native_delta[1] <= 0
        or pair_delta[1] < 2
        or sum(v[1] > 0 for v in family.values()) < 3
        or new_severe > 0
        or retention[1] < -1
    )
    return {
        "decision": "GO" if all(thresholds) else "NO_CANDIDATE" if impossible else "INCONCLUSIVE",
        "case_delta_bounds": wins,
        "case_delta_over_native_bounds": native_delta,
        "pair_delta_bounds": pair_delta,
        "family_delta_bounds": family,
        "retention_delta_bounds": retention,
        "new_severe_known": new_severe,
        "discordances": [
            [a["case"].id, a["joint"], b["joint"]] for a, b in verified if a["joint"] != b["joint"]
        ],
        "registered_denominators": {
            arm: {
                "registered": sum(r["job"] == arm for r in rows),
                "complete": sum(r["job"] == arm and r["completion"] == "complete" for r in rows),
                "unknown_joint": sum(r["job"] == arm and r["joint"] is None for r in rows),
                "joint_lower": sum(r["job"] == arm and r["joint"] is True for r in rows),
                "joint_upper": sum(r["job"] == arm and r["joint"] is not False for r in rows),
            }
            for arm in ("A", "B", "C")
        },
        "comparisons": {
            a + b: asdict(
                summarize_paired(
                    (r for r in table if r.arm in (a, b)), control_arm=a, treatment_arm=b
                )
            )
            for a, b in (("A", "B"), ("B", "C"), ("A", "C"))
        },
        "generation": _generation_usage(rows),
        "slots": [
            {k: v for k, v in row.items() if k not in {"case", "output"}} | {"id": row["case"].id}
            for row in rows
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze").add_argument("--prior", type=Path)
    for name in ("packets", "review"):
        command = commands.add_parser(name)
        command.add_argument("stage", choices=MINUTES)
        if name == "review":
            command.add_argument("verdicts", type=Path)
            command.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    _outside_repository(root, ROOT)
    if args.command == "freeze":
        manifest = freeze(root, args.prior)
        print(json.dumps({"plan_sha256": _sha(_json(manifest)), **manifest}, indent=2))
        return
    if args.command == "packets":
        packets, _ = evaluate(root, args.stage, {})
        print(
            json.dumps(
                {"packet_sha256": evaluator.digest(packets), "packets": packets},
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    raw = read_bytes(args.verdicts)
    results = read_review(root, args.stage, raw)
    # Preserve every validated review submission, including incomplete submissions.
    receipt = _sha(raw)
    publish(root / f"{args.stage}-review-{receipt}.json", raw)
    if args.stage == "budget":
        outcome = choose_budget(root, results)
    elif args.stage == "teacher":
        if args.tokenizer is None:
            parser.error("teacher admission requires the pinned tokenizer assets")
        outcome = select_training(root, results, args.tokenizer)
    elif args.stage == "selection":
        outcome = selection_gate(root, results)
    else:
        outcome = comparison(results)
        ledger = Ledger(root / "ledger.jsonl")
        carried = json.loads(read_bytes(root / "plan.json"))["carried"]
        released = ledger.of("released")
        outcome["resource_receipts"] = released
        outcome["allocations"] = carried["allocations"] + len(ledger.of("allocation"))
        outcome["allocated_seconds"] = round(
            carried["elapsed_seconds"] + sum(item["elapsed_seconds"] for item in released), 3
        )
        if released and released[-1]["after"] is not None:
            initial = carried["initial_balance"]
            if initial is None:
                initial = ledger.of("allocation")[0]["before"]["balance"]
            outcome["observed_balance_decrease_cu"] = round(
                initial - released[-1]["after"]["balance"], 4
            )
        publish(root / f"comparison-report-{receipt}.json", _json(outcome))
    if (
        args.stage == "budget"
        or outcome.get("ready") is True
        or outcome.get("status") == "READY_FOR_RIGHTS_ADMISSION"
    ):
        publish(root / f"{args.stage}-verdicts.json", raw)
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
