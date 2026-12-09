"""Build paired C04 supervision and a separate private qualification reserve."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

from dynamislm.serialization import canonical_data, canonical_hash
from dynamislm.training_data.admission import (
    TRUST_PATH,
    Code,
    Purpose,
    Request,
    Source,
    SourceClass,
    admit_sources,
)
from projects.reason.contracts import Finding, Quantity, ReasonTask, WorkedSolution
from projects.reason.environments import Environment
from projects.reason.supervision_structures import (
    development_cases,
    qualification_cases,
    training_cases,
    verify_case,
)

VERSION = "reason-c04-corpus/1.0.0"
TOKENIZER_REVISION = "a07cc9a04f16550a088caea529712d1d335b0ac1"
TOKENIZER_HASH = "7b6a500b662a34eb3f0374db856ba4ad7de4c81040571d78dc0d357238930005"
TOKENIZER_VERSION = "0.21.1"
type Split = Literal["train", "development", "qualification"]
type Record = dict[str, Any]


@dataclass(frozen=True)
class Partition:
    split: Split
    cases: tuple[Environment, ...]


def _json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def _digest(data: bytes) -> str:
    return "sha256:" + sha256(data).hexdigest()


def _prompt(task: ReasonTask) -> Record:
    # Case IDs encode counterfactuals. Only scientific givens are solver-visible.
    assumptions = {item.id: item.statement for item in task.assumptions}
    method = assumptions.get("method", "")
    if method.startswith("Baseline uses take-off velocity;"):
        assumptions["method"] = (
            "Baseline uses take-off velocity. Follow-up uses flight time. Posture and "
            "cross-estimator bridge evidence are unavailable."
        )
    elif method.startswith("Both estimates use the same supported-system"):
        assumptions["method"] = (
            "Both estimates are for the same athlete under the same supported-system "
            "take-off velocity protocol and method."
        )
    return {
        "question": task.question,
        "inputs": canonical_data(task.inputs),
        "endpoints": task.endpoint_ids,
        "claims": canonical_data(task.claims),
        "assumptions": assumptions,
        "evidence": {item.id: canonical_data(item.source.reference) for item in task.evidence},
    }


def _targets(solution: WorkedSolution) -> tuple[Record, Record]:
    steps = {step.id: step for step in solution.steps}
    claims = []
    for claim in solution.claims:
        refusal = claim.refusal
        claims.append(
            {
                "id": claim.id,
                "level": claim.supported_level,
                "statement": claim.statement,
                "refusal": None
                if refusal is None
                else {
                    "status": refusal.status,
                    "class": refusal.refusal_class,
                    "reasons": refusal.reason_codes,
                    "missing": refusal.missing_information,
                    "safe": refusal.what_can_still_be_safely_described,
                },
            }
        )
    answer = {
        "endpoints": {
            binding.id: canonical_data(steps[binding.step_id].result)
            for binding in solution.endpoints
        },
        "claims": claims,
    }
    worked = {
        "answer": answer,
        "steps": canonical_data(solution.steps),
        "endpoint_bindings": {binding.id: binding.step_id for binding in solution.endpoints},
        "claim_bindings": {claim.id: claim.support_ids for claim in solution.claims},
    }
    return answer, worked


def _shape(solution: WorkedSolution) -> str:
    by_id = {step.id: step for step in solution.steps}

    # This is a derivation-shape count. Numeric values and arbitrary step names are excluded.
    def visit(step_id: str) -> tuple[object, ...]:
        step = by_id[step_id]
        bindings = {key: position for position, key in enumerate(step.dependencies)}

        def normalize(value: Any) -> Any:
            if isinstance(value, str):
                return ("prior", bindings[value]) if value in bindings else value
            if isinstance(value, list):
                return [normalize(item) for item in value]
            if isinstance(value, dict):
                return {key: normalize(item) for key, item in value.items()}
            return value

        return (
            step.kind.value,
            type(step.result).__name__,
            normalize(canonical_data(step.expression)),
            normalize(canonical_data(step.result))
            if type(step.result).__name__ == "Relation"
            else None,
            tuple(visit(parent) for parent in step.dependencies),
        )

    return canonical_hash(
        tuple(
            (endpoint.id, visit(endpoint.step_id))
            for endpoint in sorted(solution.endpoints, key=lambda item: item.id)
        )
    )


def _difficulty(solution: WorkedSolution, receipt_order: tuple[str, ...]) -> tuple[int, str]:
    by_id = {step.id: step for step in solution.steps}
    depths: dict[str, int] = {}
    for key in receipt_order:
        depths[key] = 1 + max((depths[parent] for parent in by_id[key].dependencies), default=0)
    depth = max(depths.values(), default=0)
    if depth >= 3 or len(solution.claims) >= 3:
        return depth, "deep"
    if (
        depth >= 2
        or solution.claims
        or any(isinstance(step.result, Finding) for step in solution.steps)
    ):
        return depth, "composed"
    return depth, "direct"


def _template(question: str) -> str:
    return re.sub(r"[-+]?\d+(?:\.\d+)?", "#", " ".join(question.casefold().split()))


def audit_isolation(partitions: Iterable[Partition]) -> None:
    owner: dict[tuple[str, str], Split] = {}
    visible: set[str] = set()
    givens: set[str] = set()
    ids: set[str] = set()
    for partition in partitions:
        for case in partition.cases:
            scenario = case.scenario
            prompt = _prompt(case.task)
            prompt_hash = _digest(_json(prompt))
            problem_hash = _digest(
                _json({key: value for key, value in prompt.items() if key != "question"})
            )
            if prompt_hash in visible or problem_hash in givens or case.task.id in ids:
                raise ValueError("duplicate visible problem or case identity")
            visible.add(prompt_hash)
            givens.add(problem_hash)
            ids.add(case.task.id)
            # Clusters are the declared original source/template lineages, including
            # paraphrases and counterfactual descendants. Papers are authority citations.
            for kind, key in (
                ("family", scenario.family),
                ("structure", scenario.archetype),
                ("source cluster", scenario.cluster),
                ("template", _template(case.task.question)),
            ):
                previous = owner.setdefault((kind, key), partition.split)
                if previous != partition.split:
                    raise ValueError(f"{kind} overlap between {previous} and {partition.split}")


def _audit_shortcuts(cases: tuple[Environment, ...]) -> Record:
    by_question: dict[str, set[str]] = defaultdict(set)
    by_numeric: dict[bytes, set[str]] = defaultdict(set)
    for case in cases:
        answer, _ = _targets(case.worked_solutions[0])
        outcome = _digest(_json(answer))
        numbers = tuple(
            (item.id, item.value.unit.identifier.stable_id, item.value.magnitude)
            for item in case.task.inputs
            if isinstance(item.value, Quantity)
        )
        by_question[case.task.question].add(outcome)
        by_numeric[_json(numbers)].add(outcome)
    question_conflicts = sum(len(group) > 1 for group in by_question.values())
    numeric_conflicts = sum(len(group) > 1 for group in by_numeric.values())
    if not question_conflicts or not numeric_conflicts:
        raise ValueError("restricted-input audit lacks label-disagreeing pairs")
    return {
        "question_only_conflicting_groups": question_conflicts,
        "numeric_only_conflicting_groups": numeric_conflicts,
        "scope": "deterministic collision audit, not shortcut absence or model performance",
    }


def _rights(content: bytes, split: Split, name: str, repository: Path) -> Record:
    purpose = Purpose.SFT
    source = Source(
        f"reason-c04-original-synthetic-{split}-{name.removesuffix('.jsonl')}",
        VERSION,
        _digest(content),
        SourceClass.INSTRUCTION,
    )
    # No applicant-issued grant. RES-416 remains the release gate for any future training.
    diagnostic = admit_sources(
        (
            (
                Request(
                    source,
                    purpose,
                    ("serialize original authored synthetic work",),
                    partition=split.upper(),
                ),
                content,
                b"{}",
            ),
        ),
        repository_root=repository,
        evaluated_at=datetime(2026, 12, 9, tzinfo=UTC),
    )
    row = diagnostic["sources"][0]
    if row["code"] != Code.EVIDENCE_REQUIRED:
        raise ValueError("unexpected training admission disposition")
    return {
        "source_id": source.source_id,
        "partition_role": split,
        "content_sha256": source.content_sha256,
        "origin": "original synthetic repository authorship",
        "third_party_content": "method citations and pinned tokenizer for counting only",
        "production_training": str(row["code"]),
        "partition_training_eligible": split == "train",
        "authorized_use": "internal corpus engineering and review",
        "independent_rights_clearance": False,
        "trust_sha256": diagnostic["trust_sha256"],
    }


def _partition_files(
    partition: Partition,
    count: Callable[[str], int],
    profile: Record,
    repository: Path,
) -> tuple[dict[str, bytes], Record, frozenset[str]]:
    model_rows: dict[str, list[bytes]] = {"answer-only": [], "worked": []}
    reserve_tasks: list[bytes] = []
    index: list[Record] = []
    references: list[bytes] = []
    levels: Counter[str] = Counter()
    difficulty: Counter[str] = Counter()
    length: dict[str, list[int]] = defaultdict(list)
    shape_by_case: list[int] = []
    distinct_shapes: set[str] = set()
    no_claim = 0
    verified = 0
    for case in partition.cases:
        receipts = tuple(verify_case(case, solution) for solution in case.worked_solutions)
        if not receipts:
            raise ValueError("case has no independently verified target")
        verified += len(receipts)
        primary = case.worked_solutions[0]
        answer, worked = _targets(primary)
        shapes = {_shape(solution) for solution in case.worked_solutions}
        distinct_shapes.update(shapes)
        shape_by_case.append(len(shapes))
        no_claim += not primary.claims
        if any(_targets(solution)[0] != answer for solution in case.worked_solutions):
            raise ValueError("alternative derivations must retain a matched final target")
        depth, grade = _difficulty(primary, receipts[0].verified_steps)
        difficulty[grade] += 1
        for claim in primary.claims:
            outcome = claim.refusal.status.value if claim.refusal else "SUPPORTED"
            levels[outcome] += 1
        prompt = _prompt(case.task)
        prompt_bytes = _json(prompt)
        final_text = [
            step.result.statement
            for step in primary.steps
            if isinstance(step.result, Finding)
            and any(answer.step_id == step.id for answer in primary.endpoints)
        ] + [claim.statement for claim in primary.claims if claim.statement is not None]
        if any(_json(statement)[1:-1] in prompt_bytes for statement in final_text):
            raise ValueError("solver-visible fields contain an authored conclusion")
        prompt_hash = _digest(prompt_bytes)
        if partition.split == "qualification":
            reserve_tasks.append(_json({"key": prompt_hash, "prompt": prompt}))
        for arm, target in (("answer-only", answer), ("worked", worked)):
            # The reserve has tasks and a sealed reference sidecar, never training rows.
            if partition.split != "qualification":
                model_rows[arm].append(
                    _json({"key": prompt_hash, "prompt": prompt, "target": target})
                )
            length[arm].append(count(_json(target).decode()))
        length["prompt"].append(count(prompt_bytes.decode()))
        references.append(
            _json(
                {
                    "key": prompt_hash,
                    "references": canonical_data(case.reference),
                    "solutions": canonical_data(case.worked_solutions),
                    "verification": canonical_data(receipts),
                }
            )
        )
        index.append(
            {
                "key": prompt_hash,
                "scenario": canonical_data(case.scenario),
                "task_hash": canonical_hash(case.task),
                "depth": depth,
                "difficulty": grade,
                "derivation_shapes": len(shapes),
                "generation_receipt": canonical_hash(case.receipt),
                "provenance": canonical_data(case.provenance),
            }
        )

    files = (
        {"tasks.jsonl": b"\n".join(reserve_tasks) + b"\n"}
        if partition.split == "qualification"
        else {f"{arm}.jsonl": b"\n".join(rows) + b"\n" for arm, rows in model_rows.items()}
    )
    files["references.jsonl"] = b"\n".join(references) + b"\n"
    for name, data in files.items():
        if not data or any(not row for row in data.splitlines()):
            raise ValueError(f"empty or malformed output: {name}")
    rights = {
        name: _rights(data, partition.split, name, repository) for name, data in files.items()
    }
    stats: Record = {
        "problems": len(index),
        "unique_structures": len({c.scenario.archetype for c in partition.cases}),
        "clusters": len({c.scenario.cluster for c in partition.cases}),
        "families": len({c.scenario.family for c in partition.cases}),
        "verified_derivations": verified,
        "derivation_shapes_per_problem": shape_by_case,
        "distinct_derivation_shapes": len(distinct_shapes),
        "no_claim_problems": no_claim,
        "difficulty": dict(difficulty),
        "claim_outcomes": dict(levels),
        "token_counts_sorted": {key: sorted(values) for key, values in length.items()},
        "verified_problems": len(index),
    }
    manifest = {
        "version": VERSION,
        "split": partition.split,
        "tokenizer": profile,
        "rights": rights,
        "files": {name: _digest(data) for name, data in files.items()},
        "case_index": index,
        "stats": stats,
        "exposure": (
            {
                "construction": "generator and verifier reviewed in Git",
                "instances": "private generated reserve; deterministic verification only",
                "independent_custody": False,
                "human_review": False,
                "model_or_candidate_consumption": "none during construction",
            }
            if partition.split == "qualification"
            else {
                "instances": "reviewed synthetic construction and deterministic replay",
                "previous_exposure": "C02 anchors were already in Git; C04 source is reviewable",
                "independent_custody": False,
                "human_review": False,
                "model_or_candidate_consumption": "none during construction",
            }
        ),
    }
    files["manifest.json"] = _json(manifest) + b"\n"
    return files, stats, frozenset(distinct_shapes)


def build(
    seed: int | None,
    count: Callable[[str], int],
    profile: Record,
    repository: Path,
) -> tuple[dict[str, bytes], Record]:
    train = Partition("train", training_cases())
    dev = Partition("development", development_cases())
    partitions: tuple[Partition, ...] = (train, dev)
    if seed is not None:
        partitions = (*partitions, Partition("qualification", qualification_cases(seed)))
    audit_isolation(partitions)
    audit = _audit_shortcuts((*train.cases, *dev.cases))
    files: dict[str, bytes] = {}
    report: Record = {"version": VERSION, "shortcut_audit": audit, "tokenizer": profile}
    prior_shapes: set[str] = set()
    for partition in partitions:
        bundle, stats, shapes = _partition_files(partition, count, profile, repository)
        if prior_shapes & shapes:
            raise ValueError("verified derivation shape overlaps across partitions")
        prior_shapes.update(shapes)
        files.update((f"{partition.split}/{key}", value) for key, value in bundle.items())
        if partition.split == "qualification":
            # Raw reserve rows, private seed and per-instance statistics stay below its own dir.
            report["qualification"] = {
                "problems": len(partition.cases),
                "structure_families": len({case.scenario.family for case in partition.cases}),
                "clusters": len({case.scenario.cluster for case in partition.cases}),
                "manifest_sha256": _digest(bundle["manifest.json"]),
                "independent_custody": False,
                "human_review": False,
            }
        else:
            report[partition.split] = {
                **stats,
                "manifest_sha256": _digest(bundle["manifest.json"]),
            }
    pins = json.loads(
        subprocess.run(
            ["git", "show", f"HEAD:{TRUST_PATH}"],
            cwd=repository,
            check=True,
            capture_output=True,
        ).stdout
    )["protected_digests"]
    _reject_protected(files, pins)
    return files, report


def _reject_protected(files: dict[str, bytes], pins: list[str]) -> None:
    if not isinstance(pins, list) or any(
        not isinstance(pin, str) or re.fullmatch("sha256:[0-9a-f]{64}", pin) is None for pin in pins
    ):
        raise ValueError("invalid committed protected digest list")
    seen = {_digest(data) for data in files.values()}
    if set(pins) & seen:
        raise ValueError("corpus artifact overlaps a committed protected digest")


def _outside_repository(path: Path, repository: Path) -> None:
    roots = subprocess.run(
        ["git", "worktree", "list", "--porcelain"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    resolved = path.resolve()
    if any(
        resolved.is_relative_to(Path(line[9:]).resolve())
        for line in roots
        if line.startswith("worktree ")
    ) or any((parent / ".git").exists() for parent in (resolved, *resolved.parents)):
        raise ValueError("corpus and qualification files must remain outside Git")


def write_bundle(output: Path, files: dict[str, bytes], report: Record, repository: Path) -> None:
    _outside_repository(output, repository)
    expected = {
        f"{split}/{name}"
        for split in ("train", "development")
        for name in ("answer-only.jsonl", "worked.jsonl", "references.jsonl", "manifest.json")
    }
    if "qualification" in report:
        expected.update(
            f"qualification/{name}" for name in ("tasks.jsonl", "references.jsonl", "manifest.json")
        )
    if set(files) != expected:
        raise ValueError("corpus file inventory differs from the fixed private layout")
    # A fresh private directory is the publication boundary. Completion requires report.json.
    output.mkdir(mode=0o700)
    for relative, data in (*files.items(), ("report.json", _json(report) + b"\n")):
        path = output / relative
        path.parent.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)


def _tokenizer(path: Path) -> tuple[Callable[[str], int], Record]:
    if _digest(path.read_bytes()) != "sha256:" + TOKENIZER_HASH:
        raise ValueError("tokenizer snapshot hash mismatch")
    tokenizers = import_module("tokenizers")
    if tokenizers.__version__ != TOKENIZER_VERSION:
        raise ValueError("tokenizers version differs from pinned QA group")
    tokenizer = tokenizers.Tokenizer.from_file(str(path))

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count, {
        "model": "HuggingFaceTB/SmolLM3-3B",
        "revision": TOKENIZER_REVISION,
        "tokenizer_sha256": TOKENIZER_HASH,
        "tokenizers_version": TOKENIZER_VERSION,
        "counting": "separate canonical UTF-8 JSON prompt/target segments, no special tokens",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification-seed-file", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[2]
    _outside_repository(args.output, repository)
    seed = None
    if args.qualification_seed_file is not None:
        _outside_repository(args.qualification_seed_file, repository)
        if args.qualification_seed_file.stat().st_mode & 0o077:
            raise ValueError("qualification seed file must be private")
        seed = int(args.qualification_seed_file.read_text().strip())
    count, profile = _tokenizer(args.tokenizer)
    files, report = build(seed, count, profile, repository)
    write_bundle(args.output, files, report, repository)


if __name__ == "__main__":
    main()
