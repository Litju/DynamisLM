"""Immutable public Reason experiment plans."""

from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

from dynamislm.serialization import canonical_bytes, canonical_hash, from_canonical_json
from projects.reason.contracts import REASON_V1
from projects.reason.environments import Environment
from projects.reason.evaluation import (
    _CONTROLS,
    _RUNTIME_ARMS,
    EVALUATION_VERSION,
    EvaluationArm,
    Treatment,
    public_cases,
)
from projects.reason.experiment_fixture import fixture_request
from projects.reason.gguf_profile import (
    GGUF_REVISION,
    GGUF_SHA256,
    GGUF_SOURCE,
    LLAMA_BINARY_SHA256,
    LLAMA_REVISION,
    PRIMARY_PROFILE,
)
from projects.reason.inference import INFERENCE_VERSION, InferenceBudget
from projects.reason.inference_protocol import _strict_load
from projects.reason.inference_tools import ToolRequest
from projects.reason.sft import SFT_VERSION, SupervisionArm
from projects.reason.supervision import VERSION as CORPUS_VERSION
from projects.reason.supervision import _digest, _json
from projects.reason.supervision_structures import VERIFIER as STRUCTURAL_VERIFIER
from projects.reason.verifier import NUMERIC_POLICY_VERSION, VERIFIER

ROOT = Path(__file__).resolve().parents[2]
PLAN_VERSION = "reason-experiment/1.0.0"
SCRIPTED = "scripted-c09/1.0.0"
PINNED = "pinned-gguf"
VERSIONS = (
    PLAN_VERSION,
    REASON_V1,
    CORPUS_VERSION,
    INFERENCE_VERSION,
    SFT_VERSION,
    EVALUATION_VERSION,
    NUMERIC_POLICY_VERSION,
    VERIFIER.stable_id,
    STRUCTURAL_VERIFIER.stable_id,
)


@dataclass(frozen=True, slots=True)
class Entry:
    treatment: Treatment
    oracle_plans: tuple[tuple[str, str], ...] = ()

    def oracle(self, case_id: str) -> tuple[ToolRequest, ...]:
        raw = dict(self.oracle_plans).get(case_id)
        if raw is None:
            return ()
        requests = _strict_load(raw)
        if not isinstance(requests, list):
            raise ValueError("invalid stored oracle request array")
        return tuple(ToolRequest(request) for request in requests)


@dataclass(frozen=True, slots=True)
class Plan:
    source_revision: str
    source_changes: str | None
    runtime: tuple[str, ...]
    versions: tuple[str, ...]
    backend: str
    model: tuple[str, ...]
    tokenizer: str
    profile: str
    authorization: str
    inventory: tuple[tuple[str, str, str], ...]
    entries: tuple[Entry, ...]
    pairs: tuple[tuple[str, str], ...]
    max_generations: int
    max_seconds: float
    session_seconds: float

    def cases(self) -> tuple[Environment, ...]:
        visible = {case.task.id: case for case in public_cases()}
        cases = tuple(visible[case_id] for case_id, _, _ in self.inventory)
        if _inventory(cases) != self.inventory:
            raise ValueError("public case inventory has drifted")
        return cases


def _inventory(cases: tuple[Environment, ...]) -> tuple[tuple[str, str, str], ...]:
    return tuple(
        (case.task.id, case.scenario.cluster, canonical_hash(case.receipt)) for case in cases
    )


def _git(*args: str) -> bytes:
    return subprocess.check_output(("git", *args), cwd=ROOT)


def _source() -> tuple[str, str | None]:
    revision = _git("rev-parse", "HEAD").decode().strip()
    state = _git("status", "--porcelain=v1", "-z", "--untracked-files=normal")
    diff = _git(
        "diff",
        "HEAD",
        "--binary",
        "--no-ext-diff",
        "--no-textconv",
        "--",
        "projects/reason",
        "projects/action",
        "src",
        "pyproject.toml",
        "uv.lock",
    )
    extras = [
        name
        for name in _git(
            "ls-files", "--others", "--exclude-standard", "-z", "--", "projects/reason"
        ).split(b"\0")
        if name.endswith(b".py")
    ]
    untracked = tuple(
        (name.decode(), _digest((ROOT / name.decode()).read_bytes()))
        for name in extras
        if name and not (ROOT / name.decode()).is_symlink()
    )
    links = tuple(
        (name.decode(), str((ROOT / name.decode()).readlink()))
        for name in extras
        if name and (ROOT / name.decode()).is_symlink()
    )
    return revision, canonical_hash(
        (_digest(state), _digest(diff), untracked, links)
    ) if state else None


def _identity(backend: str) -> tuple[tuple[str, ...], str]:
    if backend == SCRIPTED:
        return (SCRIPTED,), "reason-scripted-byte-tokenizer/1.0.0"
    if backend == PINNED:
        return (GGUF_SOURCE, GGUF_REVISION, GGUF_SHA256, LLAMA_REVISION, LLAMA_BINARY_SHA256), (
            canonical_hash(PRIMARY_PROFILE.native.candidate)
        )
    raise ValueError("unknown Reason backend")


def _runtime() -> tuple[str, ...]:
    return (
        platform.python_implementation(),
        platform.python_version(),
        platform.system(),
        platform.machine(),
    )


def _entry(item: Any, case_ids: set[str]) -> Entry:
    if (
        not isinstance(item, dict)
        or not {"label", "arm"} <= item.keys()
        or (item.keys() - {"label", "arm", "target", "budget", "oracle"})
    ):
        raise ValueError("invalid treatment declaration")
    arm = EvaluationArm(item["arm"])
    if arm not in _CONTROLS and arm not in _RUNTIME_ARMS:
        raise ValueError("unsupported pipeline treatment")
    target = SupervisionArm(item.get("target", "answer-only" if arm in _CONTROLS else "worked"))
    if arm in _CONTROLS and (target is not SupervisionArm.ANSWER_ONLY or "budget" in item):
        raise ValueError("fixed controls take answer-only targets and no model budget")
    budget = InferenceBudget(**item.get("budget", {}))
    # Preserve the annotated wire type for exact replay.
    budget = InferenceBudget(
        budget.max_generations,
        budget.max_tool_turns,
        budget.max_context_tokens,
        budget.max_output_tokens,
        float(budget.max_seconds),
    )
    oracle = item.get("oracle", {})
    if (
        not isinstance(oracle, dict)
        or (arm is EvaluationArm.ORACLE and oracle.keys() != case_ids)
        or (arm is not EvaluationArm.ORACLE and oracle)
    ):
        raise ValueError("oracle plans must separately bind every oracle case")
    if any(not isinstance(requests, list) or not requests for requests in oracle.values()):
        raise ValueError("each oracle plan needs an explicit nonempty list")
    return Entry(
        Treatment(item["label"], arm, target, budget),
        tuple((key, _json(requests).decode()) for key, requests in sorted(oracle.items())),
    )


def _fixture() -> dict[str, Any]:
    visible = public_cases()
    cases = tuple(visible[index] for index in (0, 1, 2, 3, 4))
    return {
        "backend": SCRIPTED,
        "authorization": "public synthetic engineering fixture",
        "case_ids": [case.task.id for case in cases],
        "treatments": [
            {
                "label": "direct",
                "arm": "direct",
                "budget": {"max_generations": 1, "max_seconds": 2},
            },
            {
                "label": "autonomous",
                "arm": "autonomous",
                "budget": {"max_generations": 2, "max_seconds": 2},
            },
            {"label": "conventional", "arm": "conventional"},
            {
                "label": "oracle",
                "arm": "oracle",
                "budget": {"max_generations": 1, "max_seconds": 2},
                "oracle": {case.task.id: [fixture_request(case)] for case in cases},
            },
        ],
        "pairs": [["direct", "autonomous"], ["conventional", "direct"], ["direct", "oracle"]],
        "max_generations": 20,
        "max_seconds": 120,
        "session_seconds": 30,
    }


def prepare_plan(spec: str | None) -> Plan:
    raw = _fixture() if spec is None else _strict_load(spec)
    keys = {
        "backend",
        "authorization",
        "case_ids",
        "treatments",
        "pairs",
        "max_generations",
        "max_seconds",
        "session_seconds",
    }
    if not isinstance(raw, dict) or set(raw) != keys:
        raise ValueError("invalid experiment specification fields")
    backend = raw["backend"]
    if backend != (SCRIPTED if spec is None else PINNED):
        raise ValueError("fixture mode selects scripted inference, a spec selects pinned GGUF")
    auth = raw["authorization"]
    if not isinstance(auth, str) or not auth.strip():
        raise ValueError("an owner approval reference must be recorded")
    visible = {case.task.id: case for case in public_cases()}
    ids = raw["case_ids"]
    if not isinstance(ids, list) or not ids or not all(isinstance(key, str) for key in ids):
        raise ValueError("provide an ordered public case inventory")
    if len(set(ids)) != len(ids) or not set(ids) <= visible.keys():
        raise ValueError("case IDs must be unique and public")
    if not isinstance(raw["treatments"], list) or not isinstance(raw["pairs"], list):
        raise ValueError("provide treatment and paired-comparison arrays")
    entries = tuple(_entry(item, set(ids)) for item in raw["treatments"])
    treatments = {entry.treatment.label: entry.treatment for entry in entries}
    pairs = []
    for pair in raw["pairs"]:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(key, str) and key in treatments for key in pair)
            or pair[0] == pair[1]
        ):
            raise ValueError("each comparison must name two distinct declared treatments")
        left, right = (treatments[key] for key in pair)
        if EvaluationArm.MATCHED_RETRIEVAL in {left.arm, right.arm} and (
            {left.arm, right.arm} != {EvaluationArm.MATCHED_RETRIEVAL, EvaluationArm.DIRECT}
            or left.budget != right.budget
            or left.target != right.target
        ):
            raise ValueError("retrieval requires a matched direct budget and target")
        pairs.append((pair[0], pair[1]))
    if (
        len(treatments) != len(entries)
        or not pairs
        or len(set(pairs)) != len(pairs)
        or ({label for pair in pairs for label in pair} != treatments.keys())
    ):
        raise ValueError("all uniquely declared treatments must be covered by distinct comparisons")
    generations, seconds, session = (
        raw["max_generations"],
        raw["max_seconds"],
        raw["session_seconds"],
    )
    if (
        type(generations) is not int
        or generations < 1
        or type(seconds) not in (float, int)
        or (not isfinite(seconds) or seconds <= 0)
    ):
        raise ValueError("invalid experiment ceilings")
    if (
        type(session) not in (float, int)
        or not isfinite(session)
        or not 0 < session <= seconds
        or any(
            entry.treatment.budget.max_seconds >= session
            for entry in entries
            if entry.treatment.arm in _RUNTIME_ARMS
        )
    ):
        raise ValueError("frozen session must fit each attempt and the experiment ceiling")
    worst = len(ids) * sum(
        entry.treatment.budget.max_generations
        for entry in entries
        if entry.treatment.arm in _RUNTIME_ARMS
    )
    if not 0 < worst <= generations:
        raise ValueError("frozen model treatment caps must fit the generation ceiling")
    revision, changes = _source()
    if backend == PINNED and changes is not None:
        raise ValueError("pinned GGUF requires an exact clean source revision")
    model, tokenizer = _identity(backend)
    return Plan(
        revision,
        changes,
        _runtime(),
        VERSIONS,
        backend,
        model,
        tokenizer,
        PRIMARY_PROFILE.identity,
        auth,
        _inventory(tuple(visible[key] for key in ids)),
        entries,
        tuple(pairs),
        generations,
        float(seconds),
        float(session),
    )


def load_plan(raw: bytes, expected: str) -> Plan:
    if _digest(raw) != expected:
        raise ValueError("experiment manifest digest differs from the retained SHA-256")
    plan = from_canonical_json(raw.decode(), Plan)
    if canonical_bytes(plan) != raw:
        raise ValueError("experiment manifest is not in its exact canonical form")
    if (plan.source_revision, plan.source_changes) != _source():
        raise ValueError("experiment source revision or working tree drifted")
    if (plan.runtime, plan.versions, plan.profile, (plan.model, plan.tokenizer)) != (
        _runtime(),
        VERSIONS,
        PRIMARY_PROFILE.identity,
        _identity(plan.backend),
    ):
        raise ValueError("runtime, scoring or pinned model/tokenizer identity drifted")
    return plan
