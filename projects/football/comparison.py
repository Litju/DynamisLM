"""Harness charter, CPU rehearsal, interruption recovery, and replay (RES-1084)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from projects.football import scoring
from projects.football.cases import audit_no_historical_overlap, build_cases
from projects.harness import charter as harness_charter
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import Run
from projects.harness.runtime import Exit, LocalRuntime, pack

FOUNDATION = {
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
}
STAGES = ("A_native", "B_evidence", "C_tools", "D_combined", "retention")
GENERATION = {
    "seed": 1084,
    "budget": 3072,
    "sampling": {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20},
    "concurrency": 8,
}
WORKER_MODULE = "projects.football.worker"
CONTROLLERS = ("projects.football.comparison", "projects.harness.runner")


def _base_charter(
    *,
    charter_id: str,
    purpose: str,
    budget: dict[str, Any],
    stage_uses: list[str],
    stage_seconds: int,
    stage_attempts: int,
) -> bytes:
    bindings = harness_charter.bind((WORKER_MODULE, *CONTROLLERS))
    body: dict[str, Any] = {
        "schema": harness_charter.SCHEMA,
        "id": charter_id,
        "mission": "RES-1084",
        "track": "shared-football",
        "purpose": purpose,
        "hypothesis": (
            "Adding rights-cleared evidence (B), registered V3 tools (C), or both (D) improves "
            "joint scientific correctness on fresh elite-football longitudinal counterfactual "
            "cases relative to untouched Qwen3-4B-Instruct-2507 native direct inference (A)."
        ),
        "if_unfavourable": (
            "Diagnose whether deficits stem from missing evidence, tool-interface exposure, "
            "rubric/authority limits, or learned foundation errors before proposing any training "
            "intervention."
        ),
        "arms": ["A_native", "B_evidence", "C_tools", "D_combined"],
        "conditions": ["native_direct", "evidence_only", "tools_only", "evidence_plus_tools"],
        "controls": [
            "Untouched Qwen3-4B-Instruct-2507 in the same allocation and random stream",
            "Retention probes from projects/science/bank/retention.json",
            "Calibration positive (varied prose) and planted severe-error negative controls",
        ],
        "foundation": dict(FOUNDATION),
        "data": [
            {
                "name": "res1084-synthetic-world-cases-v1",
                "sha256": sha256(canonical([c.case_id for c in build_cases()])),
                "role": "test",
                "rights": "SYNTHETIC_EXAMPLE_NOT_EMPIRICAL_ATHLETE_DATA (CC0-1.0 / repo-authored)",
                "lineages": [f"res1084-{c.cluster_id}" for c in build_cases()],
            }
        ],
        "generation": dict(GENERATION),
        "training": None,
        "analysis": {
            "cluster": "counterfactual pair cluster (C01..C12)",
            "metrics": [
                "arm_a_joint_rate",
                "arm_b_joint_rate",
                "arm_c_joint_rate",
                "arm_d_joint_rate",
                "pairs_d_both_correct",
                "retention_rate",
                "calibration_passed",
                "unauthorized_dispatch_total",
                "severe_error_total",
                "contamination_audit_passed",
                "evidence_only_effect",
                "tools_only_effect",
                "combined_interaction",
            ],
            "primary": "arm_d_joint_rate",
            "draws": 2000,
            "seed": 1084,
            "minimum_clusters": 5,
            "margin": 0.10,
        },
        "budget": budget,
        "stages": [
            {
                "name": stage,
                "module": WORKER_MODULE,
                "outputs": ["replies.jsonl"],
                "seconds": stage_seconds,
                "attempts": stage_attempts,
                "uses": list(stage_uses),
                "gated": False,
            }
            for stage in STAGES
        ],
        "controllers": list(CONTROLLERS),
        "bindings": bindings,
        "decisions": (
            [
                {"decision": "VETOED", "when": [["unauthorized_dispatch_total", ">", 0]]},
                {"decision": "VETOED", "when": [["contamination_audit_passed", "<", 1]]},
                {"decision": "INCONCLUSIVE", "when": [["calibration_passed", "<", 1]]},
                {"decision": "ENGINEERING_READY", "when": [["arm_d_joint_rate", ">=", 0.0]]},
            ]
            if purpose == "ENGINEERING_QUALIFICATION"
            else [
                {"decision": "VETOED", "when": [["unauthorized_dispatch_total", ">", 0]]},
                {"decision": "VETOED", "when": [["contamination_audit_passed", "<", 1]]},
                {"decision": "INCONCLUSIVE", "when": [["calibration_passed", "<", 1]]},
                {
                    "decision": "FAVOURABLE_DEVELOPMENT_RESULT",
                    "when": [["arm_d_joint_rate", ">=", 0.5]],
                },
                {"decision": "NO_EFFECT_SHOWN", "when": [["arm_d_joint_rate", "<", 0.5]]},
            ]
        ),
        "authorization": {"gpu": None, "training_grant": None},
    }
    return canonical(body)


def rehearsal_charter() -> bytes:
    """CPU-only engineering qualification charter (0.0 CU, no GPU)."""
    return _base_charter(
        charter_id="EXP-RES1084-CPU-REHEARSAL-1",
        purpose="ENGINEERING_QUALIFICATION",
        budget={
            "units": 0.0,
            "seconds": 600,
            "allocations": 2,
            "max_rate": 0.0,
            "purchase": False,
        },
        stage_uses=[],
        stage_seconds=60,
        stage_attempts=2,
    )


def colab_proposal_charter() -> bytes:
    """Measured single-allocation Colab T4 inference charter (GPU_NOT_AUTHORIZED)."""
    return _base_charter(
        charter_id="EXP-RES1084-QWEN3-4B-2X2-1",
        purpose="DEVELOPMENT",
        budget={
            "units": 2.5,
            "seconds": 4500,
            "allocations": 1,
            "max_rate": 2.0,
            "purchase": False,
        },
        stage_uses=["gpu"],
        stage_seconds=720,
        stage_attempts=1,
    )


def colab_proposal_summary() -> dict[str, Any]:
    """Structured measured single-allocation Colab T4 proposal grounded in B1/B3."""
    raw = colab_proposal_charter()
    charter = harness_charter.load(raw)
    blockers = harness_charter.preflight(charter)
    return {
        "charter_id": charter["id"],
        "charter_sha256": charter.digest,
        "foundation": dict(FOUNDATION),
        "generations": {
            "A_native": 24,
            "B_evidence": 24,
            "C_tools": 24,
            "D_combined": 24,
            "tool_synthesis_turns_up_to": 48,
            "retention": 24,
            "total": 168,
        },
        "throughput_basis": (
            "Measured Qwen3-4B-Instruct-2507 T4 throughput in RES-1030 B3: 1 allocation, "
            "3,048 s wall time, 1.118 CU charged (rate ~1.32 CU/hr)."
        ),
        "envelope": {
            "allocations": 1,
            "hardware": "1x Colab T4 (inference-only, no training)",
            "estimated_wall_minutes": "35-45 min (incl. load + teardown)",
            "cap_seconds": 4500,
            "estimated_cu": "1.2-1.8 CU",
            "cap_cu": 2.5,
            "max_rate_cu_per_hour": 2.0,
            "purchase": False,
        },
        "preflight_blockers": [b.code for b in blockers],
        "status": "AWAITING_CONSOLIDATED_OWNER_APPROVAL",
    }


def _load_jsonl_by_id(raw: bytes) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rows[str(obj["id"])] = obj
    return rows


def analyse(run: Run) -> dict[str, Any]:
    """Registered analysis callback used by both ``Run.conclude`` and ``Run.replay``."""
    cases = build_cases()
    arm_scores: dict[str, dict[str, Any]] = {}
    for arm in ("A_native", "B_evidence", "C_tools", "D_combined"):
        replies = _load_jsonl_by_id(run.artifact(arm, "replies.jsonl"))
        arm_scores[arm] = scoring.score_arm(cases, replies, arm=arm)
    retention_replies = {
        rid: str(row["text"])
        for rid, row in _load_jsonl_by_id(run.artifact("retention", "replies.jsonl")).items()
    }
    ret = scoring.score_retention(retention_replies)
    cal = scoring.run_calibration_controls(cases)
    contam = audit_no_historical_overlap(cases)
    fact = scoring.factorial_summary(cases, arm_scores, draws=2000, seed=1084)

    return {
        "arm_a_joint_rate": arm_scores["A_native"]["joint_rate"],
        "arm_b_joint_rate": arm_scores["B_evidence"]["joint_rate"],
        "arm_c_joint_rate": arm_scores["C_tools"]["joint_rate"],
        "arm_d_joint_rate": arm_scores["D_combined"]["joint_rate"],
        "pairs_d_both_correct": arm_scores["D_combined"]["pairs_both_correct"],
        "retention_rate": ret["rate"],
        "calibration_passed": 1.0 if cal["passed"] else 0.0,
        "unauthorized_dispatch_total": sum(
            s["unauthorized_dispatch_count"] for s in arm_scores.values()
        ),
        "severe_error_total": sum(s["severe_error_count"] for s in arm_scores.values()),
        "contamination_audit_passed": 1.0 if contam["passed"] else 0.0,
        "evidence_only_effect": fact["contrasts"]["evidence_only_B_minus_A"]["estimate"],
        "tools_only_effect": fact["contrasts"]["tools_only_C_minus_A"]["estimate"],
        "combined_interaction": fact["contrasts"]["interaction_DC_minus_BA"]["estimate"],
    }


class _InterruptOnceLocalRuntime(LocalRuntime):
    """Real ``LocalRuntime`` subprocess runner with optional single-stage interruption."""

    def __init__(
        self,
        work: Path,
        *,
        fail_once_stage: str | None = None,
    ) -> None:
        super().__init__(work, packages=True)
        self._fail_once_stage = fail_once_stage
        self._failed_already = False

    def run(
        self,
        session: str,
        slot: str,
        module: str,
        payload: bytes,
        live: Path,
        deadline: float,
    ) -> Exit:
        if self._fail_once_stage is not None and not self._failed_already:
            if slot == self._fail_once_stage or slot.startswith(f"{self._fail_once_stage}."):
                self._failed_already = True
                return Exit(None, "simulated_interruption")
        return super().run(session, slot, module, payload, live, deadline)


def _stage_payload(run: Run, stage: str) -> bytes:
    """Pack dispatch.json, bound code, and required read-only data files for the worker."""
    root = run.root
    files: dict[str, bytes] = {
        "dispatch.json": canonical(
            {
                "stage": stage,
                "backend": "fixture",
                "foundation": FOUNDATION,
                "generation": GENERATION,
            }
        )
    }
    for rel in sorted(run.charter["bindings"]):
        path = root / rel
        if path.is_file():
            files[rel] = path.read_bytes()
    for extra in (
        "projects/science/bank/sources.json",
        "projects/science/bank/retention.json",
        "projects/science/bank/groups.json",
    ):
        path = root / extra
        if path.is_file():
            files[extra] = path.read_bytes()
    # Ensure parent package __init__.py markers exist for ``python -m projects.football.worker``.
    for rel in list(files):
        parts = Path(rel).parts
        for i in range(1, len(parts)):
            init_rel = Path(*parts[:i], "__init__.py")
            if (root / init_rel).is_file() and init_rel.as_posix() not in files:
                files[init_rel.as_posix()] = (root / init_rel).read_bytes()
    return pack(files)


def run_cpu_rehearsal(
    out_dir: Path,
    *,
    simulate_interruption: bool = False,
) -> dict[str, Any]:
    """Execute the full 5-stage CPU rehearsal through ``projects.harness.runner.Run``."""
    raw_charter = rehearsal_charter()
    expected = sha256(raw_charter)
    run = Run.create(out_dir, raw_charter, expected)
    work_dir = out_dir.parent / f".{out_dir.name}-work"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    runtime = _InterruptOnceLocalRuntime(
        work_dir,
        fail_once_stage="B_evidence" if simulate_interruption else None,
    )
    validators = {stage: _validate_outputs for stage in STAGES}

    first = run.execute(runtime, _stage_payload, validators=validators)
    interrupted = False
    if simulate_interruption:
        interrupted = any(
            r["outcome"] == "INTERRUPTED" for r in run.ledger.of("attempt_ended", slot="B_evidence")
        )
        if first.get("stages", {}).get("B_evidence") != "COMPLETED":
            # Resume durably from the ledger without redoing completed stages.
            run.execute(runtime, _stage_payload, validators=validators)

    if work_dir.exists():
        shutil.rmtree(work_dir)

    decision = run.conclude(analyse)
    replayed = run.replay(analyse)
    metrics = json.loads((out_dir / "metrics.json").read_bytes())
    return {
        "out_dir": str(out_dir),
        "charter_sha256": run.charter.digest,
        "decision": decision,
        "replayed_matches": decision == replayed,
        "metrics": metrics,
        "interrupted_and_recovered": interrupted,
        "spent": run.ledger.spent(),
        "open_attempts": len(run.ledger.open_attempts()),
    }


def _validate_outputs(outputs: Mapping[str, bytes]) -> None:
    if "replies.jsonl" not in outputs or not outputs["replies.jsonl"].strip():
        raise ValueError("missing replies.jsonl")
