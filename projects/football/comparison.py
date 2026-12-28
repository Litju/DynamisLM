"""Harness charter, CPU rehearsal, real Colab dispatch, diagnostics and replay (RES-1084).

Single-stage design: one ``inference`` stage loads ``Qwen/Qwen3-4B-Instruct-2507`` once,
produces all 5 JSONL outputs (``A_native.jsonl``, ``B_evidence.jsonl``, ``C_tools.jsonl``,
``D_combined.jsonl``, ``retention.jsonl``), and validates every file strictly before concluding.

Measured workload (single-load batched T4, ``batch_size = 8``):
- ``A_native``: 24 prompts -> 3 batches
- ``B_evidence``: 24 prompts -> 3 batches
- ``C_tools``: 24 Turn-1 + 12 tool-eligible Turn-2 = 36 prompts -> 5 batches
- ``D_combined``: 24 Turn-1 + 12 tool-eligible Turn-2 = 36 prompts -> 5 batches
- ``retention``: 24 prompts -> 3 batches
- Total: **144 generations** across **19 batches**, **1 model load**.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from projects.football import review, scoring
from projects.football.cases import audit_no_historical_overlap, build_cases
from projects.football.evidence import build_evidence_store, retrieve
from projects.football.worker import ARMS, OUTPUT_FILES, TURN_FILES, _execute_tool
from projects.football.world import build_world
from projects.harness import charter as harness_charter
from projects.harness import payload as harness_payload
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import Run
from projects.harness.runtime import Exit, LocalRuntime

ROOT = Path(__file__).resolve().parents[2]
FOUNDATION = {
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
}
STAGE = "inference"
STAGES = (STAGE,)
GENERATION: dict[str, Any] = {
    "seed": 1084,
    "budget": 3072,
    "sampling": {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20},
    "concurrency": 8,
}
WORKER_MODULE = "projects.football.worker"
CONTROLLERS = (
    "projects.football.comparison",
    "projects.harness.runner",
    "projects.harness.colab",
)
# Modules dynamically imported by worker/launch/native inference (bound explicitly).
DYNAMIC_MODULES = (
    "projects.reason.conversation.worker",
    "projects.reason.conversation.recovery_remote",
)
DATA_FILES = (
    "projects/science/bank/sources.json",
    "projects/science/bank/retention.json",
    "projects/science/bank/groups.json",
    "projects/action/experiments/a0/a02/historical-cases-v1.json",
    "projects/action/experiments/a0/a02/cases-v1.json",
    "projects/action/experiments/a1/cases-v1.json",
)


def _complete_case_digest() -> str:
    """Hash every authoritative field of all 24 cases (not IDs alone)."""
    cases = build_cases()
    snapshot = [
        {
            "case_id": c.case_id,
            "pair_id": c.pair_id,
            "cluster_id": c.cluster_id,
            "family": c.family,
            "polarity": c.polarity,
            "question": c.question,
            "intent_kind": c.intent_kind,
            "expected_refusal_class": c.expected_refusal_class,
            "expected_value": c.expected_value,
            "expected_unit": c.expected_unit,
            "expected_magnitude_only": c.expected_magnitude_only,
            "required_evidence_ids": list(c.required_evidence_ids),
            "expected_observation_ids": list(c.expected_observation_ids),
            "expected_dates": list(c.expected_dates),
            "gold_v3_action": c.gold_v3_action,
            "expected_admission_outcome": c.expected_admission_outcome,
            "forbidden_severe_errors": list(c.forbidden_severe_errors),
            "key_concepts": list(c.key_concepts),
        }
        for c in cases
    ]
    return sha256(canonical(snapshot))


def _data_entries() -> list[dict[str, Any]]:
    cases = build_cases()
    world = build_world()
    store = build_evidence_store()
    contam_bytes = b"".join(
        (ROOT / rel).read_bytes() for rel in DATA_FILES if (ROOT / rel).is_file()
    )
    return [
        {
            "name": "res1084-world-fc-valen-v1",
            "sha256": world.digest.removeprefix("sha256:"),
            "role": "test",
            "rights": "SYNTHETIC_EXAMPLE_NOT_EMPIRICAL_ATHLETE_DATA (CC0-1.0 / repo-authored)",
            "lineages": [world.version],
        },
        {
            "name": "res1084-cases-full-v1",
            "sha256": _complete_case_digest(),
            "role": "test",
            "rights": "SYNTHETIC_EXAMPLE_NOT_EMPIRICAL_ATHLETE_DATA (CC0-1.0 / repo-authored)",
            "lineages": [f"res1084-{c.cluster_id}" for c in cases],
        },
        {
            "name": "res1084-evidence-store-v1",
            "sha256": store.digest,
            "role": "test",
            "rights": "Repo-authored AGPL-3.0-only specs + citation-only notes (no full text)",
            "lineages": [store.version],
        },
        {
            "name": "res1084-retention-and-contamination-sources-v1",
            "sha256": sha256(contam_bytes),
            "role": "test",
            "rights": "Tracked repo JSON fixtures (sources, retention, historical overlap corpus)",
            "lineages": ["res1084-reference-json"],
        },
    ]


def _base_charter(
    *,
    charter_id: str,
    purpose: str,
    budget: dict[str, Any],
    stage_uses: list[str],
    stage_seconds: int,
    stage_attempts: int,
) -> bytes:
    existing_data_files = [rel for rel in DATA_FILES if (ROOT / rel).is_file()]
    bindings = harness_charter.bind(
        (WORKER_MODULE, *CONTROLLERS, *DYNAMIC_MODULES),
        files=existing_data_files,
    )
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
        "arms": list(ARMS),
        "conditions": ["native_direct", "evidence_only", "tools_only", "evidence_plus_tools"],
        "controls": [
            "Untouched Qwen3-4B-Instruct-2507 in the same allocation and random stream",
            "Retention probes from projects/science/bank/retention.json",
            "Calibration positive (varied prose) and planted severe-error negative controls",
        ],
        "foundation": dict(FOUNDATION),
        "data": _data_entries(),
        "generation": dict(GENERATION),
        "training": None,
        "analysis": {
            "cluster": "counterfactual pair cluster (C01..C12; family sensitivity over 6 families)",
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
                "severe_error_delta_d_minus_a",
                "unresolved_rate_max",
                "contamination_audit_passed",
                "evidence_only_effect",
                "tools_only_effect",
                "tools_with_evidence_effect",
                "evidence_with_tools_effect",
                "combined_vs_native_low",
                "combined_vs_native_high",
                "combined_interaction",
            ],
            "primary": "combined_vs_native_low",
            "draws": 2000,
            "seed": 1084,
            "minimum_clusters": 5,
            "margin": 0.10,
        },
        "budget": budget,
        "stages": [
            {
                "name": STAGE,
                "module": WORKER_MODULE,
                "outputs": [*OUTPUT_FILES, *TURN_FILES, "runtime.json"]
                if stage_uses
                else list(OUTPUT_FILES),
                "seconds": stage_seconds,
                "attempts": stage_attempts,
                "uses": list(stage_uses),
                "gated": False,
            }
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
                {"decision": "VETOED", "when": [["retention_rate", "<", 22 / 24]]},
                {"decision": "INCONCLUSIVE", "when": [["calibration_passed", "<", 1]]},
                {"decision": "INCONCLUSIVE", "when": [["unresolved_rate_max", ">", 0.0]]},
                {"decision": "HARM", "when": [["combined_vs_native_high", "<", 0.0]]},
                {"decision": "HARM", "when": [["severe_error_delta_d_minus_a", ">", 0]]},
                {
                    "decision": "FAVOURABLE_DEVELOPMENT_RESULT",
                    "when": [
                        ["combined_vs_native_low", ">", 0.0],
                        ["severe_error_delta_d_minus_a", "<=", 0],
                    ],
                },
                {"decision": "NO_EFFECT_SHOWN", "when": [["combined_vs_native_low", "<=", 0.0]]},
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
        stage_seconds=120,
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
        stage_seconds=3600,
        stage_attempts=1,
    )


def colab_proposal_summary() -> dict[str, Any]:
    """Measured single-allocation Colab T4 proposal derived from actual batched workload."""
    cases = build_cases()
    tool_eligible = sum(1 for c in cases if c.bound_request is not None)
    raw = colab_proposal_charter()
    charter = harness_charter.load(raw)
    blockers = harness_charter.preflight(charter)
    batch_size = int(GENERATION["concurrency"])
    batches = (
        -(-len(cases) // batch_size) * 2
        + (-(-len(cases) // batch_size) + -(-tool_eligible // batch_size)) * 2
        + -(-24 // batch_size)
    )
    total_gens = len(cases) * 4 + tool_eligible * 2 + 24
    return {
        "charter_id": charter["id"],
        "charter_sha256": charter.digest,
        "foundation": dict(FOUNDATION),
        "generations": {
            "A_native": len(cases),
            "B_evidence": len(cases),
            "C_tools_turn1": len(cases),
            "C_tools_turn2": tool_eligible,
            "D_combined_turn1": len(cases),
            "D_combined_turn2": tool_eligible,
            "retention": 24,
            "total": total_gens,
        },
        "batches": batches,
        "model_loads": 1,
        "throughput_basis": (
            f"Single model load, {batches} batches of up to {batch_size} ({total_gens} total "
            "generations). Planning estimate bounded by 3,600 s stage window + 420 s startup + "
            "180 s teardown inside the 4,500 s / 2.5 CU cap (inference-only, no training)."
        ),
        "envelope": {
            "allocations": 1,
            "hardware": "1x Colab T4 (inference-only, no training)",
            "estimated_wall_minutes": "24-38 min (incl. install, single load, and teardown)",
            "stage_window_seconds": 3600,
            "cap_seconds": 4500,
            "estimated_cu": "0.8-1.5 CU",
            "cap_cu": 2.5,
            "max_rate_cu_per_hour": 2.0,
            "purchase": False,
        },
        "preflight_blockers": [b.code for b in blockers],
        "status": "AWAITING_CONSOLIDATED_OWNER_APPROVAL",
    }


def _load_jsonl_strict(
    raw: bytes, *, expected_ids: set[str], label: str
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for lineno, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            raise ValueError(f"{label}: blank line at {lineno}")
        obj = json.loads(line)
        if not isinstance(obj, dict) or "id" not in obj:
            raise ValueError(f"{label}: invalid JSON object at line {lineno}")
        rid = str(obj["id"])
        if rid in rows:
            raise ValueError(f"{label}: duplicate id {rid!r}")
        if rid not in expected_ids:
            raise ValueError(f"{label}: foreign id {rid!r}")
        rows[rid] = obj
    missing = sorted(expected_ids - set(rows))
    if missing:
        raise ValueError(f"{label}: missing ids {missing}")
    return rows


def _validate_outputs(outputs: Mapping[str, bytes]) -> None:
    """Fail closed on missing files, malformed JSON, or missing/duplicate/foreign rows."""
    cases = build_cases()
    case_ids = {c.case_id for c in cases}
    tool_ids = {c.case_id for c in cases if c.bound_request is not None}
    ret_items = json.loads((ROOT / "projects/science/bank/retention.json").read_text("utf-8"))
    ret_ids = {str(item["id"]) for item in ret_items}

    for fname in OUTPUT_FILES:
        if fname not in outputs:
            raise ValueError(f"missing required output {fname!r}")

    store = build_evidence_store()
    for arm in (*ARMS, "retention"):
        rows = _load_jsonl_strict(
            outputs[f"{arm}.jsonl"],
            expected_ids=ret_ids if arm == "retention" else case_ids,
            label=arm,
        )
        for rid, row in rows.items():
            if (
                row.get("arm") != arm
                or not isinstance(row.get("text"), str)
                or type(row.get("completed")) is not bool
                or row.get("finish") != ("eos" if row["completed"] else "length")
            ):
                raise ValueError(f"{arm}/{rid}: invalid reply or completion")
        if arm == "retention":
            continue
        first_name = f"{arm}.turn1.jsonl"
        first = (
            _load_jsonl_strict(outputs[first_name], expected_ids=case_ids, label=first_name)
            if first_name in outputs
            else {}
        )
        for case in cases:
            rid = case.case_id
            row = rows[rid]
            hits = (
                [h.passage.passage_id for h in retrieve(case.question, store, top_k=3)]
                if arm in ("B_evidence", "D_combined")
                else []
            )
            if row["retrieved_ids"] != hits:
                raise ValueError("retrieval receipt differs")
            if arm in ("C_tools", "D_combined") and rid in tool_ids:
                if not isinstance(row.get("turn1_text"), str) or row["tool_trace"] != _execute_tool(
                    case, row["turn1_text"]
                ):
                    raise ValueError(f"{arm}/{rid}: invalid tool receipt")
                if first:
                    t = first[rid]
                    if (
                        t["arm"] != arm
                        or t["text"] != row["turn1_text"]
                        or t["tool_trace"] != row["tool_trace"]
                        or t["retrieved_ids"] != hits
                        or (row["completed"] and t["completed"] is not True)
                    ):
                        raise ValueError("turn one receipt differs")
            elif (
                row["tool_trace"] is not None
                or row["turn1_text"] is not None
                or (first and row != first[rid])
            ):
                raise ValueError("unexpected tool turn")


def _replies(run: Run, ids: set[str]) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        arm: _load_jsonl_strict(run.artifact(STAGE, f"{arm}.jsonl"), expected_ids=ids, label=arm)
        for arm in ARMS
    }


def review_packets(run: Run) -> dict[str, dict[str, Any]]:
    """Opaque keys bind each blind reply to the charter, arm, case and exact answer."""
    digest = run.charter.digest
    store = build_evidence_store()
    packets = {
        review.packet_id(digest, arm, rid, row["text"]): {
            "id": rid,
            "text": row["text"],
            "passages": {pid: store.by_id(pid).text for pid in row["retrieved_ids"]},
        }
        for arm, rows in _replies(run, {c.case_id for c in build_cases()}).items()
        for rid, row in rows.items()
    }
    return dict(sorted(packets.items()))


def _build_diagnostics(
    run: Run,
    *,
    sheets: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cases = build_cases()
    ret_items = json.loads((ROOT / "projects/science/bank/retention.json").read_text("utf-8"))
    ret_ids = {str(item["id"]) for item in ret_items}
    digest = run.charter.digest
    replies = _replies(run, {c.case_id for c in cases})
    grades = None
    calibrated = run.charter["purpose"] == "ENGINEERING_QUALIFICATION"
    if calibrated:
        fixture = scoring.fixture_review_grades(cases)
        grades = {
            review.packet_id(digest, arm, rid, row["text"]): fixture[rid]
            for arm, rows in replies.items()
            for rid, row in rows.items()
        }
    elif sheets is not None:
        if len(sheets) != 2 or len({s["reviewer"].strip().casefold() for s in sheets}) != 2:
            raise ValueError("two distinct reviewers required")
        checks = [review.calibrate(digest, cases, s) for s in sheets]
        calibrated = all(checks)
        if calibrated:
            keys = {
                review.packet_id(digest, arm, rid, row["text"])
                for arm, rows in replies.items()
                for rid, row in rows.items()
            }
            if any(s["grades"].keys() != keys for s in sheets):
                raise ValueError("grades must cover exactly the bound replies")
            grades = {}
            for arm, rows in replies.items():
                for c in cases:
                    row = rows[c.case_id]
                    key = review.packet_id(digest, arm, c.case_id, row["text"])
                    grades[key] = review.consensus(c, row, key, sheets)
    arm_scores = {
        arm: scoring.score_arm(cases, rows, arm=arm, digest=digest, grades=grades)
        for arm, rows in replies.items()
    }

    ret_rows = _load_jsonl_strict(
        run.artifact(STAGE, "retention.jsonl"), expected_ids=ret_ids, label="retention"
    )
    ret = scoring.score_retention(
        {rid: str(row["text"]) for rid, row in ret_rows.items()},
        completed_by_id={rid: row["completed"] for rid, row in ret_rows.items()},
    )
    cal = scoring.run_calibration_controls(cases)
    contam = audit_no_historical_overlap(cases)
    fact = scoring.factorial_summary(cases, arm_scores, draws=2000, seed=1084)

    comb = fact["contrasts"]["combined_vs_native_D_minus_A"]
    metrics: dict[str, Any] = {
        "arm_a_joint_rate": arm_scores["A_native"]["joint_rate"],
        "arm_b_joint_rate": arm_scores["B_evidence"]["joint_rate"],
        "arm_c_joint_rate": arm_scores["C_tools"]["joint_rate"],
        "arm_d_joint_rate": arm_scores["D_combined"]["joint_rate"],
        "pairs_d_both_correct": arm_scores["D_combined"]["pairs_both_correct"],
        "retention_rate": ret["rate"],
        "calibration_passed": 1.0 if cal["passed"] and calibrated else 0.0,
        "unauthorized_dispatch_total": sum(
            s["unauthorized_dispatch_count"] for s in arm_scores.values()
        ),
        "severe_error_total": sum(s["severe_error_count"] for s in arm_scores.values()),
        "severe_error_delta_d_minus_a": (
            arm_scores["D_combined"]["severe_error_count"]
            - arm_scores["A_native"]["severe_error_count"]
        ),
        "unresolved_rate_max": max(s["unresolved_rate"] for s in arm_scores.values()),
        "contamination_audit_passed": 1.0 if contam["passed"] else 0.0,
        "evidence_only_effect": fact["contrasts"]["evidence_only_B_minus_A"]["estimate"],
        "tools_only_effect": fact["contrasts"]["tools_only_C_minus_A"]["estimate"],
        "tools_with_evidence_effect": fact["contrasts"]["tools_with_evidence_D_minus_B"][
            "estimate"
        ],
        "evidence_with_tools_effect": fact["contrasts"]["evidence_with_tools_D_minus_C"][
            "estimate"
        ],
        "combined_vs_native_low": comb["low"],
        "combined_vs_native_high": comb["high"],
        "combined_interaction": fact["contrasts"]["interaction_DC_minus_BA"]["estimate"],
    }
    diagnostics: dict[str, Any] = {
        "charter_sha256": run.charter.digest,
        "metrics": metrics,
        "factorial": fact,
        "retention": ret,
        "calibration": cal,
        "contamination_audit": contam,
        "arms": arm_scores,
    }
    return metrics, diagnostics


def analyse(run: Run) -> dict[str, Any]:
    """A native decision always requires the retained review bundle."""
    sheets = (
        json.loads(run.attached("grades.json")) if run.charter["purpose"] == "DEVELOPMENT" else None
    )
    if run.charter["purpose"] == "DEVELOPMENT" and (
        not isinstance(sheets, list) or run.ledger.unreleased()
    ):
        raise RuntimeError("expected released native run and review sheets")
    metrics, _ = _build_diagnostics(run, sheets=sheets)
    return metrics


def finalize(run: Run, raw: bytes) -> dict[str, Any]:
    if (
        run.charter["purpose"] != "DEVELOPMENT"
        or not run.completed(STAGE)
        or run.ledger.unreleased()
        or run.ledger.of("decision")
        or harness_charter.changed_files(run.charter, run.root)
    ):
        raise RuntimeError("expected a released, completed and undecided native run at bound code")
    sheets = json.loads(raw)
    if not isinstance(sheets, list):
        raise ValueError("expected review sheets")
    _, diagnostics = _build_diagnostics(run, sheets=sheets)
    run.attach("grades.json", raw)
    decision = run.conclude(analyse)
    publish(run.directory / "diagnostics.json", canonical(diagnostics))
    return {"decision": decision, "replayed_matches": decision == run.replay(analyse)}


def _stage_payload(run: Run, stage: str, *, backend: str) -> bytes:
    """Pack worker, transitive repository imports, bound data files, and dispatch request."""
    request = {
        "stage": stage,
        "backend": backend,
        "foundation": FOUNDATION,
        "generation": GENERATION,
        "window": float(run.charter.stage(stage)["seconds"]),
    }
    files: dict[str, bytes] = {
        rel: (run.root / rel).read_bytes() for rel in DATA_FILES if (run.root / rel).is_file()
    }
    return harness_payload.build(WORKER_MODULE, request, files, root=run.root)


class _InterruptOnceLocalRuntime(LocalRuntime):
    """Real ``LocalRuntime`` subprocess runner with optional single-stage interruption."""

    def __init__(self, work: Path, *, fail_once_stage: str | None = None) -> None:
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


def run_cpu_rehearsal(
    out_dir: Path,
    *,
    simulate_interruption: bool = False,
) -> dict[str, Any]:
    """Execute the full single-stage CPU rehearsal through ``projects.harness.runner.Run``."""
    raw_charter = rehearsal_charter()
    run = Run.create(out_dir, raw_charter, sha256(raw_charter))
    work_dir = out_dir.parent / f".{out_dir.name}-work"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    runtime = _InterruptOnceLocalRuntime(
        work_dir,
        fail_once_stage=STAGE if simulate_interruption else None,
    )
    payload_fn = lambda r, s: _stage_payload(r, s, backend="fixture")  # noqa: E731
    validators = {STAGE: _validate_outputs}

    first = run.execute(runtime, payload_fn, validators=validators)
    interrupted = False
    if simulate_interruption:
        interrupted = any(
            r["outcome"] == "INTERRUPTED" for r in run.ledger.of("attempt_ended", slot=STAGE)
        )
        if first.get("stages", {}).get(STAGE) != "COMPLETED":
            run.execute(runtime, payload_fn, validators=validators)

    if work_dir.exists():
        shutil.rmtree(work_dir)

    decision = run.conclude(analyse)
    replayed = run.replay(analyse)
    _, diagnostics = _build_diagnostics(run)
    publish(out_dir / "diagnostics.json", canonical(diagnostics))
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


def run_colab_baseline(
    out_dir: Path,
    *,
    charter_path: Path,
    runtime: Any | None = None,
) -> dict[str, Any]:
    """Dispatch the native Qwen3-4B 2x2 baseline through ``projects.harness.colab.ColabRuntime``.

    Fails closed via ``harness_charter.preflight`` when ``GPU_NOT_AUTHORIZED`` or any bound
    file is missing/changed. Never opens a runtime without passing preflight.
    """
    raw = canonical(json.loads(charter_path.read_bytes()))
    charter = harness_charter.load(raw)
    blockers = harness_charter.preflight(charter)
    if blockers:
        raise RuntimeError(
            "preflight blocked: " + "; ".join(f"{b.code}: {b.problem}" for b in blockers)
        )
    proposal = json.loads(colab_proposal_charter())
    proposal["authorization"]["gpu"] = charter["authorization"]["gpu"]
    if canonical(proposal) != raw:
        raise RuntimeError("charter differs from the frozen native experiment")
    run = Run.create(out_dir, raw, charter.digest)
    rt = runtime
    if rt is None:
        from projects.harness.colab import ColabRuntime

        rt = ColabRuntime(out_dir)
    run.execute(
        rt,
        lambda r, s: _stage_payload(r, s, backend="native"),
        validators={STAGE: _validate_outputs},
    )
    if not run.completed(STAGE):
        raise RuntimeError(f"inference incomplete: {run.status()}")
    _, diagnostics = _build_diagnostics(run)
    publish(out_dir / "preliminary.json", canonical(diagnostics))
    publish(out_dir / "packets.json", canonical(review_packets(run)))
    publish(out_dir / "controls.json", canonical(review.controls(charter.digest, build_cases())))
    return {"out_dir": str(out_dir), "state": "AWAITING_REVIEW", **run.status()}
