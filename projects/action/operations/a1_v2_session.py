"""Run the RES-832 principal stage on one owner-authorized T4 allocation.

The owner authorization at ``experiments/a1/.campaign/v2-transport-authorization.json`` binds the
principal-stage manifest, frozen v2 seals, source commit, exact work order and resource envelope.
The worker executes four development smoke generations and the 384 principal calls. Each slice
harvests verified evidence before the next slice. The watchdog supervises the reserved session
through verified teardown.

An exclusive ledger lock covers the allocation intent, execution and settlement. The controller
fsyncs the intent before the provider request and charges the full session cap for an unsettled
intent. Generation budgets reserve time for transport, harvest and teardown. A failed phase,
failed qualification, missing progress or envelope breach ends the stage.
"""

from __future__ import annotations

import fcntl
import functools
import json
import math
import os
import subprocess
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.inference import a1_colab
from projects.action.operations import a02_dev_execution, a1_chain, a1_v2
from projects.action.training import a02_v3_supervision as supervision

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "projects/action/experiments/a1/.campaign"
RUNS = ROOT / "projects/action/experiments/a1/.runs-v2"
AUTHORIZATION = WORK / "v2-transport-authorization.json"
STAGE_MANIFEST = a1_v2.PRINCIPAL_STAGE_PATH
LEDGER = WORK / "allocation-ledger-v2-transport.jsonl"
AUTHORIZATION_SCHEMA = "DYNAMISLM_A1_PRINCIPAL_STAGE_AUTHORIZATION_V2"
LEDGER_SCHEMA = "DYNAMISLM_A1_V2_ALLOCATION_LEDGER_V1"
NAME = a1_colab.NAME
# Ceiling rate used for every CU projection; the observed T4 rate was 1.24-1.25 CU/h.
MAX_RATE = a1_colab.MAX_RATE_CU_PER_HOUR
RESERVE_CU = a1_colab.RESERVE_CU
SETUP_RESERVE_SECONDS = 900  # allocation, upload, bootstrap and base download
FETCH_RESERVE_SECONDS = 540  # bounded evidence exec, download and verified teardown
EVIDENCE_EXEC_TIMEOUT = 90  # transport margin leaves the rest of the fetch reserve
SMOKE_SECONDS = 300
SLICE_SECONDS = 1200
FIRST_SLICE_SECONDS = 600
CAMPAIGN_TRANSPORT_SECONDS = 360  # phase grace plus the local exec transport bound
MIN_SLICE_SECONDS = 600
POLL_SECONDS = 20
MAX_STAGE_SECONDS = 6900
MAX_STAGE_CU = 3.4


class SessionError(RuntimeError):
    pass


class PrincipalColab(a1_colab.A1Colab):
    def __init__(self) -> None:
        super().__init__()
        self.target_absent_event = threading.Event()
        self._run = functools.partial(
            a02_dev_execution._run_colab, cancel_exec=self.target_absent_event
        )

    def live_snapshot(self) -> dict[str, Any]:
        return a02_dev_execution._colab_resource_snapshot()


def model_cost(elapsed: float) -> float:
    return math.ceil((elapsed * MAX_RATE / 3600 + RESERVE_CU) * 10000) / 10000


def load_stage_manifest(path: Path = STAGE_MANIFEST) -> tuple[dict[str, Any], str]:
    try:
        return a1_v2.load_principal_stage(path)
    except (KeyError, TypeError, ValueError) as exc:
        raise SessionError(
            f"A1 principal-stage manifest does not match the frozen design: {exc}"
        ) from exc


def _source_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def load_authorization(path: Path = AUTHORIZATION) -> dict[str, Any]:
    if not path.is_file():
        raise SessionError("no owner authorization for an A1 v2 GPU session exists")
    return _validate_authorization(v3.json_object(path.read_text(encoding="utf-8")))


def _validate_authorization(value: dict[str, Any]) -> dict[str, Any]:
    required = {
        "schema",
        "stage_manifest_sha256",
        "call_manifest_sha256",
        "analysis_plan_sha256",
        "source_commit",
        "work_order_sha256",
        "max_allocations",
        "max_seconds",
        "max_cu",
        "session_cap_seconds",
        "approved_by",
    }
    if value.get("schema") != AUTHORIZATION_SCHEMA or set(value) != required:
        raise SessionError("A1 v2 authorization fields differ")
    if value["call_manifest_sha256"] != v3.sha256(a1_v2.SEAL_PATH.read_bytes()):
        raise SessionError("authorization does not bind the sealed v2 call manifest")
    if value["analysis_plan_sha256"] != v3.sha256(a1_v2.PLAN_PATH.read_bytes()):
        raise SessionError("authorization does not bind the frozen v2 analysis plan")
    _stage, stage_sha256 = load_stage_manifest()
    if value["stage_manifest_sha256"] != stage_sha256:
        raise SessionError("authorization does not bind the principal-stage manifest")
    if value["source_commit"] != _source_commit():
        raise SessionError("authorization does not bind the exact source commit")
    for field in (
        "stage_manifest_sha256",
        "call_manifest_sha256",
        "analysis_plan_sha256",
        "work_order_sha256",
    ):
        digest = value[field]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)
        ):
            raise SessionError(f"authorization {field} is not a SHA-256 digest")
    for field, ceiling in (
        ("max_seconds", MAX_STAGE_SECONDS),
        ("session_cap_seconds", MAX_STAGE_SECONDS),
    ):
        amount = value[field]
        if (
            type(amount) not in (int, float)
            or not math.isfinite(amount)
            or not 0 < amount <= ceiling
        ):
            raise SessionError(f"principal-stage {field} exceeds its authorized ceiling")
    cu = value["max_cu"]
    if type(cu) not in (int, float) or not math.isfinite(cu) or not 0 < cu <= MAX_STAGE_CU:
        raise SessionError("principal-stage max_cu exceeds its authorized ceiling")
    if type(value["max_allocations"]) is not int or value["max_allocations"] != 1:
        raise SessionError("principal-stage authorization must permit exactly one allocation")
    if value["session_cap_seconds"] > value["max_seconds"]:
        raise SessionError("principal-stage session cap exceeds its cumulative time cap")
    if not isinstance(value["approved_by"], str) or not value["approved_by"].strip():
        raise SessionError("principal-stage authorization must bind one allocation and an owner")
    return value


def read_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A torn final write is still an allocation attempt; charge it as an intent.
                rows.append({"schema": LEDGER_SCHEMA, "kind": "INTENT", "index": -1, "torn": True})
    return rows


def append_ledger(handle: Any, entry: dict[str, Any]) -> None:
    handle.write(json.dumps({"schema": LEDGER_SCHEMA, **entry}, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def envelope_state(rows: list[dict[str, Any]], authorization: dict[str, Any]) -> dict[str, Any]:
    """Cumulative allocations, seconds and CU across every restart, and the session budget."""
    intents = [row for row in rows if row.get("kind") == "INTENT"]
    settled = {row["index"]: row for row in rows if row.get("kind") == "SETTLEMENT"}
    cap = float(authorization["session_cap_seconds"])
    seconds = 0.0
    cu = 0.0
    unsettled = 0
    for row in intents:
        settlement = settled.get(row.get("index"))
        if settlement is None:
            unsettled += 1
            seconds += cap
            cu += model_cost(cap)
        else:
            seconds += float(settlement["elapsed_seconds"])
            cu += float(settlement["modeled_cu"])
    remaining_seconds = float(authorization["max_seconds"]) - seconds
    remaining_cu = float(authorization["max_cu"]) - cu
    affordable = max(0.0, (remaining_cu - RESERVE_CU) * 3600 / MAX_RATE)
    session = min(cap, remaining_seconds, affordable)
    generation = session - SETUP_RESERVE_SECONDS - FETCH_RESERVE_SECONDS
    return {
        "allocations_used": len(intents),
        "allocations_unsettled": unsettled,
        "seconds_used": round(seconds, 1),
        "cu_used": round(cu, 4),
        "remaining_allocations": int(authorization["max_allocations"]) - len(intents),
        "remaining_seconds": round(remaining_seconds, 1),
        "remaining_cu": round(remaining_cu, 4),
        "session_seconds": round(max(0.0, session), 1),
        "generation_seconds": round(max(0.0, generation), 1),
    }


def build_payload(directory: Path) -> tuple[Path, dict[str, Any]]:
    from projects.action.operations import a1_payload

    stage, stage_sha256 = load_stage_manifest()
    return a1_payload.build(
        directory,
        order_builder=lambda commit: a1_v2.work_order(
            commit,
            require_retrospective=False,
            stage_manifest=stage,
            stage_manifest_sha256=stage_sha256,
        ),
        runs=RUNS,
    )


@functools.cache
def _pinned_verifier() -> tuple[dict[str, Any], Any]:
    from projects.action.evaluation import a1_v2_score

    identity = a1_v2_score.expected_identity()
    return identity, a1_v2_score._load_pinned_tokenizer(identity)


def _verify_generation(entry: dict[str, Any], identity: dict[str, Any], tokenizer: Any) -> None:
    from projects.action.evaluation import a1_v2_score

    if a1_v2_score._identity_view(entry.get("identity") or {}) != identity:
        raise SessionError("generation identity differs from the pinned model")
    try:
        a1_v2_score._verify_generation(entry, identity, tokenizer)
    except ValueError as exc:
        raise SessionError(f"generation verification failed: {exc}") from exc


def _verify_entry_fields(
    entry: dict[str, Any], condition: dict[str, Any], item: dict[str, Any]
) -> None:
    for field in ("arm", "role", "model", "decoder", "representation", "system", "fewshot"):
        if entry.get(field) != condition[field]:
            raise SessionError(f"{condition['arm']}: harvested {field} differs from the work order")
    for field in ("request_sha256", "prompt_sha256"):
        if entry.get(field) != item[field]:
            raise SessionError(f"{condition['arm']}: harvested {field} differs from the work order")


def harvest(evidence: Path, sealed: dict[str, Any], stage: dict[str, Any]) -> dict[str, Any]:
    """Merge only verified stage and smoke chains from a remote evidence archive."""
    stage_order = a1_v2.work_order(
        None,
        require_retrospective=False,
        stage_manifest=stage["manifest"],
        stage_manifest_sha256=stage["sha256"],
    )
    conditions = {entry["arm"]: entry for entry in stage_order["conditions"]}
    smoke = stage_order["smoke"]
    smoke_conditions = {
        f"SMOKE-{condition['label']}": {
            "arm": f"SMOKE-{condition['label']}",
            "role": "SMOKE",
            "model": condition["model"],
            "decoder": condition["decoder"],
            "representation": "SMOKE",
            "system": "S-hist",
            "fewshot": "0",
            "items": [
                {
                    "case_id": "smoke-development-only",
                    "request_sha256": smoke["request_sha256"],
                    "prompt_sha256": smoke["prompt_sha256"],
                }
            ],
        }
        for condition in smoke["conditions"]
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    lines = smoke_lines = 0
    seen_runs: set[str] = set()
    seen_smoke: set[str] = set()
    smoke_receipt: dict[str, Any] | None = None
    identity, tokenizer = _pinned_verifier()
    with tarfile.open(evidence) as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            if member.name == "smoke-receipt.json":
                handle = archive.extractfile(member)
                assert handle is not None
                smoke_receipt = v3.json_object(handle.read().decode("utf-8"))
                continue
            parts = Path(member.name).parts
            if len(parts) != 2 or not parts[1].endswith(".jsonl"):
                continue
            area, filename = parts
            if area not in {"runs", "smoke"}:
                continue
            arm = filename[: -len(".jsonl")]
            expected_conditions = conditions if area == "runs" else smoke_conditions
            if arm not in expected_conditions:
                raise SessionError(f"evidence carries an unselected arm: {arm}")
            seen = seen_runs if area == "runs" else seen_smoke
            if arm in seen:
                raise SessionError(f"evidence duplicates arm {arm}")
            seen.add(arm)
            handle = archive.extractfile(member)
            assert handle is not None
            data = handle.read()
            target = (RUNS if area == "runs" else evidence.parent / "smoke") / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            existing = target.read_bytes() if target.is_file() else b""
            if existing and not data.startswith(existing):
                raise SessionError(f"evidence arm {arm} diverges from the local chain")
            staged = target.with_name(f".{filename}.staged")
            staged.write_bytes(data)
            items = expected_conditions[arm]["items"]
            expected = [
                {
                    "case_id": item.get("item_id", item.get("case_id")),
                    "prompt_sha256": item["prompt_sha256"],
                }
                for item in items
            ]
            state = a1_chain.read_arm(staged, arm, expected)
            if state["torn_tail_discarded"]:
                a1_chain.truncate_torn_tail(staged)
                state = a1_chain.read_arm(staged, arm, expected)
            for index, entry in enumerate(state["entries"]):
                _verify_entry_fields(entry, expected_conditions[arm], items[index])
                _verify_generation(entry, identity, tokenizer)
                from projects.action.evaluation import a1_v2_score

                if area == "runs":
                    sealed_condition = next(
                        row for row in sealed["conditions"] if row["arm"] == arm
                    )
                    sealed_item = next(
                        row
                        for row in sealed_condition["items"]
                        if row["item_id"] == entry["case_id"]
                    )
                    try:
                        a1_v2_score._verify_prompt_tokens(
                            sealed_condition, sealed_item, entry, identity, tokenizer
                        )
                    except ValueError as exc:
                        raise SessionError(f"{arm}: prompt token replay failed: {exc}") from exc
                else:
                    from types import SimpleNamespace

                    from projects.action.operations import a1_run

                    prompt_ids, rendered = a1_run.prompt_ids(
                        SimpleNamespace(tokenizer=tokenizer), smoke["messages"]
                    )
                    if (
                        entry.get("prompt_token_ids") != prompt_ids
                        or entry.get("prompt_tokens") != len(prompt_ids)
                        or entry.get("rendered_prompt_sha256") != v3.sha256(rendered.encode())
                    ):
                        raise SessionError(f"{arm}: smoke prompt token replay differs")
            staged.replace(target)
            if area == "runs":
                lines += len(state["entries"])
            else:
                smoke_lines += len(state["entries"])
    if smoke_receipt is not None:
        expected_labels = {name.removeprefix("SMOKE-") for name in smoke_conditions}
        receipt_arms = smoke_receipt.get("arms")
        if (
            smoke_receipt.get("schema") != "DYNAMISLM_A1_SMOKE_RECEIPT_V1"
            or smoke_receipt.get("purpose") != "DEVELOPMENT_ONLY_EXECUTION_CHECK"
            or smoke_receipt.get("complete") is not True
            or not isinstance(receipt_arms, dict)
            or set(receipt_arms) != expected_labels
        ):
            raise SessionError("four development smoke generations are not complete")
        for label in expected_labels:
            records = receipt_arms[label]
            expected_condition = next(row for row in smoke["conditions"] if row["label"] == label)
            if (
                not isinstance(records, list)
                or len(records) != 1
                or records[0].get("model") != expected_condition["model"]
                or records[0].get("decoder") != expected_condition["decoder"]
                or records[0].get("prompt_sha256") != smoke["prompt_sha256"]
            ):
                raise SessionError(f"smoke receipt differs for {label}")
            arm = f"SMOKE-{label}"
            if arm not in seen_smoke or smoke_lines != 4:
                raise SessionError("four verified smoke chains are required")
        destination = evidence.parent / "smoke-receipt.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(v3.canonical(smoke_receipt) + "\n", encoding="utf-8")
    return {
        "lines": lines,
        "arms": len(seen_runs),
        "smoke_lines": smoke_lines,
        "smoke_complete": smoke_receipt is not None,
    }


def _capture_evidence(
    client: Any,
    directory: Path,
    env: dict[str, str],
    index: int,
    slice_index: int,
    sealed: dict[str, Any],
    stage: dict[str, Any],
) -> dict[str, Any]:
    record = None
    if env.get("A1_PHASE") == "evidence":
        record = a1_colab._invoke(client, "evidence", EVIDENCE_EXEC_TIMEOUT, env)
        if record.get("returncode") != 0:
            raise SessionError("remote evidence packaging failed")
    evidence = directory / f"evidence-v2-{index}-{slice_index}.tar"
    if not client.download(NAME, "/content/a1/evidence.tar", evidence):
        raise SessionError("evidence download failed")
    return {
        "phase": record,
        "evidence_sha256": a1_colab.digest(evidence),
        **harvest(evidence, sealed, stage),
    }


def _verify_complete_stage(stage: dict[str, Any], sealed: dict[str, Any]) -> dict[str, Any]:
    arms = list(stage["expected_arms"])
    paths = sorted(path.stem for path in RUNS.glob("*.jsonl"))
    if paths != sorted(arms):
        raise SessionError("harvested principal arm inventory differs from the stage")
    conditions = {
        entry["arm"]: entry
        for entry in sealed["conditions"]
        if entry["role"] == "PRINCIPAL_FACTORIAL"
    }
    for arm in arms:
        expected = [
            {"case_id": item["item_id"], "prompt_sha256": item["prompt_sha256"]}
            for item in conditions[arm]["items"]
        ]
        state = a1_chain.read_arm(RUNS / f"{arm}.jsonl", arm, expected)
        if state["torn_tail_discarded"] or len(state["entries"]) != 48:
            raise SessionError(f"principal arm {arm} is not exactly complete")
    return {"arms": len(arms), "lines": len(arms) * 48}


def run_session(
    client: Any,
    directory: Path,
    authorization: dict[str, Any],
    ledger: Path = LEDGER,
) -> dict[str, Any]:
    """Exactly one allocation under the cumulative envelope. Returns the control record."""
    authorization = _validate_authorization(authorization)
    stage, stage_sha256 = load_stage_manifest()
    directory.mkdir(parents=True, exist_ok=True)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SessionError("another A1 session holds the allocation ledger") from exc
        state = envelope_state(read_ledger(ledger), authorization)
        control: dict[str, Any] = {"envelope_at_launch": state, "phases": [], "attempted": False}
        if state["remaining_allocations"] < 1:
            control["stop_reason"] = "ALLOCATIONS_EXHAUSTED"
            return control
        if state["generation_seconds"] < MIN_SLICE_SECONDS:
            control["stop_reason"] = "CUMULATIVE_ENVELOPE_EXHAUSTED"
            return control
        sealed = a1_v2.load_manifest()
        stage, stage_sha256 = load_stage_manifest()
        payload, receipt = build_payload(directory)
        if (
            receipt["planned_generations"] != stage["calls"]
            or receipt["planned_conditions"] != len(stage["expected_arms"])
            or receipt["source_commit"] != authorization["source_commit"]
            or receipt["work_order_sha256"] != authorization["work_order_sha256"]
        ):
            raise SessionError("payload differs from the authorized principal stage")
        if (
            receipt.get("prior_evidence_arms", 0) != 0
            or receipt.get("prior_evidence_lines", 0) != 0
        ):
            raise SessionError("principal-only stage requires a fresh evidence directory")
        stage_order = a1_v2.work_order(
            receipt["source_commit"],
            require_retrospective=False,
            stage_manifest=stage,
            stage_manifest_sha256=stage_sha256,
        )
        expected_stage_arms = [entry["arm"] for entry in stage_order["conditions"]]
        if sorted(expected_stage_arms) != sorted(stage["expected_arms"]):
            raise SessionError("payload arm order differs from the authorized principal stage")
        control["payload"] = receipt
        _pinned_verifier()
        control["tokenizer_verified"] = True
        control["worker_check"] = a1_colab.check_worker()
        before = client.snapshot()
        if (
            before["active_assignment_count"] != 0
            or before["usage_rate_cu_per_hour"] != 0
            or before["balance"] < state["remaining_cu"]
            or not client.verify_absent(NAME, allocation_attempted=False)
        ):
            control["stop_reason"] = "PROVIDER_NOT_IDLE_OR_FUNDED"
            return control
        index = state["allocations_used"]
        watchdog = client.start_watchdog(NAME, directory / f"watchdog-v2-{index}.json")
        started = time.monotonic()
        budget = state["session_seconds"]
        breach: list[str] = []
        monitor_thread: threading.Thread | None = None
        stop = threading.Event()
        prior_cu = state["cu_used"]
        evidence_sequence = 0
        campaign_started = False
        emergency: supervision.Termination | None = None

        def record_failure(stage_name: str, exc: Exception) -> dict[str, Any]:
            failure: dict[str, Any] = {"stage": stage_name, "type": type(exc).__name__}
            if isinstance(exc, a02_dev_execution.ColabCommandError):
                a02_dev_execution._record_command_failure(failure, stage_name, exc)
            else:
                failure["message"] = a02_dev_execution._safe_command_excerpt(str(exc))
            return failure

        def monitor() -> None:
            nonlocal emergency
            while not stop.wait(POLL_SECONDS):
                try:
                    live = client.live_snapshot()
                    elapsed = time.monotonic() - started
                    if (
                        not a1_colab.exact_live(live, NAME, endpoint)
                        or elapsed > budget
                        or prior_cu + model_cost(elapsed + FETCH_RESERVE_SECONDS)
                        > float(authorization["max_cu"])
                    ):
                        raise SessionError(f"live envelope breach at {elapsed:.0f} s")
                except Exception as exc:
                    if stop.is_set():
                        return
                    failure = record_failure("live_snapshot", exc)
                    failure["elapsed_seconds"] = round(time.monotonic() - started, 1)
                    breach.append(type(exc).__name__)
                    control["monitor_failure"] = failure
                    try:
                        a02_dev_execution._write_state(directory / "monitor-failure.json", failure)
                    finally:
                        emergency = supervision.terminate_until_absent(
                            client,
                            NAME,
                            supervision.SessionLifecycle(),
                            allocation_attempted=True,
                            rounds=1,
                            call_timeout=45,
                            backoff=0,
                        )
                        if emergency.absent:
                            client.target_absent_event.set()
                    return

        session: dict[str, Any] = {"phases": control["phases"]}
        try:
            if not client.watchdog_alive(watchdog):
                raise SessionError("independent watchdog is unavailable")
            append_ledger(
                handle,
                {"kind": "INTENT", "index": index, "session": NAME, "budget_seconds": budget},
            )
            control["attempted"] = True
            if not client.new(NAME) or client.hardware(NAME) != "T4":
                raise SessionError("exact T4 allocation failed or was not confirmed")
            endpoint = client.target_endpoint
            live = client.live_snapshot()
            if not endpoint or not a1_colab.exact_live(live, NAME, endpoint):
                raise SessionError("live T4 rate or inventory failed qualification")
            control["target_endpoint"] = endpoint
            monitor_thread = threading.Thread(target=monitor, daemon=True)
            monitor_thread.start()
            for local, remote in (
                (payload, "/content/a1-payload.tar"),
                (a1_colab.WORKER, "/content/a1-worker.py"),
            ):
                if not client.upload(NAME, local, remote):
                    raise SessionError(f"upload failed: {remote}")
            env = {
                "A1_PAYLOAD_SHA256": receipt["payload_sha256"],
                "A1_WORK_ORDER_SHA256": receipt["work_order_sha256"],
            }
            for phase, timeout, expected in (
                ("bootstrap", 1500, "SETUP_COMPLETE"),
                ("download", 1200, "BASE_COMPLETE"),
            ):
                if breach:
                    raise SessionError("live monitoring stopped setup")
                control["phases"].append(
                    a1_colab._invoke(client, phase, timeout, {**env, "A1_PHASE": phase})
                )
                a1_colab._require_phase(session, phase, expected, client)
            committed = 0
            if (
                breach
                or time.monotonic()
                - started
                + SMOKE_SECONDS
                + CAMPAIGN_TRANSPORT_SECONDS
                + FETCH_RESERVE_SECONDS
                > budget
            ):
                raise SessionError("live envelope leaves insufficient time for smoke and harvest")
            campaign_started = True
            smoke = a1_colab._invoke(
                client,
                "smoke",
                SMOKE_SECONDS,
                {**env, "A1_PHASE": "smoke", "A1_SECONDS": str(SMOKE_SECONDS)},
            )
            control["phases"].append(smoke)
            if breach or smoke.get("returncode") != 0:
                raise SessionError("development smoke phase failed")
            evidence_sequence += 1
            captured = _capture_evidence(
                client,
                directory,
                env,
                index,
                evidence_sequence,
                sealed,
                {"manifest": stage, "sha256": stage_sha256},
            )
            control.setdefault("harvests", []).append(captured)
            if (
                captured["lines"]
                or not captured["smoke_complete"]
                or captured["smoke_lines"] != stage["smoke_calls"]
            ):
                raise SessionError("four verified smoke chains required before principal inference")
            while not breach:
                remaining = (
                    budget
                    - (time.monotonic() - started)
                    - FETCH_RESERVE_SECONDS
                    - CAMPAIGN_TRANSPORT_SECONDS
                )
                if remaining < MIN_SLICE_SECONDS:
                    control["stop_reason"] = "SESSION_BUDGET_REACHED"
                    break
                seconds = int(
                    min(FIRST_SLICE_SECONDS if committed == 0 else SLICE_SECONDS, remaining)
                )
                record = a1_colab._invoke(
                    client,
                    "run",
                    seconds + 180,
                    {
                        **env,
                        "A1_PHASE": "run",
                        "A1_SECONDS": str(seconds),
                    },
                )
                control["phases"].append(record)
                if breach or record.get("returncode") != 0:
                    raise SessionError("campaign slice failed")
                status = a1_colab._remote_status(client)
                if status.get("error"):
                    raise SessionError(f"campaign worker error: {status['error']}")
                a1_colab._require_progress(session, committed, status)
                committed = int(status["committed"])
                evidence_sequence += 1
                captured = _capture_evidence(
                    client,
                    directory,
                    env,
                    index,
                    evidence_sequence,
                    sealed,
                    {"manifest": stage, "sha256": stage_sha256},
                )
                control.setdefault("harvests", []).append(captured)
                if captured["lines"] != committed:
                    raise SessionError("harvested principal prefixes differ from remote progress")
                if status.get("phase", {}).get("phase") == "RUN_COMPLETE":
                    if committed != stage["calls"]:
                        raise SessionError("worker reported completion without all principal calls")
                    if (
                        status.get("smoke", {}).get("complete") is not True
                        or captured.get("smoke_complete") is not True
                        or captured.get("smoke_lines") != stage["smoke_calls"]
                    ):
                        raise SessionError(
                            "worker did not complete and verify all four smoke calls"
                        )
                    control["principal_inventory"] = _verify_complete_stage(stage, sealed)
                    control["stop_reason"] = "COMPLETE"
                    break
        except Exception as exc:
            control["error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, a02_dev_execution.ColabCommandError):
                control["command_failure"] = record_failure("session", exc)["command_failure"]
            control["defect"] = session.get("defect")
            control.setdefault("stop_reason", "SESSION_FAILED")
            if (
                control.get("target_endpoint")
                and not breach
                and campaign_started
                and time.monotonic() - started + FETCH_RESERVE_SECONDS <= budget
            ):
                try:
                    live = client.live_snapshot()
                    if a1_colab.exact_live(live, NAME, control["target_endpoint"]):
                        evidence_sequence += 1
                        salvaged = _capture_evidence(
                            client,
                            directory,
                            {**env, "A1_PHASE": "evidence"},
                            index,
                            evidence_sequence,
                            sealed,
                            {"manifest": stage, "sha256": stage_sha256},
                        )
                        control.setdefault("salvaged_evidence", []).append(salvaged)
                except Exception as salvage_error:
                    control["salvage_error"] = f"{type(salvage_error).__name__}: {salvage_error}"
        finally:
            stop.set()
            if monitor_thread is not None:
                monitor_thread.join()
            if breach:
                control["monitor_breach"] = breach
                control["stop_reason"] = "LIVE_ENVELOPE_BREACH"
            termination = (
                emergency
                if emergency is not None and emergency.absent
                else supervision.terminate_until_absent(
                    client,
                    NAME,
                    supervision.SessionLifecycle(),
                    allocation_attempted=bool(
                        control.get("target_endpoint") or getattr(client, "target_endpoint", None)
                    ),
                    rounds=3,
                    call_timeout=45,
                    backoff=5,
                )
            )
            if emergency is not None:
                control["emergency_teardown_attempts"] = emergency.attempts
            control["teardown_attempts"] = termination.attempts
            client.finish_watchdog(watchdog, termination.absent)
            elapsed = time.monotonic() - started
            control.update(target_absent=termination.absent, elapsed_seconds=round(elapsed, 1))
            if control["attempted"]:
                control["modeled_cu"] = model_cost(elapsed)
                if elapsed > budget or prior_cu + control["modeled_cu"] > authorization["max_cu"]:
                    control["stop_reason"] = "SETTLED_ENVELOPE_BREACH"
                append_ledger(
                    handle,
                    {
                        "kind": "SETTLEMENT",
                        "index": index,
                        "elapsed_seconds": round(elapsed, 1),
                        "modeled_cu": control["modeled_cu"],
                        "target_absent": termination.absent,
                    },
                )
            control["envelope_after"] = envelope_state(read_ledger(ledger), authorization)
    return control


def main() -> int:
    authorization = load_authorization()
    directory = WORK / "v2-transport"
    receipt = directory / "control.json"
    if receipt.exists():
        raise SessionError("principal-stage transport receipt already exists")
    control = run_session(PrincipalColab(), directory, authorization)
    with receipt.open("x", encoding="utf-8") as out:
        json.dump(control, out, indent=2, sort_keys=True)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    print(json.dumps(control, indent=2, sort_keys=True))
    return 0 if control.get("stop_reason") == "COMPLETE" and control.get("target_absent") else 1


if __name__ == "__main__":
    raise SystemExit(main())
