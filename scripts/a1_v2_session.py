"""A1 v2 single-session T4 execution (RES-832). Not authorized to run; prepared only.

This is the RES-774 pattern that completed its campaign, not a generic multi-session controller:
one allocation, one qualified T4, upload, bootstrap, base download, bounded resumable campaign
slices inside the same session, evidence download, harvest, verified teardown. It reuses the
reviewed provider client, invocation, phase checks and worker of ``a1_colab`` unchanged.

Authorization
-------------
Nothing runs without ``experiments/a1/.campaign/v2-authorization.json``, written by the owner. It
binds the sealed v2 call manifest and analysis plan by digest and states the cumulative envelope:
allocations, seconds and CU. None exists; ``main`` therefore refuses.

Cumulative accounting
---------------------
Every allocation is an fsynced ledger ``INTENT`` line written under an exclusive lock *before*
the provider request, and a ``SETTLEMENT`` line with measured elapsed seconds and modelled CU
after teardown. ``envelope_state`` sums both across restarts. An intent without a settlement (a
crash) is charged the whole per-session cap, the worst case. The per-session duration is derived
from the cumulative envelope, never configured separately, so the two cannot disagree:

    session seconds = min(session cap, remaining seconds, remaining CU at the ceiling rate)
                      - setup, fetch and teardown reserve

Any failed phase, failed qualification, missing progress or live breach ends the session; nothing
here allocates a second session. A second allocation, if the envelope allows it, is a new owner
decision and a new invocation.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

from scripts import a02_v3_contract as v3
from scripts import a02_v3_supervision as supervision
from scripts import a1_chain, a1_colab, a1_v2

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "experiments/a1/.campaign"
RUNS = ROOT / "experiments/a1/.runs-v2"
AUTHORIZATION = WORK / "v2-authorization.json"
LEDGER = WORK / "allocation-ledger-v2.jsonl"
AUTHORIZATION_SCHEMA = "DYNAMISLM_A1_V2_AUTHORIZATION_V1"
LEDGER_SCHEMA = "DYNAMISLM_A1_V2_ALLOCATION_LEDGER_V1"
NAME = a1_colab.NAME
# Ceiling rate used for every CU projection; the observed T4 rate was 1.24-1.25 CU/h.
MAX_RATE = a1_colab.MAX_RATE_CU_PER_HOUR
RESERVE_CU = a1_colab.RESERVE_CU
SETUP_RESERVE_SECONDS = 900  # allocation, upload, bootstrap and base download
FETCH_RESERVE_SECONDS = 420  # evidence phase, download and teardown
SLICE_SECONDS = 3000  # one bounded campaign exec, as in RES-774's bounded run phase
MIN_SLICE_SECONDS = 600
POLL_SECONDS = 20


class SessionError(RuntimeError):
    pass


def model_cost(elapsed: float) -> float:
    return math.ceil((elapsed * MAX_RATE / 3600 + RESERVE_CU) * 10000) / 10000


def load_authorization(path: Path = AUTHORIZATION) -> dict[str, Any]:
    if not path.is_file():
        raise SessionError("no owner authorization for an A1 v2 GPU session exists")
    value = v3.json_object(path.read_text(encoding="utf-8"))
    required = {
        "schema",
        "call_manifest_sha256",
        "analysis_plan_sha256",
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
    from scripts import a1_payload

    return a1_payload.build(directory, order_builder=a1_v2.work_order, runs=RUNS)


def harvest(evidence: Path, sealed: dict[str, Any]) -> dict[str, Any]:
    """Restore committed chains, refusing any that do not verify against the v2 seal."""
    conditions = {entry["arm"]: entry for entry in a1_v2.all_conditions(sealed)}
    RUNS.mkdir(parents=True, exist_ok=True)
    lines = 0
    with tarfile.open(evidence) as archive:
        for member in archive.getmembers():
            name = Path(member.name).name
            if not (
                member.isfile() and member.name.startswith("runs/") and name.endswith(".jsonl")
            ):
                continue
            arm = name[: -len(".jsonl")]
            if arm not in conditions:
                raise SessionError(f"evidence carries an unsealed arm: {arm}")
            handle = archive.extractfile(member)
            assert handle is not None
            data = handle.read()
            target = RUNS / name
            existing = target.read_bytes() if target.is_file() else b""
            if existing and not data.startswith(existing):
                raise SessionError(f"evidence arm {arm} diverges from the local chain")
            staged = RUNS / f".{name}.staged"
            staged.write_bytes(data)
            expected = [
                {"case_id": item["item_id"], "prompt_sha256": item["prompt_sha256"]}
                for item in conditions[arm]["items"]
            ]
            state = a1_chain.read_arm(staged, arm, expected)
            staged.replace(target)
            lines += len(state["entries"])
    return {"lines": lines, "arms": len(list(RUNS.glob("*.jsonl")))}


def run_session(
    client: Any,
    directory: Path,
    authorization: dict[str, Any],
    ledger: Path = LEDGER,
) -> dict[str, Any]:
    """Exactly one allocation under the cumulative envelope. Returns the control record."""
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
        payload, receipt = build_payload(directory)
        if receipt["planned_generations"] != sealed["total_planned_generations"]:
            raise SessionError("payload does not carry the full sealed v2 work order")
        control["payload"] = receipt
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
        stop = threading.Event()
        prior_cu = state["cu_used"]

        def monitor() -> None:
            while not stop.wait(POLL_SECONDS):
                try:
                    live = client.snapshot()
                except Exception as exc:
                    breach.append(f"snapshot unavailable: {type(exc).__name__}")
                    client.stop(NAME)
                    return
                elapsed = time.monotonic() - started
                if (
                    live["usage_rate_cu_per_hour"] > MAX_RATE
                    or elapsed > budget
                    or prior_cu + model_cost(elapsed + FETCH_RESERVE_SECONDS)
                    > float(authorization["max_cu"])
                ):
                    breach.append(f"live envelope breach at {elapsed:.0f} s")
                    client.stop(NAME)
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
            live = client.snapshot()
            if not endpoint or not a1_colab.exact_live(live, NAME, endpoint):
                raise SessionError("live T4 rate or inventory failed qualification")
            control["target_endpoint"] = endpoint
            threading.Thread(target=monitor, daemon=True).start()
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
                control["phases"].append(
                    a1_colab._invoke(client, phase, timeout, {**env, "A1_PHASE": phase})
                )
                a1_colab._require_phase(session, phase, expected, client)
            committed = 0
            first = True
            while not breach:
                remaining = budget - (time.monotonic() - started) - FETCH_RESERVE_SECONDS
                if remaining < MIN_SLICE_SECONDS:
                    control["stop_reason"] = "SESSION_BUDGET_REACHED"
                    break
                seconds = int(min(SLICE_SECONDS, remaining))
                record = a1_colab._invoke(
                    client,
                    "campaign",
                    seconds + 180,
                    {
                        **env,
                        "A1_PHASE": "campaign",
                        "A1_SECONDS": str(seconds),
                        "A1_SMOKE": "1" if first else "0",
                    },
                )
                control["phases"].append(record)
                if record.get("returncode") != 0:
                    raise SessionError("campaign slice failed")
                status = a1_colab._remote_status(client)
                if status.get("error"):
                    raise SessionError(f"campaign worker error: {status['error']}")
                a1_colab._require_progress(session, committed, status)
                committed = int(status["committed"])
                first = False
                if status.get("phase", {}).get("phase") == "RUN_COMPLETE":
                    control["stop_reason"] = "COMPLETE"
                    break
            control["phases"].append(
                a1_colab._invoke(client, "evidence", 300, {**env, "A1_PHASE": "evidence"})
            )
            evidence = directory / f"evidence-v2-{index}.tar"
            if not client.download(NAME, "/content/a1/evidence.tar", evidence):
                raise SessionError("evidence download failed")
            control["evidence_sha256"] = a1_colab.digest(evidence)
            control["harvest"] = harvest(evidence, sealed)
        except Exception as exc:
            control["error"] = f"{type(exc).__name__}: {exc}"
            control["defect"] = session.get("defect")
            control.setdefault("stop_reason", "SESSION_FAILED")
        finally:
            stop.set()
            if breach:
                control["monitor_breach"] = breach
                control["stop_reason"] = "LIVE_ENVELOPE_BREACH"
            termination = supervision.terminate_until_absent(
                client,
                NAME,
                supervision.SessionLifecycle(),
                allocation_attempted=bool(control.get("target_endpoint")),
                rounds=3,
                call_timeout=45,
                backoff=5,
            )
            client.finish_watchdog(watchdog, termination.absent)
            elapsed = time.monotonic() - started
            control.update(target_absent=termination.absent, elapsed_seconds=round(elapsed, 1))
            if control["attempted"]:
                control["modeled_cu"] = model_cost(elapsed)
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
    control = run_session(a1_colab.A1Colab(), WORK / "v2", authorization)
    (WORK / "v2-control.json").write_text(json.dumps(control, indent=2, sort_keys=True) + "\n")
    print(json.dumps(control, indent=2, sort_keys=True))
    return 0 if control.get("stop_reason") == "COMPLETE" and control.get("target_absent") else 1


if __name__ == "__main__":
    raise SystemExit(main())
