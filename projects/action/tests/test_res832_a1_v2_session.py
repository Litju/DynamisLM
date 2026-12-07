"""RES-832 A1 v2 single-session path: cumulative accounting and the one-allocation rule.

These tests use a fake provider. They are evidence about accounting logic only, never about GPU
execution.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from projects.action.contracts import a02_v3_contract as v3
from projects.action.inference import a1_colab, a1_colab_worker
from projects.action.operations import a02_dev_execution as dev
from projects.action.operations import a02_execution, a1_v2
from projects.action.operations import a1_v2_session as session
from projects.action.training import a02_v3_supervision as supervision


class _Provider:
    def __init__(self, ledger: Path, *, allocate: bool = False) -> None:
        self.ledger = ledger
        self.allocate = allocate
        self.requests = 0
        self.intents_at_request: list[int] = []
        self.target_endpoint = ""
        self.target_absent_event = threading.Event()

    def snapshot(self) -> dict[str, Any]:
        return {"active_assignment_count": 0, "usage_rate_cu_per_hour": 0, "balance": 100.0}

    def live_snapshot(self) -> dict[str, Any]:
        return self.snapshot()

    def verify_absent(self, name: str, *, allocation_attempted: bool = True) -> bool:
        return True

    def start_watchdog(self, name: str, receipt: Path) -> object:
        return object()

    def watchdog_alive(self, watchdog: Any) -> bool:
        return True

    def finish_watchdog(self, watchdog: Any, verified: bool) -> None:
        return None

    def new(self, name: str) -> bool:
        self.requests += 1
        rows = session.read_ledger(self.ledger)
        self.intents_at_request.append(sum(1 for row in rows if row["kind"] == "INTENT"))
        return self.allocate

    def hardware(self, name: str) -> str:
        return "T4"

    def upload(self, name: str, local: Path, remote: str) -> bool:
        return True

    def stop(self, name: str) -> bool:
        return True


def _authorization(**override: Any) -> dict[str, Any]:
    _, stage_sha256 = session.load_stage_manifest()
    value = {
        "schema": session.AUTHORIZATION_SCHEMA,
        "stage_manifest_sha256": stage_sha256,
        "call_manifest_sha256": v3.sha256(a1_v2.SEAL_PATH.read_bytes()),
        "analysis_plan_sha256": v3.sha256(a1_v2.PLAN_PATH.read_bytes()),
        "source_commit": session._source_commit(),
        "work_order_sha256": "f" * 64,
        "max_allocations": 1,
        "max_seconds": 6900,
        "max_cu": 3.4,
        "session_cap_seconds": 6900,
        "approved_by": "test",
    }
    value.update(override)
    return value


@pytest.fixture
def fake_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    ledger = tmp_path / "ledger.jsonl"
    provider = _Provider(ledger)
    stage, stage_sha256 = session.load_stage_manifest()
    monkeypatch.setattr(
        session, "load_stage_manifest", lambda path=session.STAGE_MANIFEST: (stage, stage_sha256)
    )
    auth = _authorization()
    monkeypatch.setattr(
        session,
        "build_payload",
        lambda d: (
            tmp_path / "p.tar",
            {
                "planned_generations": 384,
                "planned_conditions": 8,
                "source_commit": auth["source_commit"],
                "work_order_sha256": auth["work_order_sha256"],
                "prior_evidence_arms": 0,
                "prior_evidence_lines": 0,
                "payload_sha256": "0" * 64,
            },
        ),
    )
    monkeypatch.setattr(a1_colab, "check_worker", lambda: {"status": "fake"})
    monkeypatch.setattr(session, "_pinned_verifier", lambda: ({"test": True}, object()))
    monkeypatch.setattr(a1_v2, "load_manifest", lambda: {"total_planned_generations": 384})
    monkeypatch.setattr(
        a1_v2,
        "work_order",
        lambda *args, **kwargs: {"conditions": [{"arm": arm} for arm in stage["expected_arms"]]},
    )

    return provider, ledger, tmp_path


def test_session_refuses_without_owner_authorization(tmp_path: Path) -> None:
    with pytest.raises(session.SessionError, match="no owner authorization"):
        session.load_authorization(tmp_path / "absent.json")
    path = tmp_path / "auth.json"
    path.write_text(v3.canonical(_authorization(call_manifest_sha256="0" * 64)))
    with pytest.raises(session.SessionError, match="call manifest"):
        session.load_authorization(path)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"max_allocations": 2}, "exactly one allocation"),
        ({"max_seconds": 6901}, "max_seconds"),
        ({"max_cu": 3.5}, "max_cu"),
        ({"source_commit": "0" * 40}, "exact source commit"),
    ],
)
def test_principal_authorization_fails_closed_on_scope_drift(
    override: dict[str, Any], message: str
) -> None:
    with pytest.raises(session.SessionError, match=message):
        session._validate_authorization(_authorization(**override))


def test_cumulative_accounting_charges_time_cu_and_crashes() -> None:
    auth = _authorization()
    rows = [
        {"kind": "INTENT", "index": 0},
        {"kind": "SETTLEMENT", "index": 0, "elapsed_seconds": 3600.0, "modeled_cu": 1.85},
        {"kind": "INTENT", "index": 1},  # crashed before settlement: worst case is charged
    ]
    state = session.envelope_state(rows, auth)
    assert state["allocations_used"] == 2 and state["remaining_allocations"] == -1
    assert state["seconds_used"] == 3600.0 + 6900
    assert state["cu_used"] == pytest.approx(1.85 + session.model_cost(6900))
    assert state["session_seconds"] == 0.0
    fresh = session.envelope_state([], auth)
    # The per-session duration is derived from the cumulative CU envelope, not set separately.
    assert fresh["session_seconds"] == pytest.approx(6900.0, abs=0.1)
    assert fresh["generation_seconds"] == pytest.approx(
        6900.0 - session.SETUP_RESERVE_SECONDS - session.FETCH_RESERVE_SECONDS,
        abs=0.2,
    )


def test_failed_allocation_is_ledgered_first_settled_and_never_retried(fake_session: Any) -> None:
    provider, ledger, tmp_path = fake_session
    control = session.run_session(provider, tmp_path / "w", _authorization(), ledger)
    assert provider.requests == 1 and provider.intents_at_request == [1]
    assert control["stop_reason"] == "SESSION_FAILED" and control["modeled_cu"] > 0
    kinds = [row["kind"] for row in session.read_ledger(ledger)]
    assert kinds == ["INTENT", "SETTLEMENT"]
    # A relaunch counts the persisted time and CU, then exhausts the allocation cap.
    second = session.run_session(provider, tmp_path / "w", _authorization(), ledger)
    assert provider.requests == 1 and second["stop_reason"] == "ALLOCATIONS_EXHAUSTED"


def test_work_order_digest_mismatch_refuses_before_allocation(fake_session: Any) -> None:
    provider, ledger, tmp_path = fake_session
    auth = _authorization(work_order_sha256="0" * 64)
    with pytest.raises(session.SessionError, match="authorized principal stage"):
        session.run_session(provider, tmp_path / "w", auth, ledger)
    assert provider.requests == 0 and session.read_ledger(ledger) == []


@pytest.mark.parametrize("smoke_verified", [False, True])
def test_session_harvests_after_each_successful_slice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, smoke_verified: bool
) -> None:
    stage, _ = session.load_stage_manifest()
    auth = _authorization()
    ledger = tmp_path / "ledger.jsonl"
    provider = _Provider(ledger, allocate=True)
    provider.target_endpoint = "endpoint"
    monkeypatch.setattr(session, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(
        session,
        "build_payload",
        lambda _directory: (
            tmp_path / "payload.tar",
            {
                "planned_generations": 384,
                "planned_conditions": 8,
                "source_commit": auth["source_commit"],
                "work_order_sha256": auth["work_order_sha256"],
                "prior_evidence_arms": 0,
                "prior_evidence_lines": 0,
                "payload_sha256": "a" * 64,
            },
        ),
    )
    monkeypatch.setattr(
        a1_v2,
        "work_order",
        lambda *args, **kwargs: {"conditions": [{"arm": arm} for arm in stage["expected_arms"]]},
    )
    monkeypatch.setattr(a1_colab, "check_worker", lambda: {"status": "fake"})
    monkeypatch.setattr(a1_colab, "exact_live", lambda *args: True)
    monkeypatch.setattr(a1_colab, "_require_phase", lambda *args: None)
    phase_calls: list[dict[str, Any]] = []

    def invoke(_client: Any, phase: str, _timeout: int, env: dict[str, str]) -> dict[str, Any]:
        record = {"phase": phase, "returncode": 0, "env": env}
        phase_calls.append(record)
        return record

    monkeypatch.setattr(a1_colab, "_invoke", invoke)
    statuses = iter(
        (
            {
                "committed": 100,
                "phase": {"phase": "RUN_PARTIAL"},
                "smoke": {"complete": True},
                "error": None,
            },
            {
                "committed": 384,
                "phase": {"phase": "RUN_COMPLETE"},
                "smoke": {"complete": True},
                "error": None,
            },
        )
    )
    monkeypatch.setattr(a1_colab, "_remote_status", lambda _client: next(statuses))
    monkeypatch.setattr(session, "_pinned_verifier", lambda: ({"test": True}, object()))
    harvested: list[int] = []

    def capture(
        _client: Any,
        _directory: Path,
        env: dict[str, str],
        _index: int,
        step: int,
        _sealed: dict[str, Any],
        _stage: dict[str, Any],
    ) -> dict[str, Any]:
        harvested.append(step)
        return {
            "phase": {"phase": "evidence", "returncode": 0},
            "lines": (0, 100, 384)[step - 1],
            "arms": 8,
            "smoke_lines": 4,
            "smoke_complete": smoke_verified,
        }

    monkeypatch.setattr(session, "_capture_evidence", capture)
    monkeypatch.setattr(session, "_verify_complete_stage", lambda *_args: {"arms": 8, "lines": 384})
    monkeypatch.setattr(
        supervision,
        "terminate_until_absent",
        lambda *args, **kwargs: supervision.Termination(absent=True),
    )
    control = session.run_session(provider, tmp_path / "work", auth, ledger)
    inference = [row for row in phase_calls if row["phase"] in ("smoke", "run")]
    assert provider.requests == 1
    if not smoke_verified:
        assert [row["phase"] for row in inference] == ["smoke"]
        assert control["stop_reason"] == "SESSION_FAILED"
        assert control["target_absent"] is True
        return
    assert harvested == [1, 2, 3]
    assert [row["phase"] for row in inference] == ["smoke", "run", "run"]
    assert [int(row["env"]["A1_SECONDS"]) for row in inference] == [300, 600, 1200]
    assert control["principal_inventory"] == {"arms": 8, "lines": 384}
    assert control["stop_reason"] == "COMPLETE" and control["target_absent"] is True


def test_single_allocation_auth_blocks_relaunch(fake_session: Any) -> None:
    provider, ledger, tmp_path = fake_session
    ledger.write_text(
        json.dumps({"kind": "INTENT", "index": 0})
        + "\n"
        + json.dumps(
            {"kind": "SETTLEMENT", "index": 0, "elapsed_seconds": 600.0, "modeled_cu": 3.4}
        )
        + "\n"
    )
    control = session.run_session(provider, tmp_path / "w", _authorization(), ledger)
    assert control["stop_reason"] == "ALLOCATIONS_EXHAUSTED"
    assert provider.requests == 0


def test_late_teardown_is_charged_as_an_envelope_breach(
    fake_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, ledger, tmp_path = fake_session
    samples = iter((0.0, 6901.0))
    monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=lambda: next(samples)))
    control = session.run_session(provider, tmp_path / "w", _authorization(), ledger)
    assert control["stop_reason"] == "SETTLED_ENVELOPE_BREACH"
    settlement = session.read_ledger(ledger)[-1]
    assert settlement["elapsed_seconds"] == 6901.0
    assert settlement["modeled_cu"] == session.model_cost(6901.0)


def test_harvest_precedes_next_slice_and_salvages_failure(
    fake_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, ledger, tmp_path = fake_session
    provider.allocate = True
    provider.target_endpoint = "fake-endpoint"
    monkeypatch.setattr(provider, "hardware", lambda name: "T4", raising=False)
    monkeypatch.setattr(provider, "upload", lambda *args: True, raising=False)
    monkeypatch.setattr(a1_colab, "exact_live", lambda *args: True)
    monkeypatch.setattr(a1_colab, "_require_phase", lambda *args: None)
    monkeypatch.setattr(
        a1_colab,
        "_remote_status",
        lambda client: {"phase": {"phase": "RUN_PARTIAL"}, "committed": 1},
    )
    events: list[tuple[str, str | int]] = []

    def invoke(client: Any, phase: str, timeout: int, env: dict[str, str]) -> dict[str, Any]:
        if phase not in ("smoke", "run"):
            return {"phase": phase, "returncode": 0}
        failed = phase == "run" and ("run", "ok") in events
        events.append((phase, "failed" if failed else "ok"))
        return {"phase": phase, "returncode": int(failed)}

    def capture(*args: Any) -> dict[str, Any]:
        sequence = args[4]
        events.append(("harvest", sequence))
        return {"lines": sequence - 1, "smoke_complete": True, "smoke_lines": 4}

    monkeypatch.setattr(a1_colab, "_invoke", invoke)
    monkeypatch.setattr(session, "_capture_evidence", capture)
    control = session.run_session(provider, tmp_path / "w", _authorization(), ledger)
    assert events == [
        ("smoke", "ok"),
        ("harvest", 1),
        ("run", "ok"),
        ("harvest", 2),
        ("run", "failed"),
        ("harvest", 3),
    ]
    assert control["stop_reason"] == "SESSION_FAILED"
    assert control["harvests"][1]["lines"] == 1
    assert control["salvaged_evidence"][0]["lines"] == 2


def test_missing_pinned_tokenizer_refuses_before_allocation(
    fake_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, ledger, tmp_path = fake_session

    def unavailable() -> Any:
        raise session.SessionError("pinned tokenizer unavailable")

    monkeypatch.setattr(session, "_pinned_verifier", unavailable)
    with pytest.raises(session.SessionError, match="pinned tokenizer unavailable"):
        session.run_session(provider, tmp_path / "w", _authorization(), ledger)
    assert provider.requests == 0
    assert session.read_ledger(ledger) == []


def test_principal_stage_work_order_uses_seal_without_d6() -> None:
    stage, digest = session.load_stage_manifest()
    order = a1_v2.work_order(
        "test-commit",
        require_retrospective=False,
        stage_manifest=stage,
        stage_manifest_sha256=digest,
    )
    assert order["planned_generations"] == order["principal_generations"] == 384
    assert order["planned_conditions"] == 8
    assert order["retrospective_included"] is False
    sealed_arms = [
        condition["arm"]
        for condition in a1_v2.load_manifest()["conditions"]
        if condition["role"] == "PRINCIPAL_FACTORIAL"
    ]
    assert [condition["arm"] for condition in order["conditions"]] == sealed_arms
    assert sorted(condition["arm"] for condition in order["conditions"]) == stage["expected_arms"]
    assert order["stage"] == stage["stage"]
    assert order["stage_manifest_sha256"] == digest
    assert "stage_manifest" not in order


@pytest.mark.parametrize("split_smoke", [False, True])
def test_campaign_stack_reuses_smoke_identity_and_returns_verified_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, split_smoke: bool
) -> None:
    stage, digest = session.load_stage_manifest()
    order = a1_v2.work_order(
        "test-commit",
        require_retrospective=False,
        stage_manifest=stage,
        stage_manifest_sha256=digest,
    )
    condition = dict(order["conditions"][0])
    condition["items"] = condition["items"][:1]
    order["conditions"] = [condition]
    order["planned_conditions"] = 1
    order["planned_generations"] = 1
    work = tmp_path / "remote-work"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(a1_colab_worker, "WORK", work)
    monkeypatch.setattr(a1_colab_worker, "OUT", work / "runs")
    monkeypatch.setattr(a1_colab_worker, "SMOKE_OUT", work / "smoke")
    monkeypatch.setattr(a1_colab_worker, "EVIDENCE", work / "evidence.tar")
    monkeypatch.setattr(a1_colab_worker, "PINNED_WORKER", tmp_path / "absent-worker")
    monkeypatch.setattr(a1_colab_worker, "SOURCE", tmp_path / "source")
    (tmp_path / "source").mkdir()
    monkeypatch.setattr(a1_colab_worker, "work_order", lambda: order)
    monkeypatch.setattr(a1_colab_worker, "verify_requests", lambda: {"complete": True})

    class _Tokenizer:
        def apply_chat_template(self, messages: Any, *, tokenize: bool, **kwargs: Any) -> Any:
            return [1, 2] if tokenize else "rendered prompt"

        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            return [1, 2]

    class _Backend:
        tokenizer = _Tokenizer()
        setup_seconds = 0.0

        @contextmanager
        def adapted(self, model: str) -> Any:
            yield

        def generate(self, arm: str, request: Any, prompt: Any, deadline: float) -> Any:
            return SimpleNamespace(ids=[3], raw="output", termination="MODEL_EOS")

        def measurements(self) -> dict[str, str]:
            return {"device": "synthetic test backend"}

    identity = {"model": {"id": "test"}}

    def open_backend(label: str) -> _Backend:
        a1_colab_worker.write(work / f"{label}-identity.json", identity)
        return _Backend()

    monkeypatch.setattr(a1_colab_worker, "open_backend", open_backend)
    if split_smoke:
        monkeypatch.setattr(a1_colab_worker, "_phase_and_seconds", lambda: ("smoke", 300))
        assert a1_colab_worker.main() == 0
        with tarfile.open(work / "evidence.tar") as archive:
            assert len([m for m in archive.getnames() if m.startswith("smoke/")]) == 4
            assert not any(m.startswith("runs/") for m in archive.getnames())
        monkeypatch.setattr(a1_colab_worker, "_phase_and_seconds", lambda: ("run", 1000))
        assert a1_colab_worker.main() == 0
    else:
        result = a1_colab_worker.campaign_phase(seconds=1000, run_smoke=True)
        assert result["complete"] is True
        assert result["committed"] == result["planned"] == 1
        assert result["smoke"] is True and result["smoke_executed"] is True
    run_receipt = json.loads((work / "run-receipt.json").read_text())
    assert run_receipt["committed"] == run_receipt["planned"] == 1


def test_inference_worker_dispatch_uses_pinned_interpreter_without_recursing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    worker = tmp_path / "worker.py"
    worker.write_text("pass\n")
    python = tmp_path / "venv" / "bin" / "python"
    monkeypatch.setattr(a1_colab_worker, "PINNED_WORKER", worker)
    monkeypatch.setattr(a1_colab_worker, "PINNED_PYTHON", python)
    monkeypatch.setattr(a1_colab_worker, "SOURCE", tmp_path / "source")
    monkeypatch.setattr(sys, "executable", "/usr/bin/python")
    monkeypatch.setattr(sys, "prefix", "/usr")
    calls: list[dict[str, Any]] = []

    def run(command: list[str], **kwargs: Any) -> Any:
        calls.append({"command": command, **kwargs})
        return SimpleNamespace(returncode=7, stdout="child stdout", stderr="child stderr")

    monkeypatch.setattr("subprocess.run", run)
    assert a1_colab_worker._dispatch_pinned_worker("campaign", 45) == 7
    captured = capsys.readouterr()
    assert captured.out == "child stdout" and captured.err == "child stderr"
    assert calls[0]["command"] == [str(python), str(worker)]
    assert calls[0]["cwd"] == tmp_path / "source"
    assert calls[0]["env"]["A1_PHASE"] == "campaign"
    assert calls[0]["env"]["A1_SECONDS"] == "45"

    monkeypatch.setattr(sys, "prefix", str(python.parent.parent))
    assert a1_colab_worker._dispatch_pinned_worker("campaign", 45) is None
    assert len(calls) == 1


def test_live_snapshot_skips_admission_but_checks_independent_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    monkeypatch.setattr(a02_execution, "_assignment_command", lambda: ["python", "-c", "read"])
    monkeypatch.setattr(a02_execution, "_parse_current_usage", lambda _: (100.0, 1.24, 1))
    monkeypatch.setattr(a02_execution, "_session_rows", lambda _: [("target", "endpoint", "T4")])

    def run(command: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        calls.append(command[-1])
        return subprocess.CompletedProcess(command, 0, "0.7.5", "")

    monkeypatch.setattr(dev, "_run_colab", run)
    monkeypatch.setattr(a02_execution, "_parse_assignments", lambda _: [{"endpoint": "endpoint"}])
    assert dev._colab_snapshot()["active_assignment_count"] == 1
    assert calls == ["version", "whoami", "usage", "sessions", "read"]
    calls.clear()
    monkeypatch.setattr(a02_execution, "_parse_assignments", lambda _: [{"endpoint": "other"}])
    with pytest.raises(dev.InventoryMismatchError):
        dev._colab_resource_snapshot()
    assert calls == ["usage", "sessions", "read"]


def test_monitor_timeout_persists_failure_then_cancels_exec_after_absence(
    fake_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider: _Provider
    provider, ledger, tmp_path = fake_session
    work = tmp_path / "w"
    marker = tmp_path / "exec-started"
    colab = tmp_path / "colab"
    colab.write_text('#!/bin/sh\n: > "$3"\nexec sleep 60\n')
    colab.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + ":/usr/bin:/bin")
    provider.allocate = True
    provider.target_endpoint = "endpoint"
    monkeypatch.setattr(session, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(a1_colab, "exact_live", lambda *_: True)
    monkeypatch.setattr(a1_colab, "_require_phase", lambda *_: None)

    original_run = subprocess.run

    def inject(command: list[str], **kwargs: Any) -> Any:
        if command == ["colab", "--auth=oauth2", "usage"]:
            raise subprocess.TimeoutExpired(
                command,
                kwargs["timeout"],
                output=b"partial",
                stderr=b"token=secret-value https://signed.example/x",
            )
        return original_run(command, **kwargs)

    def live() -> dict[str, Any]:
        if marker.exists():
            return dev._colab_resource_snapshot()
        return provider.snapshot()

    events = []

    def stop(_name: str) -> bool:
        assert not provider.target_absent_event.is_set()
        assert (work / "monitor-failure.json").is_file()
        events.append("stop")
        return True

    def absent(_name: str, *, allocation_attempted: bool) -> bool:
        if allocation_attempted:
            assert events == ["stop"]
            assert not provider.target_absent_event.is_set()
            events.append("verify_absent")
        return True

    def invoke(client: Any, phase: str, timeout: int, env: dict[str, str]) -> dict[str, Any]:
        if phase != "run":
            return {"phase": phase, "returncode": 0}
        result = dev._run_colab(
            ["colab", "--auth=oauth2", "exec", str(marker)],
            timeout=10,
            cancel_exec=client.target_absent_event,
        )
        assert result.returncode == -9
        assert events == ["stop", "verify_absent"]
        return {"phase": phase, "returncode": result.returncode}

    monkeypatch.setattr(subprocess, "run", inject)
    monkeypatch.setattr(provider, "live_snapshot", live)
    monkeypatch.setattr(provider, "stop", stop)
    monkeypatch.setattr(provider, "verify_absent", absent)
    monkeypatch.setattr(a1_colab, "_invoke", invoke)
    monkeypatch.setattr(
        session,
        "_capture_evidence",
        lambda *_: {"lines": 0, "smoke_complete": True, "smoke_lines": 4},
    )
    control = session.run_session(provider, work, _authorization(), ledger)
    failure = json.loads((work / "monitor-failure.json").read_text())
    assert failure == control["monitor_failure"]
    assert failure["command_failure"] == {
        "stage": "live_snapshot",
        "command": "usage",
        "timed_out": True,
        "timeout_seconds": 30,
        "stdout_tail": "partial",
        "stderr_tail": "token=[REDACTED] [URL_REDACTED]",
    }
    assert control["stop_reason"] == "LIVE_ENVELOPE_BREACH"
    assert control["target_absent"] is True and provider.requests == 1
    assert session.read_ledger(ledger)[-1]["target_absent"] is True
    assert dev._safe_command_excerpt("{'X-Goog-Colab-Token': 'header-secret'}") == (
        "{'X-Goog-Colab-Token': '[REDACTED]'}"
    )
