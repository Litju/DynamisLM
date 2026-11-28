"""RES-832 A1 v2 single-session path: cumulative accounting and the one-allocation rule.

These tests use a fake provider. They are evidence about accounting logic only, never about GPU
execution.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from scripts import a02_v3_contract as v3
from scripts import a02_v3_supervision as supervision
from scripts import a1_v2
from scripts import a1_v2_session as session


class _Provider:
    def __init__(self, ledger: Path, *, allocate: bool = False) -> None:
        self.ledger = ledger
        self.allocate = allocate
        self.requests = 0
        self.intents_at_request: list[int] = []
        self.target_endpoint = ""

    def snapshot(self) -> dict[str, Any]:
        return {"active_assignment_count": 0, "usage_rate_cu_per_hour": 0, "balance": 100.0}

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

    def stop(self, name: str) -> bool:
        return True


def _authorization(**override: Any) -> dict[str, Any]:
    value = {
        "schema": session.AUTHORIZATION_SCHEMA,
        "call_manifest_sha256": v3.sha256(a1_v2.SEAL_PATH.read_bytes()),
        "analysis_plan_sha256": v3.sha256(a1_v2.PLAN_PATH.read_bytes()),
        "max_allocations": 2,
        "max_seconds": 5 * 3600,
        "max_cu": 8.0,
        "session_cap_seconds": 5 * 3600,
        "approved_by": "test",
    }
    value.update(override)
    return value


@pytest.fixture
def fake_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    ledger = tmp_path / "ledger.jsonl"
    provider = _Provider(ledger)
    monkeypatch.setattr(
        session,
        "build_payload",
        lambda d: (
            tmp_path / "p.tar",
            {
                "planned_generations": 1780,
                "payload_sha256": "0" * 64,
                "work_order_sha256": "0" * 64,
            },
        ),
    )
    monkeypatch.setattr(session.a1_colab, "check_worker", lambda: {"status": "fake"})
    monkeypatch.setattr(session.a1_v2, "load_manifest", lambda: {"total_planned_generations": 1780})

    class _Termination:
        absent = True

    monkeypatch.setattr(supervision, "terminate_until_absent", lambda *a, **k: _Termination())
    return provider, ledger, tmp_path


def test_session_refuses_without_owner_authorization(tmp_path: Path) -> None:
    with pytest.raises(session.SessionError, match="no owner authorization"):
        session.load_authorization(tmp_path / "absent.json")
    path = tmp_path / "auth.json"
    path.write_text(v3.canonical(_authorization(call_manifest_sha256="0" * 64)))
    with pytest.raises(session.SessionError, match="call manifest"):
        session.load_authorization(path)


def test_cumulative_accounting_charges_time_cu_and_crashes() -> None:
    auth = _authorization()
    rows = [
        {"kind": "INTENT", "index": 0},
        {"kind": "SETTLEMENT", "index": 0, "elapsed_seconds": 3600.0, "modeled_cu": 1.85},
        {"kind": "INTENT", "index": 1},  # crashed before settlement: worst case is charged
    ]
    state = session.envelope_state(rows, auth)
    assert state["allocations_used"] == 2 and state["remaining_allocations"] == 0
    assert state["seconds_used"] == 3600.0 + 5 * 3600
    assert state["cu_used"] == pytest.approx(1.85 + session.model_cost(5 * 3600))
    assert state["session_seconds"] == 0.0
    fresh = session.envelope_state([], auth)
    # The per-session duration is derived from the cumulative CU envelope, not set separately.
    assert fresh["session_seconds"] == pytest.approx((8.0 - 0.20) * 3600 / 1.65, abs=0.1)
    assert fresh["generation_seconds"] == pytest.approx(
        fresh["session_seconds"] - session.SETUP_RESERVE_SECONDS - session.FETCH_RESERVE_SECONDS,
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
    session.run_session(provider, tmp_path / "w", _authorization(), ledger)
    third = session.run_session(provider, tmp_path / "w", _authorization(), ledger)
    assert provider.requests == 2 and third["stop_reason"] == "ALLOCATIONS_EXHAUSTED"


def test_cu_envelope_blocks_allocation_even_with_allocations_left(fake_session: Any) -> None:
    provider, ledger, tmp_path = fake_session
    ledger.write_text(
        json.dumps({"kind": "INTENT", "index": 0})
        + "\n"
        + json.dumps(
            {"kind": "SETTLEMENT", "index": 0, "elapsed_seconds": 600.0, "modeled_cu": 7.9}
        )
        + "\n"
    )
    control = session.run_session(provider, tmp_path / "w", _authorization(), ledger)
    assert control["stop_reason"] == "CUMULATIVE_ENVELOPE_EXHAUSTED"
    assert provider.requests == 0
