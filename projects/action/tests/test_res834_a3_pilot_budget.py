from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from projects.action.operations import res834_a3_pilot_budget as budget

NOW = datetime(2026, 12, 3, 12, tzinfo=UTC)
HEAD = "a" * 40
PROPOSAL_SHA = "b" * 64
APPROVAL = (
    "https://linear.app/alignerr-cmj/issue/RES-834/pilot"
    "#comment-11111111-1111-1111-1111-111111111111"
)


def proposal() -> dict[str, Any]:
    return {
        "schema": budget.SCHEMA,
        "status": "PROPOSED_NOT_AUTHORIZED",
        "preregistration_sha256": "c" * 64,
        "inputs_sha256": "d" * 64,
        "limits": {**budget.LIMITS, "billing_reserve_cu": 0.12},
        "pricing_policy": {
            "planning_rate_cu_per_hour": "1.32",
            "allow_first_assignment_rate_discovery_if_idle_quote_unavailable": True,
        },
    }


def grant() -> dict[str, Any]:
    return {
        "schema": budget.GRANT_SCHEMA,
        "decision": "APPROVE_PILOT_ONLY",
        "proposal_sha256": PROPOSAL_SHA,
        "head": HEAD,
        "owner_approval": APPROVAL,
        "issued_at": (NOW - timedelta(hours=2)).isoformat(),
        "expires_at": (NOW + timedelta(hours=2)).isoformat(),
    }


def ledger() -> dict[str, Any]:
    return {
        "schema": budget.LEDGER_SCHEMA,
        "binding": {"head": HEAD, "proposal_sha256": PROPOSAL_SHA, "approval": APPROVAL},
        "prior": [],
        "active": {
            "requested_at": (NOW - timedelta(minutes=2)).isoformat(),
            "allocated_at": (NOW - timedelta(minutes=1, seconds=50)).isoformat(),
            "worker_started_at": (NOW - timedelta(minutes=1, seconds=45)).isoformat(),
            "observed_at": (NOW - timedelta(seconds=5)).isoformat(),
            "endpoint": "endpoint-1",
            "hardware": "Tesla T4",
            "inventory_rows": [
                {"endpoint": "endpoint-1", "hardware": "Tesla T4", "status": "ACTIVE"}
            ],
            "balance_before_cu": "3.0",
            "balance_cu": "2.98",
            "rate_cu_per_hour": "1.5",
        },
    }


def test_grant_binds_exact_pilot_head_and_window() -> None:
    assert budget.validate_grant(grant(), PROPOSAL_SHA, HEAD) == {
        "head": HEAD,
        "proposal_sha256": PROPOSAL_SHA,
        "approval": APPROVAL,
    }
    with pytest.raises(ValueError, match="authorization"):
        budget.validate_grant(grant(), "0" * 64, HEAD)
    expired = grant()
    expired["expires_at"] = (NOW + timedelta(hours=49)).isoformat()
    with pytest.raises(ValueError, match="grant window"):
        budget.validate_grant(expired, PROPOSAL_SHA, HEAD)


def test_budget_uses_verified_inventory_and_conservative_decimal_spend() -> None:
    result = budget.post_assignment_budget(proposal(), ledger(), grant(), NOW)
    assert result["binding"]["head"] == HEAD
    assert result["startup_debit_compute_units"] == "0.02"
    assert result["remaining_compute_units"] == "2.735"
    assert result["worker_deadline"] < NOW + timedelta(hours=2)


def test_prior_allocation_requires_teardown_and_charges_max_of_debit_or_rate() -> None:
    state = ledger()
    state["prior"] = [
        {
            "requested_at": (NOW - timedelta(hours=1)).isoformat(),
            "allocated_at": (NOW - timedelta(minutes=59)).isoformat(),
            "worker_started_at": (NOW - timedelta(minutes=58, seconds=50)).isoformat(),
            "worker_completed_at": (NOW - timedelta(minutes=10)).isoformat(),
            "worker_status": "RESOURCE_LIMIT",
            "worker_deadline": (NOW - timedelta(minutes=10)).isoformat(),
            "allocation_deadline": (NOW - timedelta(minutes=3)).isoformat(),
            "teardown_started_at": (NOW - timedelta(minutes=5)).isoformat(),
            "verified_absent_at": (NOW - timedelta(minutes=4)).isoformat(),
            "target_absent": True,
            "endpoint": "endpoint-old",
            "hardware": "Tesla T4",
            "observed_compute_units": "1.2",
            "observed_rate_cu_per_hour": "2.0",
        }
    ]
    result = budget.post_assignment_budget(proposal(), state, grant(), NOW)
    assert result["prior_compute_units"] == "1.866666666666666666666666667"
    prior = state["prior"][0]
    original_teardown = prior["teardown_started_at"]
    prior["teardown_started_at"] = (NOW - timedelta(minutes=11)).isoformat()
    with pytest.raises(ValueError, match="teardown"):
        budget.post_assignment_budget(proposal(), state, grant(), NOW)
    prior["teardown_started_at"] = original_teardown
    state["prior"][0]["target_absent"] = False
    with pytest.raises(ValueError, match="teardown"):
        budget.post_assignment_budget(proposal(), state, grant(), NOW)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (
            lambda p, observations: p["limits"].update(maximum_aggregate_seconds=7201),
            "frozen budget",
        ),
        (lambda p, observations: observations["active"].update(hardware="A100"), "Tesla T4"),
        (lambda p, observations: observations["active"].update(inventory_rows=[]), "exactly once"),
        (lambda p, observations: observations.update(binding={}), "not bound"),
    ],
)
def test_budget_fails_closed_on_policy_or_evidence_drift(
    mutate: Callable[[dict[str, Any], dict[str, Any]], None], message: str
) -> None:
    p, observations = proposal(), ledger()
    mutate(p, observations)
    with pytest.raises(ValueError, match=message):
        budget.post_assignment_budget(p, observations, grant(), NOW)


def test_two_slot_and_cu_caps_cannot_be_exceeded() -> None:
    state = ledger()
    state["prior"] = [
        {
            "requested_at": (NOW - timedelta(minutes=100)).isoformat(),
            "allocated_at": (NOW - timedelta(minutes=99)).isoformat(),
            "worker_started_at": (NOW - timedelta(minutes=98, seconds=50)).isoformat(),
            "worker_completed_at": (NOW - timedelta(minutes=10)).isoformat(),
            "worker_status": "RESOURCE_LIMIT",
            "worker_deadline": (NOW - timedelta(minutes=10)).isoformat(),
            "allocation_deadline": (NOW - timedelta(minutes=3)).isoformat(),
            "teardown_started_at": (NOW - timedelta(minutes=5)).isoformat(),
            "verified_absent_at": (NOW - timedelta(minutes=4)).isoformat(),
            "target_absent": True,
            "endpoint": "endpoint-old",
            "hardware": "Tesla T4",
            "observed_compute_units": "2.99",
            "observed_rate_cu_per_hour": "0.1",
        }
    ]
    with pytest.raises(ValueError, match="CU budget"):
        budget.post_assignment_budget(proposal(), state, grant(), NOW)


def test_prelaunch_requires_fresh_idle_inventory_and_settlement_evidence() -> None:
    state = ledger()
    state["active"] = {
        "observed_at": (NOW - timedelta(seconds=5)).isoformat(),
        "inventory_rows": [],
        "balance_cu": "3",
        "rate_cu_per_hour": "1.5",
    }
    result = budget.prelaunch_budget(proposal(), state, grant(), NOW)
    assert result["worker_deadline"] > NOW
    state["active"]["inventory_rows"] = [{"endpoint": "endpoint-1", "hardware": "Tesla T4"}]
    with pytest.raises(ValueError, match="zero assignments"):
        budget.prelaunch_budget(proposal(), state, grant(), NOW)

    settled = ledger()
    settled["active"] = None
    settled["prior"] = [
        {
            "requested_at": (NOW - timedelta(minutes=10)).isoformat(),
            "allocated_at": (NOW - timedelta(minutes=9, seconds=50)).isoformat(),
            "worker_started_at": (NOW - timedelta(minutes=9, seconds=40)).isoformat(),
            "worker_completed_at": (NOW - timedelta(minutes=5)).isoformat(),
            "worker_status": "COMPLETED",
            "worker_deadline": (NOW - timedelta(minutes=5)).isoformat(),
            "allocation_deadline": (NOW - timedelta(minutes=2)).isoformat(),
            "teardown_started_at": (NOW - timedelta(minutes=4)).isoformat(),
            "verified_absent_at": (NOW - timedelta(minutes=3)).isoformat(),
            "target_absent": True,
            "endpoint": "endpoint-1",
            "hardware": "Tesla T4",
            "observed_compute_units": "0.1",
            "observed_rate_cu_per_hour": "1.5",
        }
    ]
    outcome = budget.validate_settlement(proposal(), settled, grant(), NOW)
    assert outcome["allocation_count"] == 1
