from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from projects.action.operations import res834_a3_pilot_budget as old
from projects.action.operations import res834_a3_pilot_eval_budget as budget


def fixtures() -> tuple[datetime, bytes, dict[str, Any], dict[str, Any], dict[str, Any], bytes]:
    now = datetime(2026, 12, 4, 3, 0, tzinfo=UTC)
    source = {
        "schema": old.LEDGER_SCHEMA,
        "active": None,
        "prior": [
            {
                "requested_at": "2026-12-03T23:10:36+00:00",
                "allocated_at": "2026-12-03T23:10:47+00:00",
                "worker_started_at": "2026-12-03T23:10:47+00:00",
                "teardown_started_at": "2026-12-03T23:11:52+00:00",
                "verified_absent_at": "2026-12-03T23:12:02+00:00",
                "allocation_deadline": "2026-12-04T01:10:35+00:00",
                "worker_deadline": "2026-12-04T01:07:35+00:00",
                "target_absent": True,
                "hardware": "Tesla T4",
                "endpoint": "old-a",
                "observed_compute_units": "0",
                "observed_rate_cu_per_hour": "1.32",
                "worker_status": "FAILED",
                "worker_completed_at": "2026-12-03T23:11:52+00:00",
            },
            {
                "requested_at": "2026-12-04T00:28:59+00:00",
                "allocated_at": "2026-12-04T00:29:12+00:00",
                "worker_started_at": "2026-12-04T00:36:30+00:00",
                "teardown_started_at": "2026-12-04T00:56:59+00:00",
                "verified_absent_at": "2026-12-04T00:57:08+00:00",
                "allocation_deadline": "2026-12-04T02:27:31+00:00",
                "worker_deadline": "2026-12-04T02:24:31+00:00",
                "target_absent": True,
                "hardware": "Tesla T4",
                "endpoint": "old-b",
                "observed_compute_units": "0.53",
                "observed_rate_cu_per_hour": "1.32",
                "worker_status": "FAILED",
                "worker_completed_at": "2026-12-04T00:56:58+00:00",
            },
        ],
    }
    raw = json.dumps(source, separators=(",", ":")).encode()
    source_sha = __import__("hashlib").sha256(raw).hexdigest()
    proposal = {
        "schema": budget.SCHEMA,
        "status": "PROPOSED_NOT_AUTHORIZED",
        "decision_requested": "APPROVE_PILOT_EVAL_ONLY",
        "original_ledger_sha256": source_sha,
        "pricing_policy": {"planning_rate_cu_per_hour": "1.32"},
        "limits": {
            "maximum_allocation_seconds": 4500,
            "maximum_allocation_compute_units": "1.8",
            "maximum_allocations": 1,
            "maximum_aggregate_seconds": 7200,
            "maximum_aggregate_compute_units": "3",
            "teardown_reserve_seconds": 180,
            "billing_reserve_cu": "0.12",
            "maximum_grant_hours": 48,
        },
    }
    head = "a" * 40
    approval = "https://linear.app/alignerr-cmj/issue/RES-834/test#comment-11111111-1111-1111-1111-111111111111"
    grant = {
        "schema": budget.GRANT_SCHEMA,
        "decision": "APPROVE_PILOT_EVAL_ONLY",
        "proposal_sha256": hashlib.sha256(
            json.dumps(proposal, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "head": head,
        "original_ledger_sha256": source_sha,
        "owner_approval": approval,
        "issued_at": (now - timedelta(minutes=5)).isoformat(),
        "expires_at": (now + timedelta(hours=2)).isoformat(),
    }
    binding = {
        "head": head,
        "proposal_sha256": grant["proposal_sha256"],
        "approval": approval,
        "original_ledger_sha256": source_sha,
    }
    ledger = {
        "schema": budget.LEDGER_SCHEMA,
        "binding": binding,
        "prior": [],
        "active": {
            "observed_at": (now - timedelta(seconds=1)).isoformat(),
            "inventory_rows": [],
            "endpoint": None,
            "rate_cu_per_hour": "1.32",
            "balance_cu": "10",
        },
    }
    proposal_raw = json.dumps(proposal, sort_keys=True, separators=(",", ":")).encode()
    return now, raw, proposal, grant, ledger, proposal_raw


def test_eval_preflight_is_bound_to_exact_original_bytes_and_caps_window() -> None:
    now, raw, proposal, grant, ledger, proposal_raw = fixtures()
    result = budget.prelaunch_budget(proposal, ledger, raw, grant, now, proposal_raw)
    assert result["allocation_seconds"] <= 4500
    assert result["allocation_seconds"] - result["worker_seconds"] == 180
    with pytest.raises(ValueError, match="bytes differ"):
        budget.prelaunch_budget(proposal, ledger, raw + b" ", grant, now, proposal_raw)
    with pytest.raises(ValueError, match="parsed evaluation proposal"):
        budget.prelaunch_budget({**proposal, "workload": {}}, ledger, raw, grant, now, proposal_raw)
    grant["issued_at"] = now.isoformat()
    with pytest.raises(ValueError, match="fresh verified idle inventory"):
        budget.prelaunch_budget(proposal, ledger, raw, grant, now, proposal_raw)
    grant["issued_at"] = "2026-12-04T00:57:07+00:00"
    with pytest.raises(ValueError, match="prior teardown"):
        budget.prelaunch_budget(proposal, ledger, raw, grant, now, proposal_raw)


def test_eval_post_assignment_and_settlement_include_original_costs() -> None:
    now, raw, proposal, grant, ledger, proposal_raw = fixtures()
    ledger["active"] = {
        "hardware": "Tesla T4",
        "endpoint": "new-c",
        "inventory_rows": [{"endpoint": "new-c", "hardware": "Tesla T4", "status": "ACTIVE"}],
        "requested_at": (now - timedelta(seconds=30)).isoformat(),
        "allocated_at": (now - timedelta(seconds=20)).isoformat(),
        "worker_started_at": (now - timedelta(seconds=10)).isoformat(),
        "observed_at": now.isoformat(),
        "rate_cu_per_hour": "1.32",
        "balance_cu": "9",
        "balance_before_cu": "10",
    }
    result = budget.post_assignment_budget(proposal, ledger, raw, grant, now, proposal_raw)
    assert result["worker_seconds_remaining"] <= 4500 - 180
    assert Decimal(result["source_compute_units"]) > Decimal("0.64")
    ledger["active"] = None
    ledger["prior"] = [
        {
            "requested_at": (now - timedelta(seconds=200)).isoformat(),
            "allocated_at": (now - timedelta(seconds=190)).isoformat(),
            "worker_started_at": (now - timedelta(seconds=190)).isoformat(),
            "teardown_started_at": (now - timedelta(seconds=10)).isoformat(),
            "verified_absent_at": now.isoformat(),
            "allocation_deadline": (now + timedelta(seconds=4500)).isoformat(),
            "worker_deadline": (now + timedelta(seconds=4320)).isoformat(),
            "target_absent": True,
            "hardware": "Tesla T4",
            "endpoint": "new-c",
            "observed_compute_units": "1.32",
            "observed_rate_cu_per_hour": "1.32",
            "worker_status": "COMPLETED",
            "worker_completed_at": (now - timedelta(seconds=10)).isoformat(),
        }
    ]
    settled = budget.validate_settlement(proposal, ledger, raw, grant, now, proposal_raw)
    assert Decimal(settled["aggregate_seconds"]) > Decimal(settled["evaluation_seconds"])
    with pytest.raises(ValueError, match="outside"):
        budget.validate_settlement(
            proposal, ledger, raw, grant, now + timedelta(days=3), proposal_raw
        )


def test_eval_rejects_wrong_decision_source_and_gpu() -> None:
    now, raw, proposal, grant, ledger, proposal_raw = fixtures()
    with pytest.raises(ValueError, match="authorization"):
        budget.validate_grant(
            {**grant, "decision": "APPROVE_PILOT_ONLY"},
            grant["proposal_sha256"],
            grant["head"],
            grant["original_ledger_sha256"],
        )
    bad = json.loads(raw)
    bad["prior"][1]["endpoint"] = "old-a"
    with pytest.raises(ValueError, match="bytes differ"):
        budget.prelaunch_budget(
            proposal, ledger, json.dumps(bad).encode(), grant, now, proposal_raw
        )
