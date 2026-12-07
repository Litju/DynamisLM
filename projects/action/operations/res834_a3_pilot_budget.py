"""Pure operator-evidence budget checks for the RES-834 A3 pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from decimal import ROUND_FLOOR, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

SCHEMA = "RES834_A3_PILOT_PROPOSAL_V1"
GRANT_SCHEMA = "RES834_A3_PILOT_GRANT_V1"
LEDGER_SCHEMA = "RES834_A3_PILOT_LEDGER_V1"
MAX_EVIDENCE_AGE_SECONDS = 60
MAXIMUM_ALLOCATIONS = 2
MAXIMUM_AGGREGATE_SECONDS = 7200
MAXIMUM_AGGREGATE_CU = 3
TEARDOWN_RESERVE_SECONDS = 180
BILLING_RESERVE_CU = Decimal("0.12")
MAXIMUM_GRANT_HOURS = 48
LIMITS = {
    "maximum_allocations": MAXIMUM_ALLOCATIONS,
    "maximum_aggregate_seconds": MAXIMUM_AGGREGATE_SECONDS,
    "maximum_aggregate_compute_units": MAXIMUM_AGGREGATE_CU,
    "teardown_reserve_seconds": TEARDOWN_RESERVE_SECONDS,
    "billing_reserve_cu": "0.12",
    "maximum_grant_hours": MAXIMUM_GRANT_HOURS,
}


def _decimal(value: Any, name: str, *, positive: bool = False) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"invalid {name}")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"invalid {name}") from None
    if not result.is_finite() or result < 0 or (positive and result == 0):
        raise ValueError(f"invalid {name}")
    return result


def _time(value: Any, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"invalid {name}")
    try:
        result = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"invalid {name}") from None
    if result.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be UTC")
    return result.astimezone(UTC)


def validate_proposal(proposal: dict[str, Any]) -> None:
    limits = proposal.get("limits")
    expected = {key: value for key, value in LIMITS.items() if key != "billing_reserve_cu"}
    if (
        proposal.get("schema") != SCHEMA
        or proposal.get("status") != "PROPOSED_NOT_AUTHORIZED"
        or not re.fullmatch(r"[0-9a-f]{64}", str(proposal.get("preregistration_sha256", "")))
        or not re.fullmatch(r"[0-9a-f]{64}", str(proposal.get("inputs_sha256", "")))
        or not isinstance(limits, dict)
        or set(limits) != set(LIMITS)
        or any(
            type(limits.get(key)) is not int or limits[key] != value
            for key, value in expected.items()
        )
        or _decimal(limits.get("billing_reserve_cu"), "billing reserve") != BILLING_RESERVE_CU
        or proposal.get("pricing_policy", {}).get("planning_rate_cu_per_hour") != "1.32"
        or proposal.get("pricing_policy", {}).get(
            "allow_first_assignment_rate_discovery_if_idle_quote_unavailable"
        )
        is not True
    ):
        raise ValueError("pilot proposal differs from the frozen budget")


def validate_grant(grant: dict[str, Any], proposal_sha256: str, head: str) -> dict[str, str]:
    approval = grant.get("owner_approval")
    if (
        grant.get("schema") != GRANT_SCHEMA
        or grant.get("decision") != "APPROVE_PILOT_ONLY"
        or grant.get("proposal_sha256") != proposal_sha256
        or not isinstance(proposal_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", proposal_sha256) is None
        or not isinstance(head, str)
        or re.fullmatch(r"[0-9a-f]{40}", head) is None
        or grant.get("head") != head
        or not isinstance(approval, str)
        or re.fullmatch(
            r"https://linear\.app/alignerr-cmj/issue/RES-834/[a-z0-9-]+#comment-[0-9a-f-]{36}",
            approval,
        )
        is None
    ):
        raise ValueError("missing owner authorization for this pilot and head")
    issued, expires = (
        _time(grant.get("issued_at"), "grant issued_at"),
        _time(grant.get("expires_at"), "grant expires_at"),
    )
    if expires <= issued or expires > issued + timedelta(hours=MAXIMUM_GRANT_HOURS):
        raise ValueError("grant window exceeds the approved pilot scope")
    return {"head": head, "proposal_sha256": proposal_sha256, "approval": approval}


def _prior_cost(entry: dict[str, Any]) -> tuple[Decimal, Decimal]:
    requested = _time(entry.get("requested_at"), "prior requested_at")
    allocated = _time(entry.get("allocated_at"), "prior allocated_at")
    worker_started = _time(entry.get("worker_started_at"), "prior worker_started_at")
    teardown = _time(entry.get("teardown_started_at"), "prior teardown_started_at")
    absent = _time(entry.get("verified_absent_at"), "prior verified_absent_at")
    allocation_deadline = _time(entry.get("allocation_deadline"), "prior allocation_deadline")
    worker_deadline = _time(entry.get("worker_deadline"), "prior worker_deadline")
    status = entry.get("worker_status")
    worker_completed_value = entry.get("worker_completed_at")
    worker_completed = (
        None
        if status == "INTERRUPTED" and worker_completed_value is None
        else _time(worker_completed_value, "prior worker_completed_at")
    )
    if (
        status not in {"COMPLETED", "RESOURCE_LIMIT", "FAILED", "INTERRUPTED"}
        or not requested <= allocated <= worker_started <= teardown <= absent
        or (
            worker_completed is not None
            and not worker_started <= worker_completed <= min(worker_deadline, teardown)
        )
        or not worker_deadline + timedelta(seconds=TEARDOWN_RESERVE_SECONDS) <= allocation_deadline
        or absent > allocation_deadline
        or absent - requested > timedelta(seconds=MAXIMUM_AGGREGATE_SECONDS)
        or entry.get("target_absent") is not True
    ):
        raise ValueError("prior allocation is incomplete or lacks verified teardown")
    if (
        entry.get("hardware") != "Tesla T4"
        or not isinstance(entry.get("endpoint"), str)
        or not entry["endpoint"]
    ):
        raise ValueError("prior allocation hardware or endpoint is invalid")
    elapsed = Decimal(str((absent - requested).total_seconds()))
    debit = _decimal(entry.get("observed_compute_units"), "prior balance debit")
    rate = _decimal(entry.get("observed_rate_cu_per_hour"), "prior CU rate", positive=True)
    return elapsed, max(debit, elapsed * rate / Decimal(3600))


def _validate_binding(ledger: dict[str, Any], grant: dict[str, Any]) -> None:
    binding = {
        "head": grant["head"],
        "proposal_sha256": grant["proposal_sha256"],
        "approval": grant["owner_approval"],
    }
    if ledger.get("schema") != LEDGER_SCHEMA or ledger.get("binding") != binding:
        raise ValueError("pilot ledger is not bound to this grant")


def _settled_totals(
    prior: list[Any], next_requested: datetime | None = None
) -> tuple[Decimal, Decimal, set[str]]:
    seconds = Decimal(0)
    compute_units = Decimal(0)
    endpoints: set[str] = set()
    previous_absent = None
    if len(prior) > MAXIMUM_ALLOCATIONS:
        raise ValueError("pilot permits at most two allocations")
    for item in prior:
        if not isinstance(item, dict):
            raise ValueError("invalid prior pilot allocation")
        endpoint = item.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint or endpoint in endpoints:
            raise ValueError("pilot allocation endpoints must be unique")
        endpoints.add(endpoint)
        duration, cost = _prior_cost(item)
        requested = _time(item["requested_at"], "prior requested_at")
        absent = _time(item["verified_absent_at"], "prior verified_absent_at")
        if previous_absent is not None and requested < previous_absent:
            raise ValueError("pilot allocations must be consecutive after verified teardown")
        previous_absent = absent
        seconds += duration
        compute_units += cost
    if (
        next_requested is not None
        and previous_absent is not None
        and previous_absent > next_requested
    ):
        raise ValueError("prior allocation must be verified absent before the next request")
    return seconds, compute_units, endpoints


def prelaunch_budget(
    proposal: dict[str, Any], ledger: dict[str, Any], grant: dict[str, Any], now: datetime
) -> dict[str, Any]:
    """Check idle T4 inventory and a live rate/balance snapshot before a request."""
    validate_proposal(proposal)
    _validate_binding(ledger, grant)
    if now.tzinfo is None or now.utcoffset() != timedelta(0):
        raise ValueError("current time must be UTC")
    now = now.astimezone(UTC)
    issued, expires = (
        _time(grant["issued_at"], "grant issued_at"),
        _time(grant["expires_at"], "grant expires_at"),
    )
    prior = ledger.get("prior")
    active = ledger.get("active")
    if (
        not isinstance(prior, list)
        or len(prior) >= MAXIMUM_ALLOCATIONS
        or not isinstance(active, dict)
    ):
        raise ValueError("no pilot allocation slot remains")
    observed = _time(active.get("observed_at"), "inventory observed_at")
    if (
        not issued <= observed <= now < expires
        or (now - observed).total_seconds() > MAX_EVIDENCE_AGE_SECONDS
    ):
        raise ValueError("prelaunch inventory, balance or rate evidence is stale")
    inventory = active.get("inventory_rows")
    if not isinstance(inventory, list) or inventory:
        raise ValueError("prelaunch requires verified idle inventory with zero assignments")
    if active.get("endpoint") is not None:
        raise ValueError("no endpoint exists before an approved provider request")
    spent_seconds, spent_cu, endpoints = _settled_totals(prior)
    if prior and prior[0].get("worker_status") not in {"INTERRUPTED", "RESOURCE_LIMIT"}:
        raise ValueError("a second allocation requires interruption or resource limit")
    rate_basis = "AUTHENTICATED_LIVE_QUOTE"
    raw_rate = active.get("rate_cu_per_hour")
    if raw_rate is None and prior:
        raw_rate = prior[0].get("observed_rate_cu_per_hour")
        rate_basis = "PRIOR_OBSERVED_RATE"
    if raw_rate is None:
        raw_rate = proposal["pricing_policy"]["planning_rate_cu_per_hour"]
        rate_basis = "PLANNING_ONLY"
    rate = _decimal(raw_rate, "live or planning CU rate", positive=True)
    balance = _decimal(active.get("balance_cu"), "available CU balance")
    remaining_seconds = Decimal(MAXIMUM_AGGREGATE_SECONDS) - spent_seconds
    available_cu = min(Decimal(MAXIMUM_AGGREGATE_CU) - spent_cu, balance)
    available_cu -= BILLING_RESERVE_CU + (Decimal(TEARDOWN_RESERVE_SECONDS) * rate / Decimal(3600))
    seconds_by_cu = int(
        (available_cu * Decimal(3600) / rate).to_integral_value(rounding=ROUND_FLOOR)
    )
    allocation_seconds = min(
        int(remaining_seconds.to_integral_value(rounding=ROUND_FLOOR)),
        seconds_by_cu + TEARDOWN_RESERVE_SECONDS,
        int((expires - now).total_seconds()),
    )
    worker_seconds = allocation_seconds - TEARDOWN_RESERVE_SECONDS
    if available_cu <= 0 or worker_seconds <= 0:
        raise ValueError("remaining budget cannot cover an allocation and verified teardown")
    return {
        "binding": ledger["binding"],
        "allocation_deadline": now + timedelta(seconds=allocation_seconds),
        "worker_deadline": now + timedelta(seconds=worker_seconds),
        "allocation_seconds": allocation_seconds,
        "worker_seconds": worker_seconds,
        "prior_seconds": str(spent_seconds),
        "prior_compute_units": str(spent_cu),
        "available_compute_units": str(available_cu),
        "rate_basis": rate_basis,
        "observed_at": observed,
    }


def validate_settlement(
    proposal: dict[str, Any], ledger: dict[str, Any], grant: dict[str, Any], now: datetime
) -> dict[str, Any]:
    """Admit a result only after every allocation has verified teardown within the caps."""
    validate_proposal(proposal)
    _validate_binding(ledger, grant)
    if now.tzinfo is None or now.utcoffset() != timedelta(0):
        raise ValueError("current time must be UTC")
    prior = ledger.get("prior")
    if not isinstance(prior, list) or not prior:
        raise ValueError("pilot has no settled allocation evidence")
    issued, expires = (
        _time(grant["issued_at"], "grant issued_at"),
        _time(grant["expires_at"], "grant expires_at"),
    )
    total_seconds, total_cu, endpoints = _settled_totals(prior)
    if (
        len(prior) > MAXIMUM_ALLOCATIONS
        or total_seconds > MAXIMUM_AGGREGATE_SECONDS
        or total_cu > Decimal(MAXIMUM_AGGREGATE_CU)
        or ledger.get("active") is not None
        or now.astimezone(UTC)
        < max(_time(item["verified_absent_at"], "prior verified_absent_at") for item in prior)
        or any(
            _time(item["requested_at"], "prior requested_at") < issued
            or _time(item["verified_absent_at"], "prior verified_absent_at") > expires
            for item in prior
        )
    ):
        raise ValueError("pilot result is not settled within aggregate caps")
    return {
        "binding": ledger["binding"],
        "allocation_count": len(prior),
        "aggregate_seconds": str(total_seconds),
        "aggregate_compute_units": str(total_cu),
        "endpoints": sorted(endpoints),
        "settled_at": now.astimezone(UTC),
        "evidence_authority": "OPERATOR_SUPPLIED_PROVIDER_OBSERVATIONS",
    }


def post_assignment_budget(
    proposal: dict[str, Any], ledger: dict[str, Any], grant: dict[str, Any], now: datetime
) -> dict[str, Any]:
    """Recheck actual T4 assignment, startup debit and remaining budget before model work."""
    validate_proposal(proposal)
    _validate_binding(ledger, grant)
    if now.tzinfo is None or now.utcoffset() != timedelta(0):
        raise ValueError("current time must be UTC")
    now = now.astimezone(UTC)
    issued, expires = (
        _time(grant["issued_at"], "grant issued_at"),
        _time(grant["expires_at"], "grant expires_at"),
    )
    prior = ledger.get("prior")
    active = ledger.get("active")
    if not isinstance(prior, list) or len(prior) > 1 or not isinstance(active, dict):
        raise ValueError(
            "pilot ledger must contain at most one settled slot and one active assignment"
        )
    if not issued <= now < expires:
        raise ValueError("pilot grant is outside its approved time window")
    if active.get("hardware") != "Tesla T4":
        raise ValueError("pilot requires an assigned Tesla T4")
    endpoint = active.get("endpoint")
    if not isinstance(endpoint, str) or not endpoint:
        raise ValueError("active endpoint is missing")
    inventory = active.get("inventory_rows")
    if (
        not isinstance(inventory, list)
        or len(inventory) != 1
        or sum(
            isinstance(row, dict)
            and row.get("endpoint") == endpoint
            and row.get("hardware") == "Tesla T4"
            and row.get("status") == "ACTIVE"
            for row in inventory
        )
        != 1
    ):
        raise ValueError("active endpoint must appear exactly once in verified T4 inventory")
    inventory_endpoints = [row.get("endpoint") for row in inventory if isinstance(row, dict)]
    if len(inventory_endpoints) != len(inventory) or len(set(inventory_endpoints)) != len(
        inventory
    ):
        raise ValueError("verified inventory endpoints must be present and unique")
    if any(row.get("endpoint") == endpoint for row in prior if isinstance(row, dict)):
        raise ValueError("pilot allocation endpoint was already used")
    if prior and prior[0].get("worker_status") not in {"INTERRUPTED", "RESOURCE_LIMIT"}:
        raise ValueError("a second allocation requires interruption or resource limit")
    requested = _time(active.get("requested_at"), "active requested_at")
    allocated = _time(active.get("allocated_at"), "active allocated_at")
    observed = _time(active.get("observed_at"), "active observed_at")
    worker_started = _time(active.get("worker_started_at"), "active worker_started_at")
    if (
        not issued <= requested <= allocated <= worker_started <= observed <= now
        or (now - observed).total_seconds() > MAX_EVIDENCE_AGE_SECONDS
    ):
        raise ValueError("active allocation timestamps are inconsistent")
    rate = _decimal(active.get("rate_cu_per_hour"), "live CU rate", positive=True)
    balance = _decimal(active.get("balance_cu"), "available CU balance")
    balance_before = _decimal(active.get("balance_before_cu"), "pre-assignment CU balance")
    startup_debit = balance_before - balance
    if startup_debit < 0:
        raise ValueError("assignment increased the observed CU balance")
    spent_seconds, spent_cu, seen_endpoints = _settled_totals(prior, requested)
    active_elapsed = Decimal(str((now - requested).total_seconds()))
    remaining_time = Decimal(MAXIMUM_AGGREGATE_SECONDS) - spent_seconds - active_elapsed
    if remaining_time <= 0:
        raise ValueError("pilot aggregate time cap is exhausted")
    prior_cost = max(spent_cu, Decimal(0)) + startup_debit
    active_cost_so_far = active_elapsed * rate / Decimal(3600)
    reserve_cu = BILLING_RESERVE_CU + (Decimal(TEARDOWN_RESERVE_SECONDS) * rate / Decimal(3600))
    budget_cu = (
        min(
            Decimal(MAXIMUM_AGGREGATE_CU) - prior_cost - active_cost_so_far,
            balance,
        )
        - reserve_cu
    )
    if budget_cu <= 0:
        raise ValueError("pilot aggregate CU budget is exhausted")
    rate_seconds = int((budget_cu * Decimal(3600) / rate).to_integral_value(rounding=ROUND_FLOOR))
    worker_seconds = min(
        int(remaining_time.to_integral_value(rounding=ROUND_FLOOR)) - TEARDOWN_RESERVE_SECONDS,
        rate_seconds,
    )
    allocation_seconds = min(
        int(remaining_time.to_integral_value(rounding=ROUND_FLOOR)),
        rate_seconds + TEARDOWN_RESERVE_SECONDS,
    )
    allocation_deadline = min(now + timedelta(seconds=allocation_seconds), expires)
    worker_deadline = min(
        now + timedelta(seconds=worker_seconds),
        expires - timedelta(seconds=TEARDOWN_RESERVE_SECONDS),
    )
    if worker_seconds <= 0 or worker_deadline <= now:
        raise ValueError("remaining budget cannot cover work and verified teardown")
    return {
        "binding": ledger["binding"],
        "allocation_deadline": allocation_deadline,
        "worker_deadline": worker_deadline,
        "allocation_seconds_remaining": int((allocation_deadline - now).total_seconds()),
        "worker_seconds_remaining": int((worker_deadline - now).total_seconds()),
        "prior_compute_units": str(spent_cu),
        "startup_debit_compute_units": str(startup_debit),
        "remaining_compute_units": str(budget_cu),
        "observed_at": observed.isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prelaunch", "post-assignment", "settle"))
    parser.add_argument("--proposal", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--grant", required=True, type=Path)
    parser.add_argument("--head", required=True)
    parser.add_argument("--now", help="UTC ISO-8601 override for deterministic checking")
    args = parser.parse_args()
    proposal_bytes = args.proposal.read_bytes()
    proposal = json.loads(proposal_bytes)
    ledger = json.loads(args.ledger.read_text())
    grant = json.loads(args.grant.read_text())
    proposal_hash = hashlib.sha256(proposal_bytes).hexdigest()
    validate_grant(grant, proposal_hash, args.head)
    now = _time(args.now, "current time") if args.now else datetime.now(UTC)
    if args.action == "prelaunch":
        result = prelaunch_budget(proposal, ledger, grant, now)
    elif args.action == "post-assignment":
        result = post_assignment_budget(proposal, ledger, grant, now)
    else:
        result = validate_settlement(proposal, ledger, grant, now)
    print(
        json.dumps(
            result,
            default=lambda value: value.isoformat() if isinstance(value, datetime) else str(value),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
