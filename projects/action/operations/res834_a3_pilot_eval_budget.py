"""CPU-only budget checks for the separately authorized RES-834 evaluation window."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime, timedelta
from decimal import ROUND_FLOOR, Decimal
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.operations import res834_a3_pilot_budget as pilot

SCHEMA = "RES834_A3_PILOT_EVAL_PROPOSAL_V1"
GRANT_SCHEMA = "RES834_A3_PILOT_EVAL_GRANT_V1"
LEDGER_SCHEMA = "RES834_A3_PILOT_EVAL_LEDGER_V1"
MAX_SECONDS = 4500
MAX_CU = Decimal("1.8")
MAX_TOTAL_SECONDS = 7200
MAX_TOTAL_CU = Decimal("3")
TEARDOWN_SECONDS = 180
RESERVE_CU = Decimal("0.12")


def _original_totals(raw: bytes) -> tuple[Decimal, Decimal, set[str], datetime]:
    ledger = v3.json_object(raw.decode())
    rows = ledger.get("prior")
    if (
        ledger.get("schema") != pilot.LEDGER_SCHEMA
        or ledger.get("active") is not None
        or not isinstance(rows, list)
        or len(rows) != 2
    ):
        raise ValueError("original pilot must have exactly two settled allocations")
    seconds, cu, endpoints = pilot._settled_totals(rows)
    if seconds > MAX_TOTAL_SECONDS or cu > MAX_TOTAL_CU:
        raise ValueError("original pilot already exceeds cumulative caps")
    return seconds, cu, endpoints, pilot._time(rows[-1]["verified_absent_at"], "source absence")


def validate_proposal(proposal: dict[str, Any], original_sha256: str) -> None:
    limits = {
        "maximum_allocation_seconds": MAX_SECONDS,
        "maximum_allocation_compute_units": str(MAX_CU),
        "maximum_allocations": 1,
        "maximum_aggregate_seconds": MAX_TOTAL_SECONDS,
        "maximum_aggregate_compute_units": str(MAX_TOTAL_CU),
        "teardown_reserve_seconds": TEARDOWN_SECONDS,
        "billing_reserve_cu": str(RESERVE_CU),
        "maximum_grant_hours": 48,
    }
    if (
        proposal.get("schema") != SCHEMA
        or proposal.get("status") != "PROPOSED_NOT_AUTHORIZED"
        or proposal.get("decision_requested") != "APPROVE_PILOT_EVAL_ONLY"
        or proposal.get("original_ledger_sha256") != original_sha256
        or not re.fullmatch(r"[0-9a-f]{64}", original_sha256)
        or proposal.get("limits") != limits
        or proposal.get("pricing_policy", {}).get("planning_rate_cu_per_hour") != "1.32"
    ):
        raise ValueError("evaluation proposal differs from the frozen budget")


def validate_grant(
    grant: dict[str, Any], proposal_sha256: str, head: str, original_ledger_sha256: str
) -> dict[str, str]:
    approval = grant.get("owner_approval")
    if (
        grant.get("schema") != GRANT_SCHEMA
        or grant.get("decision") != "APPROVE_PILOT_EVAL_ONLY"
        or grant.get("proposal_sha256") != proposal_sha256
        or grant.get("head") != head
        or grant.get("original_ledger_sha256") != original_ledger_sha256
        or not isinstance(proposal_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", proposal_sha256) is None
        or not isinstance(head, str)
        or re.fullmatch(r"[0-9a-f]{40}", head) is None
        or not isinstance(approval, str)
        or re.fullmatch(
            r"https://linear\.app/alignerr-cmj/issue/RES-834/[a-z0-9-]+#comment-[0-9a-f-]{36}",
            approval,
        )
        is None
    ):
        raise ValueError("missing owner authorization for this evaluation and source")
    issued, expires = (
        pilot._time(grant.get("issued_at"), "grant issued_at"),
        pilot._time(grant.get("expires_at"), "grant expires_at"),
    )
    if expires <= issued or expires > issued + timedelta(hours=48):
        raise ValueError("grant window exceeds the evaluation scope")
    return {
        "head": head,
        "proposal_sha256": proposal_sha256,
        "original_ledger_sha256": original_ledger_sha256,
        "approval": approval,
    }


def _inputs(
    proposal: dict[str, Any],
    ledger: dict[str, Any],
    original_raw: bytes,
    grant: dict[str, Any],
    now: datetime,
    proposal_raw: bytes,
) -> tuple[datetime, dict[str, str], Decimal, Decimal, set[str], datetime, datetime]:
    if now.tzinfo is None or now.utcoffset() != timedelta(0):
        raise ValueError("current time must be UTC")
    if v3.json_object(proposal_raw.decode()) != proposal:
        raise ValueError("parsed evaluation proposal differs from the approved bytes")
    now = now.astimezone(UTC)
    original_sha = hashlib.sha256(original_raw).hexdigest()
    if proposal.get("original_ledger_sha256") != original_sha:
        raise ValueError("original settled ledger bytes differ from the proposal binding")
    validate_proposal(proposal, original_sha)
    head = grant.get("head")
    if not isinstance(head, str):
        raise ValueError("evaluation grant head is missing")
    binding = validate_grant(grant, hashlib.sha256(proposal_raw).hexdigest(), head, original_sha)
    expected_binding = {
        "head": binding["head"],
        "proposal_sha256": binding["proposal_sha256"],
        "approval": binding["approval"],
        "original_ledger_sha256": original_sha,
    }
    if ledger.get("schema") != LEDGER_SCHEMA or ledger.get("binding") != expected_binding:
        raise ValueError("evaluation ledger is not bound to this grant")
    source_seconds, source_cu, source_endpoints, source_absent = _original_totals(original_raw)
    issued, expires = (
        pilot._time(grant["issued_at"], "grant issued_at"),
        pilot._time(grant["expires_at"], "grant expires_at"),
    )
    if issued < source_absent:
        raise ValueError("evaluation requires prior teardown before grant issuance")
    if not issued <= now < expires:
        raise ValueError("evaluation grant is outside its approved time window")
    return now, binding, source_seconds, source_cu, source_endpoints, issued, expires


def prelaunch_budget(
    proposal: dict[str, Any],
    ledger: dict[str, Any],
    original_raw: bytes,
    grant: dict[str, Any],
    now: datetime,
    proposal_raw: bytes,
) -> dict[str, Any]:
    now, binding, source_seconds, source_cu, _endpoints, issued, expires = _inputs(
        proposal, ledger, original_raw, grant, now, proposal_raw
    )
    prior, active = ledger.get("prior"), ledger.get("active")
    if prior != [] or not isinstance(active, dict):
        raise ValueError("evaluation requires one unused allocation slot")
    observed = pilot._time(active.get("observed_at"), "inventory observed_at")
    if (
        not issued <= observed <= now
        or (now - observed).total_seconds() > pilot.MAX_EVIDENCE_AGE_SECONDS
        or active.get("inventory_rows") != []
        or active.get("endpoint") is not None
    ):
        raise ValueError("prelaunch requires fresh verified idle inventory")
    rate = pilot._decimal(
        active.get("rate_cu_per_hour") or proposal["pricing_policy"]["planning_rate_cu_per_hour"],
        "live or planning rate",
        positive=True,
    )
    balance = pilot._decimal(active.get("balance_cu"), "available CU balance")
    available_total_cu = MAX_TOTAL_CU - source_cu
    available_cu = (
        min(MAX_CU, available_total_cu, balance)
        - RESERVE_CU
        - Decimal(TEARDOWN_SECONDS) * rate / Decimal(3600)
    )
    seconds_by_cu = int((available_cu * 3600 / rate).to_integral_value(rounding=ROUND_FLOOR))
    allocation_seconds = min(
        MAX_SECONDS,
        MAX_TOTAL_SECONDS - int(source_seconds),
        seconds_by_cu + TEARDOWN_SECONDS,
        int((expires - now).total_seconds()),
    )
    worker_seconds = allocation_seconds - TEARDOWN_SECONDS
    if worker_seconds <= 0 or available_cu <= 0:
        raise ValueError("remaining evaluation budget cannot cover work and teardown")
    return {
        "binding": binding,
        "allocation_deadline": now + timedelta(seconds=allocation_seconds),
        "worker_deadline": now + timedelta(seconds=worker_seconds),
        "allocation_seconds": allocation_seconds,
        "worker_seconds": worker_seconds,
        "source_seconds": str(source_seconds),
        "source_compute_units": str(source_cu),
        "available_compute_units": str(available_cu),
        "observed_at": observed,
    }


def post_assignment_budget(
    proposal: dict[str, Any],
    ledger: dict[str, Any],
    original_raw: bytes,
    grant: dict[str, Any],
    now: datetime,
    proposal_raw: bytes,
) -> dict[str, Any]:
    now, binding, source_seconds, source_cu, endpoints, issued, expires = _inputs(
        proposal, ledger, original_raw, grant, now, proposal_raw
    )
    if ledger.get("prior") != [] or not isinstance(ledger.get("active"), dict):
        raise ValueError("evaluation ledger must contain one active assignment")
    active = ledger["active"]
    endpoint = active.get("endpoint")
    inventory = active.get("inventory_rows")
    if (
        active.get("hardware") != "Tesla T4"
        or not isinstance(endpoint, str)
        or not endpoint
        or endpoint in endpoints
        or not isinstance(inventory, list)
        or len(inventory) != 1
        or inventory[0] != {"endpoint": endpoint, "hardware": "Tesla T4", "status": "ACTIVE"}
    ):
        raise ValueError("active assignment must be a unique verified Tesla T4")
    requested, allocated, started, observed = [
        pilot._time(active.get(key), f"active {key}")
        for key in ("requested_at", "allocated_at", "worker_started_at", "observed_at")
    ]
    if (
        not issued <= requested <= allocated <= started <= observed <= now
        or (now - observed).total_seconds() > pilot.MAX_EVIDENCE_AGE_SECONDS
    ):
        raise ValueError("active assignment timestamps are inconsistent or stale")
    rate = pilot._decimal(active.get("rate_cu_per_hour"), "live rate", positive=True)
    balance = pilot._decimal(active.get("balance_cu"), "balance")
    debit = pilot._decimal(active.get("balance_before_cu"), "prior balance") - balance
    if debit < 0:
        raise ValueError("assignment increased observed balance")
    elapsed = Decimal(str((now - requested).total_seconds()))
    remaining_time = (
        min(Decimal(MAX_SECONDS), Decimal(MAX_TOTAL_SECONDS) - source_seconds) - elapsed
    )
    charge_so_far = debit + elapsed * rate / Decimal(3600)
    available_cu = (
        min(MAX_CU - charge_so_far, MAX_TOTAL_CU - source_cu - charge_so_far, balance)
        - RESERVE_CU
        - Decimal(TEARDOWN_SECONDS) * rate / Decimal(3600)
    )
    worker_seconds = min(
        int(remaining_time) - TEARDOWN_SECONDS,
        int((available_cu * 3600 / rate).to_integral_value(rounding=ROUND_FLOOR)),
    )
    if remaining_time <= TEARDOWN_SECONDS or available_cu <= 0 or worker_seconds <= 0:
        raise ValueError("remaining evaluation budget cannot cover work and teardown")
    worker_deadline = min(
        now + timedelta(seconds=worker_seconds), expires - timedelta(seconds=TEARDOWN_SECONDS)
    )
    if worker_deadline <= now:
        raise ValueError("evaluation grant expires before work and teardown can finish")
    return {
        "binding": binding,
        "allocation_deadline": worker_deadline + timedelta(seconds=TEARDOWN_SECONDS),
        "worker_deadline": worker_deadline,
        "worker_seconds_remaining": int((worker_deadline - now).total_seconds()),
        "source_seconds": str(source_seconds),
        "source_compute_units": str(source_cu),
        "startup_debit_compute_units": str(debit),
        "remaining_compute_units": str(available_cu),
        "observed_at": observed.isoformat(),
    }


def validate_settlement(
    proposal: dict[str, Any],
    ledger: dict[str, Any],
    original_raw: bytes,
    grant: dict[str, Any],
    now: datetime,
    proposal_raw: bytes,
) -> dict[str, Any]:
    now, binding, source_seconds, source_cu, endpoints, issued, expires = _inputs(
        proposal, ledger, original_raw, grant, now, proposal_raw
    )
    prior = ledger.get("prior")
    if not isinstance(prior, list) or len(prior) != 1 or ledger.get("active") is not None:
        raise ValueError("evaluation must have exactly one settled allocation")
    duration, charge = pilot._prior_cost(prior[0])
    row = prior[0]
    endpoint = row.get("endpoint")
    if (
        endpoint in endpoints
        or source_seconds + duration > MAX_TOTAL_SECONDS
        or source_cu + charge > MAX_TOTAL_CU
        or duration > MAX_SECONDS
        or charge > MAX_CU
        or _time(row.get("requested_at"), "requested_at") < issued
        or _time(row.get("verified_absent_at"), "verified_absent_at") > min(expires, now)
    ):
        raise ValueError("evaluation settlement exceeds source-bound budget or window")
    return {
        "binding": binding,
        "allocation_count": 1,
        "aggregate_seconds": str(source_seconds + duration),
        "aggregate_compute_units": str(source_cu + charge),
        "evaluation_seconds": str(duration),
        "evaluation_compute_units": str(charge),
        "settled_at": now,
        "evidence_authority": "OPERATOR_SUPPLIED_PROVIDER_OBSERVATIONS",
    }


_time = pilot._time
