"""Bind the A3 optimizer schedule and account for exact token exposure."""

from __future__ import annotations

import math
import re
import subprocess
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.inference.a03_model_core import digest
from projects.action.operations import res834_a3_data as data
from projects.action.training import a02_v3_training as fit

SPEC = v3.ROOT / "projects/action/experiments/a3/spec-v1.json"
PROPOSAL = SPEC.parent / "calibration-proposal-v1.json"
A100_PROPOSAL = SPEC.parent / "calibration-proposal-a100-v1.json"


def timestamp(raw: str) -> datetime:
    date = datetime.fromisoformat(raw)
    if date.utcoffset() != timedelta(0):
        raise ValueError("authorization and allocation timestamps must be UTC")
    return date


def calibration_binding(grant: dict[str, Any], proposal_hash: str, head: str) -> dict[str, str]:
    approval = grant.get("owner_approval")
    if (
        grant.get("schema") != "RES834_OWNER_CALIBRATION_GRANT_V1"
        or grant.get("decision") != "APPROVE_CALIBRATION_ONLY"
        or grant.get("proposal_sha256") != proposal_hash
        or re.fullmatch(r"[0-9a-f]{40}", head) is None
        or grant.get("head") != head
        or not isinstance(approval, str)
        or re.fullmatch(
            r"https://linear\.app/alignerr-cmj/issue/RES-834/[a-z0-9-]+#comment-[0-9a-f-]{36}",
            approval,
        )
        is None
    ):
        raise ValueError("missing owner authorization for this calibration and head")
    return {"head": head, "proposal_sha256": proposal_hash, "approval": approval}


def specification() -> dict[str, Any]:
    spec = v3.json_object(SPEC.read_text())
    if spec["dataset_manifest_sha256"] != digest(data.MANIFEST):
        raise ValueError("A3 specification is bound to another corpus")
    return spec


def calibration_proposal(proposal_hash: str) -> tuple[dict[str, Any], str]:
    settings = specification()
    for path, gpu in ((PROPOSAL, "Tesla T4"), (A100_PROPOSAL, "A100")):
        blob = path.read_bytes()
        if v3.sha256(blob) != proposal_hash:
            continue
        proposal = v3.json_object(blob.decode())
        if (
            proposal["specification_sha256"] != digest(SPEC)
            or proposal["exposure_sha256"] != digest(SPEC.with_name("exposures-v1.json"))
            or proposal["request_limits"] != {**settings["calibration"], "gpu": gpu}
        ):
            raise ValueError("calibration proposal differs from the frozen specification")
        return proposal, gpu
    raise ValueError("unknown calibration proposal SHA-256")


def accelerator_matches(expected: str, observed: str) -> bool:
    return re.search(rf"\b{re.escape(expected.split()[-1])}\b", observed) is not None


def a100_allocation_seconds(
    proposal: dict[str, Any], rate_cu_per_hour: float, spent_cu: float, phase: str
) -> int:
    if phase not in {"reference", "resume"}:
        raise ValueError("unknown calibration phase")
    limits = proposal["request_limits"]
    policy = proposal["a100_rate_policy"]
    remaining = seconds(limits["maximum_aggregate_compute_units"]) - seconds(spent_cu)
    remaining -= seconds(policy["aggregate_billing_reserve_cu"])
    allocations = int(limits["allocations"]) if phase == "reference" else 1
    time_cap = math.floor(remaining * 3600 / seconds(rate_cu_per_hour, positive=True) / allocations)
    limit = min(int(limits["maximum_minutes_per_allocation"]) * 60, time_cap)
    if limit <= policy["teardown_reserve_seconds"]:
        raise ValueError("A100 remaining CU cannot cover teardown and calibration")
    return limit


def fit_spec(schema: str, fraction: int, *, calibration: bool = False) -> dict[str, Any]:
    spec = specification()
    if schema not in data.SCHEMAS or fraction not in spec["learning_curve_fractions"]:
        raise ValueError("unknown schema or TRAIN fraction")
    inherited = fit.specification()
    if any(inherited["adaptation"][field] != spec[field] for field in ("lora", "optimizer")):
        raise ValueError("historical optimizer or LoRA settings drifted")
    revision = inherited["base_model"]["revision"]
    if revision != spec["base_revision"]:
        raise ValueError("historical foundation revision drifted")
    return {
        **inherited,
        "schema": "RES834_A3_TRAINING_V1",
        "training": {
            "split": "TRAIN",
            "target_schema": schema,
            "fraction": fraction,
            "manifest_sha256": spec["dataset_manifest_sha256"],
        },
        "checkpoint_interval_steps": 1 if calibration else inherited["checkpoint_interval_steps"],
    }


def subset(rows: list[dict[str, Any]], fraction: int) -> list[int]:
    if fraction not in (25, 50, 100) or any(row["split"] != "TRAIN" for row in rows):
        raise ValueError("learning curves use only frozen TRAIN clusters")
    grouped: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[row["scenario_id"]].append(i)
    selected = []
    for cluster in sorted(grouped, key=lambda k: (v3.sha256(f"RES834:541:{k}".encode()), k)):
        selected.extend(grouped[cluster])
        if len(selected) >= math.ceil(len(rows) * fraction / 100):
            break
    return sorted(selected)


def schedule(
    examples: Sequence[fit.TokenExample],
    spec: dict[str, Any],
) -> list[dict[str, int]]:
    return [
        {
            "examples": len(batch),
            "input_tokens": sum(len(examples[i].ids) - 1 for i in batch),
            "target_tokens": sum(len(examples[i].ids) - examples[i].start for i in batch),
        }
        for batch in fit.batches(examples, spec)
    ]


def exposure(steps: list[dict[str, int]]) -> dict[str, int]:
    return {
        "steps": len(steps),
        **{
            key: sum(step[key] for step in steps)
            for key in (
                "examples",
                "input_tokens",
                "target_tokens",
            )
        },
    }


def target_prefix(steps: list[dict[str, int]], budget: int) -> int:
    total = 0
    for i, step in enumerate(steps):
        total += step["target_tokens"]
        if total > budget:
            return i
    return len(steps)


def checkpoints(steps: list[dict[str, int]], matched_steps: int, matched_targets: int) -> list[int]:
    total = len(steps)
    return sorted(
        {
            math.ceil(total / 4),
            math.ceil(total / 2),
            total,
            matched_steps,
            target_prefix(steps, matched_targets),
        }
        - {0}
    )


def chosen_shots(rows: list[dict[str, Any]]) -> list[str]:
    ids: list[str] = []
    for analysis in ("SCALAR_ABSOLUTE_CHANGE", "SCALAR_RELATIVE_CHANGE", v3.NONE):
        ids.append(
            next(
                row["example_id"]
                for row in rows
                if row["split"] == "TRAIN"
                and row["gold_action"]["analysis_class"] == analysis
                and (
                    analysis != "SCALAR_ABSOLUTE_CHANGE"
                    or row["runtime"]["outcome"] == "GROUNDED_RESULT"
                )
            )
        )
    return ids


def totals(root: Path, tokenizer: Any) -> dict[str, Any]:
    plans: dict[str, list[dict[str, int]]] = {}
    report: dict[str, Any] = {}
    base_rows: list[dict[str, Any]] = []
    for schema in data.SCHEMAS:
        examples, rows = data.examples(root, tokenizer, schema)
        if base_rows and [r["example_id"] for r in rows] != [r["example_id"] for r in base_rows]:
            raise ValueError("schema arms have different ordered samples")
        base_rows = rows
        for fraction in (25, 50, 100):
            indices = subset(rows, fraction)
            selected = [examples[i] for i in indices]
            steps = schedule(selected, fit_spec(schema, fraction))
            if fraction == 100:
                plans[schema] = steps
            report[f"{schema}:{fraction}"] = {
                "unique_examples": len(selected),
                "scenario_clusters": len({rows[i]["scenario_id"] for i in indices}),
                "selected_ids_sha256": v3.sha256(v3.canonical([e.id for e in selected]).encode()),
                "tokens_sha256": v3.sha256(
                    v3.canonical([[e.id, e.start, e.ids] for e in selected]).encode()
                ),
                "totals": exposure(steps),
                "first_four_steps": steps[:4],
            }
    steps_cap = min(len(steps) for steps in plans.values())
    target_cap = min(exposure(steps)["target_tokens"] for steps in plans.values())
    comparisons = {
        schema: {
            "evaluation_cursors": checkpoints(steps, steps_cap, target_cap),
            "equal_optimizer_steps": exposure(steps[:steps_cap]),
            "target_budget_prefix": exposure(steps[: target_prefix(steps, target_cap)]),
        }
        for schema, steps in plans.items()
    }
    return {
        "schedules": report,
        "matched_prefixes": comparisons,
        "target_ceiling": target_cap,
        "three_shot_train_ids": chosen_shots(base_rows),
    }


def seconds(value: Any, *, positive: bool = False) -> float:
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError("missing or invalid timing measurement")
    return float(value)


def sha256_value(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def lifecycle_timings(
    reference: dict[str, Any],
    resumed: dict[str, Any],
    lifecycle: dict[str, Any],
    grant: dict[str, Any],
    proposal: dict[str, Any],
    expected_gpu: str,
    reported_rate: float,
) -> dict[str, dict[str, float]]:
    if lifecycle.get("binding") != reference["binding"]:
        raise ValueError("provider lifecycle does not bind this calibration")
    issued, expires = timestamp(grant["issued_at"]), timestamp(grant["expires_at"])
    out: dict[str, dict[str, float]] = {}
    last_absent = None
    for receipt in (reference, resumed):
        phase = receipt["phase"]
        observed = lifecycle[phase]
        allocated = timestamp(observed["allocated_at"])
        started = timestamp(receipt["worker_started_at"])
        completed = timestamp(receipt["worker_completed_at"])
        teardown = timestamp(observed["teardown_started_at"])
        absent = timestamp(observed["verified_absent_at"])
        limit = proposal["request_limits"]["maximum_minutes_per_allocation"] * 60
        if expected_gpu == "A100":
            rate_limit = receipt["rate_limit"]
            limit = a100_allocation_seconds(proposal, reported_rate, rate_limit["spent_cu"], phase)
            reserve = proposal["a100_rate_policy"]["teardown_reserve_seconds"]
            if (
                rate_limit["observed_cu_per_hour"] != reported_rate
                or rate_limit["allocation_seconds"] != limit
                or completed
                > min(allocated + timedelta(seconds=limit), expires) - timedelta(seconds=reserve)
            ):
                raise ValueError("A100 reported rate and allocation limit differ from the receipt")
            if phase == "resume":
                startup = Fraction(str(reference["rate_limit"]["spent_cu"]))
                elapsed = Fraction(str(out["reference"]["total_allocation_seconds"]))
                billed = Fraction(
                    str(seconds(lifecycle["reference"].get("observed_compute_units", 0)))
                )
                floor = max(startup + elapsed * Fraction(str(reported_rate)) / 3600, billed)
                if Fraction(str(rate_limit["spent_cu"])) < floor:
                    raise ValueError("A100 resume spending omits verified reference consumption")
        if (
            observed.get("target_absent") is not True
            or allocated != timestamp(receipt["allocated_at"])
            or not issued <= allocated <= started <= completed <= teardown <= absent <= expires
            or expires > issued + timedelta(hours=48)
            or absent - allocated > timedelta(seconds=limit)
            or (last_absent is not None and allocated < last_absent)
        ):
            raise ValueError("invalid or unverified allocation and teardown evidence")
        last_absent = absent
        out[phase] = {
            "allocation_and_provisioning_seconds": (started - allocated).total_seconds(),
            "worker_seconds": (completed - started).total_seconds(),
            "post_worker_handoff_seconds": (teardown - completed).total_seconds(),
            "teardown_seconds": (absent - teardown).total_seconds(),
            "total_allocation_seconds": (absent - allocated).total_seconds(),
        }
    return out


def checkpoint_schedule(
    total: int, interval: int, candidates: list[int], boundaries: list[int]
) -> dict[str, list[int]]:
    if (
        not isinstance(boundaries, list)
        or any(type(cursor) is not int or not 0 < cursor < total for cursor in boundaries)
        or boundaries != sorted(set(boundaries))
    ):
        raise ValueError("session boundaries must be increasing, interior optimizer cursors")
    ends = [*boundaries, total]
    periodic = list(range(interval, total, interval))
    regular = set(periodic) | set(candidates) | {total}
    return {
        "periodic_save_cursors": periodic,
        "evaluation_checkpoint_cursors": candidates,
        "session_end_cursors": ends,
        # The existing engine saves once more on each stop, even at a cursor already saved.
        "serialization_cursors": [0, *sorted([*regular, *ends])],
        "drive_transfer_cursors": sorted(set(candidates) | set(ends)),
    }


def evaluation_envelope(
    planned: dict[str, Any], timings: dict[str, Any], rate: float, multiplier: float
) -> dict[str, Any]:
    rows = planned["custody"]["rows"]
    dev, ood = rows["dev"], rows["dev-ood"]
    candidates = planned["matched_prefixes"]
    dev_checks = sum(len(candidates[schema]["evaluation_cursors"]) for schema in data.SCHEMAS)
    subset_checks = len(data.SCHEMAS) * (len(specification()["learning_curve_fractions"]) - 1)
    arc = specification()["capability_probe"]
    # The capability probe pins a physical range, including both endpoints.
    first, last = arc["rows"].split()[3:6:2]
    arc_rows = int(last) - int(first) + 1
    workloads = {
        "baseline": {
            "m0_zero_dev_generations": dev * 2,
            "m0_three_dev_generations": dev * 2,
            "m1_dev_generations": dev * 2,
        },
        "checkpoint_selection": {
            "full_data_dev_generations": dev * 2 * dev_checks,
            "full_data_dev_loss_examples": dev * dev_checks,
        },
        "learning_curve": {
            "subset_dev_generations": dev * 2 * subset_checks,
            "subset_dev_loss_examples": dev * subset_checks,
        },
        "terminal": {
            "m0_zero_dev_ood_generations": ood * 2,
            "m0_three_dev_ood_generations": ood * 2,
            "m1_dev_ood_generations": ood * 2,
            "selected_dev_ood_generations": ood * 2,
            "arc_baseline_questions": arc_rows,
            "arc_selected_questions": arc_rows,
        },
    }
    if timings.keys() - {name for items in workloads.values() for name in items}:
        raise ValueError("unknown evaluation timing workload")
    out: dict[str, Any] = {}
    for group, items in workloads.items():
        costs: dict[str, Any] = {}
        for name, units in items.items():
            timing = timings.get(name)
            duration = None
            if timing is not None:
                duration = multiplier * (
                    units * seconds(timing["seconds_per_unit"], positive=True)
                    + seconds(timing["fixed_seconds"])
                )
            costs[name] = {
                "units": units,
                "seconds_projected": duration,
                "cu_projected": None if duration is None else duration * rate / 3600,
            }
        complete = all(item["seconds_projected"] is not None for item in costs.values())
        out[group] = {
            "workloads": costs,
            "status": "EXTRAPOLATED_FROM_EVALUATION_TIMINGS" if complete else "UNMEASURED",
            "cu_projected": sum(item["cu_projected"] for item in costs.values())
            if complete
            else None,
        }
    out["baseline"]["cpu_workloads"] = {
        "dev_examples_per_control": dev,
        "controls": ["a2-retrieval", "per-field-nb"],
        "gpu_cu": 0,
    }
    out["learning_curve"]["full_data_endpoints_reused_from_selection"] = len(data.SCHEMAS)
    return out


def measured_envelope(
    reference: dict[str, Any],
    resumed: dict[str, Any],
    planned: dict[str, Any],
    *,
    cu_per_hour: float,
    session_boundaries: dict[str, list[int]],
    lifecycle: dict[str, Any],
    grant: dict[str, Any],
    expected_head: str,
    evaluation_timings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reported_rate = seconds(cu_per_hour, positive=True)
    proposal_hash = grant["proposal_sha256"]
    proposal, gpu = calibration_proposal(proposal_hash)
    receipts = (reference, resumed)
    if (
        any(receipt.get("status") != "COMPLETED" for receipt in receipts)
        or reference["binding"] != resumed["binding"]
        or (reference["phase"], resumed["phase"]) != ("reference", "resume")
        or not all(receipt["boot_id"] for receipt in receipts)
        or reference["boot_id"] == resumed["boot_id"]
        or reference["accelerator"] != resumed["accelerator"]
        or not accelerator_matches(gpu, reference["accelerator"]["name"])
        or any(set(receipt["reports"]) != set(data.SCHEMAS) for receipt in receipts)
    ):
        raise ValueError("need matching completed receipts from two distinct runtimes")
    if gpu == "A100" and any(
        receipt["accelerator"].get("compute_capability") != [8, 0]
        or type(receipt["accelerator"].get("total_memory_bytes")) is not int
        or receipt["accelerator"]["total_memory_bytes"] < 35 * 1024**3
        for receipt in receipts
    ):
        raise ValueError("incomplete or invalid A100 capability and VRAM evidence")
    exposure_bytes = (SPEC.parent / "exposures-v1.json").read_bytes()
    if (
        proposal["specification_sha256"] != digest(SPEC)
        or proposal["exposure_sha256"] != v3.sha256(exposure_bytes)
        or planned != v3.json_object(exposure_bytes.decode())
    ):
        raise ValueError("projection must bind the sealed proposal and plan")
    if reference["binding"] != calibration_binding(grant, proposal_hash, expected_head):
        raise ValueError("receipts must bind the approved source head, grant and sealed proposal")
    lifecycle_costs = lifecycle_timings(
        reference, resumed, lifecycle, grant, proposal, gpu, reported_rate
    )
    settings = specification()
    budget = proposal["request_limits"]
    observed_cu = seconds(lifecycle.get("observed_compute_units"))
    allocation_seconds = seconds(
        sum(phase["total_allocation_seconds"] for phase in lifecycle_costs.values()),
        positive=True,
    )
    elapsed_cu = reported_rate * allocation_seconds / 3600
    if max(observed_cu, elapsed_cu) > budget["maximum_aggregate_compute_units"]:
        raise ValueError("calibration exceeds the approved aggregate compute-unit cap")
    rate = max(reported_rate, observed_cu * 3600 / allocation_seconds)
    policy = settings["envelope_policy"]
    fractions = settings["learning_curve_fractions"]
    if set(session_boundaries) != {
        f"{schema}:{fraction}" for schema in data.SCHEMAS for fraction in fractions
    }:
        raise ValueError(
            "need explicitly planned session boundaries for all six training schedules"
        )
    multiplier = policy["time_multiplier"]
    training: dict[str, Any] = {}
    calibration: dict[str, Any] = {}
    observed_work = {
        receipt["phase"]: seconds(receipt["runtime_initialization_seconds"])
        + seconds(receipt["snapshot_and_tokenizer_load_seconds"])
        for receipt in receipts
    }
    seen_digests: set[str] = set()
    for schema in data.SCHEMAS:
        before, after = (receipt["reports"][schema] for receipt in receipts)
        first = planned["schedules"][f"{schema}:100"]["first_four_steps"]
        cumulative_loss = before.get("loss_sum")
        if (
            after.get("reference_resume_parity_passed") is not True
            or after.get("resume_differences") != {}
            or type(cumulative_loss) not in (int, float)
            or not math.isfinite(cumulative_loss)
            or cumulative_loss < 0
            or cumulative_loss != after.get("loss_sum")
            or any(
                not sha256_value(before.get(key)) or before[key] != after.get(key)
                for key in ("adapter_fingerprint", "data_order_sha256")
            )
            or any(
                record["status"] != "COMPLETED"
                or record.get("target_schema") != schema
                or record["next_step"] != 4
                or record["target_tokens"] != exposure(first)["target_tokens"]
                or record["steps_this_session"] != len(expected_steps)
                or [event["step"] for event in record["step_events"]] != expected_steps
                or record["exposure"] != exposure(first[start - 1 :])
                for record, expected_steps, start in ((before, [1, 2, 3, 4], 1), (after, [3, 4], 3))
            )
        ):
            raise ValueError(
                "calibration needs exact exposure, completed cohorts and resume parity"
            )
        tokens = [step["input_tokens"] for step in [*first, *first[2:]]]
        step_times = [
            seconds(event["seconds"], positive=True)
            for record in (before, after)
            for event in record["step_events"]
        ]
        before_saves, after_saves = (record["serialization_events"] for record in (before, after))
        before_transfers, after_transfers = (record["drive_events"] for record in (before, after))
        if (
            [event["cursor"] for event in before_saves] != [0, 1, 2, 3, 4, 4]
            or [event["cursor"] for event in after_saves] != [3, 4, 4]
            or [event["cursor"] for event in before_transfers] != [2, 4]
            or [event["cursor"] for event in after_transfers] != [4]
        ):
            raise ValueError("missing exact per-event serialization or transfer timings")
        checkpoint_hashes = [
            before.get("resume_checkpoint_sha256"),
            before.get("final_checkpoint_sha256"),
            after.get("final_checkpoint_sha256"),
        ]
        if (
            not all(sha256_value(value) for value in checkpoint_hashes)
            or checkpoint_hashes[0] in checkpoint_hashes[1:]
            or after.get("restored_checkpoint_sha256") != checkpoint_hashes[0]
            or after.get("reference_checkpoint_sha256") != checkpoint_hashes[1]
            or [before.get("checkpoint_sha256"), after.get("checkpoint_sha256")]
            != checkpoint_hashes[1:]
            or [event.get("sha256") for event in [*before_transfers, *after_transfers]]
            != checkpoint_hashes
        ):
            raise ValueError("missing or inconsistent verified checkpoint digests")
        if seen_digests.intersection(checkpoint_hashes):
            raise ValueError("verified checkpoint digests cannot be shared across schemas")
        seen_digests.update(checkpoint_hashes)
        initialization = seconds(before_saves[0]["seconds"])
        serialization = max(
            seconds(event["seconds"]) for event in [*before_saves[1:], *after_saves]
        )
        transfer = max(
            seconds(event["write_seconds"]) + seconds(event["readback_seconds"])
            for event in [*before_transfers, *after_transfers]
        )
        restore = seconds(after["checkpoint_read_seconds"]) + seconds(
            after["optimizer_restore_seconds"]
        )
        setup = [
            {
                "allocation_and_provisioning": lifecycle_costs[receipt["phase"]][
                    "allocation_and_provisioning_seconds"
                ],
                "teardown": lifecycle_costs[receipt["phase"]]["teardown_seconds"],
                "post_worker_handoff": lifecycle_costs[receipt["phase"]][
                    "post_worker_handoff_seconds"
                ],
                "runtime_initialization": seconds(receipt["runtime_initialization_seconds"]),
                "snapshot_and_tokenizer_load": seconds(
                    receipt["snapshot_and_tokenizer_load_seconds"]
                ),
                "dataset_verification_and_tokenization": seconds(record["dataset_seconds"]),
                "model_load": seconds(record["model_load_seconds"]),
                "adapter_attach": seconds(record["adapter_attach_seconds"]),
                "training_engine_overhead": seconds(record["training_engine_overhead_seconds"]),
            }
            for receipt, record in zip(receipts, (before, after), strict=True)
        ]
        for receipt, record, startup in zip(receipts, (before, after), setup, strict=True):
            phase = receipt["phase"]
            observed_work[phase] += (
                startup["dataset_verification_and_tokenization"]
                + startup["model_load"]
                + startup["adapter_attach"]
                + startup["training_engine_overhead"]
                + sum(seconds(event["seconds"], positive=True) for event in record["step_events"])
                + sum(seconds(event["seconds"]) for event in record["serialization_events"])
                + sum(
                    seconds(event["write_seconds"]) + seconds(event["readback_seconds"])
                    for event in record["drive_events"]
                )
                + seconds(record["calibration_journal_seconds"])
                + (restore if phase == "resume" else 0.0)
            )
        calibration[schema] = {
            "observed_updates_per_second": len(step_times) / sum(step_times),
            "observed_input_tokens_per_second": sum(tokens) / sum(step_times),
            "peak_allocated_bytes": max(
                record["peak_allocated_bytes"] for record in (before, after)
            ),
            "peak_reserved_bytes": max(record["peak_reserved_bytes"] for record in (before, after)),
            "initial_serialization_seconds": initialization,
            "optimizer_checkpoint_serialization_seconds_per_event": serialization,
            "drive_transfer_and_readback_seconds_per_event": transfer,
            "checkpoint_restore_seconds_per_event": restore,
        }
        for fraction in fractions:
            name = f"{schema}:{fraction}"
            total = planned["schedules"][name]["totals"]
            candidates = (
                planned["matched_prefixes"][schema]["evaluation_cursors"]
                if fraction == 100
                else [total["steps"]]
            )
            schedule = checkpoint_schedule(
                total["steps"],
                policy["checkpoint_interval_steps"],
                candidates,
                session_boundaries[name],
            )
            resumes = len(schedule["session_end_cursors"]) - 1
            costs = {key: setup[0][key] + resumes * setup[1][key] for key in setup[0]}
            costs.update(
                optimizer_updates=max(
                    max(step_times) * total["steps"],
                    max(t / n for t, n in zip(step_times, tokens, strict=True))
                    * total["input_tokens"],
                ),
                checkpoint_initialization=initialization,
                checkpoint_serialization=(len(schedule["serialization_cursors"]) - 1)
                * serialization,
                drive_publication_and_readback=len(schedule["drive_transfer_cursors"]) * transfer,
                checkpoint_restore=resumes * restore,
            )
            projected = multiplier * sum(costs.values())
            training[name] = {
                "planned": total,
                "checkpoints": schedule,
                "seconds_before_planning_multiplier": costs,
                "seconds_projected": projected,
                "cu_projected": projected * rate / 3600,
            }
    for phase, measured_seconds in observed_work.items():
        # Intervals use a monotonic clock. The operator window uses UTC timestamps.
        if measured_seconds > lifecycle_costs[phase]["worker_seconds"] + 0.1:
            raise ValueError("timed events exceed the recorded worker window")
    return {
        "estimate_basis": (
            f"Extrapolated from the initial four-update {gpu} window and cursor-2 resume"
        ),
        "planning_multiplier": multiplier,
        "observed_rate_cu_per_hour": reported_rate,
        "projection_rate_cu_per_hour": rate,
        "observed_calibration_compute_units": observed_cu,
        "elapsed_rate_calibration_compute_units": elapsed_cu,
        "observed_lifecycle": lifecycle_costs,
        "calibration": calibration,
        "training": training,
        "evaluation": evaluation_envelope(planned, evaluation_timings or {}, rate, multiplier),
    }


def main() -> None:
    import argparse

    from projects.action.operations.a02_v3_preflight import load_pinned_tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    preflight = commands.add_parser("preflight")
    for name in ("dataset", "e_archive", "drive_readback"):
        preflight.add_argument(name, type=Path)
    envelope = commands.add_parser("envelope")
    envelope.add_argument("reference", type=Path)
    envelope.add_argument("resume", type=Path)
    envelope.add_argument("--observed-cu-per-hour", type=float, required=True)
    for option in ("session-boundaries", "lifecycle", "approval"):
        envelope.add_argument(f"--{option}", type=Path, required=True)
    envelope.add_argument("--evaluation-timings", type=Path)
    args = parser.parse_args()
    if args.action == "preflight":
        custody = data.verify_copies(args.dataset, args.e_archive, args.drive_readback)
        result = {"custody": custody, **totals(args.dataset, load_pinned_tokenizer())}
    else:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v3.ROOT, text=True).strip()
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=v3.ROOT, check=True)
        result = measured_envelope(
            v3.json_object(args.reference.read_text()),
            v3.json_object(args.resume.read_text()),
            v3.json_object((SPEC.parent / "exposures-v1.json").read_text()),
            cu_per_hour=args.observed_cu_per_hour,
            session_boundaries=v3.json_object(args.session_boundaries.read_text()),
            lifecycle=v3.json_object(args.lifecycle.read_text()),
            grant=v3.json_object(args.approval.read_text()),
            expected_head=head,
            evaluation_timings=(
                v3.json_object(args.evaluation_timings.read_text())
                if args.evaluation_timings
                else None
            ),
        )
    print(v3.canonical(result))


if __name__ == "__main__":
    main()
