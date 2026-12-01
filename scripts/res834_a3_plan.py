"""Bind the A3 optimizer schedule and account for exact token exposure."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts import a02_v3_contract as v3
from scripts import a02_v3_training as fit
from scripts import res834_a3_data as data
from scripts.a03_model_core import digest

SPEC = v3.ROOT / "experiments/a3/spec-v1.json"


def specification() -> dict[str, Any]:
    spec = v3.json_object(SPEC.read_text())
    if spec["dataset_manifest_sha256"] != digest(data.MANIFEST):
        raise ValueError("A3 specification is bound to another corpus")
    return spec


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


def measured_envelope(
    reference: dict[str, Any],
    resumed: dict[str, Any],
    planned: dict[str, Any],
    *,
    cu_per_hour: float,
    sessions_per_arm: int,
) -> dict[str, Any]:
    if (
        not math.isfinite(cu_per_hour)
        or cu_per_hour <= 0
        or sessions_per_arm < 1
        or reference["binding"] != resumed["binding"]
        or (reference["phase"], resumed["phase"]) != ("reference", "resume")
    ):
        raise ValueError("need matching completed receipts and observed provider accounting inputs")
    policy = specification()["envelope_policy"]
    out = {}
    for schema in data.SCHEMAS:
        before, after = (record["reports"][schema] for record in (reference, resumed))
        if after.get("reference_resume_parity_passed") is not True or (
            before["steps_this_session"],
            after["steps_this_session"],
        ) != (4, 2):
            raise ValueError("calibration did not complete both measured cohorts and resume parity")
        frozen = planned["schedules"][f"{schema}:100"]
        first = frozen["first_four_steps"]
        seconds = [
            event["seconds"] for record in (before, after) for event in record["step_events"]
        ]
        tokens = [step["input_tokens"] for step in [*first, *first[2:]]]
        if any(not math.isfinite(x) or x <= 0 for x in seconds) or len(seconds) != len(tokens):
            raise ValueError("missing or invalid calibration step timings")
        if before["exposure"] != exposure(first) or after["exposure"] != exposure(first[2:]):
            raise ValueError("measured exposure differs from the sealed schedule")
        total = frozen["totals"]
        updates = max(
            max(seconds) * total["steps"],
            max(t / n for t, n in zip(seconds, tokens, strict=True)) * total["input_tokens"],
        )
        setup = max(record["setup_seconds"] for record in (before, after))
        checkpoint = max(
            record["non_step_fit_seconds"] + record["final_publish_seconds"]
            for record in (before, after)
        )
        if any(not math.isfinite(x) or x < 0 for x in (setup, checkpoint)):
            raise ValueError("missing setup or checkpoint overhead measurements")
        checkpoints = math.ceil(total["steps"] / policy["checkpoint_interval_steps"])
        upper = policy["time_multiplier"] * (
            updates + sessions_per_arm * setup + (checkpoints + 2 * sessions_per_arm) * checkpoint
        )
        out[schema] = {
            "planned": total,
            "observed_input_tokens_per_second": sum(tokens) / sum(seconds),
            "seconds_projected": upper,
            "cu_projected": upper * cu_per_hour / 3600,
            "sessions_assumed": sessions_per_arm,
            "observed_rate_cu_per_hour": cu_per_hour,
            "peak_allocated_bytes": max(
                record["peak_allocated_bytes"] for record in (before, after)
            ),
            "peak_reserved_bytes": max(record["peak_reserved_bytes"] for record in (before, after)),
        }
    return out


def main() -> None:
    import argparse

    from scripts.a02_v3_preflight import load_pinned_tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    preflight = commands.add_parser("preflight")
    for name in ("dataset", "e_archive", "drive_readback"):
        preflight.add_argument(name, type=Path)
    envelope = commands.add_parser("envelope")
    envelope.add_argument("reference", type=Path)
    envelope.add_argument("resume", type=Path)
    envelope.add_argument("--observed-cu-per-hour", type=float, required=True)
    envelope.add_argument("--sessions-per-arm", type=int, required=True)
    args = parser.parse_args()
    if args.action == "preflight":
        custody = data.verify_copies(args.dataset, args.e_archive, args.drive_readback)
        result = {"custody": custody, **totals(args.dataset, load_pinned_tokenizer())}
    else:
        result = measured_envelope(
            v3.json_object(args.reference.read_text()),
            v3.json_object(args.resume.read_text()),
            v3.json_object((SPEC.parent / "exposures-v1.json").read_text()),
            cu_per_hour=args.observed_cu_per_hour,
            sessions_per_arm=args.sessions_per_arm,
        )
    print(v3.canonical(result))


if __name__ == "__main__":
    main()
