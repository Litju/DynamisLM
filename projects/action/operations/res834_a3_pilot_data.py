"""Frozen input packet and paired readout for the RES-834 S-min feasibility pilot."""

from __future__ import annotations

import math
import os
import random
from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.evaluation import res833_a2_audit as a2
from projects.action.evaluation import res834_a3_evaluate as evaluate
from projects.action.inference.a03_model_core import digest
from projects.action.operations import res834_a3_data as data
from projects.action.operations import res834_a3_plan as plan
from projects.action.training import a02_v3_training as fit
from projects.action.training.a02_v3_training import TokenExample

TRAIN_IDS_SHA256 = "84f2e15df6f5f59fa80902118fdc2e8c14017b65e22b6d8c9c138a68bb90e9fc"
DEV_IDS_SHA256 = "d78a041f978fbccaab696b12b799f7bdb33afcf0cf56b44e821bc5d86cfe97ac"
MODEL_SCHEMAS = {"m0-zero": "s-min", "m0-three-shot": "s-hist", "m2": "s-min"}
MODEL_ARMS = ("m2", "m0-zero", "m0-three-shot")
ARMS = (*MODEL_ARMS, "retrieval-full", "retrieval-matched")
BOOTSTRAP = {
    "seed": 834,
    "replicates": 10000,
    "level": 0.95,
    "unit": "scenario_id",
    "interval": "nearest-rank equal-tailed percentile",
}


def _cohort(rows: list[dict[str, Any]], target: int, prefix: str) -> list[int]:
    if not rows or any(row["split"] not in {"TRAIN", "DEV"} for row in rows):
        raise ValueError("pilot cohort accepts TRAIN or DEV rows only")
    groups: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["scenario_id"]].append(i)
    chosen: list[int] = []
    for cluster in sorted(groups, key=lambda key: (v3.sha256(f"{prefix}{key}".encode()), key)):
        chosen.extend(groups[cluster])
        if len(chosen) >= target:
            break
    return sorted(chosen)


def _digest_ids(ids: list[str]) -> str:
    return v3.sha256(v3.canonical(ids).encode())


def fit_spec() -> dict[str, Any]:
    """Return the frozen one-epoch pilot optimizer specification."""
    spec = plan.fit_spec("s-min", 100)
    spec["schema"] = "RES834_A3_PILOT_TRAINING_V1"
    spec["adaptation"]["optimizer"].update(
        {
            "epochs": 1,
            "learning_rate": 0.0002,
            "warmup_ratio": 0.03,
            "seed": 541,
            "batch_tokens": 16384,
        }
    )
    return spec


def prepare(root: Path, tokenizer: Any) -> dict[str, Any]:
    """Render and bind the exact 513-row TRAIN / 49-row DEV pilot packet on CPU."""
    train_all = data.read_member(root, "train", "audit")
    dev_all = data.read_member(root, "dev", "audit")
    train_ix = _cohort(train_all, 512, "RES834:541:")
    dev_ix = _cohort(dev_all, 48, "RES834:M2-FEASIBILITY:DEV:834:")
    train = [train_all[i] for i in train_ix]
    dev = [dev_all[i] for i in dev_ix]
    train_ids = [row["example_id"] for row in train]
    dev_ids = [row["example_id"] for row in dev]
    if (_digest_ids(train_ids), _digest_ids(dev_ids)) != (TRAIN_IDS_SHA256, DEV_IDS_SHA256):
        raise ValueError("frozen pilot cohort identity differs")

    tokenized, token_rows = data.examples(root, tokenizer, "s-min", "train")
    token_by_id = {example.id: example for example in tokenized}
    if [row["example_id"] for row in token_rows] != [row["example_id"] for row in train_all]:
        raise ValueError("S-min training rows differ from audit member")
    fit_rows = [
        {"key": key, "ids": token_by_id[key].ids, "start": token_by_id[key].start}
        for key in train_ids
    ]
    fit_examples = [token_by_id[key] for key in train_ids]
    training_spec = fit_spec()
    training_schedule = plan.schedule(fit_examples, training_spec)
    exposure = plan.exposure(training_schedule)
    if exposure != {"steps": 35, "examples": 513, "input_tokens": 545339, "target_tokens": 26042}:
        raise ValueError("frozen pilot training exposure differs")
    order_sha = v3.sha256(
        v3.canonical(
            [
                [fit_examples[i].id for i in batch]
                for batch in fit.batches(fit_examples, training_spec)
            ]
        ).encode()
    )
    dev_tokenized, _ = data.examples(root, tokenizer, "s-min", "dev")
    dev_token_by_id = {example.id: example for example in dev_tokenized}
    shots = evaluate.frozen_shots(root)
    prompts: dict[str, dict[str, list[int]]] = {}
    for row in dev:
        key, request = row["example_id"], row["request"]
        prompts[key] = {
            "m2": evaluate.evaluation_prompt(tokenizer, request, "s-min"),
            "m0-zero": evaluate.evaluation_prompt(tokenizer, request, "s-min"),
            "m0-three-shot": evaluate.evaluation_prompt(tokenizer, request, "s-hist", shots),
        }
    retrieval_full = a2._control_predictions(train_all, dev, "full", "full_action")
    retrieval_matched = a2._control_predictions(train, dev, "full", "full_action")
    packet = {
        "schema": "RES834_A3_PILOT_PACKET_V1",
        "manifest_sha256": digest(data.MANIFEST),
        "spec_sha256": digest(plan.SPEC),
        "cohort": {
            "train_ids": train_ids,
            "train_ids_sha256": TRAIN_IDS_SHA256,
            "train_rows": len(train),
            "train_clusters": len({r["scenario_id"] for r in train}),
            "dev_ids": dev_ids,
            "dev_ids_sha256": DEV_IDS_SHA256,
            "dev_rows": len(dev),
            "dev_clusters": len({r["scenario_id"] for r in dev}),
        },
        "arms": list(ARMS),
        "model_schemas": MODEL_SCHEMAS,
        "bootstrap": BOOTSTRAP,
        "training": fit_rows,
        "training_exposure": exposure,
        "training_order_sha256": order_sha,
        "dev": [
            {
                "example_id": r["example_id"],
                "scenario_id": r["scenario_id"],
                "request": r["request"],
                "gold_action": r["gold_action"],
                "loss_example": {
                    "ids": dev_token_by_id[r["example_id"]].ids,
                    "start": dev_token_by_id[r["example_id"]].start,
                },
                "prompts": prompts[r["example_id"]],
                "retrieval_full": v3.strict_json(retrieval_full[r["example_id"]]),
                "retrieval_matched": v3.strict_json(retrieval_matched[r["example_id"]]),
            }
            for r in dev
        ],
    }
    packet["packet_sha256"] = v3.sha256(v3.canonical(packet).encode())
    return packet


def validate_packet(
    packet: dict[str, Any], expected_sha256: str | None = None
) -> tuple[list[TokenExample], list[dict[str, Any]]]:
    """Validate the portable worker input without opening any source corpus."""
    body = dict(packet)
    received = body.pop("packet_sha256", None)
    if received != v3.sha256(v3.canonical(body).encode()):
        raise ValueError("pilot packet digest differs")
    if expected_sha256 is not None and received != expected_sha256:
        raise ValueError("pilot packet differs from approved digest")
    if (
        packet.get("schema"),
        packet.get("manifest_sha256"),
        packet.get("spec_sha256"),
        packet.get("arms"),
        packet.get("model_schemas"),
        packet.get("bootstrap"),
    ) != (
        "RES834_A3_PILOT_PACKET_V1",
        digest(data.MANIFEST),
        digest(plan.SPEC),
        list(ARMS),
        MODEL_SCHEMAS,
        BOOTSTRAP,
    ):
        raise ValueError("pilot packet authority binding differs")
    cohort, raw_train, raw_dev = packet["cohort"], packet["training"], packet["dev"]
    if (
        (cohort["train_ids_sha256"], cohort["dev_ids_sha256"], len(raw_train), len(raw_dev))
        != (TRAIN_IDS_SHA256, DEV_IDS_SHA256, 513, 49)
        or [x["key"] for x in raw_train] != cohort["train_ids"]
        or [x["example_id"] for x in raw_dev] != cohort["dev_ids"]
    ):
        raise ValueError("pilot packet cohort differs")
    if (
        _digest_ids(cohort["train_ids"]) != TRAIN_IDS_SHA256
        or _digest_ids(cohort["dev_ids"]) != DEV_IDS_SHA256
    ):
        raise ValueError("pilot packet ordered ID digest differs")
    examples = []
    for item in raw_train:
        ids, start = item["ids"], item["start"]
        if (
            not isinstance(ids, list)
            or not ids
            or not isinstance(start, int)
            or not 0 < start < len(ids)
        ):
            raise ValueError("invalid portable S-min training example")
        examples.append(TokenExample(ids, start, item["key"]))
    rows = []
    for item in raw_dev:
        if item["scenario_id"] is None or set(item["prompts"]) != set(MODEL_ARMS):
            raise ValueError("invalid portable DEV record")
        if any(
            not isinstance(prompt, list)
            or not prompt
            or not all(type(token) is int for token in prompt)
            for prompt in item["prompts"].values()
        ):
            raise ValueError("invalid portable DEV prompt tokens")
        loss = item["loss_example"]
        if (
            not isinstance(loss["ids"], list)
            or not loss["ids"]
            or not isinstance(loss["start"], int)
            or not 0 < loss["start"] < len(loss["ids"])
        ):
            raise ValueError("invalid portable DEV loss example")
        row = {key: item[key] for key in ("example_id", "scenario_id", "request", "gold_action")}
        rows.append(row)
    if packet.get("training_exposure") != {
        "steps": 35,
        "examples": 513,
        "input_tokens": 545339,
        "target_tokens": 26042,
    }:
        raise ValueError("pilot training exposure differs")
    schedule = plan.schedule(examples, fit_spec())
    exposure = plan.exposure(schedule)
    order_sha = v3.sha256(
        v3.canonical(
            [[examples[i].id for i in batch] for batch in fit.batches(examples, fit_spec())]
        ).encode()
    )
    if exposure != packet["training_exposure"] or order_sha != packet.get("training_order_sha256"):
        raise ValueError("portable training token schedule differs")
    return examples, rows


def score_outputs(
    packet: dict[str, Any], outputs: dict[str, dict[str, dict[str, str]]]
) -> dict[str, Any]:
    """Score complete paired C1 outputs and apply the frozen pilot scale screen."""
    _, rows = validate_packet(packet)
    expected_ids = {r["example_id"] for r in rows}
    if set(outputs) != set(MODEL_ARMS) or any(
        set(outputs[arm]) != expected_ids for arm in MODEL_ARMS
    ):
        raise ValueError("pilot scoring requires every DEV case exactly once for every arm")
    by_id = {item["example_id"]: item for item in packet["dev"]}
    scored: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in MODEL_ARMS:
        scored[arm] = {}
        for row in rows:
            key = row["example_id"]
            raw = outputs[arm][key]
            if set(raw) != {"raw", "completion"}:
                raise ValueError("output requires raw text and completion status")
            raw_action, completion = raw["raw"], raw["completion"]
            scored[arm][key] = evaluate.score(row, MODEL_SCHEMAS[arm], raw_action, completion)
    for arm in ("retrieval-full", "retrieval-matched"):
        scored[arm] = {}
        for row in rows:
            key = row["example_id"]
            prediction = by_id[key][
                "retrieval_full" if arm == "retrieval-full" else "retrieval_matched"
            ]
            scored[arm][key] = evaluate.score(
                row, "s-hist", v3.format_action(prediction), "MODEL_EOS"
            )

    clusters = sorted({r["scenario_id"] for r in rows})
    grouped = {
        arm: evaluate.cluster_means(rows, {k: bool(v["exact"]) for k, v in values.items()})
        for arm, values in scored.items()
    }
    points = {
        arm: sum(values.values(), Fraction()) / len(clusters) for arm, values in grouped.items()
    }
    paired = {
        arm: {
            cluster: grouped[arm][cluster] - grouped["m2"][cluster]
            for cluster in clusters
            if arm != "m2"
        }
        for arm in ARMS
        if arm != "m2"
    }
    rng = random.Random(834)
    draw: dict[str, list[Fraction]] = {arm: [] for arm in paired}
    m0_gain_draws: list[Fraction] = []
    for _ in range(10000):
        sample = [clusters[i] for i in rng.choices(range(len(clusters)), k=len(clusters))]
        gains = {
            arm: sum((grouped["m2"][c] - grouped[arm][c] for c in sample), Fraction()) / len(sample)
            for arm in paired
        }
        for arm in paired:
            draw[arm].append(gains[arm])
        m0_gain_draws.append(min(gains["m0-zero"], gains["m0-three-shot"]))

    def lower(values: list[Fraction]) -> Fraction:
        return sorted(values)[math.ceil(0.025 * len(values)) - 1]

    def upper(values: list[Fraction]) -> Fraction:
        return sorted(values)[math.ceil(0.975 * len(values)) - 1]

    gold_abstentions = {
        r["example_id"] for r in rows if r["gold_action"]["analysis_class"] == v3.NONE
    }
    gold_actionable = {
        r["example_id"] for r in rows if r["gold_action"]["analysis_class"] != v3.NONE
    }
    false_actions: dict[str, set[str]] = {arm: set() for arm in ARMS}
    for arm in ARMS:
        for key in gold_abstentions:
            result = scored[arm][key]
            if result["syntax"]:
                schema = (
                    "s-hist" if arm == "m0-three-shot" or arm.startswith("retrieval") else "s-min"
                )
                try:
                    action = (
                        data.parse(
                            schema,
                            outputs[arm][key]["raw"],
                            v3.observation_ids(by_id[key]["request"]),
                        )
                        if arm in MODEL_ARMS
                        else result.get("canonical_action")
                    )
                except (ValueError, TypeError):
                    action = None
                if action is not None and action["analysis_class"] != v3.NONE:
                    false_actions[arm].add(key)
    report = {
        "schema": "RES834_A3_PILOT_REPORT_V1",
        "packet_sha256": packet["packet_sha256"],
        "clusters": len(clusters),
        "rows": len(rows),
        "arms": {},
        "paired_m2_minus": {},
        "bootstrap": BOOTSTRAP,
        "scaling_screen": {},
        "scores": scored,
    }
    for arm in ARMS:
        field_counts = {
            field: sum(
                bool(result.get("fields", {}).get(field, False)) for result in scored[arm].values()
            )
            for field in evaluate.FIELDS
        }
        report["arms"][arm] = {
            "cluster_exact": float(points[arm]),
            "row_exact": sum(v["exact"] for v in scored[arm].values()),
            "field_correct_rows": field_counts,
            "joint_claim_correct_rows": sum(
                all(
                    result.get("fields", {}).get(axis, False)
                    for axis in ("measurement", "relationship")
                )
                for result in scored[arm].values()
            ),
            "false_action_abstentions": len(false_actions[arm]),
            "false_abstention_actionable": sum(
                scored[arm][key]["completed"]
                and scored[arm][key].get("canonical_action", {}).get("analysis_class") == v3.NONE
                for key in gold_actionable
            ),
            "parser_valid": sum(v["syntax"] for v in scored[arm].values()),
            "completed": sum(v["completed"] for v in scored[arm].values()),
        }
    for arm in paired:
        delta = points["m2"] - points[arm]
        report["paired_m2_minus"][arm] = {
            "pp": float(delta * 100),
            "lower95_pp": float(lower([x * 100 for x in draw[arm]])),
            "upper95_pp": float(upper([x * 100 for x in draw[arm]])),
        }
    m0point = max(points["m0-zero"], points["m0-three-shot"])
    m0_arm = "m0-zero" if points["m0-zero"] >= points["m0-three-shot"] else "m0-three-shot"
    no_new_m0 = not (false_actions["m2"] - false_actions[m0_arm])
    retrieval_within_five = points["retrieval-full"] - points["m2"] <= Fraction(1, 20)
    retrieval_abstention_gain = any(
        scored["m2"][key].get("exact", False)
        and not scored["retrieval-full"][key].get("exact", False)
        for key in gold_abstentions
    ) and not (false_actions["m2"] - false_actions["retrieval-full"])
    retrieval_gate = retrieval_within_five or retrieval_abstention_gain
    learning_screen = points["m2"] - m0point >= Fraction(1, 10) and lower(m0_gain_draws) > 0
    screen = (
        learning_screen
        and no_new_m0
        and points["m2"] >= points["retrieval-matched"]
        and retrieval_gate
    )
    report["scaling_screen"] = {
        "m0_point_comparator": "m0-zero"
        if points["m0-zero"] >= points["m0-three-shot"]
        else "m0-three-shot",
        "m2_gain_pp": float((points["m2"] - m0point) * 100),
        "paired_gain_lower95_pp": float(lower(m0_gain_draws) * 100),
        "at_least_10pp_and_lower_above_zero": learning_screen,
        "no_new_false_actions_vs_stronger_m0": no_new_m0,
        "m2_at_least_matched_retrieval": points["m2"] >= points["retrieval-matched"],
        "full_retrieval_within_5pp_or_abstention_win_without_regression": retrieval_gate,
        "retrieval_abstention_win": retrieval_abstention_gain,
        "passes": screen,
        "retrieval_context": (
            "CPU exact/nearest retrieval; full uses all TRAIN, matched uses the 513-row prefix."
        ),
    }
    return report


def main() -> None:
    parser = ArgumentParser(description="Prepare the sealed RES-834 CPU pilot packet")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from projects.action.operations.a02_v3_preflight import load_pinned_tokenizer

    packet = prepare(args.dataset, load_pinned_tokenizer())
    fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as output:
        output.write(v3.canonical(packet) + "\n")


if __name__ == "__main__":
    main()
