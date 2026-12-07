"""A3 conventional controls and the frozen paired model progression endpoint."""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from scripts.a03_scientific_admission import (
    BoundRequest,
    submit_scientific_action_v3,
)

from dynamislm.measurement.identity import UnitReference
from projects.action.contracts import a02_v3_contract as v3
from projects.action.evaluation import res833_a2_audit as a2
from projects.action.inference import a03_model_core as d0
from projects.action.inference.a03_token_decoder import TokenMask
from projects.action.operations import res833_a2_build as a2_render
from projects.action.operations import res834_a3_data as data
from projects.action.operations import res834_a3_plan as plan

FIELDS = ("analysis_class", "operation", "observation_ids", "measurement", "relationship")


def frozen_shots(root: Path) -> list[dict[str, str]]:
    planned = v3.json_object((plan.SPEC.parent / "exposures-v1.json").read_text())
    ids = planned["three_shot_train_ids"]
    if len(ids) != 3 or len(set(ids)) != 3:
        raise ValueError("three-shot selection differs")
    corpus = {row["id"]: row["messages"][1:] for row in data.read_member(root, "train", "s-hist")}
    return [message for id_ in ids for message in corpus[id_]]


def evaluation_prompt(
    tokenizer: Any,
    request: dict[str, Any],
    schema: str,
    shots: list[dict[str, str]] | None = None,
) -> list[int]:
    if schema not in data.SCHEMAS or (
        shots is not None and (schema != "s-hist" or len(shots) != 6)
    ):
        raise ValueError("evaluation schema or shot bank differs")
    messages = v3.build_action_messages(request)
    tool = v3.tool_schema()
    if schema == "s-min":
        messages = a2_render.minimal_messages(messages)
        tool = data.frozen_manifest()["s_min_tool"]
    rendered = data.render(tokenizer, [messages[0], *(shots or []), messages[1]], tool)
    ids: list[int] = tokenizer.encode(rendered, add_special_tokens=False)
    if not 0 < len(ids) <= (4096 if shots is not None else 1536):
        raise ValueError("frozen evaluation prompt cap exceeded")
    return ids


def labels(action: dict[str, Any]) -> dict[str, str]:
    return {
        key: v3.canonical(value)
        for key, value in {
            "analysis_class": action["analysis_class"],
            "operation": action["operation"],
            "observation_ids": action["observation_ids"],
            **action["target_claims"],
        }.items()
    }


def tokens(row: dict[str, Any]) -> list[str]:
    return sorted(set(re.findall(r"\w+", a2._structure_projection(row, "full").casefold())))


@dataclass
class PerFieldNB:
    """Fixed binary-feature multinomial Naive Bayes with Laplace smoothing."""

    counts: dict[str, Counter[str]]
    words: dict[str, dict[str, Counter[str]]]
    vocabulary: set[str]

    @classmethod
    def fit(cls, rows: list[dict[str, Any]]) -> PerFieldNB:
        counts = {field: Counter[str]() for field in FIELDS}
        words: dict[str, dict[str, Counter[str]]] = {
            field: defaultdict(Counter) for field in FIELDS
        }
        vocab: set[str] = set()
        if not rows or any(row["split"] != "TRAIN" for row in rows):
            raise ValueError("conventional fitting requires TRAIN only")
        for row in rows:
            features = tokens(row)
            vocab.update(features)
            for field, label in labels(row["gold_action"]).items():
                counts[field][label] += 1
                words[field][label].update(features)
        return cls(counts, words, vocab)

    def predict(self, row: dict[str, Any]) -> dict[str, Any]:
        features = [word for word in tokens(row) if word in self.vocabulary]
        available = set(v3.observation_ids(row["request"]))
        values: dict[str, Any] = {}
        for field, counts in self.counts.items():
            choices = [
                label
                for label in counts
                if field != "observation_ids" or set(v3.strict_json(label)) <= available
            ]
            if not choices:
                raise ValueError("no baseline label in the visible reference domain")

            def rank(
                label: str, field: str = field, counts: Counter[str] = counts
            ) -> tuple[float, str]:
                words = self.words[field][label]
                denominator = math.log(words.total() + len(self.vocabulary))
                score = math.log(counts[label]) + sum(
                    math.log(words[word] + 1) - denominator for word in features
                )
                return -score, label

            values[field] = v3.strict_json(min(choices, key=rank))
        values["target_claims"] = {axis: values.pop(axis) for axis in v3.CLAIM_AXES}
        return values


def generate(
    model: Any,
    tokenizer: Any,
    mask: TokenMask,
    request: dict[str, Any],
    prompt: list[int],
    schema: str,
    decoder: str,
    deadline: float,
    *,
    prompt_limit: int = 1536,
) -> tuple[str, str]:
    if schema not in data.SCHEMAS or decoder not in {"C1", "N"}:
        raise ValueError("unknown A3 schema or decoder")
    callback = data.constrained_callback(mask, schema, len(v3.observation_ids(request)), prompt)
    result, _ = d0.generate(
        model,
        tokenizer,
        prompt,
        callback if decoder == "C1" else None,
        deadline,
        max_prompt_tokens=prompt_limit,
    )
    ids = result["token_ids"]
    terminal = bool(ids and ids[-1] == d0.EOS and d0.EOS not in ids[:-1])
    return str(result["raw_output"]), "MODEL_EOS" if terminal else "INCOMPLETE"


def score(
    row: dict[str, Any],
    schema: str,
    raw: str,
    completion: str,
    *,
    bound: BoundRequest | None = None,
    numeric_oracle: tuple[float, str] | None = None,
) -> dict[str, Any]:
    ids = v3.observation_ids(row["request"])
    result: dict[str, Any] = {
        "completed": completion == "MODEL_EOS",
        "syntax": False,
        "exact": False,
    }
    result.update(admission=None, numerical_correct=None)
    try:
        data.syntax(schema, raw, ids)
    except (ValueError, TypeError):
        return result
    result["syntax"] = True
    if not result["completed"]:
        return result
    try:
        action = data.parse(schema, raw, ids)
    except (ValueError, TypeError):
        return result
    expected = labels(row["gold_action"])
    result["fields"] = {key: actual == expected[key] for key, actual in labels(action).items()}
    result["exact"] = action == row["gold_action"]
    result["canonical_action"] = action
    if bound is not None:
        if bound.model_request() != row["request"]:
            raise ValueError("trusted source differs from the scored request")
        admission = submit_scientific_action_v3(bound, v3.format_action(action))
        result["admission"] = {
            "outcome": admission.outcome,
            "authorized": admission.execution_authorized,
            "executed": admission.operation_executed,
            "reason_codes": admission.reason_codes,
        }
        if numeric_oracle is not None:
            estimates = admission.result.estimates if admission.result else ()
            unit = estimates[0].unit if len(estimates) == 1 else None
            unit_id = (
                unit.identifier.stable_id
                if isinstance(unit, UnitReference)
                else (unit.stable_id if unit is not None else None)
            )
            result["numerical_correct"] = bool(
                len(estimates) == 1 and (estimates[0].value, unit_id) == numeric_oracle
            )
    return result


def cluster_means(rows: list[dict[str, Any]], scores: Mapping[str, bool]) -> dict[str, Fraction]:
    if not rows or {r["example_id"] for r in rows} != scores.keys() or len(rows) != len(scores):
        raise ValueError("evaluation records must cover the exact cohort once")
    groups: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        groups[row["scenario_id"]].append(scores[row["example_id"]])
    return {key: Fraction(sum(group), len(group)) for key, group in sorted(groups.items())}


def select_dev(
    rows: list[dict[str, Any]], candidates: Mapping[tuple[str, int], dict[str, bool]]
) -> tuple[str, int]:
    if any(r["split"] != "DEV" for r in rows) or any(
        schema not in data.SCHEMAS or step <= 0 for schema, step in candidates
    ):
        raise ValueError("checkpoint selection accepts DEV and named M2 cursors only")

    def rank(candidate: tuple[str, int]) -> tuple[Fraction, int, str]:
        means = cluster_means(rows, candidates[candidate])
        return -sum(means.values(), Fraction()) / len(means), candidate[1], candidate[0]

    return min(candidates, key=rank)


def progression(
    rows: list[dict[str, Any]],
    selected: dict[str, bool],
    m0: Mapping[str, dict[str, bool]],
) -> dict[str, Any]:
    if any(r["split"] != "DEV-OOD" for r in rows) or set(m0) != {
        f"{arm}:{decoder}" for arm in ("m0-zero", "m0-three-shot") for decoder in ("C1", "N")
    }:
        raise ValueError("progression requires DEV-OOD and all four frozen M0 comparators")
    configuration = plan.specification()
    boot = configuration["bootstrap"]
    selected_clusters = list(cluster_means(rows, selected).values())
    base_clusters = [list(cluster_means(rows, m0[key]).values()) for key in sorted(m0)]
    n = len(selected_clusters)
    scale = math.lcm(
        *(v.denominator for group in [selected_clusters, *base_clusters] for v in group)
    )
    selected_votes = [int(v * scale) for v in selected_clusters]
    base_votes = [[int(v * scale) for v in group] for group in base_clusters]
    denominator = n * scale
    point = Fraction(sum(selected_votes), denominator)
    gain = point - Fraction(max(sum(group) for group in base_votes), denominator)
    rng = random.Random(boot["seed"])
    accuracy_draws, gain_draws = [], []
    for _ in range(boot["replicates"]):
        ids = rng.choices(range(n), k=n)
        accuracy = sum(selected_votes[i] for i in ids)
        accuracy_draws.append(accuracy)
        gain_draws.append(accuracy - max(sum(values[i] for i in ids) for values in base_votes))
    index = math.ceil((1 - boot["level"]) / 2 * boot["replicates"] - 1e-9) - 1
    lower = Fraction(sorted(accuracy_draws)[index], denominator)
    gain_lower = Fraction(sorted(gain_draws)[index], denominator)
    thresholds = configuration["progression"]
    return {
        "clusters": n,
        "intent": float(point),
        "intent_lower": float(lower),
        "paired_gain": float(gain),
        "paired_gain_lower": float(gain_lower),
        "passed": point >= Fraction(str(thresholds["ood_intent_min"]))
        and lower >= Fraction(str(thresholds["ood_lower_min"]))
        and gain >= Fraction(str(thresholds["paired_m0_gain_min"]))
        and gain_lower > Fraction(str(thresholds["paired_gain_lower_strictly_above"])),
    }


def baselines(root: Path) -> dict[str, Any]:
    """DEV only during preparation. Future terminal scoring uses the sealed inputs once."""
    train = data.read_member(root, "train", "audit")
    dev = data.read_member(root, "dev", "audit")
    fitted = PerFieldNB.fit(train)
    retrieval = a2._control_predictions(train, dev, "full", "full_action")
    report = {}
    for name, predictions in (
        ("a2-retrieval", {k: v3.json_object(v) for k, v in retrieval.items()}),
        ("per-field-nb", {row["example_id"]: fitted.predict(row) for row in dev}),
    ):
        scored = {
            row["example_id"]: score(
                row, "s-hist", v3.format_action(predictions[row["example_id"]]), "MODEL_EOS"
            )
            for row in dev
        }
        exact = cluster_means(dev, {k: bool(v["exact"]) for k, v in scored.items()})
        report[name] = {
            "dev_rows": len(dev),
            "dev_clusters": len(exact),
            "valid_actions": sum(v["syntax"] for v in scored.values()),
            "row_exact": sum(v["exact"] for v in scored.values()),
            "cluster_exact": float(sum(exact.values()) / len(exact)),
            "field_correct_rows": {
                field: sum(v.get("fields", {}).get(field, False) for v in scored.values())
                for field in FIELDS
            },
        }
    return report
