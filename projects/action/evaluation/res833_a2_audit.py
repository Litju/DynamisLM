"""Deterministic RES-833 A2 split, contrast, shortcut, and diversity audit."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from typing import Any

from projects.action.contracts import a02_v3_contract as v3

REPORT_SCHEMA = "DYNAMISLM_RES833_A2_AUDIT_V1"
SPLITS = {"TRAIN", "DEV", "DEV-OOD"}
RELEVANT_OBSERVATION_FIELDS = ("measurement", "protocol", "device", "unit", "date", "value")
REQUIRED_CONTRASTS = frozenset(
    {
        "same_evidence_changed_intent_claims",
        "same_evidence_absolute_vs_relative_analysis",
        "fixed_question_evidence_adequacy",
        "missing_vs_sufficient_evidence",
        "temporal_subset_selection",
        "fixed_question_unit_compatibility",
        "fixed_question_protocol_compatibility",
        "same_vs_foreign_measurement_distractor_invariance",
        "irrelevant_middle_value_gold_invariant",
    }
)
REQUIRED_FAMILIES = frozenset(
    {
        "CHANGE_NUM",
        "CHANGE_REL",
        "CHANGE_BOTH",
        "CHANGE_NONE",
        "CAUSAL",
        "PRACTICAL",
        "NONE",
        "RELATIVE",
    }
)
DECLARED_OOD = frozenset({"body-mass/SCALAR_RELATIVE_CHANGE"})


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold(), flags=re.UNICODE))


def normalize_rendered(value: Any) -> Any:
    if isinstance(value, str):
        return normalize(value)
    if isinstance(value, list):
        return [normalize_rendered(item) for item in value]
    if isinstance(value, dict):
        return {key: normalize_rendered(item) for key, item in value.items()}
    return value


def ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = normalize(text).split()
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def character_ngrams(text: str, n: int = 5) -> set[str]:
    normalized = normalize(text)
    return {normalized[i : i + n] for i in range(max(0, len(normalized) - n + 1))}


def _jaccard(left: set[Any], right: set[Any], *, same_when_empty: bool = False) -> float:
    union = left | right
    return len(left & right) / len(union) if union else (1.0 if same_when_empty else 0.0)


def entropy(values: list[str]) -> float:
    counts = Counter(values)
    total = len(values)
    return (
        round(-sum((n / total) * math.log2(n / total) for n in counts.values()), 8)
        if total
        else 0.0
    )


def _action(row: dict[str, Any]) -> dict[str, Any]:
    return v3.normalize_action(row["gold_action"])


def _question(row: dict[str, Any]) -> str:
    question: str = row["request"]["question"]
    return question


def _observations(row: dict[str, Any]) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = row["request"]["observations"]
    return observations


def _claims(row: dict[str, Any]) -> Any:
    return row["request"].get("requested_claims", {})


def _claims_nonempty(row: dict[str, Any]) -> bool:
    claims = _claims(row)
    return (
        any(bool(values) for values in claims.values())
        if isinstance(claims, dict)
        else bool(claims)
    )


def _observation_key(obs: dict[str, Any]) -> dict[str, Any]:
    return {key: obs[key] for key in RELEVANT_OBSERVATION_FIELDS if key in obs}


def _joint_pattern(row: dict[str, Any]) -> str:
    claims = _action(row).get("target_claims", {})
    return (
        f"measurement={bool(claims.get('measurement'))};"
        f"relationship={bool(claims.get('relationship'))}"
    )


def _projection(row: dict[str, Any], arm: str) -> str:
    if arm == "full":
        return canonical(row["visible_request"])
    if arm.startswith("full_without_"):
        request = dict(row["visible_request"])
        field = {
            "question": "question",
            "observations": "observations",
            "metadata": "requested_claims",
        }[arm.removeprefix("full_without_")]
        request.pop(field, None)
        return canonical(request)
    if arm == "question_only":
        return normalize(_question(row))
    if arm == "observations_only":
        return canonical([_observation_key(obs) for obs in _observations(row)])
    if arm == "metadata_only":
        return canonical(_claims(row))
    raise ValueError(f"unknown audit arm: {arm}")


def _structure_projection(row: dict[str, Any], arm: str) -> str:
    """Nearest-neighbor key preserving request structure while masking measured values."""
    if arm in {"question_only", "metadata_only"}:
        return _projection(row, arm)
    if arm == "observations_only":
        return canonical(_structural_observations(_observations(row)))
    request = row["visible_request"]
    if not isinstance(request, dict):
        return canonical(request)
    shaped = dict(request)
    if arm.startswith("full_without_"):
        field = {
            "question": "question",
            "observations": "observations",
            "metadata": "requested_claims",
        }[arm.removeprefix("full_without_")]
        shaped.pop(field, None)
    shaped["question"] = re.sub(r"\b\d+(?:\.\d+)?\b", "<number>", str(shaped.get("question", "")))
    observations = shaped.get("observations", [])
    if isinstance(observations, list):
        shaped["observations"] = _structural_observations(_observations(row))
    return canonical(shaped)


def _structural_observations(observations: list[dict[str, Any]]) -> dict[str, Any]:
    fields = [
        {key: value for key, value in obs.items() if key not in {"value", "date"}}
        for obs in observations
    ]
    counts = Counter(str(obs.get("measurement")) for obs in observations)
    return {
        f"observation_count_{len(fields)}": fields,
        "per_measurement_counts": sorted(f"{metric}_count_{n}" for metric, n in counts.items()),
    }


def _field_labels(row: dict[str, Any]) -> dict[str, Any]:
    action = _action(row)
    return {
        "full_action": action,
        "analysis_class": action.get("analysis_class"),
        "operation": action.get("operation"),
        "observation_ids": action.get("observation_ids"),
        "measurement_claims": action.get("target_claims", {}).get("measurement", []),
        "relationship_claims": action.get("target_claims", {}).get("relationship", []),
        "requested_claims": _claims(row),
        "joint_claims": action.get("target_claims", {}),
        "evidence_adequate": row.get("intent_record", {}).get("evidence_adequate"),
    }


def _ambiguity(rows: list[dict[str, Any]], arm: str, labels: list[str]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_projection(row, arm)].append(row)
    output: dict[str, Any] = {}
    for label in labels:
        correct = 0
        scored = 0
        identified = 0
        for group in groups.values():
            if label == "full_action" and arm != "full":
                continue
            values = [canonical(_field_labels(row)[label]) for row in group]
            counts = Counter(values)
            correct += max(counts.values())
            scored += len(group)
            if len(counts) == 1:
                identified += len(group)
        output[label] = {
            "eligible_rows": scored,
            "equivalence_classes": len(groups),
            "lookup_ceiling": round(correct / scored, 8) if scored else None,
            "identifiable_rows": identified,
        }
    return output


def _cluster_weighted_ceiling(rows: list[dict[str, Any]], arm: str, label: str) -> float | None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("scenario_id", row["example_id"]))].append(row)
    accuracies: list[float] = []
    for cluster_rows in grouped.values():
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for row in cluster_rows:
            if label == "full_action" and arm != "full":
                continue
            counts[_projection(row, arm)][canonical(_field_labels(row)[label])] += 1
        total = sum(sum(c.values()) for c in counts.values())
        if total:
            accuracies.append(sum(max(c.values()) for c in counts.values()) / total)
    return round(sum(accuracies) / len(accuracies), 8) if accuracies else None


def _control_predictions(
    train: list[dict[str, Any]], test: list[dict[str, Any]], arm: str, label: str
) -> dict[str, str]:
    """Fixed exact/nearest TRAIN retrieval, with a fixed TRAIN-majority fallback."""
    counts: Counter[str] = Counter(canonical(_field_labels(row)[label]) for row in train)
    if not counts:
        return {}
    majority = min(counts, key=lambda value: (-counts[value], value))
    candidates: dict[str, Counter[str]] = defaultdict(Counter)
    structured: dict[frozenset[str], Counter[str]] = defaultdict(Counter)
    for row in train:
        value = canonical(_field_labels(row)[label])
        candidates[_projection(row, arm)][value] += 1
        words = frozenset(re.findall(r"\w+", _structure_projection(row, arm).casefold()))
        structured[words][value] += 1
    result: dict[str, str] = {}
    nearest: dict[frozenset[str], str] = {}
    for row in test:
        key = _projection(row, arm)
        if key in candidates:
            result[row["example_id"]] = min(
                candidates[key], key=lambda value: (-candidates[key][value], value)
            )
            continue
        words = frozenset(re.findall(r"\w+", _structure_projection(row, arm).casefold()))
        if words not in nearest:
            best = 0.0
            tied: Counter[str] = Counter()
            for other, labels in structured.items():
                common = len(words & other)
                union = len(words) + len(other) - common
                similarity = common / union if union else 1.0
                if similarity > best:
                    best, tied = similarity, labels.copy()
                elif similarity == best and best > 0:
                    tied.update(labels)
            nearest[words] = min(tied, key=lambda value: (-tied[value], value), default=majority)
        result[row["example_id"]] = nearest[words]
    return result


def _eligible(row: dict[str, Any], arm: str, label: str) -> bool:
    intervention = row.get("intervention", "")
    kind = (
        intervention.get("kind", "") if isinstance(intervention, dict) else str(intervention)
    ).casefold()
    if label == "evidence_adequate":
        return "evidence" in kind and isinstance(
            row.get("intent_record", {}).get("evidence_adequate"), bool
        )
    if arm == "question_only":
        return "intent" in kind and bool(
            row.get("intent_record", {}).get("question_identifies_intent", False)
        )
    return True


def _eligible_rows(rows: list[dict[str, Any]], arm: str, label: str) -> list[dict[str, Any]]:
    selected = [row for row in rows if _eligible(row, arm, label)]
    if arm != "question_only" and label != "evidence_adequate":
        return selected
    labels: dict[str, set[str]] = defaultdict(set)
    for row in selected:
        if row["pair_id"]:
            labels[row["pair_id"]].add(canonical(_field_labels(row)[label]))
    return [row for row in selected if len(labels.get(row["pair_id"], ())) >= 2]


def _control_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    train = [row for row in rows if row["split"] == "TRAIN"]
    output: dict[str, Any] = {}
    labels_by_arm = {
        "full": [
            "full_action",
            "analysis_class",
            "operation",
            "observation_ids",
            "measurement_claims",
            "relationship_claims",
            "joint_claims",
            "evidence_adequate",
        ],
        "question_only": ["analysis_class", "joint_claims"],
        "observations_only": ["evidence_adequate"],
        "metadata_only": ["evidence_adequate"],
    }
    for split in ("DEV", "DEV-OOD"):
        test = [row for row in rows if row["split"] == split]
        output[split] = {}
        full_actions: dict[str, str] = {}
        for arm, labels in labels_by_arm.items():
            output[split][arm] = {}
            for label in labels:
                eligible_test = _eligible_rows(test, arm, label)
                eligible_train = _eligible_rows(train, arm, label)
                predictions = _control_predictions(eligible_train, eligible_test, arm, label)
                full_predictions = (
                    predictions
                    if arm == "full"
                    else _control_predictions(eligible_train, eligible_test, "full", label)
                )
                if arm == "full" and label == "full_action":
                    full_actions = predictions
                majority_counts = Counter(
                    canonical(_field_labels(row)[label]) for row in eligible_train
                )
                majority = (
                    min(majority_counts, key=lambda value: (-majority_counts[value], value))
                    if majority_counts
                    else None
                )
                grouped: dict[str, list[bool]] = defaultdict(list)
                full_grouped: dict[str, list[bool]] = defaultdict(list)
                majority_grouped: dict[str, list[bool]] = defaultdict(list)
                n = 0
                for row in eligible_test:
                    prediction = predictions.get(row["example_id"])
                    if prediction is None:
                        continue
                    actual = canonical(_field_labels(row)[label])
                    grouped[str(row.get("scenario_id", row["example_id"]))].append(
                        prediction == actual
                    )
                    full_grouped[str(row.get("scenario_id", row["example_id"]))].append(
                        full_predictions.get(row["example_id"]) == actual
                    )
                    majority_grouped[str(row.get("scenario_id", row["example_id"]))].append(
                        majority == actual
                    )
                    n += 1
                cluster_scores = [sum(values) / len(values) for values in grouped.values()]
                full_scores = [sum(values) / len(values) for values in full_grouped.values()]
                majority_scores = [
                    sum(values) / len(values) for values in majority_grouped.values()
                ]
                arm_score = sum(cluster_scores) / len(cluster_scores) if cluster_scores else None
                full_score = sum(full_scores) / len(full_scores) if full_scores else None
                majority_score = (
                    sum(majority_scores) / len(majority_scores) if majority_scores else None
                )
                output[split][arm][label] = {
                    "correct": sum(sum(v) for v in grouped.values()),
                    "eligible_rows": n,
                    "distinct_gold_labels": len(
                        {canonical(_field_labels(row)[label]) for row in eligible_test}
                    ),
                    "clusters": len(grouped),
                    "cluster_weighted_accuracy": round(arm_score, 8)
                    if arm_score is not None
                    else None,
                    "paired_full_accuracy": round(full_score, 8)
                    if full_score is not None
                    else None,
                    "paired_full_minus_restricted": round(full_score - arm_score, 8)
                    if full_score is not None and arm_score is not None
                    else None,
                    "train_majority_accuracy": round(majority_score, 8)
                    if majority_score is not None
                    else None,
                    "full_beats_majority_by_5pp": bool(
                        full_score is not None
                        and majority_score is not None
                        and full_score - majority_score >= 0.05 - 1e-12
                    ),
                    "restricted_within_full_5pp": bool(
                        full_score is not None
                        and arm_score is not None
                        and arm_score - full_score <= 0.05 + 1e-12
                    ),
                }
        ablations: dict[str, Any] = {}
        for feature in ("question", "observations", "metadata"):
            arm = f"full_without_{feature}"
            endpoint, eligible_arm = {
                "question": ("evidence_adequate", "observations_only"),
                "observations": ("joint_claims", "question_only"),
                "metadata": ("full_action", "full"),
            }[feature]
            eligible_train = _eligible_rows(train, eligible_arm, endpoint)
            eligible_test = _eligible_rows(test, eligible_arm, endpoint)
            restricted = _control_predictions(eligible_train, eligible_test, arm, endpoint)
            full = (
                full_actions
                if endpoint == "full_action"
                else _control_predictions(eligible_train, eligible_test, "full", endpoint)
            )
            grouped_restricted: dict[str, list[bool]] = defaultdict(list)
            grouped_full: dict[str, list[bool]] = defaultdict(list)
            changed = 0
            n = 0
            for row in eligible_test:
                expected = canonical(_field_labels(row)[endpoint])
                rp, fp = restricted.get(row["example_id"]), full.get(row["example_id"])
                if rp is None or fp is None:
                    continue
                cluster = str(row.get("scenario_id", row["example_id"]))
                grouped_restricted[cluster].append(rp == expected)
                grouped_full[cluster].append(fp == expected)
                changed += rp != fp
                n += 1
            r_scores = [sum(values) / len(values) for values in grouped_restricted.values()]
            f_scores = [sum(values) / len(values) for values in grouped_full.values()]
            r_score = sum(r_scores) / len(r_scores) if r_scores else None
            f_score = sum(f_scores) / len(f_scores) if f_scores else None
            ablations[feature] = {
                "endpoint": endpoint,
                "eligible_rows": n,
                "clusters": len(r_scores),
                "restricted_exact": round(r_score, 8) if r_score is not None else None,
                "full_exact": round(f_score, 8) if f_score is not None else None,
                "rowwise_decisions_changed": changed,
                "paired_success_both": sum(
                    sum(
                        1
                        for a, b in zip(grouped_restricted[k], grouped_full[k], strict=True)
                        if a and b
                    )
                    for k in grouped_restricted
                ),
            }
        output[split]["one_feature_ablations"] = ablations
        output[split]["full_action_diagnostics"] = _prediction_diagnostics(test, full_actions)
    return output


def _prediction_diagnostics(
    rows: list[dict[str, Any]], predictions: dict[str, str]
) -> dict[str, Any]:
    errors: Counter[str] = Counter()
    pairs: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        if row["example_id"] not in predictions:
            continue
        predicted = v3.json_object(predictions[row["example_id"]])
        expected = _action(row)
        if row["pair_id"]:
            pairs[row["pair_id"]].append(predicted == expected)
        for field in ("analysis_class", "operation"):
            if predicted[field] != expected[field]:
                errors[f"wrong_{field}"] += 1
        for axis in ("measurement", "relationship"):
            if predicted["target_claims"][axis] != expected["target_claims"][axis]:
                errors[f"wrong_{axis}_claims"] += 1
        refs, gold_refs = set(predicted["observation_ids"]), set(expected["observation_ids"])
        if refs - gold_refs:
            errors["spurious_observation"] += 1
        if gold_refs - refs:
            errors["missed_observation"] += 1
        if predicted["analysis_class"] == v3.NONE and expected["analysis_class"] != v3.NONE:
            errors["false_abstention"] += 1
        if expected["analysis_class"] == v3.NONE and predicted["analysis_class"] != v3.NONE:
            errors["false_action"] += 1
    complete = [pair for pair in pairs.values() if len(pair) == 2]
    return {
        "error_counts": dict(sorted(errors.items())),
        "contrast_pairs": len(complete),
        "contrast_pair_joint_exact": sum(all(pair) for pair in complete),
    }


def _token_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        for field, count in row.get("token_counts", {}).items():
            groups[field].append(count)
    return {
        field: {
            "n": len(counts),
            "min": min(counts),
            "max": max(counts),
            "p50": sorted(counts)[math.ceil(len(counts) * 0.50) - 1],
            "p95": sorted(counts)[math.ceil(len(counts) * 0.95) - 1],
            "mean": round(sum(counts) / len(counts), 3),
        }
        for field, counts in groups.items()
    }


def _validate_rows(rows: list[dict[str, Any]]) -> None:
    ids: set[str] = set()
    for row in rows:
        required = {
            "example_id",
            "split",
            "scenario_id",
            "family",
            "template_family",
            "pair_id",
            "intervention",
            "request",
            "visible_request",
            "gold_action",
        }
        missing = required - row.keys()
        if missing:
            raise ValueError(f"{row.get('example_id', '<unknown>')}: missing {sorted(missing)}")
        if row["example_id"] in ids:
            raise ValueError(f"duplicate example_id: {row['example_id']}")
        ids.add(row["example_id"])
        if row["split"] not in SPLITS:
            raise ValueError(f"{row['example_id']}: invalid split {row['split']!r}")


def _split_collisions(
    split_rows: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, dict[str, list[str]]]] = {}
    for split, rows in split_rows.items():
        buckets: dict[str, dict[str, list[str]]] = {
            kind: defaultdict(list)
            for kind in (
                "exact_rendered_input",
                "exact_normalized_question",
                "exact_ordered_observation_tuple",
            )
        }
        for row in rows:
            keys = {
                "exact_rendered_input": canonical(normalize_rendered(row["visible_request"])),
                "exact_normalized_question": normalize(_question(row)),
            }
            if _observations(row):
                keys["exact_ordered_observation_tuple"] = canonical(
                    [_observation_key(obs) for obs in _observations(row)]
                )
            for kind, key in keys.items():
                buckets[kind][key].append(row["example_id"])
        grouped[split] = buckets

    matches: list[dict[str, Any]] = []
    questions = {
        text for buckets in grouped.values() for text in buckets["exact_normalized_question"]
    }
    grams = {text: (ngrams(text), character_ngrams(text)) for text in questions}
    for left, right in combinations(grouped, 2):
        for kind in grouped[left]:
            left_keys, right_keys = grouped[left][kind], grouped[right][kind]
            for key in sorted(left_keys.keys() & right_keys.keys()):
                matches.append(
                    {
                        "kind": kind,
                        "left": left_keys[key][0],
                        "right": right_keys[key][0],
                        "pair_count": len(left_keys[key]) * len(right_keys[key]),
                    }
                )
        left_q, right_q = (grouped[split]["exact_normalized_question"] for split in (left, right))
        for a, b in product(left_q, right_q):
            word_a, char_a = grams[a]
            word_b, char_b = grams[b]
            if (
                a != b
                and max(
                    min(len(word_a), len(word_b)) / max(1, len(word_a), len(word_b)),
                    min(len(char_a), len(char_b)) / max(1, len(char_a), len(char_b)),
                )
                < 0.80
            ):
                continue
            word = _jaccard(word_a, word_b, same_when_empty=a == b)
            char = _jaccard(char_a, char_b, same_when_empty=a == b)
            if max(word, char) >= 0.80:
                matches.append(
                    {
                        "kind": "question_5gram_review",
                        "left": left_q[a][0],
                        "right": right_q[b][0],
                        "word_jaccard": round(word, 8),
                        "character_jaccard": round(char, 8),
                        "pair_count": len(left_q[a]) * len(right_q[b]),
                    }
                )
    return matches


def _measurement_combinations(split_rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    combos: dict[str, Counter[tuple[str, str]]] = {}
    for split, rows in split_rows.items():
        values: Counter[tuple[str, str]] = Counter()
        for row in rows:
            intent = row.get("intent_record", {})
            metric, analysis = intent.get("candidate_measurement_key"), intent.get("analysis_class")
            if metric and analysis and analysis != v3.NONE:
                values[(metric, analysis)] += 1
        combos[split] = values
    train = combos.get("TRAIN", Counter())
    known_metrics = {key[0] for key in train}
    known_analyses = {key[1] for key in train}
    held_out = combos.get("DEV-OOD", Counter()).keys() - (
        train.keys() | combos.get("DEV", Counter()).keys()
    )
    return {
        "by_split": {
            split: {f"{metric}/{analysis}": n for (metric, analysis), n in sorted(values.items())}
            for split, values in combos.items()
        },
        "held_out": [f"{metric}/{analysis}" for metric, analysis in sorted(held_out)],
        "held_out_both_factors_in_train": [
            f"{metric}/{analysis}"
            for metric, analysis in sorted(held_out)
            if metric in known_metrics and analysis in known_analyses
        ],
    }


def audit(
    rows: list[dict[str, Any]],
    *,
    prior_texts: list[str] | None = None,
) -> dict[str, Any]:
    _validate_rows(rows)
    split_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        split_rows[row["split"]].append(row)

    # Scenario/template connected groups are indivisible even when rendered wording differs.
    family_members: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        split = row["split"]
        for field in ("scenario_id", "template_family", "template_skeleton", "pair_id"):
            if row.get(field) is None:
                continue
            family_members[(field, str(row[field]))].add(split)
    structural_leaks = [
        {"kind": field, "key": key, "splits": sorted(splits)}
        for (field, key), splits in sorted(family_members.items())
        if len(splits) > 1
    ]

    collisions = _split_collisions(split_rows)

    if prior_texts:
        prior = {normalize(text) for text in prior_texts}
        for row in rows:
            if normalize(_question(row)) in prior:
                collisions.append(
                    {"kind": "frozen_prior_question_collision", "example_id": row["example_id"]}
                )

    pair_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("pair_id") is not None:
            pair_groups[str(row["pair_id"])].append(row)
    pair_checks: list[dict[str, Any]] = []
    pair_failures = 0
    for pair_id, pair in sorted(pair_groups.items()):
        questions = {normalize(_question(row)) for row in pair}
        observations = {
            canonical([_observation_key(o) for o in _observations(row)]) for row in pair
        }
        actions = {canonical(_action(row)) for row in pair}
        raw_intervention = pair[0]["intervention"]
        kind = (
            str(raw_intervention.get("kind", ""))
            if isinstance(raw_intervention, dict)
            else str(raw_intervention)
        ).casefold()
        invariant = (
            "question"
            if "evidence" in kind.casefold()
            else "observations"
            if "intent" in kind.casefold()
            else None
        )
        intent_fields = [
            "candidate_analysis_class",
            "candidate_requested_claims",
            "candidate_measurement_key",
        ]
        if invariant == "observations":
            intent_fields.append("candidate_observation_indices")
        candidate_intents = {
            canonical({key: row.get("intent_record", {}).get(key) for key in intent_fields})
            for row in pair
        }
        differing_inputs = []
        if len(pair) >= 2:
            baseline = pair[0]
            for row in pair[1:]:
                diffs = []
                if normalize(_question(row)) != normalize(_question(baseline)):
                    diffs.append("question")
                if canonical(_observations(row)) != canonical(_observations(baseline)):
                    diffs.append("observations")
                if canonical(_claims(row)) != canonical(_claims(baseline)):
                    diffs.append("requested_claims")
                differing_inputs.append(diffs)
        one_feature = bool(differing_inputs) and all(len(diff) == 1 for diff in differing_inputs)
        expected_diff = (
            "observations"
            if invariant == "question"
            else "question"
            if invariant == "observations"
            else None
        )
        feature_match = expected_diff is None or all(
            diff == [expected_diff] for diff in differing_inputs
        )
        intent_match = invariant != "question" or len(candidate_intents) == 1
        intent_changed = invariant != "observations" or len(candidate_intents) > 1
        shortcut_pair = "shortcut" in kind or "irrelevant" in kind or "ablation" in kind
        if shortcut_pair:
            declared = (
                raw_intervention.get("changed_feature")
                if isinstance(raw_intervention, dict)
                else None
            )
            feature_match = bool(declared) and all(diff == [declared] for diff in differing_inputs)
            if len(pair) == 2 and declared == "observations":
                a, b = (_observations(row) for row in pair)
                if len(a) == len(b):
                    changes = [
                        (i, old, new)
                        for i, (old, new) in enumerate(zip(a, b, strict=True), 1)
                        if old != new
                    ]
                    if len(changes) == 1:
                        index, old, new = changes[0]
                        changed_cells = {
                            key for key in old.keys() | new.keys() if old.get(key) != new.get(key)
                        }
                        stratum = raw_intervention.get("stratum", "")
                        cell_check = (
                            "measurement" in changed_cells and "date" not in changed_cells
                            if stratum == "same_vs_foreign_measurement_distractor_invariance"
                            else changed_cells == {"value"}
                        )
                        feature_match = (
                            feature_match
                            and cell_check
                            and (f"observation-{index}" not in _action(pair[0])["observation_ids"])
                        )
                    else:
                        feature_match = False
                else:
                    feature_match = False
            intent_match = len(actions) == 1
            intent_changed = True
        valid = (
            len(pair) == 2
            and len({row["scenario_id"] for row in pair}) == 1
            and len({canonical(row["intervention"]) for row in pair}) == 1
            and (invariant is not None or shortcut_pair)
            and (
                invariant is None
                or (len(questions) == 1 if invariant == "question" else len(observations) == 1)
            )
            and (len(actions) > 1 if not shortcut_pair else len(actions) == 1)
            and one_feature
            and feature_match
            and intent_match
            and intent_changed
        )
        pair_checks.append(
            {
                "pair_id": pair_id,
                "rows": len(pair),
                "intervention": kind,
                "invariant": invariant,
                "candidate_intents": len(candidate_intents),
                "input_differences": differing_inputs,
                "gold_actions": len(actions),
                "valid": valid,
            }
        )
        pair_failures += not valid
    pair_strata = Counter(
        str(row.get("intervention", {}).get("stratum", "UNSPECIFIED"))
        if isinstance(row.get("intervention"), dict)
        else "UNSPECIFIED"
        for pair in pair_groups.values()
        for row in pair[:1]
    )

    distributions: dict[str, Any] = {}
    for split, subset in sorted(split_rows.items()):
        split_actions = [canonical(_action(row)) for row in subset]
        targets = [str(row.get("target_text", "")) for row in subset]
        distributions[split] = {
            "rows": len(subset),
            "scenario_clusters": len({str(row["scenario_id"]) for row in subset}),
            "families": dict(sorted(Counter(str(row["family"]) for row in subset).items())),
            "templates": dict(
                sorted(Counter(str(row["template_family"]) for row in subset).items())
            ),
            "unique_actions": len(set(split_actions)),
            "action_entropy_bits": entropy(split_actions),
            "unique_targets": len(set(targets)),
            "target_entropy_bits": entropy(targets),
            "analysis_classes": dict(
                sorted(Counter(_action(row)["analysis_class"] for row in subset).items())
            ),
            "operations": dict(
                sorted(Counter(_action(row)["operation"] for row in subset).items())
            ),
            "tokens": _token_summary(subset),
            "runtime_outcomes": dict(
                sorted(
                    Counter(row["runtime"]["outcome"] for row in subset if "runtime" in row).items()
                )
            ),
            "runtime_reason_codes": dict(
                sorted(
                    Counter(
                        code
                        for row in subset
                        if "runtime" in row
                        for code in row["runtime"]["reason_codes"]
                    ).items()
                )
            ),
            "unique_normalized_questions": len({normalize(_question(row)) for row in subset}),
            "unique_question_5grams": len(set().union(*(ngrams(_question(row)) for row in subset)))
            if subset
            else 0,
            "joint_claim_patterns": dict(
                sorted(Counter(_joint_pattern(row) for row in subset).items())
            ),
            "visible_observation_counts": dict(
                sorted(Counter(str(len(_observations(row))) for row in subset).items())
            ),
            "selected_observation_counts": dict(
                sorted(
                    Counter(
                        str(len(_action(row).get("observation_ids", []))) for row in subset
                    ).items()
                )
            ),
        }

    arms = {
        "full": [
            "full_action",
            "analysis_class",
            "operation",
            "observation_ids",
            "measurement_claims",
            "relationship_claims",
            "joint_claims",
            "evidence_adequate",
        ],
        "question_only": ["analysis_class", "joint_claims"],
        "observations_only": ["evidence_adequate"],
        "metadata_only": ["evidence_adequate"],
    }
    shortcut: dict[str, Any] = {}
    train = split_rows.get("TRAIN", [])
    for arm, labels in arms.items():
        shortcut[arm] = {
            "fields": {
                label: _ambiguity(_eligible_rows(rows, arm, label), arm, [label])[label]
                for label in labels
            },
            "train_cluster_lookup_ceiling": {
                label: _cluster_weighted_ceiling(_eligible_rows(train, arm, label), arm, label)
                for label in labels
            },
        }

    controls = _control_results(rows)
    measurement_combinations = _measurement_combinations(split_rows)
    primary_control_criteria = {
        f"{arm}.{label}": (
            controls.get("DEV", {})
            .get(arm, {})
            .get(label, {})
            .get("full_beats_majority_by_5pp", False),
            controls.get("DEV", {})
            .get(arm, {})
            .get(label, {})
            .get("restricted_within_full_5pp", False),
            controls.get("DEV", {}).get(arm, {}).get(label, {}).get("eligible_rows", 0),
            controls.get("DEV", {}).get(arm, {}).get(label, {}).get("distinct_gold_labels", 0),
        )
        for arm, label in (
            ("question_only", "analysis_class"),
            ("question_only", "joint_claims"),
            ("observations_only", "evidence_adequate"),
            ("metadata_only", "evidence_adequate"),
        )
    }
    full_action_metrics = controls.get("DEV", {}).get("full", {}).get("full_action", {})

    return {
        "schema": REPORT_SCHEMA,
        "rows": len(rows),
        "splits": distributions,
        "split_isolation": {
            "structural_leaks": structural_leaks,
            "cross_split_collisions": collisions,
            "measurement_analysis": measurement_combinations,
        },
        "collision_summary": {
            "normalization": (
                "Unicode casefold; retain Unicode word characters; collapse punctuation and "
                "whitespace to single spaces"
            ),
            "question_5gram_threshold": 0.80,
            "cross_split_pair_denominator": sum(
                len(split_rows[a]) * len(split_rows[b])
                for a, b in (("TRAIN", "DEV"), ("TRAIN", "DEV-OOD"), ("DEV", "DEV-OOD"))
            ),
            "matches_by_kind": {
                kind: sum(c.get("pair_count", 1) for c in collisions if c["kind"] == kind)
                for kind in sorted({c["kind"] for c in collisions})
            },
            "disposition": "review_required_for_question_5gram_review"
            if any(c["kind"] == "question_5gram_review" for c in collisions)
            else "no_review_matches",
        },
        "contrastive": {"pairs": pair_checks, "invalid_pairs": pair_failures},
        "contrastive_strata": dict(sorted(pair_strata.items())),
        "shortcut_audit": shortcut,
        "metadata_control": {
            "host_claim_fields_empty": all(not _claims_nonempty(row) for row in rows),
            "unique_host_claim_values": len({canonical(_claims(row)) for row in rows}),
            "metadata_invariant": len({canonical(_claims(row)) for row in rows}) <= 1,
            "metadata_only_matches_majority_on_dev": (
                controls.get("DEV", {})
                .get("metadata_only", {})
                .get("evidence_adequate", {})
                .get("cluster_weighted_accuracy")
                == controls.get("DEV", {})
                .get("metadata_only", {})
                .get("evidence_adequate", {})
                .get("train_majority_accuracy")
            ),
        },
        "controls": controls,
        "admission": {
            "structural_isolation_pass": not structural_leaks,
            "held_out_compositional_combination": bool(
                DECLARED_OOD.issubset(measurement_combinations["held_out_both_factors_in_train"])
            ),
            "exact_collision_pass": not any(
                c["kind"]
                in {
                    "exact_rendered_input",
                    "exact_normalized_question",
                    "exact_ordered_observation_tuple",
                    "frozen_prior_question_collision",
                }
                for c in collisions
            ),
            "contrastive_pass": pair_failures == 0 and REQUIRED_CONTRASTS.issubset(pair_strata),
            "missing_contrast_strata": sorted(REQUIRED_CONTRASTS - pair_strata.keys()),
            "decision_family_coverage": REQUIRED_FAMILIES.issubset({row["family"] for row in rows}),
            "at_least_12_actions_overall": len({canonical(_action(row)) for row in rows}) >= 12,
            "four_joint_claim_patterns_overall": len(
                {
                    (
                        bool(_action(row).get("target_claims", {}).get("measurement")),
                        bool(_action(row).get("target_claims", {}).get("relationship")),
                    )
                    for row in rows
                }
            )
            == 4,
            "at_least_20_actions_per_target_split": all(
                len(split_rows.get(split, [])) < size
                or distributions.get(split, {}).get("unique_actions", 0) >= 20
                for split, size in (("TRAIN", 6000), ("DEV", 600), ("DEV-OOD", 300))
            ),
            "visible_observation_coverage": set(range(1, 7)).issubset(
                {len(_observations(row)) for row in rows}
            )
            and all(len(_observations(row)) <= 6 for row in rows),
            "dev_full_action_beats_majority_by_5pp": bool(
                full_action_metrics.get("full_beats_majority_by_5pp", False)
            ),
            "dev_variable_endpoints_pass": all(
                rows_count > 0 and labels >= 2 and beats_majority and restricted_within
                for beats_majority, restricted_within, rows_count, labels in (
                    primary_control_criteria.values()
                )
            ),
            "dev_variable_endpoint_details": {
                key: {
                    "full_beats_majority_by_5pp": values[0],
                    "restricted_within_full_5pp": values[1],
                    "eligible_rows": values[2],
                    "distinct_gold_labels": values[3],
                }
                for key, values in primary_control_criteria.items()
            },
        },
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", nargs="+", type=Path, help="synthetic A2 audit JSONL files")
    parser.add_argument(
        "--prior-questions", type=Path, help="JSONL corpus of frozen prior questions to check"
    )
    parser.add_argument("--output", type=Path, help="write canonical audit report here")
    args = parser.parse_args()
    prior = (
        [row["question"] for row in read_jsonl(args.prior_questions)]
        if args.prior_questions
        else None
    )
    report = audit([row for path in args.rows for row in read_jsonl(path)], prior_texts=prior)
    payload = json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
