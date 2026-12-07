"""Read-only, aggregate leakage comparison with the frozen exposed cohorts."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.contracts import a02_v3_decision
from projects.action.evaluation import a02_v3_score
from projects.action.operations import a1_cases, a1_retrospective
from projects.action.training import a02_v3_synthetic


def frozen_cohorts() -> dict[str, list[dict[str, Any]]]:
    data = a02_v3_decision.load_protocol()["data"]
    cohorts = {"A0.2 exposed": [case["request"] for case in a02_v3_score._cases().values()]}
    for key in ("training", "heldout_evaluation"):
        spec = data[key]
        rows = a02_v3_synthetic.generate(spec["split"], spec["seed"], spec["count"])
        if a02_v3_synthetic.manifest_sha256(rows) != spec["manifest_sha256"]:
            raise ValueError(f"Frozen A0.2 corpus differs: {key}")
        cohorts[f"A0.2 {key}"] = [row["request"] for row in rows]
    cohorts["A1 exposed"] = [
        a1_cases.deployed_request(case) for case in a1_cases.load_manifest()["cases"]
    ]
    if a1_retrospective.available():
        cohorts["RES-774"] = [row["request"] for row in a1_retrospective.cohort_request()]
    return cohorts


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def grams(text: str) -> set[str]:
    words = text.split()
    return {" ".join(words[index : index + 5]) for index in range(len(words) - 4)}


def compare(
    rows: Iterable[dict[str, Any]], cohorts: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Return A2 IDs and withheld-source digests for collisions without copying source text."""
    rows = tuple(rows)
    report: dict[str, Any] = {}
    for name, requests in cohorts.items():
        texts = {
            normalize(request[field])
            for request in requests
            for field in ("question", "objective")
            if isinstance(request.get(field), str)
        } - {""}
        value_tuples = {_values(request) for request in requests} - {()}
        text_grams = {text: grams(text) for text in texts}
        index = defaultdict(set)
        for text, tokens in text_grams.items():
            for token in tokens:
                index[token].add(text)
        matches: list[dict[str, Any]] = []
        for row in rows:
            request = row["request"]
            text = normalize(request["question"])
            tokens = grams(text)
            candidates = set().union(*(index[token] for token in tokens if token in index))
            near = sorted(
                v3.sha256(other.encode())
                for other in candidates - {text}
                if 5 * len(tokens & text_grams[other]) >= 4 * len(tokens | text_grams[other])
            )
            exact, values = text in texts, _values(request) in value_tuples
            if exact or values or near:
                matches.append(
                    {
                        "example_id": row["example_id"],
                        "exact_text": exact,
                        "exact_ordered_values": values,
                        "near_text_sha256": near,
                    }
                )
        report[name] = {
            "requests": len(requests),
            "distinct_normalized_texts": len(texts),
            "checked_a2_rows": len(rows),
            "requests_sha256": v3.sha256(v3.canonical(requests).encode()),
            "matches": matches,
        }
    return {"cohorts": report, "unavailable": sorted({"RES-774"} - cohorts.keys())}


def _values(request: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(observation["value"] for observation in request["observations"])
