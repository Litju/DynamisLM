"""Paired, cluster-level statistics for small studies. Standard library only, so replay is exact."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

# Below this a percentile interval over clusters says more about the clusters than the effect.
MINIMUM_CLUSTERS = 5


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _quantile(ordered: Sequence[float], q: float) -> float:
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def cluster_bootstrap(
    clusters: Mapping[str, Sequence[Any]],
    estimate: Callable[[list[Any]], float | None],
    *,
    draws: int,
    seed: int,
    minimum_clusters: int = MINIMUM_CLUSTERS,
) -> dict[str, Any]:
    """Resample whole clusters. Too few of them gives a point estimate without an interval."""
    names = sorted(clusters)
    if not names or any(not clusters[n] for n in names):
        raise ValueError("every cluster needs at least one observation")
    point = estimate([row for n in names for row in clusters[n]])
    result: dict[str, Any] = {
        "estimate": point,
        "clusters": len(names),
        "observations": sum(len(clusters[n]) for n in names),
        "low": None,
        "high": None,
    }
    if len(names) < max(minimum_clusters, MINIMUM_CLUSTERS):
        return {**result, "note": "too few independent clusters for an interval"}
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        value = estimate([row for n in rng.choices(names, k=len(names)) for row in clusters[n]])
        if value is not None:
            values.append(value)
    if point is None or len(values) < 0.99 * draws:
        return {**result, "note": "the estimator is undefined in too many resamples"}
    values.sort()
    return {**result, "low": _quantile(values, 0.025), "high": _quantile(values, 0.975)}


CELLS = ("base", "adapted", "base_evidence", "adapted_evidence")
# Each contrast is a weight per cell. All are computed on the same items.
CONTRASTS: dict[str, tuple[int, int, int, int]] = {
    "adaptation": (-1, 1, 0, 0),
    "evidence": (-1, 0, 1, 0),
    "adaptation_with_evidence": (0, 0, -1, 1),
    "interaction": (1, -1, -1, 1),
}


def factorial(
    outcomes: Mapping[str, Mapping[str, float]],
    cluster_of: Mapping[str, str],
    *,
    draws: int,
    seed: int,
    minimum_clusters: int = MINIMUM_CLUSTERS,
) -> dict[str, Any]:
    """The matched 2x2: adaptation by evidence, on identical items in all four cells."""
    if set(outcomes) != set(CELLS):
        raise ValueError(f"the comparison needs exactly the cells {CELLS}")
    items = set(outcomes["base"])
    if not items or any(set(outcomes[cell]) != items for cell in CELLS):
        raise ValueError("all four cells must cover the same items")
    if not items <= set(cluster_of):
        raise ValueError("every item needs a cluster")
    clusters: dict[str, list[tuple[float, ...]]] = {}
    for item in sorted(items):
        clusters.setdefault(cluster_of[item], []).append(
            tuple(float(outcomes[cell][item]) for cell in CELLS)
        )
    result: dict[str, Any] = {
        "cells": {cell: _mean([float(v) for v in outcomes[cell].values()]) for cell in CELLS}
    }
    for name, weights in CONTRASTS.items():

        def contrast(rows: list[Any], w: tuple[int, ...] = weights) -> float:
            return _mean([sum(a * b for a, b in zip(w, row, strict=True)) for row in rows])

        result[name] = cluster_bootstrap(
            clusters, contrast, draws=draws, seed=seed, minimum_clusters=minimum_clusters
        )
    return result


def rates(pairs: Sequence[tuple[bool, bool]]) -> dict[str, Any]:
    """Agreement of a judge with the truth, from (truth, judged) pairs."""
    positives = [judged for truth, judged in pairs if truth]
    negatives = [judged for truth, judged in pairs if not truth]
    if not positives or not negatives:
        raise ValueError("calibration needs both correct and incorrect replies")
    sensitivity = sum(positives) / len(positives)
    specificity = 1 - sum(negatives) / len(negatives)
    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "youden": sensitivity + specificity - 1,
        "positives": len(positives),
        "negatives": len(negatives),
    }


def corrected_rate(observed: float, sensitivity: float, specificity: float, floor: float) -> float:
    """Rogan-Gladen prevalence. Refuses a judge whose Youden index is under ``floor``."""
    youden = sensitivity + specificity - 1
    if not 0 < floor <= youden:
        raise ValueError(f"the judge separates too weakly to correct (J = {youden:.2f})")
    return min(1.0, max(0.0, (observed + specificity - 1) / youden))


def wilson(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    if not 0 <= successes <= total or total < 1:
        raise ValueError("invalid count")
    p, n = successes / total, total
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - half) / (1 + z * z / n)), min(1.0, (centre + half) / (1 + z * z / n))
