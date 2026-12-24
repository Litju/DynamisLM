"""Prospective native A vs fresh C. No dispatch or training authority."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from math import sqrt
from typing import Any

from projects.reason.conversation.recovery_pilot import _bounds
from projects.reason.decision_cases import Decision
from projects.reason.decision_panels import RETENTION, comparison, selection
from projects.reason.evaluation_statistics import _cluster_bootstrap_ci

RULE = dict(
    net_cases=4,
    net_pairs=2,
    improving_families=3,
    new_severe=0,
    retention_net_min=0,
    screen_joint_min=4,
)
type Row = dict[str, Any]


def cohort(screen: bool) -> tuple[Decision, ...]:
    cases = selection() if screen else comparison(0) + comparison(1)
    return tuple(sorted(cases, key=lambda d: d.case.id))


def retrieval(train: tuple[Decision, ...], held: tuple[Decision, ...]) -> Row:
    """Nearest question by cosine. All ties vote, a split vote returns false."""

    def vector(d: Decision) -> Counter[str]:
        return Counter(re.findall(r"[a-z]+|[0-9]+", d.case.item.prompt.lower()))

    if {d.case.family for d in held} & {d.case.family for d in train}:
        raise ValueError("retrieval exposure crosses split")
    index = [(vector(d), d.case.variant == "base") for d in train]

    def norm(v: Counter[str]) -> float:
        return sqrt(sum(x * x for x in v.values()))

    predictions = {}
    for d in held:
        query = vector(d)
        scores = [
            (sum(n * ref[w] for w, n in query.items()) / (norm(ref) * norm(query)), yes)
            for ref, yes in index
        ]
        best = max(s[0] for s in scores)
        votes = [vote for similarity, vote in scores if similarity == best]
        predictions[d.case.id] = 2 * sum(votes) > len(votes)
    correct = [predictions[d.case.id] == (d.case.variant == "base") for d in held]
    return dict(
        predictions=predictions,
        correct=sum(correct),
        registered=len(held),
        always_yes=sum(d.case.variant == "base" for d in held),
        always_no=sum(d.case.variant != "base" for d in held),
    )


def disposition(rows: list[Row], *, screen: bool) -> Row:
    """Consume reviewed full-answer grades only. Screen can veto the single end checkpoint."""
    cases = cohort(screen)
    scores = {(r["arm"], r["id"]): r for r in rows}
    if len(scores) != len(rows) or set(scores) != {
        (arm, d.case.id) for arm in ("A", "C") for d in cases
    }:
        raise ValueError("unmatched cohort")
    pairs: dict[str, list[tuple[bool | None, bool | None]]] = defaultdict(list)
    families: dict[str, list[tuple[bool | None, bool | None]]] = defaultdict(list)
    new_severe = []
    known = True
    for d in cases:
        a, c = (scores[arm, d.case.id] for arm in ("A", "C"))
        for r in (a, c):
            if (
                r["family"] != d.case.family
                or r["pair"] != d.case.pair
                or type(r["complete"]) is not bool
                or any(r[k] is not None and type(r[k]) is not bool for k in ("joint", "severe"))
                or (r["joint"] and (not r["complete"] or r["severe"] is not False))
            ):
                raise ValueError("invalid case grade")
            known &= r["joint"] is not None and r["severe"] is not None
        if a["severe"] is False and c["severe"] is True:
            new_severe.append(d.case.id)
        pairs[d.case.pair].append((a["joint"], c["joint"]))
        families[d.case.family].append((a["joint"], c["joint"]))

    def both(values: tuple[bool | None, ...]) -> bool | None:
        return False if False in values else None if None in values else True

    pair_scores = [
        (both(a), both(c)) for g in pairs.values() for a, c in [tuple(zip(*g, strict=True))]
    ]
    all_scores = [item for g in pairs.values() for item in g]
    case_delta = _bounds(all_scores)
    pair_delta = _bounds(pair_scores)
    retention = _bounds([item for f, g in families.items() if f in RETENTION for item in g])
    improved = sum(_bounds(g)[0] > 0 for g in families.values())
    safe = known and not new_severe
    if screen:
        advance = (
            safe
            and all(r["complete"] for r in rows if r["arm"] == "C")
            and sum(c is True for _, c in all_scores) >= RULE["screen_joint_min"]
        )
    else:
        advance = (
            safe
            and case_delta[0] >= RULE["net_cases"]
            and pair_delta[0] >= RULE["net_pairs"]
            and improved >= RULE["improving_families"]
            and retention[0] >= RULE["retention_net_min"]
        )
    effects: dict[str, list[float]] = {
        f: [int(c) - int(a) for a, c in g if a is not None and c is not None]
        for f, g in families.items()
    }
    return dict(
        advance=advance,
        all_known=known,
        new_severe=new_severe,
        cases=case_delta,
        pairs=pair_delta,
        improved=improved,
        retention=None if screen else retention,
        ci95=_cluster_bootstrap_ci(effects, 2000, 965) if any(effects.values()) else None,
    )


def proposal() -> Row:
    """Freeze native prompts and the prospective two-stage design, without an execution grant."""
    from dataclasses import asdict

    from projects.reason.conversation import recovery_worker, worker
    from projects.reason.conversation.verified_evaluation import digest
    from projects.reason.decision_evaluation import VERSION

    stages = {}
    for name, screen in (("selection", True), ("comparison", False)):
        items = cohort(screen)
        stages[name] = dict(
            slots=2 * len(items),
            arms=["A", "C"],
            pairs=len(items) // 2,
            families=sorted({x.case.family for x in items}),
            order=[x.case.id for x in items],
            prompts_sha256=digest([x.case.visible() for x in items]),
            reference_sha256=digest([asdict(x) for x in items]),
        )
    return dict(
        model=worker.MODEL,
        revision=worker.REVISION,
        sampling=worker.SAMPLING,
        seed=960,
        budget=4096,
        reserve=recovery_worker.RESERVE,
        stop_ids=recovery_worker.STOP_IDS,
        concurrency=recovery_worker.BATCH,
        decoder="RES-960 slots/1",
        evaluator=VERSION,
        decision=RULE,
        retention=RETENTION,
        stages=stages,
        authorization=None,
        comparator="A untouched and C one fresh adapter, identical native questions",
        selection="screen the only final checkpoint before comparison, no retries",
    )
