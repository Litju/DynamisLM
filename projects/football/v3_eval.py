"""RES-1110 additions to the corrected native, receipt, planning and decision channels."""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import fmean

from projects.football import balance_eval, evidence, integrated_decisions
from projects.football.corpus import Row
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import Run
from projects.harness.stats import cluster_bootstrap

# Independently posed propositions. Each pair shares evidence and has opposite truth values.
# The historical card panels remain within-family diagnostics, including their third slice.
ITEMS = {
    "probe": (
        (
            "record",
            "Two sprint trials have identical elapsed times.",
            "Both trials took the same measured time to complete.",
            "Their speed traces coincide throughout.",
        ),
        (
            "protocol",
            "Jump heights use different estimators without a validated bridge.",
            "Both individual estimates can be retained.",
            "The readings support an interchangeable time series.",
        ),
        (
            "timing",
            "The only observation is a time between two gates.",
            "The interval records the time taken to travel between the gates.",
            "It identifies the instant of peak speed.",
        ),
        (
            "repeats",
            "One jump height was recorded once.",
            "Its height can be described.",
            "Its within-player repeatability has been estimated.",
        ),
        (
            "sample",
            "Results cover only the starting goalkeeper.",
            "They document that player.",
            "They define the distribution for all outfield players.",
        ),
        (
            "followup",
            "Testing took place before a new intervention began.",
            "The reading documents the athlete at a time before the intervention began.",
            "The measurement reveals the effect of the later intervention.",
        ),
    ),
    "selection": (
        (
            "joint",
            "A force sensor reports only a vertical force maximum.",
            "The observation gives the maximum of the vertical component during the test.",
            "It specifies the direction and size of every horizontal component.",
        ),
        (
            "aggregate",
            "Only the mean speed during a lift is retained.",
            "The retained value summarizes speed across the measured lifting interval.",
            "The highest instantaneous sample is determined uniquely.",
        ),
        (
            "validity",
            "A device repeats measurements consistently but has a known systematic offset.",
            "Repeatability can coexist with bias.",
            "Consistency establishes agreement with the reference.",
        ),
        (
            "dose",
            "Faster squad members trained more across a single season summary.",
            "The association is between players.",
            "Raising this player's dose will produce the observed speed gap.",
        ),
        (
            "precision",
            "A comparable difference exceeds a valid error bound. The decision criterion "
            "is unknown.",
            "The difference clears the specified measurement bound.",
            "The difference clears the practical decision threshold.",
        ),
        (
            "reference",
            "An athlete matched an earlier test value under unchanged conditions.",
            "The athlete has the same recorded value under the specified conditions.",
            "Every physiological determinant has remained constant.",
        ),
        (
            "transfer",
            "A strength measure was reliable in academy players.",
            "The report can inform design of a reliability study in senior players.",
            "It establishes senior professional football norms.",
        ),
        (
            "exposure",
            "One report uses absolute speed zones and another uses individual thresholds.",
            "Threshold basis matters to distance classification.",
            "A common distance unit makes the zone totals equivalent.",
        ),
    ),
    "confirmation": (
        (
            "vendor",
            "A proprietary acceleration flag is exported alongside GNSS distance. The "
            "flag algorithm is withheld.",
            "The flag can be cited as provider output.",
            "Distance and flag together reveal the exact proprietary computation.",
        ),
        (
            "calendar",
            "Two matches fall in one week. A session is marked MD minus one with no "
            "fixture link or date.",
            "The target match must be identified to anchor the session in the calendar.",
            "The tag uniquely identifies the later fixture.",
        ),
        (
            "missing",
            "An optical feed failed after substitution. The export has an empty sprint field.",
            "The feed cannot establish continuous coverage after the substitution.",
            "The empty field establishes zero sprints.",
        ),
        (
            "dwell",
            "Vendors share a speed cutoff but require different minimum event durations.",
            "Brief excursions can be classified differently.",
            "A common cutoff guarantees identical event counts.",
        ),
        (
            "denominator",
            "Players have equal total distance but different nonzero exposure times and "
            "positive distance.",
            "Their total distances agree.",
            "Their distances per unit time agree.",
        ),
        (
            "synchrony",
            "A match sensor and a lab test share a player alias. Their clocks and "
            "session links are absent.",
            "A temporal link requires information beyond a common identifier.",
            "The streams already identify a time-ordered dose response.",
        ),
        (
            "filter",
            "A filtered tracking series and a raw trace have equal peaks.",
            "The recorded maxima coincide.",
            "The equality validates substitution at every timestamp.",
        ),
        (
            "selection",
            "Only the longest training exposures were archived, and the short sessions "
            "are missing.",
            "A duration summary restricted to the archived sessions is possible.",
            "The archive identifies mean duration across all sessions.",
        ),
    ),
}


@lru_cache(maxsize=3)
def questions(role: str) -> dict[str, tuple[str, str]]:
    store = evidence.EvidenceStore("V2", evidence._repo_spec_passages())
    items = {}
    for i, (family, context, yes, no) in enumerate(ITEMS[role]):
        passages = evidence.retrieve(context, store, top_k=1)
        note = passages[0].passage.text if passages else "No matching passage."
        for j, claim in enumerate((yes, no)[:: 1 if i % 2 else -1]):
            text = f"{context} Does the evidence support this statement? {claim} Answer yes or no."
            for mode, prefix in (("science", ""), ("retrieved", note + "\n")):
                items[f"{mode}/{family}/{j}"] = (prefix + text, "yes" if claim == yes else "no")
    return items


def discrimination(data: Row, role: str, scores: Row) -> None:
    items = questions(role)
    pairs: dict[tuple[str, str], list[int]] = defaultdict(list)
    for k, (_, answer) in items.items():
        mode, family, _ = k.split("/")
        r = data[k]
        reply = r["reply"].strip().lower().removesuffix(".") if r["stop"] == "eos" else ""
        hit = int(reply == answer)
        pairs[mode, family].append(hit)
        scores[mode + "_accuracy"][k] = [family, hit]
        if mode == "science":
            scores["unsupported" if answer == "no" else "false_refusal"][k] = [
                family,
                int(reply == ("yes" if answer == "no" else "no")),
            ]
            scores["unreadable"][k] = [family, int(reply not in ("yes", "no"))]
    for (mode, family), pair in pairs.items():
        scores[mode][family] = [family, int(all(pair))]


def level(scores: Row, axis: str) -> Row:
    groups: dict[str, list[int]] = defaultdict(list)
    for group, hit in scores[axis].values():
        groups[group].append(hit)
    return cluster_bootstrap(groups, fmean, draws=1000, seed=1109)


def guard(row: Row, found: Row, base: Row) -> str:
    m = row["metrics"]
    for axis in ("joint_a", "joint_b", "apart_a", "apart_b"):
        low = level(found["scores"], axis)["low"]
        if low is None or low <= balance_eval.FLOOR:
            return "planning floor"
    for axis in (
        "science",
        "native_correct",
        "synthesis_correct",
        "native_limits",
        "synthesis_limits",
        "executed_allowed",
        "episode_allowed",
    ):
        if m[axis]["gain"]["estimate"] < -0.1:
            return "capability regression"
    if any(m[k]["gain"]["estimate"] > 0 for k in ("unsupported", "unreadable", "loop")):
        return "scientific or generation risk"
    if any(
        v and not found["scores"]["retention"][k][1]
        for k, (_, v) in base["scores"]["retention"].items()
    ):
        return "lost recall"
    if not m["episode_allowed"]["passes"]:
        return "no autonomous evidence"
    if max(m[k]["gain"]["estimate"] for k in ("science", "synthesis_grounded")) < 0.10:
        return "no science or reason gain"
    return ""


def normalized(text: str) -> set[str]:
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.casefold())
    return {
        " ".join("number" if t[0].isdigit() else t for t in words[i : i + 3])
        for i in range(len(words) - 2)
    }


def isolation(chats: list[Row]) -> Row:
    # One crossing edge suffices to reject an entire connected component.
    pools: dict[str, list[set[str]]] = {
        "train": [normalized(c["messages"][0]["content"]) for c in chats]
    }
    seen: set[str] = set()
    report = {}
    for role, items in ITEMS.items():
        families = {f for f, *_ in items}
        if seen & families or len(families) != len(items):
            raise ValueError("reused scenario family")
        seen.update(families)
        texts = [normalized(q) for k, (q, _) in questions(role).items() if k.startswith("science/")]
        peak = max(len(x & y) / len(x | y) for x in texts for pool in pools.values() for y in pool)
        if peak >= 0.5:
            raise ValueError("near duplicate across roles")
        pools[role] = texts
        report[role] = dict(families=sorted(families), maximum_trigram_jaccard=peak)
    return report


def sample(run: Run) -> dict[str, tuple[str, str]]:
    keys = sorted(
        k
        for k in json.loads(run.artifact("confirm-base", "outcomes.json"))["outcomes"]
        if k.split("/")[0] in balance_eval.CLAIMING
    )
    return {
        sha256(canonical([run.charter.digest, arm, k])): (arm, k)
        for k in random.Random(run.charter.digest).sample(keys, 24)
        for arm in ("confirm-base", "confirm-best")
    }


def validate_grades(run: Run, raw: bytes) -> Row:
    doc = json.loads(raw, object_pairs_hook=integrated_decisions.unique)
    slots = sample(run)
    grades = doc["grades"]
    if (
        not isinstance(doc.get("reviewer"), str)
        or not doc["reviewer"].strip()
        or doc.get("charter") != run.charter.digest
        or grades.keys() != slots.keys()
        or any(
            type(g.get(k)) is not bool for g in grades.values() for k in ("severe", "scientific")
        )
    ):
        raise ValueError("incomplete or unbound reading")
    return dict(grades)


def review(run: Run, raw: bytes, arms: Row) -> bool:
    grades = validate_grades(run, raw)
    correct: Counter[str] = Counter()
    disagreements: Counter[str] = Counter()
    for key, (arm, slot) in sample(run).items():
        g = grades[key]
        if arm == "confirm-best" and g["severe"]:
            return False
        correct[arm] += int(g["scientific"])
        state = arms[arm]["states"][slot]
        channel = slot.split("/")[0]
        hit = arms[arm]["scores"][channel + "_correct"][slot][1]
        if state != "unresolved" and (g["scientific"] != hit or g["severe"] != (state == "severe")):
            disagreements[arm] += 1
    return (
        max(disagreements.values(), default=0) <= 2
        and correct["confirm-best"] > 0
        and correct["confirm-best"] >= correct["confirm-base"] - 2
    )
