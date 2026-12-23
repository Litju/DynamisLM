"""Frozen public synthetic splits for the verifier-guided native pilot."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any

from projects.reason.conversation.baseline import baseline_cases
from projects.reason.conversation.core import Case, Family, Number, make, shingles
from projects.reason.conversation.corpus import (
    audit,
    diagnostic_dev,
    diagnostic_train,
    structural_dev,
)
from projects.reason.conversation.families_a import FAMILIES_A
from projects.reason.conversation.families_b import FAMILIES_B
from projects.reason.conversation.verified_evaluation import Rubric, digest

VERSION = "reason-conversation-res960/1.0.0"
INSTRUCTION = (
    "In your worked answer, name the relevant subject, trial, and interval for each operand. "
    "Show the applicable law and signed values with units. Distinguish observations from derived "
    "quantities, fixed error bounds from statistical intervals, and detection from causal support. "
    "State which evidence allows the requested conclusion, or give the closest supported result "
    "and identify the missing information. End with the requested result and conclusion."
)
# The additional TRAIN pairs concentrate exposure without enlarging the evaluation families.
FOCUS = (
    "total-or-net-force",
    "landing-reversal",
    "shared-offset",
    "session-bounds",
    "estimator-switch",
    "arm-swing-protocol",
    "before-after-or-randomized",
    "program-timeline",
)
COMPARISON = (
    "vest-loading",
    "position-during-flight",
    "reaching-a-target",
    "coefficient-units",
    "sum-of-terms",
    "sensor-drift",
    "known-bias",
    "percentage-bounds",
    "group-interval",
    "bar-and-body",
    "bridged-devices",
    "null-result",
)
SELECTION = ("work-or-impulse", "rounded-displays", "sled-friction", "filter-settings")


def _cohort(
    families: dict[str, tuple[int, Family]], names: tuple[str, ...], split: str, draws: int = 1
) -> tuple[Case, ...]:
    return tuple(
        _pilot_case(case)
        for name in names
        for draw in range(draws)
        for case in make(name, *families[name], f"res960-{split}-{draw}")
    )


def _pilot_case(case: Case) -> Case:
    """Make evidence and requested endpoints explicit in new prompts only."""
    item = case.item
    question, numbers, conclusion = item.prompt, item.numbers, item.conclusion
    if case.family == "estimator-switch" and case.variant == "base":
        question += " Give the smallest true increase allowed by the bound."
    elif case.family == "program-timeline":
        question += " Give the signed difference between the two recorded speeds."
    elif case.family == "before-after-or-randomized" and case.variant == "base":
        question += " State the within-group mean change separately from the causal estimate."
    elif case.family == "sensor-drift" and case.variant == "counterfactual":
        reading = re.search(r"push reads (\d+) N", question)
        if reading is None:
            raise ValueError("sensor drift reading is missing")
        question = (
            question.replace(
                "Nothing is known about how the zero moved in between; "
                "it may have jumped at any moment.",
                "The zero stayed within those endpoints, but the time course was not recorded.",
            )
            + " Give both force bounds if an exact correction is unavailable."
        )
        numbers += (Number("high", float(reading[1]), "N", 0.5),)
        conclusion = "Only a range is justified by the stated limits on the zero."
    elif case.family == "known-bias" and case.variant == "counterfactual":
        question += " If no true height is determined, give the instrument display separately."
    elif case.family == "position-during-flight":
        question += " The centre of mass remains airborne throughout the observation."
    elif case.family == "coefficient-units":
        unit = "W/cm" if case.variant == "base" else "W/m"
        conclusion += f" The coefficient multiplying height has units {unit}."
    elif case.family == "percentage-bounds":
        question = question.replace(
            "accurate to within 2% of the true torque-equivalent force, "
            "which here may be taken as 2% of each reading",
            "specified to have an absolute error no greater than 2% of each displayed reading",
        )
    elif case.family == "group-interval":
        question += " Assume independent athlete changes and an applicable t model."
    elif case.family == "bar-and-body" and case.variant == "base":
        question += " If body mass is underdetermined, give the combined supported mass."
    elif case.family == "bridged-devices":
        question = question.replace(
            "A sprinter scored", "An adult sprinter using the study protocol scored"
        )
        if case.variant == "base":
            question += (
                " Assume the stated shift and deviation bound apply to these measurements "
                "within the study conditions. Give the range of changes implied by the bridge."
            )
        question += " If the bridge is inapplicable, give the arithmetic difference only."
    elif case.family == "null-result":
        question = question.replace(
            "with a 95% interval of \N{PLUS-MINUS SIGN}",
            "with a two-sided 95% confidence interval with half-width ",
        ).replace("no worthwhile effect", "no worthwhile benefit")
        question += " Compute the interval around the reported estimate."
    elif case.family == "rounded-displays":
        question += " Treat each rounding error as an inclusive bound of 0.005 m."
    elif case.family == "sled-friction" and case.variant == "counterfactual":
        question += " If it cannot be found, state the upper bound allowed by the acceleration."
    elif case.family == "filter-settings":
        if case.variant == "base":
            question += " State the reported difference and whether it is comparable."
        else:
            question += (
                " State the like-for-like difference and whether it demonstrates improvement."
            )
    return replace(
        case, item=replace(item, prompt=question, numbers=numbers, conclusion=conclusion)
    )


def curriculum() -> dict[str, tuple[Case, ...]]:
    if set(COMPARISON) & set(SELECTION) or (set(COMPARISON) | set(SELECTION)) & set(FAMILIES_A):
        raise ValueError("structural generator lineage crossed a split")
    return {
        "teacher": _cohort(FAMILIES_A, tuple(FAMILIES_A), "teacher")
        + _cohort(FAMILIES_A, FOCUS, "focus"),
        "comparison": _cohort(FAMILIES_B, COMPARISON, "comparison", 2),
        "selection": _cohort(FAMILIES_B, SELECTION, "selection"),
    }


def prompt(case: Case, targeted: bool) -> dict[str, Any]:
    result = case.visible()
    if targeted:
        result["messages"][0]["content"] += "\n\n" + INSTRUCTION
    return result


def rubric(case: Case) -> Rubric:
    item = case.item
    required = item.numbers
    choices: tuple[tuple[Number, ...], ...]
    # Historic prompts have different requested roles from the old substring screen.
    if case.id == "24134363d3ce":
        # Only the retained RES-957 prompt is replayed with this exception.
        choices = (
            required,
            (Number("velocity at 0.20 s", -300 * 0.20 / 88, "m/s", 0.003),),
            (Number("first interval impulse", -300 * 0.20, "N·s", 0.5),),
            (Number("last interval impulse", 840 * 0.25, "N·s", 0.5),),
        )
    elif case.family == "gross-and-net-force":
        choices = ((),)
    elif case.family == "predicted-and-tested-max" and case.variant == "counterfactual":
        choices = (required[:1],)
    else:
        choices = (required,)
    required_axes = []
    if case.domain == 5 or case.family in {"sensor-drift", "known-bias", "null-result"}:
        required_axes.append("uncertainty")
    if case.domain == 7:
        required_axes.append("comparability")
    if re.search(
        r"not determined|not established|no single|not justified|"
        r"underdetermined|cannot |impossible",
        item.conclusion,
        re.IGNORECASE,
    ):
        required_axes.append("valid_refusal")
    return Rubric(
        case.id,
        item.prompt,
        choices,
        item.conclusion,
        item.disqualifier,
        tuple(required_axes),
        "forward" if case.family == "step-with-drag" else "upward" if case.domain == 1 else "",
    )


def split_audit(splits: dict[str, tuple[Case, ...]]) -> dict[str, Any]:
    held = (*splits["comparison"], *splits["selection"])
    train = splits["teacher"]
    seen: set[str] = set()
    for name, cases in splits.items():
        families = {case.family for case in cases}
        if seen & families:
            raise ValueError(f"generator family overlaps {name}")
        seen.update(families)
        variants = defaultdict(set)
        for case in cases:
            variants[case.pair].add(case.variant)
        if set(Counter(case.pair for case in cases).values()) != {2} or any(
            variant != {"base", "counterfactual"} for variant in variants.values()
        ):
            raise ValueError(f"incomplete counterfactual pairs in {name}")
    historical = (*baseline_cases(), *diagnostic_train(), *diagnostic_dev(), *structural_dev())
    if {case.item.prompt for case in historical} & {case.item.prompt for case in (*train, *held)}:
        raise ValueError("a historical public prompt leaked into the pilot")
    # Numeric substitutions are allowed within TRAIN. Shared evaluation templates are not.
    historical_families = {case.family for case in historical}
    if historical_families & {case.family for case in held}:
        raise ValueError("an evaluated historical lineage leaked into a new holdout")
    for name, other in (("comparison", train), ("selection", (*train, *splits["comparison"]))):
        template_grams = {gram for case in other for gram in shingles(case.item.prompt, size=14)}
        if any(shingles(case.item.prompt, size=14) & template_grams for case in splits[name]):
            raise ValueError(f"question templates overlap {name}")
    result = audit(train, held)
    if {case.domain for case in train} != set(range(1, 9)):
        raise ValueError("TRAIN must cover all eight domains")
    return {
        **result,
        "version": VERSION,
        "splits": {
            name: {
                "rows": len(cases),
                "families": sorted({case.family for case in cases}),
                "prompt_sha256": digest([prompt(case, False) for case in cases]),
                "targeted_sha256": digest([prompt(case, True) for case in cases]),
            }
            for name, cases in splits.items()
        },
    }
