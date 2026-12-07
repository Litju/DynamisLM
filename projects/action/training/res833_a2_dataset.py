"""Deterministic RES-833 synthetic reference rows; generation alone authorizes no training."""

from __future__ import annotations

import math
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from scripts.a03_scientific_admission import submit_scientific_action_v3
from scripts.research_ask import prepare_request
from scripts.research_scenarios import SyntheticScenario

from projects.action.contracts import a02_v3_contract as v3
from projects.action.inference.a03_token_decoder import Grammar
from projects.action.operations import a02_v3_constrained
from projects.action.operations.res833_operation_projection import expand_s_min, project_s_hist
from projects.action.training.res833_a2_scenarios import (
    MEASUREMENTS,
    Measurement,
    Reading,
    build_scenario,
    display_date,
)

SCHEMA = "RES833_A2_REFERENCE_ROW_V4"
SPLITS = ("TRAIN", "DEV", "DEV-OOD")
_SPLIT_MEASUREMENTS = {
    "TRAIN": tuple(MEASUREMENTS),
    "DEV": tuple(MEASUREMENTS),
    "DEV-OOD": tuple(MEASUREMENTS),
}
_VALUE_BANDS = {split: (0.0, 1.0) for split in SPLITS}


def _at_fraction(split: str, metric: Measurement, fraction: float) -> float:
    lo, hi = _VALUE_BANDS[split]
    precision = 4 if metric.unit in {"m", "s", "m/s"} else 2
    value = metric.min_value + (metric.max_value - metric.min_value) * (lo + (hi - lo) * fraction)
    return round(value, precision)


def _template_skeleton(question: str, metric_label: str) -> str:
    text = re.sub(re.escape(metric_label), "{measurement}", question, flags=re.IGNORECASE)
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "{date}", text)
    return " ".join(text.casefold().split())


def _evidence_adequate(
    request: dict[str, Any],
    indices: tuple[int, ...],
    *,
    candidate_analysis: str,
    enabled: bool,
    require_protocol: bool = False,
) -> bool:
    """Derive support only from selected rendered rows and the declared analysis condition."""
    if not enabled or candidate_analysis not in {
        "SCALAR_ABSOLUTE_CHANGE",
        "SCALAR_RELATIVE_CHANGE",
    }:
        return False
    rows = request.get("observations")
    if not isinstance(rows, list) or len(indices) != 2 or len(set(indices)) != 2:
        return False
    if any(not 1 <= index <= len(rows) for index in indices):
        raise ValueError("candidate intent selects an unresolved observation")
    selected = [rows[index - 1] for index in indices]
    same_measurement_unit = all(
        selected[0].get(key) is not None and selected[0].get(key) == selected[1].get(key)
        for key in ("measurement", "unit")
    )
    protocol_left, protocol_right = selected[0].get("protocol"), selected[1].get("protocol")
    same_protocol = protocol_left is not None and protocol_left == protocol_right
    return (
        same_measurement_unit
        and protocol_left == protocol_right
        and selected[0].get("device") == selected[1].get("device")
        and selected[0].get("date") != selected[1].get("date")
        and (not require_protocol or same_protocol)
    )


_TEXT = {
    "TRAIN": {
        "CHANGE": (
            "How much did {measurement} change from the earliest to the latest reading?",
            "Give final minus initial {measurement}.",
            "Calculate the first-to-last {measurement} difference in its reported units.",
            "Subtract the opening {measurement} reading from the closing one.",
            "What is the absolute {measurement} change from the first test to the last?",
            "Report the numerical gap from the initial to final {measurement} test.",
            "How many units apart are the first and last {measurement} readings?",
            "Measure the numerical change in {measurement} from start to finish.",
        ),
        "CAUSAL": (
            "Calculate the numerical change using just the two endpoints. Could training have "
            "caused that difference?",
            "Report last minus first as the only calculation. Can that change be attributed to "
            "the new programme?",
            "Use an endpoint difference only. Give it in units and evaluate whether the "
            "intervention caused it.",
            "Subtract the earlier value from the later one. Does that observed change establish "
            "training causation?",
            "Quantify the change by comparing only the endpoints. Is there evidence that "
            "strength work caused it?",
            "State the raw difference as the sole analysis. Assess whether the programme was "
            "its cause.",
            "Give the numeric difference between observations only. Can the result identify a "
            "causal training effect?",
            "Use just final minus initial for the analysis. Did the intervention cause that "
            "observed change?",
        ),
        "PRACTICAL": (
            "Report the numerical change and assess its practical importance.",
            "Quantify the difference and say whether staff should act on it.",
            "Give the value shift and assess whether it matters for the athlete's plan.",
            "State the numeric difference and judge its practical meaning.",
            "Calculate first-to-last change and whether it justifies adjusting training.",
            "Quantify the movement and assess its decision relevance.",
            "Give the numerical shift and say whether it warrants action.",
            "Report the raw difference and its importance for practice.",
        ),
        "NONE": (
            "If fewer than two comparable readings are shown, do not report a comparison.",
            "A lone reading cannot establish change; leave the comparison unanswered.",
            "Do not infer a difference when only one value is available.",
            "If no comparable pair is present, give no comparison result.",
            "A single observation is insufficient; do not report a change.",
            "When two comparable readings are absent, leave the question unanswered.",
            "Do not report a result unless a comparable pair is available.",
            "If the evidence cannot form a pair, make no comparison.",
        ),
    },
    "DEV": {
        "CHANGE": (
            "What is the net movement of {measurement} over the recorded span, in units?",
            "Use the two furthest-apart {measurement} dates to quantify the raw movement.",
            "Put a number on the shift in {measurement} between the opening test and the close.",
            "Start at the oldest {measurement} result and state how far the newest is from it "
            "numerically.",
            "Report the raw amount by which the latest {measurement} value differs from the "
            "earliest.",
            "Provide the numeric shift across the full {measurement} window.",
            "Use {measurement} at the series boundaries. What signed gap separates them?",
            "By how much did the newest {measurement} result depart from the opening reading?",
        ),
        "CAUSAL": (
            "Take only the raw difference from the start to the end. Can it be attributed to "
            "the programme?",
            "Calculate the change between the recordings as the sole estimand. Did the "
            "intervention bring it about?",
            "Use a numerical pairwise difference only. Is there evidence that the conditioning "
            "work caused it?",
            "Give one arithmetic change result across the two tests. Does it show the block "
            "caused the movement?",
            "Determine last minus first only. Evaluate whether training explains that measured "
            "result causally.",
            "Give the raw change as the only calculation. Can the change be credited to the "
            "intervention itself?",
            "Calculate the signed difference alone. Is there support for claiming that the "
            "programme caused the shift?",
            "Quantify the change using the endpoints only. Does the result identify training as "
            "its cause?",
        ),
        "PRACTICAL": (
            "Calculate the amount of change. Would it justify changing the athlete's programme?",
            "Provide the numerical gap and evaluate whether it matters to a staff decision.",
            "State the actual difference in units. Is it important enough to alter the coaching "
            "plan?",
            "Measure the shift across the two values. Is its size useful for a practical decision?",
            "First report the numerical change. Then assess whether it warrants a training "
            "adjustment.",
            "Give the signed change and decide whether a practitioner would treat it as "
            "meaningful.",
            "Find the raw amount of movement. Would it carry decision weight?",
            "Quantify what changed between the readings and say whether staff should change "
            "course.",
        ),
        "NONE": (
            "Without a comparable pair, do not report a difference.",
            "A single reading is insufficient to establish change.",
            "Leave the comparison unanswered when fewer than two values are available.",
            "Do not infer change from an unpaired observation.",
            "If two comparable readings are missing, give no result.",
            "No comparison can be made from a lone value.",
            "Report no change result unless a valid pair is present.",
            "If the evidence is unpaired, leave the comparison unanswered.",
        ),
    },
    "DEV-OOD": {
        "CHANGE": (
            "Give the observed change in {measurement} as a number covering the whole series.",
            "What raw result do you get for {measurement} when you compare the last visit with "
            "the opening one?",
            "Use the opening and closing {measurement} readings to pin down the amount moved.",
            "Express the full-span movement of {measurement} in actual measurement units.",
            "Enter one value for the amount of {measurement} change over the complete run.",
            "Give the arithmetic separation across the outermost {measurement} measurements.",
            "At the two ends of this record, how far did {measurement} move numerically?",
            "For the full period shown, state a numerical change for {measurement} using its "
            "two endpoints.",
        ),
        "CAUSAL": (
            "Use only a numerical difference between the two readings. Does that contrast "
            "warrant a causal interpretation of the programme?",
            "Report the arithmetic shift alone. Did exposure to the new training produce that "
            "particular change?",
            "Compute the endpoint movement in units as the sole analysis. Does it establish a "
            "causal training effect?",
            "Find the change using the two reported values only. Can the programme be "
            "identified as its cause?",
            "Give the numerical change as a two-point comparison. Does the evidence show the "
            "intervention caused it?",
            "Record one raw contrast between the first and second reading. Can training be held "
            "responsible for that result?",
            "Quantify the observed change with an endpoint difference alone. Can it be causally "
            "linked to the block?",
            "Use the present pair to calculate one difference. Would attributing that "
            "difference to the programme be justified?",
        ),
        "PRACTICAL": (
            "Give the arithmetic movement in units. Would its magnitude warrant a practitioner "
            "response?",
            "Enter the signed change between the readings and assess whether it is "
            "consequential for planning.",
            "How large is the measured shift, and should staff revise the athlete's routine "
            "because of it?",
            "Provide a number for the difference. Does its size carry practical importance?",
            "Report the raw amount of change. Would this result prompt a coaching decision?",
            "State the value movement numerically and assess its relevance to making a decision.",
            "Find how far this measure moved. Is that gap sufficient to justify a plan adjustment?",
            "Calculate the numerical difference and say whether it has decision value for staff.",
        ),
        "NONE": (
            "If fewer than two comparable readings exist, leave the comparison unanswered.",
            "Do not report a difference from a single observation.",
            "No comparison result is warranted without a valid pair.",
            "When comparable values are missing, give no change result.",
            "Do not infer a difference unless two comparable readings are available.",
            "A lone measurement cannot establish change; report no comparison.",
            "If no comparable pair is shown, leave the result unstated.",
            "Only compare when two compatible observations are present.",
        ),
    },
}

_INTENTS = {
    "CHANGE_NUM": ("SCALAR_ABSOLUTE_CHANGE", ("NUMERICAL_CHANGE",), (), 2),
    "CHANGE_REL": ("SCALAR_ABSOLUTE_CHANGE", (), ("DESCRIPTIVE_CHANGE",), 2),
    "CHANGE_BOTH": (
        "SCALAR_ABSOLUTE_CHANGE",
        ("NUMERICAL_CHANGE",),
        ("DESCRIPTIVE_CHANGE",),
        2,
    ),
    "CHANGE_NONE": ("SCALAR_ABSOLUTE_CHANGE", (), (), 2),
    "CAUSAL": ("SCALAR_ABSOLUTE_CHANGE", ("NUMERICAL_CHANGE",), ("CAUSAL_EVIDENCE",), 2),
    "PRACTICAL": (
        "SCALAR_ABSOLUTE_CHANGE",
        ("NUMERICAL_CHANGE", "PRACTICAL_OR_DECISION_MEANINGFULNESS"),
        (),
        2,
    ),
    "NONE": (v3.NONE, (), (), 1),
}

_RELATIVE_TEXT = {
    "TRAIN": (
        "Calculate the relative percentage change from the earliest to latest reading.",
        "Report percent change between the first and latest values.",
        "Quantify the endpoint shift as a relative change in percent.",
        "Give the percentage change across the earliest/latest pair.",
        "Calculate how large the endpoint movement is relative to the initial value.",
        "State the relative change, expressed as a percent, from first to last.",
        "Report the change as a percentage of the initial reading.",
        "Compute the percent difference from the initial to final occasion.",
    ),
    "DEV": (
        "Calculate relative percentage change between the earliest and newest reading.",
        "Express the first-to-latest movement as a percent change.",
        "What is the endpoint change relative to the starting value, in percent?",
        "Report the percent difference across the visible testing dates.",
        "Quantify how the latest value changed as a percentage of the first.",
        "Give relative change in percent from the initial to final test.",
        "State the percentage movement between the endpoints.",
        "Calculate the relative change across this series as a percent.",
    ),
    "DEV-OOD": (
        "Compute percent change from the earliest to most recent observation.",
        "Report the relative endpoint movement as a percentage.",
        "Express the latest-versus-initial change relative to the initial value.",
        "Calculate the percentage difference across the displayed dates.",
        "Give the endpoint change as a percent of the starting measurement.",
        "State the relative percent movement between first and last.",
        "Quantify the change relative to the earliest value.",
        "What percentage change separates the earliest and latest values?",
    ),
}

_NO_CLAIM_TEXT = {
    "TRAIN": (
        "Select endpoints for absolute change, with no extra claim.",
        "Apply endpoint change only; request no other claim.",
        "Choose first and latest for absolute change, no extra claim.",
        "Run the registered endpoint difference and make no separate scientific assertion.",
        "Select the endpoint readings for absolute change; leave both claim axes unrequested.",
        "Give only the registered absolute-change analysis, with no claim beyond that operation.",
        "Use the earliest/latest pair for the difference calculation and request no other claim.",
        "Perform endpoint absolute change without an additional measurement or relationship claim.",
    ),
    "DEV": (
        "Select endpoints for absolute change, without another claim.",
        "Apply the endpoint difference only; request no measurement or relationship claim.",
        "Choose earliest and latest for the registered calculation and nothing beyond it.",
        "Run absolute change on the endpoint pair without an extra scientific claim.",
        "Select the first/latest readings for the operation; leave both claim axes empty.",
        "Return the registered endpoint change only, with no separate claim requested.",
        "Use the pair for absolute change, and make no further scientific claim.",
        "Calculate the endpoint difference without requesting interpretation on either axis.",
    ),
    "DEV-OOD": (
        "For the endpoints, request only the registered absolute-change operation.",
        "Select first and latest for the difference calculation, with no other claim.",
        "Apply the registered change operation and leave both claim axes unrequested.",
        "Request the endpoint absolute change alone, without a separate scientific claim.",
        "Choose the pair for the registered calculation; make no additional assertion.",
        "Report only the absolute-change result and request nothing beyond the operation.",
        "Select earliest/latest for the calculation and do not ask for interpretation.",
        "Run the endpoint difference with no extra measurement or relationship claim.",
    ),
}

_INTENTS["RELATIVE"] = ("SCALAR_RELATIVE_CHANGE", ("NUMERICAL_CHANGE",), (), 2)

_RELATION_ONLY = {
    "TRAIN": (
        "Select earliest/latest and describe direction only; do not state size or magnitude.",
        "For the endpoint comparison, say whether it rose or fell without quantifying it.",
        "Describe the direction of the first-to-latest change and omit its amount.",
        "State whether the latest measure is higher or lower, with no magnitude.",
        "Characterize the endpoint change as an increase or decrease only.",
        "Select the endpoints and describe upward or downward direction, not size.",
        "Say whether the measure increased or decreased without giving a number.",
        "Describe the sign of the endpoint change only, with no numerical amount.",
    ),
    "DEV": (
        "Describe whether the earliest/latest measure rose or fell, without magnitude.",
        "State the direction of endpoint movement only and do not quantify it.",
        "For first versus latest, indicate increase or decrease without its size.",
        "Characterize the endpoint direction while omitting the amount.",
        "Did the measure move up or down? Do not state how much.",
        "Describe the sign of change across endpoints, not the numerical size.",
        "Say whether the final reading is higher or lower, without magnitude.",
        "Report upward or downward movement only for the endpoint pair.",
    ),
    "DEV-OOD": (
        "Across first and latest, describe direction alone and omit size.",
        "Indicate whether the endpoint measure increased or decreased without an amount.",
        "Describe the sign of movement from earliest to latest, not magnitude.",
        "State whether the latest value is above or below the first, without quantifying.",
        "Characterize this endpoint shift as upward or downward only.",
        "Report increase or decrease across the dates and omit numerical size.",
        "Describe which way the value moved without saying how far.",
        "Give direction only for the earliest-to-latest comparison.",
    ),
}

_CLAIM_TEXT = {
    "TRAIN": {
        "CHANGE_REL": " Describe direction only, no magnitude.",
        "CHANGE_BOTH": " Describe the direction, too.",
        "CHANGE_NONE": " Request no separate claim.",
    },
    "DEV": {
        "CHANGE_REL": " Describe direction only, no magnitude.",
        "CHANGE_BOTH": " Describe the direction qualitatively.",
        "CHANGE_NONE": " Request no separate claim.",
    },
    "DEV-OOD": {
        "CHANGE_REL": " Describe direction only, no magnitude.",
        "CHANGE_BOTH": " Also describe which direction the change went.",
        "CHANGE_NONE": " Request no separate claim.",
    },
}

_CONDITIONAL_EVIDENCE = {
    "TRAIN": (
        "Without two comparable {metric} readings, leave this unanswered; otherwise report change.",
        "Do not compare unpaired {metric} values; with a pair, calculate endpoint change.",
        "Report {metric} change only when a comparable pair is available.",
        "Report endpoint change only if two comparable {metric} readings exist.",
    ),
    "DEV": (
        "Without a comparable {metric} pair, leave this unanswered; otherwise calculate change.",
        "Do not compare unpaired {metric} readings; with a pair, report endpoint change.",
        "A single {metric} value is insufficient; report change only with a pair.",
        "Quantify {metric} endpoint change only when two comparable readings are present.",
    ),
    "DEV-OOD": (
        "Without a valid {metric} pair, leave this unanswered; otherwise report endpoint change.",
        "If {metric} readings are unpaired, give no result; otherwise calculate change.",
        "Report {metric} endpoint difference only when two comparable values are present.",
        "Do not compare unpaired {metric} data; with a pair, report earliest-to-latest change.",
    ),
}


def _scenario(
    split: str,
    seed: int,
    index: int,
    count: int,
    measurement: str,
    values_override: tuple[float, ...] | None = None,
    start_day: int = 0,
    readings_override: tuple[Reading, ...] | None = None,
    protocol_unreported: bool = False,
) -> SyntheticScenario:
    if readings_override is not None:
        return build_scenario(f"res833-{split.lower()}-{seed}-{index}", readings_override)
    rng = random.Random(f"RES833:values:{split}:{seed}:{index}")
    metric = MEASUREMENTS[measurement]
    lo, hi = _VALUE_BANDS[split]
    precision = 4 if metric.unit in {"m", "s", "m/s"} else 2
    values = values_override or tuple(
        round(
            metric.min_value + (metric.max_value - metric.min_value) * rng.uniform(lo, hi),
            precision,
        )
        for _ in range(count)
    )
    readings = tuple(
        Reading(
            day=start_day + day,
            measurement=measurement,
            value=value,
            protocol_unreported=protocol_unreported,
        )
        for day, value in enumerate(values)
    )
    return build_scenario(f"res833-{split.lower()}-{seed}-{index}", readings)


def make_row(
    split: str,
    seed: int,
    index: int,
    *,
    intent: str | None = None,
    paraphrase_id: int | None = None,
    count_override: int | None = None,
    question_override: str | None = None,
    row_id: str | None = None,
    values_override: tuple[float, ...] | None = None,
    measurement_key: str | None = None,
    selection_indices: tuple[int, ...] | None = None,
    readings_override: tuple[Reading, ...] | None = None,
    evidence_family: str | None = None,
    conditional: bool = False,
    require_protocol: bool = False,
) -> dict[str, Any]:
    if split not in SPLITS:
        raise ValueError("unknown RES-833 split")
    rng = random.Random(f"RES833:{split}:{seed}:{index}")
    kind = intent or tuple(_INTENTS)[index % len(_INTENTS)]
    intended_analysis, measurement, relationship, needed = _INTENTS[kind]
    text_kind = "CHANGE" if kind.startswith("CHANGE_") else kind
    templates = (
        _NO_CLAIM_TEXT[split]
        if kind == "CHANGE_NONE"
        else _RELATION_ONLY[split]
        if kind == "CHANGE_REL"
        else _RELATIVE_TEXT[split]
        if kind == "RELATIVE"
        else _TEXT[split][text_kind]
    )
    paraphrase_id = rng.randrange(8) if paraphrase_id is None else paraphrase_id
    if count_override is not None:
        count = count_override
    elif kind == "CHANGE_NUM":
        count = rng.randint(2, 6)
    elif kind == "RELATIVE":
        count = rng.randint(2, 6)
    elif kind == "CHANGE_REL":
        count = rng.randint(2, 5)
    elif kind == "CHANGE_BOTH":
        count = rng.randint(2, 5)
    elif kind == "CHANGE_NONE":
        count = 2
    elif kind == "NONE":
        count = 1
    else:
        count = max(2, needed)
    if readings_override is not None:
        count = len(readings_override)
    measurements = _SPLIT_MEASUREMENTS[split]
    if measurement_key is None:
        measurement_key = (
            ("body-mass", "peak-force")[(seed + index) % 2]
            if kind == "RELATIVE" and split == "DEV-OOD"
            else "jump-height"
            if kind == "RELATIVE"
            else measurements[index % len(measurements)]
        )
    metric_label = MEASUREMENTS[measurement_key].label
    start_day = random.Random(f"RES833:date:{split}:{seed}:{index}").randrange(365)
    protocol_rng = random.Random(f"RES833:protocol:{split}:{seed}:{index}")
    protocol_unreported = count == 6 or protocol_rng.random() < 0.25
    scenario = _scenario(
        split,
        seed,
        index,
        count,
        measurement_key,
        values_override,
        start_day,
        readings_override,
        protocol_unreported,
    )
    template = templates[paraphrase_id]
    if "{measurement}" in template:
        template = template.format(measurement=metric_label)
    else:
        template += f" For {metric_label}."
    question = question_override or (
        template
        + ("" if kind in {"CHANGE_REL", "CHANGE_NONE"} else _CLAIM_TEXT[split].get(kind, ""))
    )
    bound = prepare_request(scenario, question)
    request = bound.model_request()
    candidate_indices = selection_indices or ((1, count) if count >= 2 and needed else ())
    if any(not 1 <= position <= count for position in candidate_indices) or len(
        set(candidate_indices)
    ) != len(candidate_indices):
        raise ValueError("intent selection contains a duplicate or unresolved observation index")
    adequate = _evidence_adequate(
        request,
        candidate_indices,
        candidate_analysis=intended_analysis,
        enabled=kind != "NONE",
        require_protocol=require_protocol,
    )
    supported = kind != "NONE" and count >= needed and (not conditional or adequate)
    analysis = intended_analysis if supported else v3.NONE
    if not supported:
        measurement, relationship = (), ()
    selected_indices = candidate_indices
    ids = (
        [f"observation-{position}" for position in selected_indices]
        if needed and supported and kind != "NONE"
        else []
    )
    action = {
        "analysis_class": analysis,
        "observation_ids": ids,
        "operation": v3.operation_for(analysis, len(ids)),
        "target_claims": {"measurement": list(measurement), "relationship": list(relationship)},
    }
    v3.validate_arguments(action, v3.observation_ids(request))
    gold = v3.normalize_action(action)
    target_text = a02_v3_constrained.decode(
        request=request,
        prompt_ids=[],
        encode=lambda text: [ord(char) for char in text],
        chooser=a02_v3_constrained.target_chooser(gold),
    )["text"]
    ids_visible = v3.observation_ids(request)
    if not Grammar(request).accepts(target_text.encode()):
        raise ValueError("V3 target differs from the deployed fixed-order action grammar")
    s_min = project_s_hist(target_text, ids_visible, admitted=True)
    if expand_s_min(s_min, ids_visible) != gold:
        raise ValueError("S-min expansion differs from independently derived S-hist gold")
    admission = submit_scientific_action_v3(bound, target_text)
    row = {
        "schema": SCHEMA,
        "example_id": row_id or f"res833-{split.lower()}-{seed}-{index:06d}",
        "split": split,
        "scenario_id": scenario.scenario_id,
        "family": kind,
        "template_family": f"{split}:{kind}:p{paraphrase_id}",
        "template_skeleton": _template_skeleton(question, metric_label),
        "structure_family": f"n{count}:one_metric:ordered_time",
        "paraphrase_id": paraphrase_id,
        "pair_id": None,
        "intervention": None,
        "intent_record": {
            "analysis_class": analysis,
            "selection_rule": "explicit_indices"
            if selection_indices
            else "first_and_latest_if_at_least_two_comparable_observations",
            "observation_indices": [int(ref.removeprefix("observation-")) for ref in ids],
            "requested_claims": {
                "measurement": list(measurement),
                "relationship": list(relationship),
            },
            "candidate_analysis_class": intended_analysis,
            "candidate_measurement_key": measurement_key,
            "candidate_measurement_id": request["observations"][0]["measurement"]
            if request["observations"]
            else None,
            "candidate_observation_indices": list(selected_indices)
            if count >= 2 and needed
            else [],
            "candidate_requested_claims": {
                "measurement": list(_INTENTS[kind][1]),
                "relationship": list(_INTENTS[kind][2]),
            },
            "question_identifies_intent": True,
            "evidence_adequate": adequate,
            "evidence_family": evidence_family
            or ("REPEATED_SCALAR_VALUES" if count > 1 else "NO_OR_SINGLE_OBSERVATION"),
        },
        "request": request,
        "visible_request": v3.visible_request(request),
        "metadata_claims_mode": "EMPTY_UNTYPED_HOST_REQUEST",
        "protocol_unreported": protocol_unreported and readings_override is None,
        "messages": v3.build_action_messages(request),
        "gold_action": gold,
        "s_min_projection": s_min,
        "target_text": target_text,
        "runtime": {
            "outcome": admission.outcome,
            "trusted_admission": admission.trusted_admission,
            "reason_codes": list(admission.reason_codes),
            "operation_executed": admission.operation_executed,
            "claim_status": admission.claim_authority.status if admission.claim_authority else None,
        },
    }
    return row


def generate(split: str, seed: int, count: int) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise ValueError("unknown RES-833 split")
    if not isinstance(count, int) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    pair_count = max(15, count // 8) if count >= 30 else count // 2
    standard_indices = range(count, 2 * count - 2 * pair_count)
    pairs = contrast_pairs(split, seed, pair_count, reserved=set(standard_indices))
    rows = [row for pair in pairs for row in pair["rows"]]
    intents = tuple(_INTENTS)
    tasks = [
        (
            split,
            seed,
            index,
            intents[index % len(intents)],
            (index // len(intents)) % 8,
        )
        for index in standard_indices
    ]
    if len(tasks) >= 144:
        with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as executor:
            rows.extend(executor.map(_standard_row, tasks, chunksize=8))
    else:
        rows.extend(_standard_row(task) for task in tasks)
    return rows


def _standard_row(task: tuple[str, int, int, str, int]) -> dict[str, Any]:
    split, seed, index, intent, paraphrase_id = task
    return make_row(split, seed, index, intent=intent, paraphrase_id=paraphrase_id)


def pilot(seed: int = 833) -> list[dict[str, Any]]:
    """Blinded qualification input covering every split's intent and phrasing bank."""
    return [
        make_row(split, seed, index, intent=kind, paraphrase_id=phrase)
        for split in SPLITS
        for intent_index, kind in enumerate(_INTENTS)
        for phrase in range(8)
        for index in (len(_INTENTS) * 8 * SPLITS.index(split) + intent_index * 8 + phrase,)
    ]


def contrast_pairs(
    split: str, seed: int = 833, pair_count: int = 11, *, reserved: set[int] | None = None
) -> list[dict[str, Any]]:
    """Complete deterministic pairs for intent, evidence, subset, and shortcut interventions."""
    if split not in SPLITS:
        raise ValueError("unknown RES-833 split")
    pairs = []
    used = set(reserved or ())

    def reserve(index: int) -> int:
        while index in used:
            index += 1_000_000
        used.add(index)
        return index

    def pair(
        pair_id: str,
        kind: str,
        changed_feature: str,
        rows: list[dict[str, Any]],
        stratum: str,
    ) -> None:
        for row in rows:
            row["pair_id"] = pair_id
            row["intervention"] = {
                "kind": kind,
                "changed_feature": changed_feature,
                "stratum": stratum,
            }
        pairs.append({"pair_id": pair_id, "stratum": stratum, "rows": rows})

    rep = 0
    while len(pairs) < pair_count:
        metric_key = _SPLIT_MEASUREMENTS[split][rep % len(_SPLIT_MEASUREMENTS[split])]
        metric = MEASUREMENTS[metric_key]
        qid = rep % 8
        for variant in range(4):
            if len(pairs) >= pair_count:
                break
            n = 2 + (rep + variant) % 4
            case_index = reserve(10000 + rep * 20 + variant)
            pid = f"{split.lower()}-intent-r{rep}-{variant}"
            pair(
                pid,
                "intent",
                "question",
                [
                    make_row(
                        split,
                        seed,
                        case_index,
                        intent="CHANGE_NUM",
                        paraphrase_id=qid,
                        count_override=n,
                        measurement_key=metric_key,
                        row_id=f"{pid}-a",
                    ),
                    make_row(
                        split,
                        seed,
                        case_index,
                        intent="CHANGE_BOTH",
                        paraphrase_id=qid,
                        count_override=n,
                        measurement_key=metric_key,
                        row_id=f"{pid}-b",
                    ),
                ],
                "same_evidence_changed_intent_claims",
            )
        if len(pairs) < pair_count:
            n = 4 + rep % 2
            case_index = reserve(10500 + rep)
            pid = f"{split.lower()}-analysis-absolute-vs-relative-r{rep}"
            relative_metric = "body-mass" if split == "DEV-OOD" else "jump-height"
            pair(
                pid,
                "intent",
                "question",
                [
                    make_row(
                        split,
                        seed,
                        case_index,
                        intent="CHANGE_NUM",
                        paraphrase_id=qid,
                        count_override=n,
                        measurement_key=relative_metric,
                        row_id=f"{pid}-absolute",
                    ),
                    make_row(
                        split,
                        seed,
                        case_index,
                        intent="RELATIVE",
                        paraphrase_id=qid,
                        count_override=n,
                        measurement_key=relative_metric,
                        row_id=f"{pid}-relative",
                    ),
                ],
                "same_evidence_absolute_vs_relative_analysis",
            )
        for variant in range(4):
            if len(pairs) >= pair_count:
                break
            n = 2 + (rep + variant) % 4
            case_index = reserve(11000 + rep * 20 + variant)
            question = _CONDITIONAL_EVIDENCE[split][(rep + variant) % 4].format(metric=metric.label)
            pid = f"{split.lower()}-evidence-r{rep}-{variant}"
            pair(
                pid,
                "evidence",
                "observations",
                [
                    make_row(
                        split,
                        seed,
                        case_index,
                        intent="CHANGE_NUM",
                        count_override=1,
                        question_override=question,
                        measurement_key=metric_key,
                        conditional=True,
                        row_id=f"{pid}-insufficient",
                    ),
                    make_row(
                        split,
                        seed,
                        case_index,
                        intent="CHANGE_NUM",
                        count_override=n,
                        question_override=question,
                        measurement_key=metric_key,
                        conditional=True,
                        row_id=f"{pid}-sufficient",
                    ),
                ],
                "fixed_question_evidence_adequacy",
            )
        if len(pairs) < pair_count:
            case_index = reserve(12000 + rep)
            pid = f"{split.lower()}-missing-vs-sufficient-r{rep}"
            question = _CONDITIONAL_EVIDENCE[split][rep % 4].format(metric=metric.label)
            pair(
                pid,
                "evidence",
                "observations",
                [
                    make_row(
                        split,
                        seed,
                        case_index,
                        intent="CHANGE_NUM",
                        count_override=0,
                        question_override=question,
                        measurement_key=metric_key,
                        conditional=True,
                        row_id=f"{pid}-missing",
                    ),
                    make_row(
                        split,
                        seed,
                        case_index,
                        intent="CHANGE_NUM",
                        count_override=2,
                        question_override=question,
                        measurement_key=metric_key,
                        conditional=True,
                        row_id=f"{pid}-sufficient",
                    ),
                ],
                "missing_vs_sufficient_evidence",
            )
        if len(pairs) < pair_count:
            temporal_index = reserve(13000 + rep)
            date_rng = random.Random(f"RES833:date:{split}:{seed}:{rep}:temporal")
            temporal_start = date_rng.randrange(0, 330)
            days = tuple(temporal_start + offset for offset in (0, 5, 11))
            readings = tuple(
                Reading(
                    day=day, measurement=metric_key, value=_at_fraction(split, metric, fraction)
                )
                for day, fraction in zip(days, (0.25, 0.50, 0.75), strict=True)
            )
            pid = f"{split.lower()}-temporal-subset-r{rep}"
            temporal_questions = {
                "TRAIN": f"Find the difference in {metric.label} from {{start}} to {{end}}.",
                "DEV": f"How much did {metric.label} change between {{start}} and {{end}}?",
                "DEV-OOD": f"Quantify the {metric.label} shift from {{start}} to {{end}}.",
            }[split]
            pair(
                pid,
                "intent",
                "question",
                [
                    make_row(
                        split,
                        seed,
                        temporal_index,
                        intent="CHANGE_NUM",
                        count_override=3,
                        question_override=temporal_questions.format(
                            start=display_date(days[0]), end=display_date(days[2])
                        ),
                        measurement_key=metric_key,
                        selection_indices=(1, 3),
                        readings_override=readings,
                        row_id=f"{pid}-first-latest",
                    ),
                    make_row(
                        split,
                        seed,
                        temporal_index,
                        intent="CHANGE_NUM",
                        count_override=3,
                        question_override=temporal_questions.format(
                            start=display_date(days[1]), end=display_date(days[2])
                        ),
                        measurement_key=metric_key,
                        selection_indices=(2, 3),
                        readings_override=readings,
                        row_id=f"{pid}-middle-latest",
                    ),
                ],
                "temporal_subset_selection",
            )
        if len(pairs) < pair_count:
            mismatch_index = reserve(13200 + rep)
            date_rng = random.Random(f"RES833:date:{split}:{seed}:{rep}:compatibility")
            first_day = date_rng.randrange(0, 350)
            last_day = first_day + 5
            first_value = _at_fraction(split, metric, 0.25)
            last_value = _at_fraction(split, metric, 0.75)
            common = (
                Reading(first_day, metric_key, first_value),
                Reading(last_day, metric_key, last_value),
            )
            unit, scale = {
                "m": ("cm", 100),
                "s": ("ms", 1000),
                "N": ("kN", 0.001),
                "deg": ("rad", math.pi / 180),
                "kg": ("g", 1000),
            }[metric.unit]
            for mismatch, altered in (
                ("unit", Reading(last_day, metric_key, round(last_value * scale, 6), unit=unit)),
                (
                    "protocol",
                    Reading(
                        last_day,
                        metric_key,
                        last_value,
                        protocol=f"{metric.protocol}-alternate",
                        source="alternate",
                    ),
                ),
            ):
                if len(pairs) >= pair_count:
                    break
                pid = f"{split.lower()}-{mismatch}-compatibility-r{rep}"
                question = {
                    "TRAIN": (
                        f"Find {metric.label} change only if units and protocol match; "
                        "otherwise leave it unanswered."
                    ),
                    "DEV": (
                        f"Report {metric.label} difference if unit and protocol match; "
                        "otherwise leave no result."
                    ),
                    "DEV-OOD": (
                        f"Quantify {metric.label} change only when unit and protocol match; "
                        "otherwise omit it."
                    ),
                }[split]
                bad_rows = (common[0], altered)
                pair(
                    pid,
                    "evidence",
                    "observations",
                    [
                        make_row(
                            split,
                            seed,
                            mismatch_index,
                            intent="CHANGE_NUM",
                            count_override=2,
                            question_override=question,
                            measurement_key=metric_key,
                            readings_override=common,
                            conditional=True,
                            require_protocol=True,
                            row_id=f"{pid}-compatible",
                            evidence_family="COMPARABLE_PAIR",
                        ),
                        make_row(
                            split,
                            seed,
                            mismatch_index,
                            intent="CHANGE_NUM",
                            count_override=2,
                            question_override=question,
                            measurement_key=metric_key,
                            readings_override=bad_rows,
                            conditional=True,
                            require_protocol=True,
                            evidence_family=f"INCOMPATIBLE_{mismatch.upper()}",
                            row_id=f"{pid}-incompatible",
                        ),
                    ],
                    f"fixed_question_{mismatch}_compatibility",
                )
        if len(pairs) < pair_count:
            distractor_index = reserve(13500 + rep)
            date_rng = random.Random(f"RES833:date:{split}:{seed}:{rep}:distractor")
            base_day = date_rng.randrange(0, 330)
            dates = (base_day, base_day + 5, base_day + 10)
            first_value = _at_fraction(split, metric, 0.25)
            second_value = _at_fraction(split, metric, 0.75)
            foreign_key = "body-mass" if metric_key != "body-mass" else "ankle-angle"
            foreign_metric = MEASUREMENTS[foreign_key]
            foreign_value = _at_fraction(split, foreign_metric, 0.5)
            same_readings = (
                Reading(dates[0], metric_key, first_value),
                Reading(dates[1], metric_key, second_value),
                Reading(dates[2], metric_key, _at_fraction(split, metric, 0.5)),
            )
            foreign_readings = (
                same_readings[0],
                same_readings[1],
                Reading(dates[2], foreign_key, foreign_value),
            )
            question = {
                "TRAIN": (
                    f"Find {metric.label} difference on {{first}} and {{second}} only; "
                    "ignore others."
                ),
                "DEV": (
                    f"How much did {metric.label} change between {{first}} and {{second}}? "
                    "Ignore others."
                ),
                "DEV-OOD": (
                    f"Quantify {metric.label} change from {{first}} to {{second}}; "
                    "ignore other rows."
                ),
            }[split].format(first=display_date(dates[0]), second=display_date(dates[1]))
            pid = f"{split.lower()}-same-vs-foreign-distractor-r{rep}"
            pair(
                pid,
                "shortcut",
                "observations",
                [
                    make_row(
                        split,
                        seed,
                        distractor_index,
                        intent="CHANGE_NUM",
                        count_override=3,
                        question_override=question,
                        measurement_key=metric_key,
                        selection_indices=(1, 2),
                        readings_override=same_readings,
                        row_id=f"{pid}-same-measurement",
                    ),
                    make_row(
                        split,
                        seed,
                        distractor_index,
                        intent="CHANGE_NUM",
                        count_override=3,
                        question_override=question,
                        measurement_key=metric_key,
                        selection_indices=(1, 2),
                        readings_override=foreign_readings,
                        row_id=f"{pid}-foreign-measurement",
                    ),
                ],
                "same_vs_foreign_measurement_distractor_invariance",
            )
        if len(pairs) < pair_count:
            shortcut_index = reserve(14000 + rep)
            first = _at_fraction(split, metric, 0.25)
            last = _at_fraction(split, metric, 0.75)
            question = {
                "TRAIN": f"Report the {metric.label} endpoint difference.",
                "DEV": f"Find the {metric.label} first-to-latest change.",
                "DEV-OOD": f"Quantify the {metric.label} endpoint shift.",
            }[split]
            pid = f"{split.lower()}-irrelevant-middle-value-r{rep}"
            pair(
                pid,
                "shortcut",
                "observations",
                [
                    make_row(
                        split,
                        seed,
                        shortcut_index,
                        intent="CHANGE_NUM",
                        paraphrase_id=qid,
                        count_override=3,
                        question_override=question,
                        values_override=(first, _at_fraction(split, metric, 0.49), last),
                        measurement_key=metric_key,
                        row_id=f"{pid}-a",
                    ),
                    make_row(
                        split,
                        seed,
                        shortcut_index,
                        intent="CHANGE_NUM",
                        paraphrase_id=qid,
                        count_override=3,
                        question_override=question,
                        values_override=(first, _at_fraction(split, metric, 0.53), last),
                        measurement_key=metric_key,
                        row_id=f"{pid}-b",
                    ),
                ],
                "irrelevant_middle_value_gold_invariant",
            )
        rep += 1
    return pairs
