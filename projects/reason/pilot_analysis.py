"""Deterministic scoring and analysis of the RES-947 six-arm pilot (JSON plus Markdown).

Everything here is computed mechanically from the run ledger, the per-case generation
records and the reviewed C08 scorers. The report never selects a candidate and carries no
qualification or release authority. Interpretation fields are descriptive indicators for
human review: they say which mechanical evidence bears on each explanation, never which
explanation is true.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from projects.reason.counterfactual_groups import (
    NestedPairedSummary,
    UnitOutcome,
    case_units,
    group_units,
    nested_family_paired,
    score_prospective_counterfactuals,
)
from projects.reason.environments import Environment
from projects.reason.evaluation import EvaluationResult, evaluation_row
from projects.reason.evaluation_statistics import EvaluationRow
from projects.reason.inference_protocol import InferenceArm, build_prompt
from projects.reason.pilot_curriculum import (
    pilot_registry,
    pilot_structure_stratum,
)
from projects.reason.pilot_experiment import (
    ARMS,
    COMPLETE_REPRESENTATION_CONTRASTS,
    NEAR_SINGLE_FACTOR_CONTRASTS,
    NONCOMPLETING_WORKED_RATE,
    PRIMARY_CONTRAST,
    SECONDARY_CONTRAST,
    SINGLE_FACTOR_CONTRASTS,
    PilotArm,
    _c04_worked,
    score_response,
    training_rows,
)

ANALYSIS_VERSION = "reason-c12-pilot-analysis/1.0.0"
PRIMARY = "final_answer_joint_correctness"
WORKED_ARMS = (PilotArm.C, PilotArm.D, PilotArm.E)
WORKED_DIMENSIONS = (
    "mathematical_validity",
    "intermediate_step_correctness",
    "operand_grounding",
    "scientific_assumptions",
    "applicability",
)
ANSWER_DIMENSIONS = ("endpoint_correctness", "claim_preservation", "refusal")
# Fixed before any real output: generated-token bins for the length-effect table.
LENGTH_BINS = ((0, 255), (256, 767), (768, 1791), (1792, 1792))
REPRESENTATIVES_PER_KIND = 2
_NUMBER = re.compile(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
FINISH_STATUS = {"eos": "complete", "length": "truncated", "deadline": "incomplete"}


def _fraction(value: Fraction) -> dict[str, Any]:
    return {"exact": f"{value.numerator}/{value.denominator}", "value": round(float(value), 6)}


def _rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": round(numerator / denominator, 6) if denominator else None,
    }


def _nested(summary: NestedPairedSummary) -> dict[str, Any]:
    return {
        "units": summary.units,
        "control_units_passed": summary.control_units_passed,
        "treatment_units_passed": summary.treatment_units_passed,
        "mean_family_difference": _fraction(summary.mean_family_difference),
        "families_favoring_treatment": summary.families_favoring_treatment,
        "families_favoring_control": summary.families_favoring_control,
        "tied_families": summary.tied_families,
        "sign_test_p_two_sided": round(summary.sign_test_p_two_sided, 6),
        "family_bootstrap_ci95_descriptive": None
        if summary.family_bootstrap_ci95 is None
        else [round(value, 6) for value in summary.family_bootstrap_ci95],
        "families": [
            {
                "family": item.family,
                "clusters": item.clusters,
                "units": item.units,
                "control_rate": _fraction(item.control_rate),
                "treatment_rate": _fraction(item.treatment_rate),
                "difference": _fraction(item.difference),
            }
            for item in summary.families
        ],
    }


def _numbers(text: str) -> set[str]:
    out = set()
    for raw in _NUMBER.findall(text):
        try:
            out.add(str(Fraction(raw)))
        except (ValueError, ZeroDivisionError):
            continue
    return out


def _selector(arm: PilotArm, case_id: str) -> str:
    return hashlib.sha256(f"{arm.value}/{case_id}".encode()).hexdigest()


class ScoredArm:
    """One arm's scored responses over the frozen development inventory."""

    def __init__(
        self,
        arm: PilotArm,
        cases: Sequence[Environment],
        records: Mapping[str, Mapping[str, Any]],
    ) -> None:
        registry = pilot_registry("development")
        self.arm = arm
        self.results: dict[str, EvaluationResult] = {}
        self.rows: dict[str, EvaluationRow] = {}
        self.parsed: dict[str, bool] = {}
        self.records = records
        if set(records) != {case.task.id for case in cases}:
            raise ValueError(f"arm {arm.value} generation records differ from the inventory")
        for case in cases:
            record = records[case.task.id]
            status = FINISH_STATUS[record["finish_reason"]]
            text = record["text"] if status == "complete" else None
            result = score_response(arm, case, text, response_status=status)
            self.results[case.task.id] = result
            self.rows[case.task.id] = evaluation_row(
                case, result, label=arm.value, registry=registry
            )
            self.parsed[case.task.id] = (
                text is not None and result.score.response_status != "malformed"
            )


def _units(
    cases: Sequence[Environment], scored: ScoredArm | None, arm: PilotArm
) -> tuple[UnitOutcome, ...]:
    inventory = {case.task.id: (case.scenario.family, case.scenario.cluster) for case in cases}
    rows = [] if scored is None else list(scored.rows.values())
    return case_units(inventory, rows, arm=arm.value)


def _groups(scored: ScoredArm) -> Any:
    registry = pilot_registry("development")
    return score_prospective_counterfactuals(
        registry, scored.rows.values(), arm=scored.arm.value, expected_digest=registry.digest
    )


def _outcome(row: EvaluationRow, name: str) -> tuple[int, int] | None:
    return dict(row.outcomes).get(name)


def _sum_dimension(rows: Iterable[EvaluationRow], name: str) -> dict[str, Any]:
    numerator = denominator = 0
    for row in rows:
        value = _outcome(row, name)
        if value is not None:
            numerator += value[0]
            denominator += value[1]
    return _rate(numerator, denominator)


def _strata(cases: Sequence[Environment], scored: ScoredArm) -> dict[str, Any]:
    out: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for case in cases:
        row = scored.rows[case.task.id]
        correct = int(_outcome(row, PRIMARY) == (1, 1) and row.completed)
        keys = dict(row.strata)
        keys["family"] = case.scenario.family
        for key, value in keys.items():
            out[key][value][0] += correct
            out[key][value][1] += 1
    return {
        key: {value: _rate(*counts) for value, counts in sorted(values.items())}
        for key, values in sorted(out.items())
    }


def _length_profile(scored: ScoredArm) -> dict[str, Any]:
    tokens = [int(record["new_tokens"]) for record in scored.records.values()]
    bins = []
    for low, high in LENGTH_BINS:
        ids = [
            case_id
            for case_id, record in scored.records.items()
            if low <= int(record["new_tokens"]) <= high
        ]
        correct = sum(_outcome(scored.rows[case_id], PRIMARY) == (1, 1) for case_id in ids)
        bins.append({"tokens": [low, high], **_rate(correct, len(ids))})
    return {
        "generated_tokens_total": sum(tokens),
        "generated_tokens_mean": round(statistics.fmean(tokens), 3) if tokens else None,
        "generated_tokens_median": statistics.median(tokens) if tokens else None,
        "generated_tokens_max": max(tokens) if tokens else None,
        "primary_by_generated_length": bins,
    }


def _train_values(arm: PilotArm) -> tuple[set[str], set[str]]:
    if not ARMS[arm].trained:
        return set(), set()
    rows = training_rows(arm)
    numbers: set[str] = set()
    for row in rows:
        numbers |= _numbers(row.target)
    return numbers, {row.target for row in rows}


def _overlap(cases: Sequence[Environment], scored: ScoredArm) -> dict[str, Any]:
    """Train-overlap of emitted values and strings (memorization evidence, descriptive)."""
    if not ARMS[scored.arm].trained:
        return {"status": "not-applicable", "reason": "untrained arm"}
    train_numbers, train_targets = _train_values(scored.arm)
    encode = ARMS[scored.arm].encode or _c04_worked
    emitted = train_only = copies = 0
    cases_with_train_only = 0
    for case in cases:
        text = scored.records[case.task.id]["text"]
        if text in train_targets:
            copies += 1
        values = _numbers(text)
        allowed = _numbers(build_prompt(case.task, InferenceArm.DIRECT)) | _numbers(
            encode(case.worked_solutions[0])
        )
        foreign = (values & train_numbers) - allowed
        emitted += len(values)
        train_only += len(foreign)
        cases_with_train_only += bool(foreign)
    return {
        "exact_training_target_copies": copies,
        "emitted_numeric_values": emitted,
        "train_only_numeric_values": train_only,
        "train_only_numeric_value_rate": round(train_only / emitted, 6) if emitted else None,
        "cases_with_train_only_values": cases_with_train_only,
        "definition": (
            "numbers in the response that occur in this arm's training targets but neither in "
            "the case prompt nor in the case's own reference target"
        ),
    }


def _lexical(cases: Sequence[Environment], scored: ScoredArm) -> dict[str, Any]:
    """Claim-level and refusal distributions emitted versus referenced (lexical preference)."""
    emitted_levels: Counter[str] = Counter()
    reference_levels: Counter[str] = Counter()
    patterns: Counter[str] = Counter()
    for case in cases:
        score = scored.results[case.task.id].score
        reference = json.loads(_c04_worked(case.worked_solutions[0]))["answer"]["claims"]
        for claim in reference:
            reference_levels[str(claim["level"])] += 1
        if not score.answer_claims:
            continue
        pattern = []
        for name, value in sorted(score.answer_claims.items()):
            level = value.get("level") if isinstance(value, dict) else None
            refused = isinstance(value, dict) and value.get("refusal") is not None
            emitted_levels[str(level)] += 1
            pattern.append(f"{name}={level}{'/refused' if refused else ''}")
        patterns["|".join(pattern)] += 1
    answered = sum(patterns.values())
    top = patterns.most_common(1)
    return {
        "emitted_claim_levels": dict(sorted(emitted_levels.items())),
        "reference_claim_levels": dict(sorted(reference_levels.items())),
        "responses_with_claims": answered,
        "most_common_claim_pattern_share": round(top[0][1] / answered, 6) if top else None,
        "distinct_claim_patterns": len(patterns),
    }


def _representatives(cases: Sequence[Environment], scored: ScoredArm) -> dict[str, Any]:
    """Deterministic rule: the lowest sha256("<arm>/<case>") cases in each category."""
    successes: list[str] = []
    failures_complete: list[str] = []
    failures_noncomplete: list[str] = []
    for case in cases:
        row = scored.rows[case.task.id]
        correct = _outcome(row, PRIMARY) == (1, 1)
        worked = _outcome(row, "joint_scientific_correctness")
        if correct and (scored.arm not in WORKED_ARMS or worked == (1, 1)):
            successes.append(case.task.id)
        elif row.completed:
            failures_complete.append(case.task.id)
        else:
            failures_noncomplete.append(case.task.id)

    def pick(ids: list[str]) -> list[dict[str, Any]]:
        chosen = sorted(ids, key=lambda case_id: _selector(scored.arm, case_id))
        out = []
        for case_id in chosen[:REPRESENTATIVES_PER_KIND]:
            row = scored.rows[case_id]
            record = scored.records[case_id]
            out.append(
                {
                    "case_id": case_id,
                    "strata": dict(row.strata),
                    "finish_reason": record["finish_reason"],
                    "outcome_status": row.outcome_status,
                    "strict_parse": scored.parsed[case_id],
                    "outcomes": {
                        name: None if value is None else list(value) for name, value in row.outcomes
                    },
                    "text": record["text"],
                }
            )
        return out

    failures = failures_complete or failures_noncomplete
    return {
        "rule": "lowest sha256('<arm>/<case_id>') within each category",
        "successful": pick(successes),
        "failed": pick(failures),
        "failed_category": "complete-but-incorrect" if failures_complete else "noncomplete",
    }


def _arm_report(cases: Sequence[Environment], scored: ScoredArm) -> dict[str, Any]:
    rows = [scored.rows[case.task.id] for case in cases]
    results = [scored.results[case.task.id] for case in cases]
    records = [scored.records[case.task.id] for case in cases]
    groups = _groups(scored)
    total = len(cases)
    primary = sum(_outcome(row, PRIMARY) == (1, 1) for row in rows)
    finish = Counter(record["finish_reason"] for record in records)
    parsed = sum(scored.parsed.values())
    complete = sum(row.completed for row in rows)
    observed_groups = [
        group
        for group in groups.groups
        if all(member.category not in ("missing", "noncomplete") for member in group.members)
    ]
    report: dict[str, Any] = {
        "primary_final_answer_joint_correctness": _rate(primary, total),
        "co_primary_counterfactual_groups": _rate(groups.passing_groups, groups.registered_groups),
        "co_primary_group_failure_reasons": {
            "missing_member": groups.groups_with_missing_members,
            "noncomplete_member": groups.groups_with_noncomplete_members,
            "incorrect_member": groups.groups_with_incorrect_members,
            "absent": groups.absent_groups,
        },
        "c08_style_groups_among_fully_observed_nondecisional": _rate(
            sum(group.passed for group in observed_groups), len(observed_groups)
        ),
        "protocol": {
            "eos_within_cap": finish["eos"],
            "truncated_at_cap": finish["length"],
            "deadline_exceeded": finish["deadline"],
            "strict_representation_parse": _rate(parsed, total),
            "complete_after_scoring": _rate(complete, total),
            "primary_given_strict_parse": _rate(primary, parsed),
        },
        "answer_dimensions": {name: _sum_dimension(rows, name) for name in ANSWER_DIMENSIONS},
        "claims": {
            "unsupported_or_overclaimed": sum(len(r.score.unsupported_claims) for r in results),
            "over_refusals": sum(len(r.score.over_refusal_claims) for r in results),
            "missed_refusals": sum(len(r.score.missed_refusal_claims) for r in results),
        },
        "dimensional": {
            "responses_with_polynomial_unit_signatures": sum(
                bool(r.score.polynomial_unit_signatures) for r in results
            ),
            "c03_acceptance_includes_dimension_checks": _rate(
                sum(r.score.verifier_accepted is True for r in results), total
            ),
        },
        "strata": _strata(cases, scored),
        "length": _length_profile(scored),
        "decode": {
            "wall_seconds": round(sum(float(r["wall_seconds"]) for r in records), 3),
            "prompt_tokens": sum(int(r["prompt_tokens"]) for r in records),
        },
        "train_overlap": _overlap(cases, scored),
        "lexical": _lexical(cases, scored),
        "representatives": _representatives(cases, scored),
    }
    if scored.arm in WORKED_ARMS:
        worked_complete = sum(row.completed and scored.parsed[row.case_id] for row in rows)
        report["worked"] = {
            "worked_scientific_correctness": _rate(
                sum(_outcome(row, "joint_scientific_correctness") == (1, 1) for row in rows), total
            ),
            "c03_acceptance": _rate(sum(r.score.verifier_accepted is True for r in results), total),
            "worked_completion": _rate(worked_complete, total),
            "non_completing": worked_complete / total < NONCOMPLETING_WORKED_RATE,
            **{name: _sum_dimension(rows, name) for name in WORKED_DIMENSIONS},
        }
    return report


def _contrast(
    cases: Sequence[Environment],
    scored: Mapping[PilotArm, ScoredArm],
    unavailable: Mapping[PilotArm, str],
    treatment: PilotArm,
    control: PilotArm,
) -> dict[str, Any]:
    name = f"{treatment.name} vs {control.name}"
    missing = [arm for arm in (treatment, control) if arm not in scored]
    if missing:
        return {
            "contrast": name,
            "status": "unevaluable",
            "reason": "; ".join(
                f"{arm.name}: {unavailable.get(arm, 'no generations')}" for arm in missing
            ),
        }
    primary = nested_family_paired(
        _units(cases, scored[control], control), _units(cases, scored[treatment], treatment)
    )
    groups = nested_family_paired(
        group_units(_groups(scored[control])), group_units(_groups(scored[treatment]))
    )
    return {
        "contrast": name,
        "status": "evaluated",
        "primary_final_answer_joint_correctness": _nested(primary),
        "co_primary_counterfactual_groups": _nested(groups),
    }


def _improves(contrast: Mapping[str, Any]) -> dict[str, bool | None]:
    if contrast["status"] != "evaluated":
        return {"point_estimate": None, "sign_test_0_05": None}
    point = significant = False
    for key in ("primary_final_answer_joint_correctness", "co_primary_counterfactual_groups"):
        item = contrast[key]
        favourable = (
            Fraction(item["mean_family_difference"]["exact"]) > 0
            and item["families_favoring_treatment"] > item["families_favoring_control"]
        )
        point |= favourable
        significant |= favourable and item["sign_test_p_two_sided"] < 0.05
    return {"point_estimate": point, "sign_test_0_05": significant}


def _stopping_rules(
    arms: Mapping[str, Any],
    contrasts: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    gate_failed = sorted(
        arm for arm, item in gate.items() if isinstance(item, dict) and not item.get("passed")
    )
    non_completing = sorted(
        arm
        for arm, item in arms.items()
        if item.get("status") == "evaluated" and item.get("worked", {}).get("non_completing")
    )
    scaling = {key: _improves(contrasts[key]) for key in ("primary_D_vs_B", "secondary_E_vs_F")}
    readings: dict[str, Any] = {}
    for reading in ("point_estimate", "sign_test_0_05"):
        values = [scaling[key][reading] for key in scaling]
        if any(value is True for value in values):
            readings[reading] = "scaling-not-blocked"
        elif all(value is False for value in values):
            readings[reading] = "do-not-scale"
        else:
            readings[reading] = "unevaluable"
    claims: dict[str, Any] = {}
    reference = arms.get(PilotArm.A.value, {})
    for arm, item in sorted(arms.items()):
        if arm == PilotArm.A.value:
            continue
        if item.get("status") != "evaluated" or reference.get("status") != "evaluated":
            claims[arm] = {"status": "unevaluable"}
            continue
        mine, base = item["claims"], reference["claims"]
        over = mine["unsupported_or_overclaimed"] > base["unsupported_or_overclaimed"]
        missed = mine["missed_refusals"] > base["missed_refusals"]
        claims[arm] = {
            "status": "evaluated",
            "overclaim_increase_vs_A": over,
            "missed_refusal_increase_vs_A": missed,
            "stop": over or missed,
        }
    return {
        "equivalence_gate_failed_no_free_generation": gate_failed,
        "non_completing_worked_excluded_from_worked_comparisons": non_completing,
        "scaling": {
            "contrasts": scaling,
            "decision_by_reading": readings,
            "note": (
                "The frozen rule does not fix how 'improves at family level' is read; both "
                "readings are reported for review and neither is selected here"
            ),
        },
        "claims_vs_A": claims,
        "stop_on_claims": sorted(arm for arm, item in claims.items() if item.get("stop")),
    }


def _interpretation(arms: Mapping[str, Any]) -> dict[str, Any]:
    """Descriptive indicators that bear on each explanation; no explanation is asserted."""
    reference = arms.get(PilotArm.A.value, {})
    out: dict[str, Any] = {}
    for arm, item in sorted(arms.items()):
        if arm == PilotArm.A.value or item.get("status") != "evaluated":
            continue
        protocol = item["protocol"]
        indicators: dict[str, Any] = {
            "serialization_learning": {
                "strict_parse_rate": protocol["strict_representation_parse"]["rate"],
                "primary_given_strict_parse": protocol["primary_given_strict_parse"]["rate"],
                "eos_within_cap": protocol["eos_within_cap"],
            },
            "memorization": item["train_overlap"],
            "lexical_preference": item["lexical"],
            "computational_effects": {
                "endpoint_correctness": item["answer_dimensions"]["endpoint_correctness"]["rate"],
                "claim_preservation": item["answer_dimensions"]["claim_preservation"]["rate"],
                "length": {
                    key: item["length"][key]
                    for key in ("generated_tokens_mean", "primary_by_generated_length")
                },
            },
            "scientific_reasoning": {
                "primary": item["primary_final_answer_joint_correctness"]["rate"],
                "co_primary": item["co_primary_counterfactual_groups"]["rate"],
                "structure_strata": item["strata"].get("structure"),
                "worked": item.get("worked"),
            },
        }
        if reference.get("status") == "evaluated":
            base = reference["protocol"]
            indicators["serialization_learning"]["strict_parse_rate_A"] = base[
                "strict_representation_parse"
            ]["rate"]
            indicators["scientific_reasoning"]["primary_A"] = reference[
                "primary_final_answer_joint_correctness"
            ]["rate"]
        out[arm] = indicators
    return {
        "categories": {
            "scientific_reasoning_improvement": (
                "primary and co-primary family-level gains that hold in the held-out family "
                "and compositional strata, with worked correctness for worked arms"
            ),
            "serialization_learning": (
                "strict-parse and completion gains without a matching gain in correctness "
                "given a strict parse"
            ),
            "memorization": "training-only values or verbatim training targets in responses",
            "lexical_preference": (
                "a dominant emitted claim pattern or level distribution unlike the reference"
            ),
            "computational_effects": (
                "endpoint versus claim correctness, and correctness by generated length"
            ),
        },
        "authority": "descriptive indicators for review; they assert no explanation",
        "per_arm": out,
    }


def analyze(
    cases: Sequence[Environment],
    generations: Mapping[PilotArm, Mapping[str, Mapping[str, Any]]],
    unavailable: Mapping[PilotArm, str],
    *,
    gate: Mapping[str, Any],
    training: Mapping[str, Any],
    accounting: Mapping[str, Any],
    run: Mapping[str, Any],
) -> dict[str, Any]:
    """Score every available arm and assemble the deterministic report."""
    scored = {
        arm: ScoredArm(arm, cases, generations[arm]) for arm in PilotArm if arm in generations
    }
    arms: dict[str, Any] = {}
    for arm in PilotArm:
        if arm in scored:
            arms[arm.value] = {"status": "evaluated", **_arm_report(cases, scored[arm])}
        else:
            arms[arm.value] = {
                "status": "unavailable",
                "reason": unavailable.get(arm, "no generations"),
                "primary_final_answer_joint_correctness": _rate(0, len(cases)),
            }
    contrasts: dict[str, Any] = {
        "primary_D_vs_B": _contrast(cases, scored, unavailable, *PRIMARY_CONTRAST),
        "secondary_E_vs_F": _contrast(cases, scored, unavailable, *SECONDARY_CONTRAST),
    }
    for kind, pairs in (
        ("single_factor", SINGLE_FACTOR_CONTRASTS),
        ("near_single_factor", NEAR_SINGLE_FACTOR_CONTRASTS),
        ("complete_representation", COMPLETE_REPRESENTATION_CONTRASTS),
    ):
        for treatment, control in pairs:
            contrasts[f"{kind}_{treatment.name}_vs_{control.name}"] = _contrast(
                cases, scored, unavailable, treatment, control
            )
    for arm in PilotArm:
        if arm is not PilotArm.A:
            contrasts[f"versus_untouched_{arm.name}_vs_A"] = _contrast(
                cases, scored, unavailable, arm, PilotArm.A
            )
    structure = Counter(pilot_structure_stratum(case) for case in cases)
    return {
        "version": ANALYSIS_VERSION,
        "authority": (
            "exploratory development; no qualification, candidate selection or release claim"
        ),
        "run": dict(run),
        "inventory": {
            "cases": len(cases),
            "families": len({case.scenario.family for case in cases}),
            "structure_strata": dict(sorted(structure.items())),
            "registry_digest": pilot_registry("development").digest,
        },
        "primary_contrast": contrasts["primary_D_vs_B"],
        "contrasts": contrasts,
        "arms": arms,
        "gate": dict(gate),
        "training": dict(training),
        "accounting": dict(accounting),
        "stopping_rules": _stopping_rules(arms, contrasts, gate),
        "interpretation": _interpretation(arms),
    }


def report_bytes(report: Mapping[str, Any]) -> bytes:
    return (json.dumps(report, sort_keys=True, indent=1, allow_nan=False) + "\n").encode()


def _cell(value: Any) -> str:
    if isinstance(value, dict) and "rate" in value:
        rate = value["rate"]
        return f"{value['numerator']}/{value['denominator']}" + (
            "" if rate is None else f" ({rate:.3f})"
        )
    return "—" if value is None else str(value)


def render_markdown(report: Mapping[str, Any]) -> str:
    """A deterministic human-readable rendering of the JSON report."""
    lines = [
        "# RES-947 pilot analysis (exploratory development)",
        "",
        f"Authority: {report['authority']}.",
        "",
        "## Primary contrast D vs B",
        "",
    ]
    isolation = report["run"].get("reserve_isolation")
    if isolation:
        lines[4:4] = [f"Qualification reserve isolation: {isolation['result'].lower()}.", ""]
    primary = report["primary_contrast"]
    if primary["status"] != "evaluated":
        lines.append(f"**Unevaluable.** {primary['reason']}")
    else:
        for key in ("primary_final_answer_joint_correctness", "co_primary_counterfactual_groups"):
            item = primary[key]
            lines.append(
                f"- {key}: mean family difference {item['mean_family_difference']['exact']} "
                f"({item['families_favoring_treatment']} for D, "
                f"{item['families_favoring_control']} for B, {item['tied_families']} tied; "
                f"sign test p = {item['sign_test_p_two_sided']}; descriptive bootstrap "
                f"{item['family_bootstrap_ci95_descriptive']})"
            )
    lines += [
        "",
        "## Arms",
        "",
        "| Arm | Status | Primary | Co-primary groups | EOS | Truncated | Deadline | "
        "Strict parse | Worked correct |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm, item in report["arms"].items():
        if item["status"] != "evaluated":
            lines.append(
                f"| {arm} | unavailable: {item['reason']} | "
                f"{_cell(item['primary_final_answer_joint_correctness'])} | — | — | — | — | — | — |"
            )
            continue
        protocol = item["protocol"]
        worked = item.get("worked", {}).get("worked_scientific_correctness")
        lines.append(
            f"| {arm} | evaluated | {_cell(item['primary_final_answer_joint_correctness'])} | "
            f"{_cell(item['co_primary_counterfactual_groups'])} | {protocol['eos_within_cap']} | "
            f"{protocol['truncated_at_cap']} | {protocol['deadline_exceeded']} | "
            f"{_cell(protocol['strict_representation_parse'])} | {_cell(worked)} |"
        )
    lines += ["", "## Contrasts", "", "| Contrast | Status | Primary mean family diff | p |"]
    lines.append("| --- | --- | --- | --- |")
    for key, item in report["contrasts"].items():
        if item["status"] != "evaluated":
            lines.append(f"| {key} | unevaluable: {item['reason']} | — | — |")
        else:
            primary_item = item["primary_final_answer_joint_correctness"]
            lines.append(
                f"| {key} | evaluated | {primary_item['mean_family_difference']['exact']} | "
                f"{primary_item['sign_test_p_two_sided']} |"
            )
    rules = report["stopping_rules"]
    lines += [
        "",
        "## Frozen stopping rules (applied mechanically)",
        "",
        f"- Equivalence gate failed (no free generation): "
        f"{', '.join(rules['equivalence_gate_failed_no_free_generation']) or 'none'}",
        f"- Non-completing worked arms: "
        f"{', '.join(rules['non_completing_worked_excluded_from_worked_comparisons']) or 'none'}",
        f"- Scaling decision by reading: {rules['scaling']['decision_by_reading']}",
        f"- Stop on over-claiming or missed refusals vs A: "
        f"{', '.join(rules['stop_on_claims']) or 'none'}",
        "",
        "## Training and costs",
        "",
        "```json",
        json.dumps(
            {
                "training": report["training"],
                "development_loss": {
                    arm: item["development_loss"]
                    for arm, item in report["gate"].items()
                    if isinstance(item, dict) and item.get("development_loss") is not None
                },
                "accounting": report["accounting"],
            },
            sort_keys=True,
            indent=1,
        ),
        "```",
        "",
        "## Interpretation indicators",
        "",
        report["interpretation"]["authority"] + ".",
        "",
    ]
    for category, text in report["interpretation"]["categories"].items():
        lines.append(f"- **{category}**: {text}")
    lines += ["", "## Representative derivations", ""]
    for arm, item in report["arms"].items():
        if item["status"] != "evaluated":
            continue
        reps = item["representatives"]
        for kind in ("successful", "failed"):
            for rep in reps[kind]:
                lines += [
                    f"### {arm} — {kind}: {rep['case_id']}",
                    "",
                    f"finish {rep['finish_reason']}, status {rep['outcome_status']}, "
                    f"strict parse {rep['strict_parse']}",
                    "",
                    "```",
                    rep["text"],
                    "```",
                    "",
                ]
    return "\n".join(lines) + "\n"
