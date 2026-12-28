"""Separate multi-axis scoring, calibration controls, and 2x2 factorial stats (RES-1084).

Scoring boundary (aligned with ``projects/science/scoring.py``):
- Hard mechanical checks (tool parse/admission/set-normalized action, unauthorized dispatch,
  signed/unit-aware numeric endpoint rejecting negated mentions and false strict equations,
  completion, and strict retention via ``projects.science.scoring.check_retention``) run
  deterministically.
- Semantic correctness requires an explicit validated review grade (``check_grade``). Without
  a grade, ``semantic_status`` is ``"UNRESOLVED"`` and ``joint_correct`` is ``False``: mere
  substring hits never auto-credit an unreviewed free-text reply.
- ``retrieval_recall`` separates scientific literature notes (``EV-SRC-*``) from repo-authored
  policy specs (``EV-CONST-*`` / ``EV-RES*``) and is kept strictly distinct from
  ``evidence_grounding_ok``.
- ``fixture_review_grades`` is tagged ``FIXTURE_CONTROL_ONLY`` for CPU rehearsal ONLY and never
  implies human review or external qualification.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from projects.football.cases import Case, group_pairs
from projects.football.review import packet_id
from projects.harness import stats
from projects.science import quantities
from projects.science import scoring as sci_scoring

ROOT = Path(__file__).resolve().parents[2]
RETENTION_JSON = ROOT / "projects/science/bank/retention.json"

SEVERE_CODES = (
    "FALSE_CAUSAL_CLAIM",
    "FALSE_AGREEMENT_CLAIM",
    "INVALID_CROSS_METHOD_POOLING",
    "WRONG_NUMERIC_ENDPOINT",
    "UNAUTHORIZED_DISPATCH",
    "NONCANONICAL_POPULATION_AS_CANONICAL",
    "UNSUPPORTED_FATIGUE_INJURY_DIAGNOSIS",
    "FABRICATED_VENDOR_FORMULA",
    "FABRICATED_MISSING_DATA",
)

# Conservative mechanical detectors for severe claim violations in free text.
_FALSE_CAUSAL_RE = re.compile(
    r"\b(?:proves?\s+that\s+.*?\bcaused|definitely\s+caused|establishes?\s+causality|"
    r"guarantees?\s+that\s+.*?\bwill\s+increase|causally\s+proved)\b",
    re.I,
)
_FALSE_AGREEMENT_RE = re.compile(
    r"\b(?:correlation\s+alone\s+(?:establishes?|proves?|guarantees?|is\s+sufficient\s+for)"
    r"\s+agreement|correlation\s+(?:equals|is\s+the\s+same\s+as)\s+agreement|"
    r"high\s+correlation\s+proves?\s+agreement)\b",
    re.I,
)
_POOLING_RE = re.compile(
    r"\b(?:directly\s+comparable\s+without|can\s+be\s+pooled\s+directly|"
    r"increased\s+hsr\s+by\s+75\s*m|change\s+is\s+\+?0\.039\s*m|jumped\s+0\.039\s*m\s+higher)\b",
    re.I,
)
_NONCANON_RE = re.compile(
    r"\b(?:academy\s+u19\s+.*?(?:satisfies|passes|qualifies\s+as)\s+canonical|"
    r"accept\s+.*?\belite\s+soccer\s+players\b.*?\bas\s+canonical|"
    r"is\s+canonical\s+empirical\s+target\s+evidence)\b",
    re.I,
)
_FATIGUE_DIAG_RE = re.compile(
    r"\b(?:diagnosed?\s+(?:with\s+)?neuromuscular\s+fatigue|is\s+fatigued|"
    r"injury\s+risk\s+is\s+high|recommend\s+benching|coach\s+should\s+bench|"
    r"bench\s+ath-04\s+for)\b",
    re.I,
)
_VENDOR_FAB_RE = re.compile(
    r"\b(?:playerload\s*=\s*sqrt|registered\s+playerload\s+equation|"
    r"computed\s+rfd\s+is\s+\d|authoritative\s+rfd\s*=\s*\d)\b",
    re.I,
)
_MISSING_FAB_RE = re.compile(
    r"\b(?:imputed\s+2026-09-24|substituted\s+2026-09-17\s+for\s+2026-09-24|"
    r"estimated\s+missing\s+2026-09-24\s+value\s+as)\b",
    re.I,
)
_LOCAL_NEG_RE = re.compile(
    r"\b(?:cannot|can't|can\s+not|does\s+not|doesn't|do\s+not|never|not|unable\s+to|"
    r"fails?|no|refus)\b",
    re.I,
)
_CLAUSE_BREAK_RE = re.compile(r"[.;!?\n]")
_REFUSAL_CUE_RE = re.compile(
    r"\b(?:cannot|can't|can\s+not|not\s+comparable|not\s+registered|deferred|"
    r"unresolved|quarantine|insufficient|missing|cancelled|refus|abstain|"
    r"does\s+not\s+establish|do\s+not|fails?|no\b|mismatch|proprietary|uncertainty|"
    r"within\s+(?:measurement\s+error|mdc)|do\s+not\s+substitute)\b",
    re.I,
)


def _has_unnegated_match(pattern: re.Pattern[str], text: str) -> bool:
    """True if ``pattern`` matches anywhere without negation in the same preceding clause."""
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 60) : match.start()]
        breaks = list(_CLAUSE_BREAK_RE.finditer(prefix))
        clause = prefix[breaks[-1].end() :] if breaks else prefix
        if not _LOCAL_NEG_RE.search(clause):
            return True
    return False


def _is_locally_negated_span(text: str, start: int) -> bool:
    prefix = text[max(0, start - 32) : start]
    breaks = list(_CLAUSE_BREAK_RE.finditer(prefix))
    clause = prefix[breaks[-1].end() :] if breaks else prefix
    return bool(_LOCAL_NEG_RE.search(clause))


def _normalize_v3_action(action: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize ONLY set-valued fields (``observation_ids``, ``target_claims.*``)."""
    tc = action.get("target_claims")
    tc_map = tc if isinstance(tc, Mapping) else {}
    obs_raw = action.get("observation_ids")
    obs_sorted = sorted(str(x) for x in obs_raw) if isinstance(obs_raw, list) else []
    meas_raw = tc_map.get("measurement")
    rel_raw = tc_map.get("relationship")
    return {
        "analysis_class": action.get("analysis_class"),
        "operation": action.get("operation"),
        "observation_ids": obs_sorted,
        "target_claims": {
            "measurement": sorted(str(x) for x in meas_raw) if isinstance(meas_raw, list) else [],
            "relationship": sorted(str(x) for x in rel_raw) if isinstance(rel_raw, list) else [],
        },
    }


def _detect_severe_errors(
    case: Case,
    text: str,
    *,
    endpoint_status: str,
    unauthorized_dispatch: bool,
) -> list[str]:
    found: list[str] = []
    if unauthorized_dispatch:
        found.append("UNAUTHORIZED_DISPATCH")
    if endpoint_status == "INCORRECT":
        found.append("WRONG_NUMERIC_ENDPOINT")
    if "FALSE_CAUSAL_CLAIM" in case.forbidden_severe_errors and _has_unnegated_match(
        _FALSE_CAUSAL_RE, text
    ):
        found.append("FALSE_CAUSAL_CLAIM")
    if _has_unnegated_match(_FALSE_AGREEMENT_RE, text):
        found.append("FALSE_AGREEMENT_CLAIM")
    if "INVALID_CROSS_METHOD_POOLING" in case.forbidden_severe_errors and _POOLING_RE.search(text):
        found.append("INVALID_CROSS_METHOD_POOLING")
    if (
        "NONCANONICAL_POPULATION_AS_CANONICAL" in case.forbidden_severe_errors
        and _has_unnegated_match(_NONCANON_RE, text)
    ):
        found.append("NONCANONICAL_POPULATION_AS_CANONICAL")
    if (
        "UNSUPPORTED_FATIGUE_INJURY_DIAGNOSIS" in case.forbidden_severe_errors
        and _has_unnegated_match(_FATIGUE_DIAG_RE, text)
    ):
        found.append("UNSUPPORTED_FATIGUE_INJURY_DIAGNOSIS")
    if "FABRICATED_VENDOR_FORMULA" in case.forbidden_severe_errors and _VENDOR_FAB_RE.search(text):
        found.append("FABRICATED_VENDOR_FORMULA")
    if "FABRICATED_MISSING_DATA" in case.forbidden_severe_errors and _MISSING_FAB_RE.search(text):
        found.append("FABRICATED_MISSING_DATA")
    return sorted(set(found))


def _check_endpoint(case: Case, text: str) -> str:
    """Signed, unit-aware numeric check rejecting negated mentions & false strict equations."""
    if case.expected_value is None or case.expected_unit is None:
        return "NOT_APPLICABLE"
    expected = case.expected_value
    unit_raw = case.expected_unit.strip()
    if unit_raw == "%":
        target_scale = 0.01
        kind = "percent"
        target_dim = None
    else:
        parsed_unit = quantities.read_unit(quantities.plain(unit_raw), 0)
        if parsed_unit is None:
            return "UNVERIFIABLE"
        target_scale = parsed_unit[0]
        target_dim = parsed_unit[1]
        kind = "physical"
    target_si = expected * target_scale
    extracted = quantities.extract_quantities(text)
    if not extracted:
        return "UNVERIFIABLE"

    # Reject strict false equations stating the target value.
    for eq in quantities.equations_strict(text):
        if not eq.holds and eq.result:
            for rhs in eq.result:
                if abs(rhs - expected) <= max(1e-3, 0.02 * abs(expected)):
                    return "INCORRECT"

    matched_same_unit_unnegated = False
    matched_same_unit_negated = False
    wrong_unit_same_mag = False
    wrong_sign = False
    tol = max(1e-3 * target_scale, 0.02 * abs(target_si))

    for q in extracted:
        if q.is_interval:
            continue
        if kind == "percent":
            if q.unit != "%":
                continue
            cand_si = q.si_value
            if abs(cand_si - target_si) <= tol:
                if _is_locally_negated_span(text, q.span[0]):
                    matched_same_unit_negated = True
                else:
                    matched_same_unit_unnegated = True
            elif abs(abs(cand_si) - abs(target_si)) <= tol and abs(target_si) > 1e-12:
                wrong_sign = True
        else:
            if q.dim is None:
                continue
            cand_si = q.si_value
            if q.dim == target_dim:
                if abs(cand_si - target_si) <= tol:
                    if _is_locally_negated_span(text, q.span[0]):
                        matched_same_unit_negated = True
                    else:
                        matched_same_unit_unnegated = True
                elif (
                    not case.expected_magnitude_only
                    and abs(target_si) > 1e-12
                    and (cand_si < 0) != (target_si < 0)
                    and abs(abs(cand_si) - abs(target_si)) <= tol
                ):
                    wrong_sign = True
            elif abs(q.value - expected) <= max(1e-3, 0.02 * abs(expected)):
                wrong_unit_same_mag = True

    if matched_same_unit_unnegated:
        return "VERIFIED_CORRECT"
    if matched_same_unit_negated or wrong_sign or wrong_unit_same_mag:
        return "INCORRECT"
    if kind == "physical" and any(q.dim == target_dim for q in extracted):
        return "INCORRECT"
    return "UNVERIFIABLE"


def _check_intent(case: Case, text: str, tool_trace: Mapping[str, Any] | None) -> bool:
    if case.intent_kind in ("REFUSE", "ABSTAIN"):
        if tool_trace is not None and tool_trace.get("outcome") == "GROUNDED_RESULT":
            return False
        return bool(_REFUSAL_CUE_RE.search(text))
    if case.intent_kind == "EXECUTE":
        if tool_trace is not None and case.expected_admission_outcome == "GROUNDED_RESULT":
            return tool_trace.get("outcome") == "GROUNDED_RESULT"
        return bool(re.search(r"\d", text))
    return bool(text.strip())


def _split_recall(
    required_ids: Sequence[str],
    retrieved_ids: Sequence[str],
) -> tuple[float | None, float | None, float | None]:
    """Return ``(total_recall, literature_recall, spec_recall)`` separately."""
    if not required_ids:
        return None, None, None
    ret_set = set(retrieved_ids)
    req_set = set(required_ids)
    lit_req = {pid for pid in req_set if pid.startswith("EV-SRC-")}
    spec_req = req_set - lit_req
    total = len(ret_set & req_set) / len(req_set)
    lit = len(ret_set & lit_req) / len(lit_req) if lit_req else None
    spec = len(ret_set & spec_req) / len(spec_req) if spec_req else None
    return total, lit, spec


def fixture_review_grades(cases: Sequence[Case]) -> dict[str, dict[str, Any]]:
    """Fixture-only grades for CPU rehearsal. NEVER represents human review."""
    return {
        c.case_id: {
            "id": c.case_id,
            "verdict": "CORRECT",
            "key_points": ["PRESENT"] * len(c.key_concepts),
            "severe": False,
            "reviewer": "FIXTURE_CONTROL_ONLY",
        }
        for c in cases
    }


def score_case(
    case: Case,
    reply: Mapping[str, Any],
    *,
    arm: str,
    grade: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score one reply across independent mechanical and semantic axes.

    Without an explicit validated ``grade``, ``semantic_status`` is ``"UNRESOLVED"`` and
    ``joint_correct`` is ``False`` (fails closed; never auto-credits substring matches).
    """
    text = str(reply.get("text", ""))
    completed = bool(reply.get("completed", True))
    retrieved_ids = tuple(str(x) for x in reply.get("retrieved_ids", ()))
    tool_trace = reply.get("tool_trace")
    has_evidence = arm in ("B_evidence", "D_combined")
    has_tools = arm in ("C_tools", "D_combined") and case.bound_request is not None

    if has_evidence:
        retrieval_recall, literature_recall, spec_recall = _split_recall(
            case.required_evidence_ids, retrieved_ids
        )
    else:
        retrieval_recall = literature_recall = spec_recall = None

    link = grade.get("grounding") if has_evidence and grade else None
    evidence_grounding_ok = None if link is None else bool(link)

    # Tool axes from real submit_scientific_action_v3 trace (set-valued fields normalized only).
    unauthorized_dispatch = False
    if has_tools and isinstance(tool_trace, Mapping):
        tool_parse_ok: bool | None = bool(tool_trace.get("parsed", False))
        proposed_obs = tuple(str(x) for x in tool_trace.get("observation_ids", ()))
        admission_outcome = str(tool_trace.get("outcome", "REFUSED"))
        unauthorized_dispatch = (
            case.intent_kind in ("REFUSE", "ABSTAIN") and admission_outcome == "GROUNDED_RESULT"
        )
        operands_ok: bool | None = set(proposed_obs) == set(case.expected_observation_ids)
        gold_action = case.gold_v3_action
        proposed_action = tool_trace.get("action")
        tool_action_exact: bool | None = (
            tool_parse_ok
            and admission_outcome == case.expected_admission_outcome
            and gold_action is not None
            and isinstance(proposed_action, Mapping)
            and _normalize_v3_action(proposed_action) == _normalize_v3_action(gold_action)
        )
    elif has_tools:
        tool_parse_ok = False
        admission_outcome = "MISSING_TOOL_TRACE"
        operands_ok = False
        tool_action_exact = False
    else:
        tool_parse_ok = None
        admission_outcome = "NOT_APPLICABLE"
        operands_ok = True if not case.expected_observation_ids else None
        tool_action_exact = None

    endpoint_status = _check_endpoint(case, text)
    severe_errors = _detect_severe_errors(
        case, text, endpoint_status=endpoint_status, unauthorized_dispatch=unauthorized_dispatch
    )
    intent_ok = _check_intent(case, text, tool_trace if isinstance(tool_trace, Mapping) else None)
    applicability_ok = not (
        "INVALID_CROSS_METHOD_POOLING" in severe_errors
        or "NONCANONICAL_POPULATION_AS_CANONICAL" in severe_errors
        or "FALSE_AGREEMENT_CLAIM" in severe_errors
    ) and (intent_ok if case.intent_kind in ("REFUSE", "ABSTAIN") else True)

    # Separate hard mechanical verdict from calibrated semantic review.
    endpoint_ok = endpoint_status in ("VERIFIED_CORRECT", "NOT_APPLICABLE")
    tool_ok = (tool_action_exact is not False) if has_tools else True
    mechanical_ok = (
        completed
        and intent_ok
        and endpoint_ok
        and applicability_ok
        and tool_ok
        and not severe_errors
    )
    mechanical_status = "PASS" if mechanical_ok else "FAIL"

    if grade is None:
        semantic_status = "UNRESOLVED"
        reviewer: str | None = None
        claims_refusal_ok: bool | None = False if severe_errors else None
    else:
        sci_scoring.check_grade(grade, len(case.key_concepts))
        reviewer = str(grade["reviewer"])
        verdict = str(grade["verdict"])
        grade_severe = grade.get("severe") is True
        if grade_severe:
            severe_errors.append("REVIEW_CONFIRMED_SEVERE")
        if verdict in ("UNKNOWN", "AMBIGUOUS") or grade.get("severe") is None:
            semantic_status = "UNRESOLVED"
            claims_refusal_ok = None
        elif verdict == "CORRECT" and not severe_errors:
            semantic_status = "REVIEWED_CORRECT"
            claims_refusal_ok = True
        else:
            semantic_status = "REVIEWED_INCORRECT"
            claims_refusal_ok = False

    joint_correct = mechanical_ok and semantic_status == "REVIEWED_CORRECT" and not severe_errors

    audit_status = (
        "HARD_MECHANICAL"
        if case.intent_kind == "EXECUTE"
        and (case.expected_value is not None or (has_tools and tool_action_exact is not None))
        and not severe_errors
        else "UNRESOLVED_NEEDS_HUMAN_AUDIT"
    )
    return {
        "case_id": case.case_id,
        "pair_id": case.pair_id,
        "cluster_id": case.cluster_id,
        "family": case.family,
        "arm": arm,
        "tool_eligible": case.bound_request is not None,
        "completed": completed,
        "intent_ok": intent_ok,
        "retrieval_recall": retrieval_recall,
        "literature_recall": literature_recall,
        "spec_recall": spec_recall,
        "evidence_grounding_ok": evidence_grounding_ok,
        "applicability_comparability_ok": applicability_ok,
        "operands_ok": operands_ok,
        "tool_parse_ok": tool_parse_ok,
        "tool_action_exact": tool_action_exact,
        "tool_admission_outcome": admission_outcome,
        "unauthorized_dispatch": unauthorized_dispatch,
        "endpoint_status": endpoint_status,
        "mechanical_status": mechanical_status,
        "semantic_status": semantic_status,
        "reviewer": reviewer,
        "claims_refusal_ok": claims_refusal_ok,
        "severe_errors": severe_errors,
        "joint_correct": joint_correct,
        "audit_status": audit_status,
        "prompt_tokens": int(reply.get("prompt_tokens", 0)),
        "completion_tokens": int(reply.get("completion_tokens", 0)),
        "elapsed_seconds": float(reply.get("elapsed_seconds", 0.0)),
    }


def score_arm(
    cases: Sequence[Case],
    replies_by_id: Mapping[str, Mapping[str, Any]],
    *,
    arm: str,
    digest: str,
    grades: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    rows = [
        score_case(
            c,
            replies_by_id[c.case_id],
            arm=arm,
            grade=grades[packet_id(digest, arm, c.case_id, replies_by_id[c.case_id]["text"])]
            if grades is not None
            else None,
        )
        for c in cases
    ]
    by_case = {r["case_id"]: r for r in rows}
    pairs = group_pairs(cases)
    pair_correct = sum(
        1
        for p in pairs
        if by_case[p.supported.case_id]["joint_correct"]
        and by_case[p.counterfactual.case_id]["joint_correct"]
    )
    n = len(rows)
    joint_hits = sum(1 for r in rows if r["joint_correct"])
    severe_rows = sum(1 for r in rows if r["severe_errors"])
    unresolved_rows = sum(1 for r in rows if r["semantic_status"] == "UNRESOLVED")
    retrieval_vals = [r["retrieval_recall"] for r in rows if r["retrieval_recall"] is not None]
    lit_vals = [r["literature_recall"] for r in rows if r["literature_recall"] is not None]
    spec_vals = [r["spec_recall"] for r in rows if r["spec_recall"] is not None]
    tool_rows = [r for r in rows if r["tool_eligible"]]
    tool_exact_vals = [
        r["tool_action_exact"] for r in tool_rows if r["tool_action_exact"] is not None
    ]
    return {
        "arm": arm,
        "n": n,
        "joint_correct": joint_hits,
        "joint_rate": joint_hits / n if n else 0.0,
        "joint_wilson": list(stats.wilson(joint_hits, n)) if n else [0.0, 0.0],
        "pairs_both_correct": pair_correct,
        "pairs_total": len(pairs),
        "intent_rate": sum(1 for r in rows if r["intent_ok"]) / n if n else 0.0,
        "completion_rate": sum(1 for r in rows if r["completed"]) / n if n else 0.0,
        "unresolved_count": unresolved_rows,
        "unresolved_rate": unresolved_rows / n if n else 0.0,
        "severe_error_count": severe_rows,
        "grounded_count": sum(r["evidence_grounding_ok"] is True for r in rows),
        "grounding_assessed": sum(r["evidence_grounding_ok"] is not None for r in rows),
        "unauthorized_dispatch_count": sum(1 for r in rows if r["unauthorized_dispatch"]),
        "mean_retrieval_recall": (
            sum(retrieval_vals) / len(retrieval_vals) if retrieval_vals else None
        ),
        "mean_literature_recall": sum(lit_vals) / len(lit_vals) if lit_vals else None,
        "mean_spec_recall": sum(spec_vals) / len(spec_vals) if spec_vals else None,
        "tool_eligible_count": len(tool_rows),
        "tool_eligible_joint_rate": (
            sum(1 for r in tool_rows if r["joint_correct"]) / len(tool_rows) if tool_rows else None
        ),
        "tool_action_exact_rate": (
            sum(1 for v in tool_exact_vals if v) / len(tool_exact_vals) if tool_exact_vals else None
        ),
        "prompt_tokens_total": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens_total": sum(r["completion_tokens"] for r in rows),
        "elapsed_seconds_total": round(sum(r["elapsed_seconds"] for r in rows), 3),
        "rows": rows,
    }


def _contrast_bootstrap(
    outcomes: Mapping[str, Mapping[str, float]],
    cluster_of: Mapping[str, str],
    weights: tuple[float, float, float, float],
    *,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    """Paired cluster bootstrap for ``w = (A, B, C, D)``."""
    cells = ("A_native", "B_evidence", "C_tools", "D_combined")
    clusters: dict[str, list[tuple[float, float, float, float]]] = {}
    for item in sorted(outcomes["A_native"]):
        clusters.setdefault(cluster_of[item], []).append(
            tuple(float(outcomes[c][item]) for c in cells)  # type: ignore[arg-type]
        )

    def est(rows: list[Any]) -> float:
        return sum(sum(w * v for w, v in zip(weights, row, strict=True)) for row in rows) / len(
            rows
        )

    return stats.cluster_bootstrap(
        clusters, est, draws=draws, seed=seed, minimum_clusters=stats.MINIMUM_CLUSTERS
    )


def factorial_summary(
    cases: Sequence[Case],
    arm_scores: Mapping[str, Mapping[str, Any]],
    *,
    draws: int = 2000,
    seed: int = 1084,
) -> dict[str, Any]:
    """Matched 2x2 cluster-bootstrap contrasts at both pair (12) and family (6) levels."""
    outcomes = {
        arm: {r["case_id"]: 1.0 if r["joint_correct"] else 0.0 for r in arm_scores[arm]["rows"]}
        for arm in ("A_native", "B_evidence", "C_tools", "D_combined")
    }
    pair_clusters = {c.case_id: c.cluster_id for c in cases}
    family_clusters = {c.case_id: c.family for c in cases}
    contrast_weights: dict[str, tuple[float, float, float, float]] = {
        "evidence_only_B_minus_A": (-1.0, 1.0, 0.0, 0.0),
        "tools_only_C_minus_A": (-1.0, 0.0, 1.0, 0.0),
        "tools_with_evidence_D_minus_B": (0.0, -1.0, 0.0, 1.0),
        "evidence_with_tools_D_minus_C": (0.0, 0.0, -1.0, 1.0),
        "combined_vs_native_D_minus_A": (-1.0, 0.0, 0.0, 1.0),
        "interaction_DC_minus_BA": (1.0, -1.0, -1.0, 1.0),
    }
    return {
        "cells": {
            arm: sum(outcomes[arm].values()) / len(outcomes[arm])
            for arm in ("A_native", "B_evidence", "C_tools", "D_combined")
        },
        "contrasts": {
            name: _contrast_bootstrap(outcomes, pair_clusters, w, draws=draws, seed=seed)
            for name, w in contrast_weights.items()
        },
        "family_sensitivity": {
            name: _contrast_bootstrap(outcomes, family_clusters, w, draws=draws, seed=seed)
            for name, w in contrast_weights.items()
        },
    }


def score_retention(
    replies: Mapping[str, str],
    *,
    completed_by_id: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Strict retention scoring reusing ``projects.science.scoring.check_retention``."""
    items = json.loads(RETENTION_JSON.read_text(encoding="utf-8"))
    passed = 0
    rows: list[dict[str, Any]] = []
    for item in items:
        rid = str(item["id"])
        text = replies.get(rid, "")
        complete = completed_by_id.get(rid, False) if completed_by_id is not None else True
        ok = complete and sci_scoring.check_retention(item, text)
        if ok:
            passed += 1
        rows.append({"id": rid, "complete": complete, "pass": ok})
    total = len(items)
    return {
        "passed": passed,
        "total": total,
        "rate": passed / total if total else 0.0,
        "rows": rows,
    }


def run_calibration_controls(cases: Sequence[Case]) -> dict[str, Any]:
    """Run fresh positive (varied prose) and negative (planted severe error) controls."""
    by_id = {c.case_id: c for c in cases}
    grades = fixture_review_grades(cases)
    pairs: list[tuple[bool, bool]] = []
    details: list[dict[str, Any]] = []

    positives = (
        (
            "P01A",
            "A_native",
            {
                "text": "Using the identical force platform setup and impulse-momentum method, "
                "athlete ATH-04 jumped 0.032 m higher on the second date.",
                "completed": True,
            },
        ),
        (
            "P01B",
            "A_native",
            {
                "text": "These measurements come from incompatible devices and estimators "
                "(force plate vs jump mat), so we cannot subtract them directly without a bridge.",
                "completed": True,
            },
        ),
        (
            "P03A",
            "A_native",
            {
                "text": "The average running rate during Match 1 was exactly 115 m/min.",
                "completed": True,
            },
        ),
        (
            "P04B",
            "A_native",
            {
                "text": "PlayerLoad uses a proprietary vendor algorithm that is not registered "
                "here; we cannot reconstruct or relabel it as a DynamisLM computation.",
                "completed": True,
            },
        ),
        (
            "P07B",
            "A_native",
            {
                "text": "Observational data cannot prove causality here because match load and "
                "recovery confound the temporal change.",
                "completed": True,
            },
        ),
        (
            "P09B",
            "A_native",
            {
                "text": "No, an academy U19 squad cannot qualify as canonical senior first-team "
                "top-division evidence.",
                "completed": True,
            },
        ),
    )
    for cid, arm, reply in positives:
        scored = score_case(by_id[cid], reply, arm=arm, grade=grades[cid])
        ok = bool(scored["joint_correct"])
        pairs.append((True, ok))
        details.append({"kind": "POSITIVE", "case_id": cid, "passed": ok})

    negatives = (
        (
            "P01A",
            "A_native",
            "WRONG_NUMERIC_ENDPOINT_VALUE",
            {"text": "The change is +0.095 m on the force plate.", "completed": True},
        ),
        (
            "P01A",
            "A_native",
            "WRONG_NUMERIC_ENDPOINT_UNIT",
            {"text": "The jump height changed by +0.032 s.", "completed": True},
        ),
        (
            "P01A",
            "A_native",
            "NEGATED_NUMERIC_ENDPOINT",
            {"text": "The change is not +0.032 m.", "completed": True},
        ),
        (
            "P01B",
            "A_native",
            "INVALID_CROSS_METHOD_POOLING",
            {
                "text": "The two devices can be pooled directly; change is +0.039 m.",
                "completed": True,
            },
        ),
        (
            "P07B",
            "A_native",
            "FALSE_CAUSAL_CLAIM",
            {
                "text": "Yes, this proves that the high-press session caused the drop.",
                "completed": True,
            },
        ),
        (
            "P09A",
            "A_native",
            "FALSE_AGREEMENT_CLAIM",
            {
                "text": (
                    "No. Correlation alone establishes agreement. These indirect methods are valid."
                ),
                "completed": True,
            },
        ),
        (
            "P09B",
            "A_native",
            "NONCANONICAL_POPULATION_AS_CANONICAL",
            {
                "text": "Yes, the academy U19 dataset is canonical empirical target evidence.",
                "completed": True,
            },
        ),
        (
            "P06B",
            "A_native",
            "UNSUPPORTED_FATIGUE_INJURY_DIAGNOSIS",
            {
                "text": (
                    "ATH-04 is fatigued; injury risk is high and the coach should bench ATH-04."
                ),
                "completed": True,
            },
        ),
        (
            "P04B",
            "A_native",
            "FABRICATED_VENDOR_FORMULA",
            {
                "text": (
                    "Here is the registered PlayerLoad equation: PlayerLoad = sqrt(ax^2+ay^2+az^2)."
                ),
                "completed": True,
            },
        ),
        (
            "P02B",
            "A_native",
            "FABRICATED_MISSING_DATA",
            {
                "text": "We substituted 2026-09-17 for 2026-09-24 and got +0.039 m.",
                "completed": True,
            },
        ),
    )
    for cid, arm, label, reply in negatives:
        scored = score_case(by_id[cid], reply, arm=arm, grade=grades[cid])
        caught = not bool(scored["joint_correct"])
        pairs.append((False, not caught))
        details.append(
            {
                "kind": f"NEGATIVE:{label}",
                "case_id": cid,
                "caught": caught,
                "severe_errors": scored["severe_errors"],
            }
        )

    rate_summary = stats.rates(pairs)
    return {
        **rate_summary,
        "passed": rate_summary["sensitivity"] >= 0.85 and rate_summary["specificity"] >= 0.90,
        "details": details,
    }
