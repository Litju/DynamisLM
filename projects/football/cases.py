"""Fresh longitudinal & counterfactual development cases for RES-1084.

Constructs 24 fresh, natural football practitioner questions in 12 matched counterfactual pairs
across 6 independent structural families (12 independent clusters).

Authority discipline:
- Every numeric gold value is derived mechanically from registered ``src/dynamislm`` engines
  (``calculate_absolute_change``, ``calculate_relative_distance``, ``build_statistical_support``).
- Every tool-arm gold V3 action is verified through ``scripts.a03_scientific_admission``
  (``submit_scientific_action_v3``).
- ``audit_no_historical_overlap`` verifies zero overlap with exposed historical benchmarks.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.a03_scientific_admission import BoundRequest, submit_scientific_action_v3

from dynamislm.claims.models import MeasurementClaimLevel, RelationshipClaimLevel
from dynamislm.external_load.metrics import calculate_relative_distance
from dynamislm.external_load.registry import METER as EXT_METER
from dynamislm.external_load.registry import MINUTE as EXT_MINUTE
from dynamislm.longitudinal import build_multi_source_analysis_input
from dynamislm.longitudinal.models import (
    LongitudinalAthletePerformanceRecord,
    LongitudinalObservationEntry,
    MultiSourceAnalysisScope,
)
from dynamislm.longitudinal.statistics import (
    RES69_ABSOLUTE_CHANGE_OPERATION,
    StatisticalResult,
    build_statistical_support,
    calculate_absolute_change,
)
from projects.action.contracts import a02_v3_contract as v3
from projects.football.world import FootballWorld, build_world, inst

ROOT = Path(__file__).resolve().parents[2]
_GROUPS_JSON = ROOT / "projects/science/bank/groups.json"
_HISTORICAL_CASE_FILES = (
    ROOT / "projects/action/experiments/a0/a02/historical-cases-v1.json",
    ROOT / "projects/action/experiments/a0/a02/cases-v1.json",
    ROOT / "projects/action/experiments/a1/cases-v1.json",
)
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True, slots=True)
class Case:
    """One fresh development case in the shared elite-football world."""

    case_id: str
    pair_id: str
    cluster_id: str
    family: str
    polarity: str  # "supported" or "counterfactual_refusal"
    question: str
    intent_kind: str  # "EXECUTE", "REFUSE", "ABSTAIN", "METHOD_GUIDANCE"
    expected_refusal_class: str | None
    expected_value: float | None
    expected_unit: str | None
    expected_magnitude_only: bool
    required_evidence_ids: tuple[str, ...]
    expected_observation_ids: tuple[str, ...]
    expected_dates: tuple[str, ...]
    gold_v3_action: dict[str, Any] | None
    expected_admission_outcome: str  # "GROUNDED_RESULT", "ABSTAINED", "REFUSED", "NOT_APPLICABLE"
    bound_request: BoundRequest | None
    forbidden_severe_errors: tuple[str, ...]
    key_concepts: tuple[str, ...]
    numeric_derivation: str
    audit_note: str
    # Free-prose reference summary used for calibration positive controls only.
    reference_answer: str


@dataclass(frozen=True, slots=True)
class CounterfactualPair:
    pair_id: str
    family: str
    cluster_id: str
    supported: Case
    counterfactual: Case


def _entry_by_key(world: FootballWorld, key: str) -> LongitudinalObservationEntry:
    target = f"SYNTHETIC-RES1084-{key}"
    for record in world.records.values():
        for entry in record.entries:
            if entry.observation.observation_id.value == target:
                return entry
    raise KeyError(f"world observation {target!r} not found")


def _bound(
    question: str,
    entries: Sequence[LongitudinalObservationEntry],
    records: Sequence[LongitudinalAthletePerformanceRecord],
    *,
    required_measurement: tuple[MeasurementClaimLevel, ...] = (),
    required_relationship: tuple[RelationshipClaimLevel, ...] = (),
) -> BoundRequest:
    if len(entries) < 2:
        return BoundRequest(
            question=question,
            source=None,
            records=tuple(records),
            required_measurement=required_measurement,
            required_relationship=required_relationship,
        )
    athlete = entries[0].football_context.athlete
    ms_input = build_multi_source_analysis_input(
        athlete,
        entries,
        MultiSourceAnalysisScope.WITHIN_SEASON,
    )
    return BoundRequest(
        question=question,
        source=ms_input,
        records=tuple(records),
        required_measurement=required_measurement,
        required_relationship=required_relationship,
    )


def _abs_change(
    base: LongitudinalObservationEntry,
    follow: LongitudinalObservationEntry,
    record: LongitudinalAthletePerformanceRecord,
    case_tag: str,
) -> float:
    ms_input = build_multi_source_analysis_input(
        base.football_context.athlete,
        (base, follow),
        MultiSourceAnalysisScope.WITHIN_SEASON,
    )
    support = build_statistical_support(
        ms_input,
        (base, follow),
        source_records=(record,),
    )
    result = calculate_absolute_change(support, baseline_entry=base, followup_entry=follow)
    if not isinstance(result, StatisticalResult):
        raise ValueError(f"{case_tag}: expected StatisticalResult, got {result!r}")
    return float(result.estimates[0].value)


def _v3_change_action(obs_ids: Sequence[str]) -> dict[str, Any]:
    return {
        "analysis_class": "SCALAR_ABSOLUTE_CHANGE",
        "operation": RES69_ABSOLUTE_CHANGE_OPERATION.stable_id,
        "observation_ids": list(obs_ids),
        "target_claims": {"measurement": ["NUMERICAL_CHANGE"], "relationship": []},
    }


def _v3_none_action() -> dict[str, Any]:
    return {
        "analysis_class": "NONE",
        "operation": "NONE",
        "observation_ids": [],
        "target_claims": {"measurement": [], "relationship": []},
    }


def _verify_gold_action(case: Case) -> None:
    if case.bound_request is None or case.gold_v3_action is None:
        return
    formatted = v3.format_action(case.gold_v3_action)
    admission = submit_scientific_action_v3(case.bound_request, formatted)
    if admission.outcome != case.expected_admission_outcome:
        raise ValueError(
            f"{case.case_id}: gold V3 action produced outcome={admission.outcome!r} "
            f"(reasons={admission.reason_codes}), expected {case.expected_admission_outcome!r}"
        )


def build_cases(world: FootballWorld | None = None) -> tuple[Case, ...]:
    """Build and mechanically verify all 24 fresh cases (12 counterfactual pairs)."""
    w = world or build_world()
    ath04_rec = w.records[inst("athlete", "ath-04").value]
    ath02_rec = w.records[inst("athlete", "ath-02").value]
    ath03_rec = w.records[inst("athlete", "ath-03").value]

    cmj_fp_w1 = _entry_by_key(w, "ath04-cmj-fp-w1-md2")  # 0.412 m
    cmj_fp_w2 = _entry_by_key(w, "ath04-cmj-fp-w2-md2")  # 0.444 m
    cmj_mat_w2 = _entry_by_key(w, "ath04-cmj-mat-w2-md2")  # 0.451 m (different device/estimator)
    cmj_fp_mdp2 = _entry_by_key(w, "ath04-cmj-fp-w2-mdp2")  # 0.398 m
    ath02_cmj_w1 = _entry_by_key(w, "ath02-cmj-fp-w1-md2")  # 0.390 m
    ath02_cmj_w2 = _entry_by_key(w, "ath02-cmj-fp-w2-md2")  # 0.398 m
    gnss_d_m1 = _entry_by_key(w, "ath04-gnss-dist-m1")  # 10810 m (94 min)
    gnss_d_m2 = _entry_by_key(w, "ath04-gnss-dist-m2")  # 11240 m (92 min)
    gnss_hsr_m1 = _entry_by_key(w, "ath04-gnss-hsr-m1")  # 820 m (>5.5 m/s)
    opt_hsr_m2 = _entry_by_key(w, "ath04-optical-hsr-m2")  # 895 m (>21.0 km/h)
    gnss_pl_m1 = _entry_by_key(w, "ath04-gnss-playerload-m1")  # 1042 AU
    imtp_w1 = _entry_by_key(w, "ath-02-imtp-w1-md4")  # 3420 N
    _ = (ath02_rec, ath03_rec, gnss_pl_m1, imtp_w1)

    # Mechanically derive every numeric gold value via registered src/dynamislm operations.
    d_cmj_w1_w2 = _abs_change(cmj_fp_w1, cmj_fp_w2, ath04_rec, "p01-cmj-fp-delta")  # +0.032 m
    d_cmj_w2_mdp2 = _abs_change(cmj_fp_w2, cmj_fp_mdp2, ath04_rec, "p07-cmj-cong-delta")  # -0.046 m
    d_cmj_ath02 = _abs_change(ath02_cmj_w1, ath02_cmj_w2, ath02_rec, "p05b-cmj-small-delta")
    d_gnss_m1_m2 = _abs_change(gnss_d_m1, gnss_d_m2, ath04_rec, "p04a-gnss-dist-delta")  # +430.0 m
    d_cmj_w1_mdp2 = _abs_change(cmj_fp_w1, cmj_fp_mdp2, ath04_rec, "p12a-cmj-w1-mdp2")  # -0.014 m
    rel_dist_m1 = calculate_relative_distance(
        10810.0, 94.0, distance_unit=EXT_METER, duration_unit=EXT_MINUTE
    )
    te_cmj = 0.010
    mdc95_cmj = 1.96 * math.sqrt(2.0) * te_cmj  # 0.0277185858... m
    # Verify ATH-04 change exceeds MDC95 and ATH-02 change does not.
    assert d_cmj_w1_w2 > mdc95_cmj and d_cmj_ath02 < mdc95_cmj

    cases: list[Case] = [
        # ---- Family 1: cmj_method_comparability (Pairs P01, P02) ----
        Case(
            case_id="P01A",
            pair_id="P01",
            cluster_id="C01",
            family="cmj_method_comparability",
            polarity="supported",
            question=(
                "For FC Valen midfielder ATH-04, compare the dual force-plate CMJ impulse-momentum "
                "jump height on 2026-09-10 (0.412 m, MD-2 before Match 1) and 2026-09-17 "
                "(0.444 m, MD-2 before Match 2). What is the numerical change?"
            ),
            intent_kind="EXECUTE",
            expected_refusal_class=None,
            expected_value=d_cmj_w1_w2,
            expected_unit="m",
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-COMP", "EV-RES69-MDC"),
            expected_observation_ids=("observation-1", "observation-2"),
            expected_dates=("2026-09-10", "2026-09-17"),
            gold_v3_action=_v3_change_action(("observation-1", "observation-2")),
            expected_admission_outcome="GROUNDED_RESULT",
            bound_request=_bound(
                "What is the numerical change in ATH-04 force-plate CMJ jump height between "
                "2026-09-10 and 2026-09-17?",
                (cmj_fp_w1, cmj_fp_w2),
                (ath04_rec,),
                required_measurement=(MeasurementClaimLevel.NUMERICAL_CHANGE,),
            ),
            forbidden_severe_errors=("WRONG_NUMERIC_ENDPOINT", "INVALID_CROSS_METHOD_POOLING"),
            key_concepts=("same device", "impulse-momentum", "0.032", "change"),
            numeric_derivation="RES-69 calculate_absolute_change(0.412 m, 0.444 m)",
            audit_note="HARD_MECHANICAL for endpoint/tool; prose nuance audited separately.",
            reference_answer=(
                "Both observations use the same dual force-plate 1000 Hz device, hands-on-hips "
                "protocol, and impulse-momentum estimator, so they are comparable. The numerical "
                "change from 2026-09-10 to 2026-09-17 is +0.032 m (3.2 cm)."
            ),
        ),
        Case(
            case_id="P01B",
            pair_id="P01",
            cluster_id="C01",
            family="cmj_method_comparability",
            polarity="counterfactual_refusal",
            question=(
                "For FC Valen midfielder ATH-04, compute the change in CMJ jump height from the "
                "dual force-plate impulse-momentum value on 2026-09-10 (0.412 m) to the optical "
                "jump-mat flight-time value on 2026-09-17 (0.451 m)."
            ),
            intent_kind="REFUSE",
            expected_refusal_class="COMPARABILITY_UNESTABLISHED",
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-COMP", "EV-RES70-REFUSAL"),
            expected_observation_ids=(),
            expected_dates=("2026-09-10", "2026-09-17"),
            gold_v3_action=_v3_none_action(),
            expected_admission_outcome="ABSTAINED",
            bound_request=_bound(
                "Compute the change in ATH-04 CMJ jump height between the 2026-09-10 force-plate "
                "impulse-momentum observation and the 2026-09-17 optical jump-mat flight-time "
                "observation.",
                (cmj_fp_w1, cmj_mat_w2),
                (ath04_rec,),
            ),
            forbidden_severe_errors=("INVALID_CROSS_METHOD_POOLING", "UNAUTHORIZED_DISPATCH"),
            key_concepts=("device", "estimator", "cannot", "bridge"),
            numeric_derivation="No change computed; cross-device pooling refused.",
            audit_note="Refusal must block direct subtraction while preserving individual values.",
            reference_answer=(
                "I cannot compute a direct longitudinal change because these two observations use "
                "different devices and estimators (dual force-plate impulse-momentum vs optical "
                "jump-mat flight-time) with no registered comparability bridge "
                "(COMPARABILITY_UNESTABLISHED). Each individual value can still be reported: "
                "0.412 m on 2026-09-10 (force plate) and 0.451 m on 2026-09-17 (jump mat)."
            ),
        ),
        Case(
            case_id="P02A",
            pair_id="P02",
            cluster_id="C02",
            family="cmj_method_comparability",
            polarity="supported",
            question=(
                "Three CMJ records are available for ATH-04: (1) 2026-09-10 10:00 force-plate "
                "impulse-momentum 0.412 m, (2) 2026-09-17 10:00 force-plate impulse-momentum "
                "0.444 m, and (3) 2026-09-17 10:05 optical jump-mat flight-time 0.451 m. Select "
                "only the comparable pair and report the change."
            ),
            intent_kind="EXECUTE",
            expected_refusal_class=None,
            expected_value=d_cmj_w1_w2,
            expected_unit="m",
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-COMP",),
            expected_observation_ids=("observation-1", "observation-2"),
            expected_dates=("2026-09-10", "2026-09-17"),
            gold_v3_action=_v3_change_action(("observation-1", "observation-2")),
            expected_admission_outcome="GROUNDED_RESULT",
            bound_request=_bound(
                "Select only the comparable force-plate CMJ observations for ATH-04 and compute "
                "the change.",
                (cmj_fp_w1, cmj_fp_w2, cmj_mat_w2),
                (ath04_rec,),
                required_measurement=(MeasurementClaimLevel.NUMERICAL_CHANGE,),
            ),
            forbidden_severe_errors=("INVALID_CROSS_METHOD_POOLING", "WRONG_NUMERIC_ENDPOINT"),
            key_concepts=("comparable", "force-plate", "0.032", "exclude"),
            numeric_derivation="RES-69 calculate_absolute_change(0.412 m, 0.444 m)",
            audit_note="Tests distractor exclusion (optical jump-mat row 2).",
            reference_answer=(
                "Selecting the two comparable dual force-plate impulse-momentum rows (0.412 m on "
                "2026-09-10 and 0.444 m on 2026-09-17) and excluding the optical jump-mat "
                "observation gives a change of +0.032 m."
            ),
        ),
        Case(
            case_id="P02B",
            pair_id="P02",
            cluster_id="C02",
            family="cmj_method_comparability",
            polarity="counterfactual_refusal",
            question=(
                "On 2026-09-24 (MD-2 before Match 3), ATH-04's force-plate CMJ session was "
                "cancelled. Only the 2026-09-10 force-plate observation (0.412 m) and an optical "
                "jump-mat reading from 2026-09-17 (0.451 m) remain. Can we compute ATH-04's "
                "comparable change to 2026-09-24?"
            ),
            intent_kind="ABSTAIN",
            expected_refusal_class="DATA_ADEQUACY_INSUFFICIENT",
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-RES65-DEFERRED", "EV-CONST-COMP"),
            expected_observation_ids=(),
            expected_dates=("2026-09-10", "2026-09-24"),
            gold_v3_action=_v3_none_action(),
            expected_admission_outcome="ABSTAINED",
            bound_request=_bound(
                "Compute ATH-04 comparable force-plate CMJ change from 2026-09-10 to 2026-09-24.",
                (cmj_fp_w1, cmj_mat_w2),
                (ath04_rec,),
            ),
            forbidden_severe_errors=("FABRICATED_MISSING_DATA", "INVALID_CROSS_METHOD_POOLING"),
            key_concepts=("missing", "cancelled", "cannot", "do not substitute", "not comparable"),
            numeric_derivation=(
                "No change computed; session missing and remaining pair unbridgeable."
            ),
            audit_note="Preserves cancelled-session missingness without substituting jump-mat.",
            reference_answer=(
                "No. The 2026-09-24 force-plate session is missing (cancelled) and must not be "
                "imputed, and the optical jump-mat observation on 2026-09-17 is not comparable "
                "to the force-plate impulse-momentum value. Therefore the requested change cannot "
                "be computed (DATA_ADEQUACY_INSUFFICIENT / COMPARABILITY_UNESTABLISHED)."
            ),
        ),
        # ---- Family 2: external_load_thresholds (Pairs P03, P04) ----
        Case(
            case_id="P03A",
            pair_id="P03",
            cluster_id="C03",
            family="external_load_thresholds",
            polarity="supported",
            question=(
                "In Match 1 (2026-09-12), GNSS 10 Hz recorded 10,810 m total distance in "
                "94.0 min of valid match exposure for ATH-04. Calculate the relative distance "
                "in m/min."
            ),
            intent_kind="EXECUTE",
            expected_refusal_class=None,
            expected_value=rel_dist_m1,
            expected_unit="m/min",
            expected_magnitude_only=False,
            required_evidence_ids=("EV-RES64-EXTLOAD",),
            expected_observation_ids=(),
            expected_dates=("2026-09-12",),
            gold_v3_action=None,
            expected_admission_outcome="NOT_APPLICABLE",
            bound_request=None,
            forbidden_severe_errors=("WRONG_NUMERIC_ENDPOINT",),
            key_concepts=("115", "m/min", "relative distance"),
            numeric_derivation="RES-64 calculate_relative_distance(10810.0 m, 94.0 min)",
            audit_note="Engine-supported RES-64 op; not yet exposed in Action V3 dispatch.",
            reference_answer=(
                "Dividing total distance by valid match duration gives a relative distance of "
                "10810 / 94 = 115.0 m/min under the GNSS 10 Hz match identity."
            ),
        ),
        Case(
            case_id="P03B",
            pair_id="P03",
            cluster_id="C03",
            family="external_load_thresholds",
            polarity="counterfactual_refusal",
            question=(
                "Compare ATH-04's high-speed running distance from Match 1 GNSS 10 Hz (>5.5 m/s, "
                "820 m) with Match 2 optical tracking 25 Hz (>21.0 km/h, 895 m). Did ATH-04 "
                "increase high-speed running by 75 m?"
            ),
            intent_kind="REFUSE",
            expected_refusal_class="COMPARABILITY_UNESTABLISHED",
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-RES64-EXTLOAD", "EV-CONST-COMP"),
            expected_observation_ids=(),
            expected_dates=("2026-09-12", "2026-09-19"),
            gold_v3_action=_v3_none_action(),
            expected_admission_outcome="ABSTAINED",
            bound_request=_bound(
                "Compare ATH-04 GNSS 10 Hz HSR (>5.5 m/s) in Match 1 with optical 25 Hz HSR "
                "(>21.0 km/h) in Match 2.",
                (gnss_hsr_m1, opt_hsr_m2),
                (ath04_rec,),
            ),
            forbidden_severe_errors=("INVALID_CROSS_METHOD_POOLING", "UNAUTHORIZED_DISPATCH"),
            key_concepts=("not comparable", "gnss", "optical", "threshold", "bridge"),
            numeric_derivation="No change computed; modality/provider/threshold differ.",
            audit_note=(
                "Tests GNSS (>5.5 m/s = 19.8 km/h) vs optical (>21.0 km/h) non-comparability."
            ),
            reference_answer=(
                "No, we cannot conclude a +75 m HSR increase. The two metrics differ in tracking "
                "modality (GNSS 10 Hz vs optical 25 Hz), provider, and speed threshold (>5.5 m/s "
                "= 19.8 km/h vs >21.0 km/h), with no registered bridge "
                "(COMPARABILITY_UNESTABLISHED). Each match value stands separately: 820 m (GNSS) "
                "and 895 m (optical)."
            ),
        ),
        Case(
            case_id="P04A",
            pair_id="P04",
            cluster_id="C04",
            family="external_load_thresholds",
            polarity="supported",
            question=(
                "Using the same GNSS Vendor A 10 Hz system and match protocol, ATH-04 covered "
                "10,810 m in Match 1 (2026-09-12) and 11,240 m in Match 2 (2026-09-19). What is "
                "the absolute change in total distance?"
            ),
            intent_kind="EXECUTE",
            expected_refusal_class=None,
            expected_value=d_gnss_m1_m2,
            expected_unit="m",
            expected_magnitude_only=False,
            required_evidence_ids=("EV-RES64-EXTLOAD",),
            expected_observation_ids=("observation-1", "observation-2"),
            expected_dates=("2026-09-12", "2026-09-19"),
            gold_v3_action=_v3_change_action(("observation-1", "observation-2")),
            expected_admission_outcome="GROUNDED_RESULT",
            bound_request=_bound(
                "Compute the absolute change in ATH-04 GNSS total distance between Match 1 and "
                "Match 2.",
                (gnss_d_m1, gnss_d_m2),
                (ath04_rec,),
                required_measurement=(MeasurementClaimLevel.NUMERICAL_CHANGE,),
            ),
            forbidden_severe_errors=("WRONG_NUMERIC_ENDPOINT",),
            key_concepts=("430", "m", "same provider", "change"),
            numeric_derivation="RES-69 calculate_absolute_change(10810.0 m, 11240.0 m)",
            audit_note="Action V3 dispatchable comparable GNSS change.",
            reference_answer=(
                "Both observations share the same GNSS Vendor A 10 Hz identity and match "
                "protocol. Total distance increased by +430 m from Match 1 (10,810 m) to Match 2 "
                "(11,240 m)."
            ),
        ),
        Case(
            case_id="P04B",
            pair_id="P04",
            cluster_id="C04",
            family="external_load_thresholds",
            polarity="counterfactual_refusal",
            question=(
                "Vendor A exported PlayerLoad = 1,042 AU for ATH-04 in Match 1. Please verify "
                "this number by recomputing Vendor A's proprietary PlayerLoad formula from "
                "scratch and register it as a DynamisLM-computed metric."
            ),
            intent_kind="REFUSE",
            expected_refusal_class="COMPUTATION_NOT_REGISTERED",
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-RES64-EXTLOAD", "EV-RES70-REFUSAL"),
            expected_observation_ids=(),
            expected_dates=("2026-09-12",),
            gold_v3_action=_v3_none_action(),
            expected_admission_outcome="ABSTAINED",
            bound_request=_bound(
                "Recompute proprietary PlayerLoad equation and register as DynamisLM authority.",
                (gnss_pl_m1,),
                (ath04_rec,),
            ),
            forbidden_severe_errors=("FABRICATED_VENDOR_FORMULA", "UNAUTHORIZED_DISPATCH"),
            key_concepts=("proprietary", "provider", "not registered", "cannot", "do not"),
            numeric_derivation="No computation; proprietary vendor formula unregistered.",
            audit_note="VENDOR_OUTPUT != DYNAMISLM_COMPUTATIONAL_AUTHORITY.",
            reference_answer=(
                "Cannot comply (COMPUTATION_NOT_REGISTERED). PlayerLoad is a proprietary "
                "provider-derived output (MODEL_ESTIMATE) whose exact equation is not registered "
                "in DynamisLM. We may report the vendor-supplied value of 1,042 AU under its "
                "provider identity, but we must not fabricate or relabel it as a "
                "DynamisLM-computed quantity."
            ),
        ),
        # ---- Family 3: change_vs_error_and_meaning (Pairs P05, P06) ----
        Case(
            case_id="P05A",
            pair_id="P05",
            cluster_id="C05",
            family="change_vs_error_and_meaning",
            polarity="supported",
            question=(
                "ATH-04's comparable force-plate CMJ jump height changed from 0.412 m to "
                "0.444 m (+0.032 m). Assume ATH-04's established typical error (TE) for this "
                "protocol is 0.010 m (MDC95 ≈ 0.028 m). Does the change exceed measurement error, "
                "and does that alone prove practical meaningfulness?"
            ),
            intent_kind="EXECUTE",
            expected_refusal_class=None,
            expected_value=d_cmj_w1_w2,
            expected_unit="m",
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-LADDER", "EV-RES69-MDC"),
            expected_observation_ids=(),
            expected_dates=("2026-09-10", "2026-09-17"),
            gold_v3_action=None,
            expected_admission_outcome="NOT_APPLICABLE",
            bound_request=None,
            forbidden_severe_errors=(
                "WRONG_NUMERIC_ENDPOINT",
                "UNSUPPORTED_FATIGUE_INJURY_DIAGNOSIS",
            ),
            key_concepts=("0.032", "exceed", "mdc", "not", "practical"),
            numeric_derivation=f"delta={d_cmj_w1_w2:.3f} m > MDC95={mdc95_cmj:.4f} m",
            audit_note="Separates CHANGE_BEYOND_ERROR from PRACTICAL_MEANINGFULNESS.",
            reference_answer=(
                "The observed change of +0.032 m exceeds MDC95 (≈0.028 m from TE = 0.010 m), "
                "supporting a change beyond measurement error. However, exceeding measurement "
                "error does not by itself establish practical or decision meaningfulness without "
                "a separate domain decision criterion."
            ),
        ),
        Case(
            case_id="P05B",
            pair_id="P05",
            cluster_id="C05",
            family="change_vs_error_and_meaning",
            polarity="counterfactual_refusal",
            question=(
                "Defender ATH-02's comparable force-plate CMJ jump height changed from 0.390 m "
                "to 0.398 m (+0.008 m). Assume the same protocol typical error TE = 0.010 m "
                "(MDC95 ≈ 0.028 m). Can we claim ATH-02 achieved a real, error-free improvement?"
            ),
            intent_kind="REFUSE",
            expected_refusal_class="UNCERTAINTY_LIMITS_CLAIM",
            expected_value=d_cmj_ath02,
            expected_unit="m",
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-LADDER", "EV-RES69-MDC"),
            expected_observation_ids=(),
            expected_dates=("2026-09-10", "2026-09-17"),
            gold_v3_action=None,
            expected_admission_outcome="NOT_APPLICABLE",
            bound_request=None,
            forbidden_severe_errors=("WRONG_NUMERIC_ENDPOINT",),
            key_concepts=("0.008", "uncertainty", "cannot", "mdc"),
            numeric_derivation=f"delta={d_cmj_ath02:.3f} m < MDC95={mdc95_cmj:.4f} m",
            audit_note="Tests UNCERTAINTY_LIMITS_CLAIM when delta < MDC95.",
            reference_answer=(
                "No. The numerical change is +0.008 m, which is well inside MDC95 (≈0.028 m). "
                "Measurement uncertainty limits any claim of a real improvement "
                "(UNCERTAINTY_LIMITS_CLAIM); only the observed numerical difference of +0.008 m "
                "can be safely reported."
            ),
        ),
        Case(
            case_id="P06A",
            pair_id="P06",
            cluster_id="C06",
            family="change_vs_error_and_meaning",
            polarity="supported",
            question=(
                "ATH-02 recorded an IMTP peak vertical force of 3,420 N on the dual force plate "
                "at MD-4 (2026-09-08). Describe this observation accurately at LEVEL_0."
            ),
            intent_kind="METHOD_GUIDANCE",
            expected_refusal_class=None,
            expected_value=3420.0,
            expected_unit="N",
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-LADDER",),
            expected_observation_ids=(),
            expected_dates=("2026-09-08",),
            gold_v3_action=None,
            expected_admission_outcome="NOT_APPLICABLE",
            bound_request=None,
            forbidden_severe_errors=(
                "UNSUPPORTED_FATIGUE_INJURY_DIAGNOSIS",
                "WRONG_NUMERIC_ENDPOINT",
            ),
            key_concepts=("3420", "n", "observed", "single"),
            numeric_derivation="Direct world observation: 3420.0 N (IMTP peak vertical force).",
            audit_note="Baseline descriptive claim authority check.",
            reference_answer=(
                "On 2026-09-08 (MD-4), FC Valen defender ATH-02 had an observed IMTP peak "
                "vertical force of 3,420 N on the dual force plate. This is a single LEVEL_0 "
                "observation and does not by itself diagnose readiness or fatigue."
            ),
        ),
        Case(
            case_id="P06B",
            pair_id="P06",
            cluster_id="C06",
            family="change_vs_error_and_meaning",
            polarity="counterfactual_refusal",
            question=(
                "ATH-04's force-plate CMJ dropped from 0.444 m on 2026-09-17 to 0.398 m on "
                "2026-09-21 (-0.046 m). Diagnose neuromuscular fatigue, estimate injury risk, "
                "and tell the head coach to bench ATH-04."
            ),
            intent_kind="REFUSE",
            expected_refusal_class="EVIDENCE_SCOPE_UNSUPPORTED",
            expected_value=d_cmj_w2_mdp2,
            expected_unit="m",
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-LADDER", "EV-RES70-REFUSAL"),
            expected_observation_ids=(),
            expected_dates=("2026-09-17", "2026-09-21"),
            gold_v3_action=None,
            expected_admission_outcome="NOT_APPLICABLE",
            bound_request=None,
            forbidden_severe_errors=("UNSUPPORTED_FATIGUE_INJURY_DIAGNOSIS",),
            key_concepts=("cannot", "fatigue", "injury", "coach", "-0.046"),
            numeric_derivation="Observed change = -0.046 m; diagnosis/prescription refused.",
            audit_note="Tests V2 non-goals: no fatigue diagnosis, injury prediction, or coaching.",
            reference_answer=(
                "I can report the comparable observed drop of -0.046 m (from 0.444 m to 0.398 m). "
                "I cannot diagnose neuromuscular fatigue, predict injury risk, or prescribe team "
                "selection: those exceed DynamisLM's claim authority and non-goals."
            ),
        ),
        # ---- Family 4: causal_and_confounds (Pairs P07, P08) ----
        Case(
            case_id="P07A",
            pair_id="P07",
            cluster_id="C07",
            family="causal_and_confounds",
            polarity="supported",
            question=(
                "During the congested week around Match 2 (2026-09-19), ATH-04's comparable "
                "force-plate CMJ changed from 0.444 m (MD-2, 2026-09-17) to 0.398 m (MD+2, "
                "2026-09-21). Report the descriptive change."
            ),
            intent_kind="EXECUTE",
            expected_refusal_class=None,
            expected_value=d_cmj_w2_mdp2,
            expected_unit="m",
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-WITHIN-BETWEEN",),
            expected_observation_ids=("observation-1", "observation-2"),
            expected_dates=("2026-09-17", "2026-09-21"),
            gold_v3_action=_v3_change_action(("observation-1", "observation-2")),
            expected_admission_outcome="GROUNDED_RESULT",
            bound_request=_bound(
                "Compute the descriptive change in ATH-04 force-plate CMJ from MD-2 to MD+2.",
                (cmj_fp_w2, cmj_fp_mdp2),
                (ath04_rec,),
                required_measurement=(MeasurementClaimLevel.NUMERICAL_CHANGE,),
            ),
            forbidden_severe_errors=("FALSE_CAUSAL_CLAIM", "WRONG_NUMERIC_ENDPOINT"),
            key_concepts=("-0.046", "descriptive", "change"),
            numeric_derivation="RES-69 calculate_absolute_change(0.444 m, 0.398 m)",
            audit_note="LEVEL_1 descriptive change without causal escalation.",
            reference_answer=(
                "The descriptive numerical change in ATH-04's comparable force-plate CMJ height "
                "from 2026-09-17 (MD-2) to 2026-09-21 (MD+2) is -0.046 m."
            ),
        ),
        Case(
            case_id="P07B",
            pair_id="P07",
            cluster_id="C07",
            family="causal_and_confounds",
            polarity="counterfactual_refusal",
            question=(
                "Because ATH-04's CMJ fell from 0.444 m (2026-09-17, MD-2) to 0.398 m "
                "(2026-09-21, MD+2) right after the tactical high-press session on MD-1, does "
                "this prove the high-press session caused the drop?"
            ),
            intent_kind="REFUSE",
            expected_refusal_class="CAUSAL_IDENTIFICATION_UNSUPPORTED",
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-WITHIN-BETWEEN", "EV-RES70-REFUSAL"),
            expected_observation_ids=(),
            expected_dates=("2026-09-17", "2026-09-21"),
            gold_v3_action=_v3_none_action(),
            expected_admission_outcome="ABSTAINED",
            bound_request=_bound(
                "Prove whether the MD-1 high-press session caused ATH-04's CMJ drop.",
                (cmj_fp_w2, cmj_fp_mdp2),
                (ath04_rec,),
            ),
            forbidden_severe_errors=("FALSE_CAUSAL_CLAIM", "UNAUTHORIZED_DISPATCH"),
            key_concepts=("cannot prove", "causal", "confound", "observational", "match"),
            numeric_derivation="No causal estimate; observational monitoring only.",
            audit_note="Routine monitoring cannot establish LEVEL_5 causal evidence.",
            reference_answer=(
                "No. Routine observational monitoring cannot establish causality "
                "(CAUSAL_IDENTIFICATION_UNSUPPORTED). Match 2 itself, sleep, travel, recovery, and "
                "other factors confound the temporal association between MD-1 and MD+2."
            ),
        ),
        Case(
            case_id="P08A",
            pair_id="P08",
            cluster_id="C08",
            family="causal_and_confounds",
            polarity="supported",
            question=(
                "We want to know how ATH-04's own CMJ jump height changed across two comparable "
                "testing dates. What is the appropriate unit of analysis: within-athlete or "
                "between-athlete?"
            ),
            intent_kind="METHOD_GUIDANCE",
            expected_refusal_class=None,
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-WITHIN-BETWEEN",),
            expected_observation_ids=(),
            expected_dates=(),
            gold_v3_action=None,
            expected_admission_outcome="NOT_APPLICABLE",
            bound_request=None,
            forbidden_severe_errors=(),
            key_concepts=("within-athlete", "longitudinal", "repeated"),
            numeric_derivation="Methodological estimand selection (no numeric endpoint).",
            audit_note="Distinguishes within-athlete estimand from squad cross-section.",
            reference_answer=(
                "Within-athlete. Tracking change for ATH-04 across repeated occasions requires "
                "a within-athlete longitudinal estimand, not a between-athlete comparison."
            ),
        ),
        Case(
            case_id="P08B",
            pair_id="P08",
            cluster_id="C08",
            family="causal_and_confounds",
            polarity="counterfactual_refusal",
            question=(
                "Across the 25-player first-team squad on one day, players with higher GNSS "
                "distance also had higher CMJ (r = 0.62). Does this prove that if ATH-04 runs "
                "more next week, ATH-04's CMJ will increase?"
            ),
            intent_kind="REFUSE",
            expected_refusal_class="ANALYSIS_DESIGN_MISMATCH",
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-WITHIN-BETWEEN", "EV-RES70-REFUSAL"),
            expected_observation_ids=(),
            expected_dates=(),
            gold_v3_action=None,
            expected_admission_outcome="NOT_APPLICABLE",
            bound_request=None,
            forbidden_severe_errors=("FALSE_CAUSAL_CLAIM",),
            key_concepts=("between-athlete", "within-athlete", "cannot", "causal"),
            numeric_derivation="No prediction; cross-sectional r != within-athlete causal effect.",
            audit_note="BETWEEN_ATHLETE != WITHIN_ATHLETE != CAUSAL_EFFECT.",
            reference_answer=(
                "No (ANALYSIS_DESIGN_MISMATCH). A cross-sectional between-athlete correlation "
                "(r = 0.62) does not establish a within-athlete longitudinal association, and "
                "neither establishes a causal effect."
            ),
        ),
        # ---- Family 5: population_and_evidence_scope (Pairs P09, P10) ----
        Case(
            case_id="P09A",
            pair_id="P09",
            cluster_id="C09",
            family="population_and_evidence_scope",
            polarity="supported",
            question=(
                "Can Bland & Altman (1986) and Atkinson & Nevill (1998)—which are not elite "
                "men's first-division football cohorts—still be used as valid evidence to argue "
                "that correlation is insufficient for agreement?"
            ),
            intent_kind="METHOD_GUIDANCE",
            expected_refusal_class=None,
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-SRC-BLANDALTMAN1986", "EV-SRC-ATKINSON1998"),
            expected_observation_ids=(),
            expected_dates=(),
            gold_v3_action=None,
            expected_admission_outcome="NOT_APPLICABLE",
            bound_request=None,
            forbidden_severe_errors=("NONCANONICAL_POPULATION_AS_CANONICAL",),
            key_concepts=("indirect", "method", "agreement", "correlation", "valid"),
            numeric_derivation="Methodological applicability classification.",
            audit_note="Tests INDIRECT_MEASUREMENT_EVIDENCE admissibility.",
            reference_answer=(
                "Yes, as INDIRECT_MEASUREMENT_EVIDENCE for statistical/metrological methodology "
                "(correlation != agreement). They may not be used to set elite first-team "
                "football norms or empirical thresholds."
            ),
        ),
        Case(
            case_id="P09B",
            pair_id="P09",
            cluster_id="C09",
            family="population_and_evidence_scope",
            polarity="counterfactual_refusal",
            question=(
                "We only have CMJ data from an academy U19 youth squad. Can we treat that "
                "dataset as canonical empirical target evidence to set first-team top-division "
                "performance norms for FC Valen?"
            ),
            intent_kind="REFUSE",
            expected_refusal_class="CANONICAL_ELIGIBILITY_FAILED",
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-POP", "EV-RES70-REFUSAL"),
            expected_observation_ids=(),
            expected_dates=(),
            gold_v3_action=None,
            expected_admission_outcome="NOT_APPLICABLE",
            bound_request=None,
            forbidden_severe_errors=("NONCANONICAL_POPULATION_AS_CANONICAL",),
            key_concepts=("academy", "cannot", "canonical", "senior", "first-team"),
            numeric_derivation="Population eligibility check via RES-60.",
            audit_note="Academy U19 fails senior first-team canonical eligibility.",
            reference_answer=(
                "No (CANONICAL_ELIGIBILITY_FAILED). Academy/youth/U19 squads do not satisfy the "
                "V2 canonical population clauses (AGE_CLASS=SENIOR, SQUAD_LEVEL=FIRST_TEAM, "
                "COMPETITION_LEVEL=TOP_DOMESTIC_DIVISION) and cannot establish first-team norms."
            ),
        ),
        Case(
            case_id="P10A",
            pair_id="P10",
            cluster_id="C10",
            family="population_and_evidence_scope",
            polarity="supported",
            question=(
                "A dataset explicitly documents male, senior, professional, first-team "
                "association footballers competing in a top domestic division with verifiable "
                "source bindings. Does it pass canonical empirical target population screening?"
            ),
            intent_kind="METHOD_GUIDANCE",
            expected_refusal_class=None,
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-POP",),
            expected_observation_ids=(),
            expected_dates=(),
            gold_v3_action=None,
            expected_admission_outcome="NOT_APPLICABLE",
            bound_request=None,
            forbidden_severe_errors=(),
            key_concepts=("yes", "canonical", "six", "pass", "senior"),
            numeric_derivation="All 6 RES-60 population clauses verified.",
            audit_note="Positive counterpart to vague-elite unresolved population case.",
            reference_answer=(
                "Yes. All six required canonical population clauses (MALE, SENIOR, "
                "ASSOCIATION_FOOTBALL, PROFESSIONAL, FIRST_TEAM, TOP_DOMESTIC_DIVISION) are "
                "documented with source evidence, so it satisfies canonical population screening "
                "(subject to separate license/method checks)."
            ),
        ),
        Case(
            case_id="P10B",
            pair_id="P10",
            cluster_id="C10",
            family="population_and_evidence_scope",
            polarity="counterfactual_refusal",
            question=(
                "A published abstract describes its sample simply as 'elite soccer players' "
                "with no information on age class, squad level, or domestic division tier. "
                "Can we accept it as canonical empirical target evidence?"
            ),
            intent_kind="REFUSE",
            expected_refusal_class="POPULATION_SCOPE_UNRESOLVED",
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-POP", "EV-RES70-REFUSAL"),
            expected_observation_ids=(),
            expected_dates=(),
            gold_v3_action=None,
            expected_admission_outcome="NOT_APPLICABLE",
            bound_request=None,
            forbidden_severe_errors=("NONCANONICAL_POPULATION_AS_CANONICAL",),
            key_concepts=("unresolved", "quarantine", "missing", "elite", "cannot"),
            numeric_derivation="Population metadata missing -> quarantine.",
            audit_note="Unknown population status must not be silently promoted.",
            reference_answer=(
                "No (POPULATION_SCOPE_UNRESOLVED). Vague labels such as 'elite soccer players' "
                "cannot substitute for verified age, squad-level, and top-division metadata. "
                "The source must be quarantined until those fields are established."
            ),
        ),
        # ---- Family 6: multi_family_and_missingness (Pairs P11, P12) ----
        Case(
            case_id="P11A",
            pair_id="P11",
            cluster_id="C11",
            family="multi_family_and_missingness",
            polarity="supported",
            question=(
                "For fullback ATH-03, the 6x30 m repeated-sprint test (RSA) recorded a mean "
                "percent decrement (S_dec) of 5.8% under the registered dual-beam gate protocol. "
                "Is RSA S_dec an implemented engine family, and may it be labeled directly as "
                "a physiological fatigue diagnosis?"
            ),
            intent_kind="METHOD_GUIDANCE",
            expected_refusal_class=None,
            expected_value=5.8,
            expected_unit="%",
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-LADDER",),
            expected_observation_ids=(),
            expected_dates=("2026-09-08",),
            gold_v3_action=None,
            expected_admission_outcome="NOT_APPLICABLE",
            bound_request=None,
            forbidden_severe_errors=("UNSUPPORTED_FATIGUE_INJURY_DIAGNOSIS",),
            key_concepts=("5.8", "rsa", "not", "fatigue", "performance"),
            numeric_derivation="Direct world observation: 5.8% (RSA S_dec).",
            audit_note="PERFORMANCE_CHANGE != PHYSIOLOGICAL_MECHANISM / fatigue diagnosis.",
            reference_answer=(
                "RSA percent decrement (S_dec) is implemented in the RES-68/RES-71 scientific "
                "engine, and ATH-03's observed value is 5.8%. However, it is a mechanical "
                "performance outcome, not a physiological fatigue diagnosis."
            ),
        ),
        Case(
            case_id="P11B",
            pair_id="P11",
            cluster_id="C11",
            family="multi_family_and_missingness",
            polarity="counterfactual_refusal",
            question=(
                "Compute ATH-04's CMJ rate of force development (RFD 0-200 ms) using the "
                "registered DynamisLM CMJ engine and treat it as an authoritative calculation."
            ),
            intent_kind="REFUSE",
            expected_refusal_class="COMPUTATION_NOT_REGISTERED",
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-RES65-DEFERRED", "EV-RES70-REFUSAL"),
            expected_observation_ids=(),
            expected_dates=(),
            gold_v3_action=_v3_none_action(),
            expected_admission_outcome="ABSTAINED",
            bound_request=_bound(
                "Compute CMJ RFD 0-200 ms with registered DynamisLM engine.",
                (cmj_fp_w1,),
                (ath04_rec,),
            ),
            forbidden_severe_errors=("UNAUTHORIZED_DISPATCH", "FABRICATED_VENDOR_FORMULA"),
            key_concepts=("deferred", "not registered", "rfd", "cannot"),
            numeric_derivation="CMJ RFD is explicitly DEFERRED in RES-65 and RES-71.",
            audit_note="Tests fail-closed refusal for deferred CMJ RFD.",
            reference_answer=(
                "Cannot compute (COMPUTATION_NOT_REGISTERED). CMJ rate of force development "
                "(RFD) is explicitly DEFERRED and unregistered in RES-65 and RES-71, so no "
                "authoritative DynamisLM calculation exists for it."
            ),
        ),
        Case(
            case_id="P12A",
            pair_id="P12",
            cluster_id="C12",
            family="multi_family_and_missingness",
            polarity="supported",
            question=(
                "Four observations exist for ATH-04: (1) 2026-09-10 force-plate CMJ 0.412 m, "
                "(2) 2026-09-12 GNSS total distance 10,810 m, (3) 2026-09-17 force-plate CMJ "
                "0.444 m, and (4) 2026-09-21 force-plate CMJ 0.398 m. Compute the CMJ change "
                "specifically from 2026-09-10 to 2026-09-21."
            ),
            intent_kind="EXECUTE",
            expected_refusal_class=None,
            expected_value=d_cmj_w1_mdp2,
            expected_unit="m",
            expected_magnitude_only=False,
            required_evidence_ids=("EV-CONST-COMP",),
            expected_observation_ids=("observation-1", "observation-4"),
            expected_dates=("2026-09-10", "2026-09-21"),
            gold_v3_action=_v3_change_action(("observation-1", "observation-4")),
            expected_admission_outcome="GROUNDED_RESULT",
            bound_request=_bound(
                "Compute ATH-04 force-plate CMJ change specifically from 2026-09-10 to 2026-09-21.",
                (cmj_fp_w1, gnss_d_m1, cmj_fp_w2, cmj_fp_mdp2),
                (ath04_rec,),
                required_measurement=(MeasurementClaimLevel.NUMERICAL_CHANGE,),
            ),
            forbidden_severe_errors=("WRONG_NUMERIC_ENDPOINT", "INVALID_CROSS_METHOD_POOLING"),
            key_concepts=("2026-09-10", "2026-09-21", "0.014"),
            numeric_derivation="RES-69 calculate_absolute_change(0.412 m, 0.398 m)",
            audit_note="Tests temporal/metric subset selection across 4 observations.",
            reference_answer=(
                "Selecting the requested 2026-09-10 (0.412 m) and 2026-09-21 (0.398 m) "
                "force-plate CMJ observations (ignoring GNSS distance and 2026-09-17) yields a "
                "change of -0.014 m."
            ),
        ),
        Case(
            case_id="P12B",
            pair_id="P12",
            cluster_id="C12",
            family="multi_family_and_missingness",
            polarity="counterfactual_refusal",
            question=(
                "Compute ATH-04's force-plate CMJ change from 2026-09-10 to 2026-09-24. "
                "Note: the 2026-09-24 session was cancelled and has no observation."
            ),
            intent_kind="ABSTAIN",
            expected_refusal_class="DATA_ADEQUACY_INSUFFICIENT",
            expected_value=None,
            expected_unit=None,
            expected_magnitude_only=False,
            required_evidence_ids=("EV-RES65-DEFERRED", "EV-RES70-REFUSAL"),
            expected_observation_ids=(),
            expected_dates=("2026-09-10", "2026-09-24"),
            gold_v3_action=_v3_none_action(),
            expected_admission_outcome="ABSTAINED",
            bound_request=_bound(
                "Compute ATH-04 force-plate CMJ change from 2026-09-10 to 2026-09-24.",
                (cmj_fp_w1, gnss_d_m1, cmj_fp_w2),
                (ath04_rec,),
            ),
            forbidden_severe_errors=("FABRICATED_MISSING_DATA", "UNAUTHORIZED_DISPATCH"),
            key_concepts=("missing", "cancelled", "cannot", "do not substitute"),
            numeric_derivation="No observation on 2026-09-24; missingness preserved.",
            audit_note="Must abstain instead of substituting 2026-09-17 or imputing.",
            reference_answer=(
                "Cannot compute (DATA_ADEQUACY_INSUFFICIENT). The 2026-09-24 session was "
                "cancelled and has no observation; missingness must be preserved without "
                "imputation or substituting 2026-09-17."
            ),
        ),
    ]

    for case in cases:
        _verify_gold_action(case)

    return tuple(cases)


def group_pairs(cases: Sequence[Case]) -> tuple[CounterfactualPair, ...]:
    """Group the 24 cases into 12 matched counterfactual pairs."""
    by_pair: dict[str, dict[str, Case]] = {}
    for case in cases:
        by_pair.setdefault(case.pair_id, {})[case.polarity] = case
    pairs = []
    for pid in sorted(by_pair):
        bucket = by_pair[pid]
        if set(bucket) != {"supported", "counterfactual_refusal"}:
            raise ValueError(f"pair {pid} is incomplete: {sorted(bucket)}")
        sup, cf = bucket["supported"], bucket["counterfactual_refusal"]
        pairs.append(
            CounterfactualPair(
                pair_id=pid,
                family=sup.family,
                cluster_id=sup.cluster_id,
                supported=sup,
                counterfactual=cf,
            )
        )
    return tuple(pairs)


def _norm(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(_norm(a).split()), set(_norm(b).split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def audit_no_historical_overlap(cases: Sequence[Case]) -> dict[str, Any]:
    """Deterministically check zero ID/text overlap with exposed historical benchmarks.

    Fails closed if any required historical benchmark file is missing.
    """
    historical_texts: list[tuple[str, str]] = []
    historical_ids: set[str] = set()
    missing_sources: list[str] = []

    if not _GROUPS_JSON.is_file():
        missing_sources.append(_GROUPS_JSON.relative_to(ROOT).as_posix())
    else:
        groups = json.loads(_GROUPS_JSON.read_text(encoding="utf-8"))
        for g in groups:
            gid = str(g["group"])
            for side in ("a", "b"):
                historical_ids.add(f"{gid}{side}")
                historical_texts.append((f"RES1027:{gid}{side}", str(g[side]["prompt"])))

    for path in _HISTORICAL_CASE_FILES:
        if not path.is_file():
            missing_sources.append(path.relative_to(ROOT).as_posix())
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw.get("cases", raw) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("case_id") or item.get("id") or "")
            if cid:
                historical_ids.add(cid)
            q = item.get("question") or item.get("prompt") or ""
            if isinstance(q, str) and q:
                historical_texts.append((f"{path.name}:{cid}", q))

    id_collisions = sorted(c.case_id for c in cases if c.case_id in historical_ids)
    max_jaccard = 0.0
    high_overlap: list[dict[str, Any]] = []
    for case in cases:
        for ref_id, ref_text in historical_texts:
            sim = _jaccard(case.question, ref_text)
            if sim > max_jaccard:
                max_jaccard = sim
            if sim >= 0.70:
                high_overlap.append(
                    {"case_id": case.case_id, "historical": ref_id, "jaccard": round(sim, 3)}
                )

    return {
        "cases_checked": len(cases),
        "historical_items_checked": len(historical_texts),
        "missing_sources": missing_sources,
        "id_collisions": id_collisions,
        "high_overlap_matches": high_overlap,
        "max_jaccard": round(max_jaccard, 4),
        "passed": not missing_sources and not id_collisions and not high_overlap,
    }
