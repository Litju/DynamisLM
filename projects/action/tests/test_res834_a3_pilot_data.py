from __future__ import annotations

from typing import Any

import pytest

from projects.action.contracts import a02_v3_contract as v3
from projects.action.operations import res834_a3_pilot_data as pilot


def test_cohort_keeps_whole_clusters_and_physical_row_order() -> None:
    rows: list[dict[str, Any]] = [
        {"split": "DEV", "scenario_id": "b", "example_id": "b0"},
        {"split": "DEV", "scenario_id": "a", "example_id": "a0"},
        {"split": "DEV", "scenario_id": "b", "example_id": "b1"},
        {"split": "DEV", "scenario_id": "c", "example_id": "c0"},
    ]
    indices = pilot._cohort(rows, 2, "RES834:M2-FEASIBILITY:DEV:834:")
    chosen = [rows[i] for i in indices]
    chosen_ids = {row["example_id"] for row in chosen}
    assert chosen_ids in ({"a0", "b0", "b1"}, {"b0", "b1", "c0"})
    assert indices == sorted(indices)


def test_report_refuses_incomplete_paired_arm_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pilot, "validate_packet", lambda _: ([], [{"example_id": "d1"}]))
    packet = {"dev": [{"example_id": "d1"}]}
    outputs = {arm: {"d1": {"raw": "", "completion": "INCOMPLETE"}} for arm in pilot.ARMS[:-1]}
    try:
        pilot.score_outputs(packet, outputs)
    except ValueError as exc:
        assert "every DEV case exactly once" in str(exc)
    else:
        raise AssertionError("incomplete arm coverage was accepted")


def test_report_uses_positive_paired_gain_and_counts_incomplete_false_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request: dict[str, Any] = {"observations": [{}, {}]}
    abstention = {
        "analysis_class": v3.NONE,
        "operation": v3.NONE,
        "observation_ids": [],
        "target_claims": {"measurement": [], "relationship": []},
    }
    actionable = {
        "analysis_class": "SCALAR_ABSOLUTE_CHANGE",
        "operation": v3.operation_for("SCALAR_ABSOLUTE_CHANGE", 2),
        "observation_ids": ["observation-1", "observation-2"],
        "target_claims": {"measurement": [], "relationship": []},
    }
    rows = [
        {
            "example_id": f"d{i}",
            "scenario_id": f"c{i}",
            "request": request,
            "gold_action": abstention,
        }
        for i in range(2)
    ]
    monkeypatch.setattr(pilot, "validate_packet", lambda _: ([], rows))
    packet = {
        "packet_sha256": "packet",
        "dev": [
            {
                "example_id": row["example_id"],
                "request": request,
                "retrieval_full": abstention,
                "retrieval_matched": abstention,
            }
            for row in rows
        ],
    }
    m2 = v3.format_action({key: value for key, value in abstention.items() if key != "operation"})
    m0_wrong = v3.format_action(
        {key: value for key, value in actionable.items() if key != "operation"}
    )
    outputs: dict[str, dict[str, dict[str, str]]] = {arm: {} for arm in pilot.MODEL_ARMS}
    for row in rows:
        key: str = str(row["example_id"])
        outputs["m2"][key] = {"raw": m2, "completion": "MODEL_EOS"}
        outputs["m0-zero"][key] = {
            "raw": m2 if key == "d0" else m0_wrong,
            "completion": "MODEL_EOS" if key == "d0" else "INCOMPLETE",
        }
        outputs["m0-three-shot"][key] = {"raw": "", "completion": "INCOMPLETE"}

    report = pilot.score_outputs(packet, outputs)
    assert report["paired_m2_minus"]["m0-zero"]["pp"] == 50.0
    assert report["paired_m2_minus"]["m0-zero"]["lower95_pp"] >= 0
    assert report["arms"]["m0-zero"]["false_action_abstentions"] == 1
    assert report["arms"]["m2"]["false_action_abstentions"] == 0
