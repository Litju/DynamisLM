from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from scripts import a02_v3_contract as v3
from scripts import res833_a2_build as build
from scripts import res833_a2_curate as curate
from scripts import res833_a2_dataset as dataset
from scripts import res833_a2_overlap as overlap
from scripts.res833_a2_scenarios import Reading, build_scenario
from scripts.research_ask import prepare_request


def test_temporal_aliases_preserve_identity_with_foreign_distractor() -> None:
    rows = (
        Reading(0, "body-mass", 76.1),
        Reading(4, "ankle-angle", 38.2, protocol_unreported=True),
        Reading(8, "body-mass", 75.4),
    )
    bound = prepare_request(build_scenario("res833-binding-test", rows), "Compare body mass.")
    request = bound.model_request()
    assert [row["measurement"].split(":")[2] for row in request["observations"]] == [
        "body-mass@4",
        "ankle-angle@4",
        "body-mass@4",
    ]
    assert request["requested_claims"] == {"measurement": [], "relationship": []}
    assert request["observations"][1]["protocol"] is None
    hist = v3.build_action_messages(request)
    minimal = build.minimal_messages(hist)
    assert hist[1] == minimal[1]
    assert "operation:" in hist[0]["content"] and "operation:" not in minimal[0]["content"]
    assert "operation" not in build.minimal_tool()["parameters"]["properties"]
    assert "operation" in v3.tool_schema()["parameters"]["properties"]


def test_overlap_receipt_retains_only_public_a2_ids() -> None:
    old: dict[str, Any] = {
        "question": "Compare ankle angles at the first and last test dates.",
        "observations": [{"value": 38.3}],
    }
    row: dict[str, Any] = {
        "example_id": "res833-test",
        "request": {
            "question": "Compare ankle angles at the first and last test dates!",
            "observations": [{"value": 38.3}],
        },
    }
    report = overlap.compare([row], {"Prior": [old]})
    assert report["cohorts"]["Prior"]["matches"] == [
        {
            "example_id": "res833-test",
            "exact_text": True,
            "exact_ordered_values": True,
            "near_text_sha256": [],
        }
    ]
    assert old["question"] not in v3.canonical(report)


def test_full_build_requires_a_passing_pilot_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build, "QUALIFICATION", tmp_path / "missing-qualification.json")
    with pytest.raises(ValueError, match="passing pilot receipt"):
        build.build(tmp_path / "full-corpus", build.FULL_COUNTS, "full")
    assert not (tmp_path / "full-corpus").exists()


def test_train_contrast_plan_reserves_independent_scenario_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def describe_row(split: str, seed: int, index: int, **kwargs: Any) -> dict[str, int]:
        return {"scenario_id": index}

    monkeypatch.setattr(dataset, "make_row", describe_row)
    train = build.FULL_COUNTS["TRAIN"]
    pair_count = train // 8
    standards = set(range(train, 2 * train - 2 * pair_count))
    pairs = dataset.contrast_pairs("TRAIN", build.FULL_SEED, pair_count, reserved=standards)
    assert len(pairs) == len({pair["pair_id"] for pair in pairs}) == pair_count
    clusters: dict[int, set[str]] = {}
    for pair in pairs:
        keys = {row["scenario_id"] for row in pair["rows"]}
        assert len(keys) == 1
        key = keys.pop()
        assert key not in standards
        strata = clusters.setdefault(key, set())
        assert pair["stratum"] not in strata
        strata.add(pair["stratum"])
        if len(strata) > 1:
            assert strata == {
                "fixed_question_unit_compatibility",
                "fixed_question_protocol_compatibility",
            }


def test_curation_flags_unclear_percent_convention_and_missing_protocol() -> None:
    def row(ident: str, analysis: str, question: str, conditional: bool) -> dict[str, Any]:
        return {
            "example_id": ident,
            "scenario_id": "paired-scenario",
            "intervention": {"kind": "evidence"} if conditional else None,
            "request": {"question": question},
            "visible_request": {"observations": [{"id": "observation-1", "protocol": None}]},
            "gold_action": {"analysis_class": analysis, "observation_ids": ["observation-1"]},
        }

    ambiguous = row("a", "SCALAR_RELATIVE_CHANGE", "Report the percent difference.", False)
    conditional = row("b", "SCALAR_ABSOLUTE_CHANGE", "Compare only if appropriate.", True)
    ordinary = row("c", "SCALAR_ABSOLUTE_CHANGE", "Compute the signed difference.", False)
    assert curate.exclusions([ordinary]) == {}
    assert curate.exclusions([ambiguous, conditional, ordinary]) == {
        "paired-scenario": [
            {"example_id": "a", "reason": "AMBIGUOUS_PERCENT_DIFFERENCE"},
            {"example_id": "b", "reason": "UNESTABLISHED_CONDITIONAL_COMPARABILITY"},
        ]
    }
