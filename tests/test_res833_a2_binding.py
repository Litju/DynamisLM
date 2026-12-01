from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from scripts import a02_v3_contract as v3
from scripts import res833_a2_build as build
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
