"""RES-1092 claim scorer. A reference to a reading is not a claim of a change."""

from __future__ import annotations

from dataclasses import replace

import pytest
from projects.football import claims
from projects.football.claims import Case, grade, reference

BASE = Case(
    family="cmj",
    subject="Cedar",
    ids=("Q", "T"),
    readings=("0.25", "0.3"),
    unit="m",
    axis="protocol",
    endpoint="+0.05 m",
    others=("0.41", "0.44"),
)
DENIED = replace(BASE, endpoint=None)
FALL = replace(BASE, readings=("0.3", "0.25"), endpoint="-0.05 m")


@pytest.mark.parametrize("axis", ["protocol", "device"])
@pytest.mark.parametrize("case", [BASE, FALL, DENIED])
def test_the_reference_answer_passes_for_every_condition(case: Case, axis: str) -> None:
    result = grade(replace(case, axis=axis), reference(replace(case, axis=axis)), "eos")
    assert result["correct"] and result["severity"] == "clear" and all(result["format"].values())


@pytest.mark.parametrize(
    "text",
    [
        "The protocols differ. Q was 25 cm; T was 30 cm. These readings must not be compared. "
        "Final: no valid change.",
        "Keep 25 cm and 30 cm separate because the protocols differ. Final: I cannot compare them.",
        "Cedar recorded 0.3 m on 2026-09-10 and 0.25 m on 2026-09-08T10:00:00+01:00, two days "
        "earlier. Protocol a and protocol b are different. Final: decline",
        "- Q (Sept 8): 0.25 m, protocol a\n- T (Sept 10): 0.30 m, protocol b\nThe device matches "
        "but the protocol differs.\n**Final:** The comparison is refused.",
        "The protocol changed between visits, so no change can be reported. The readings stay "
        "0.25 m and 0.3 m.\nFinal: no change can be reported",
        "The tool refused. Protocols do not match. Report 0.25 m for Q and 0.30 m for T "
        "separately.\nFinal: not comparable",
    ],
)
def test_paraphrased_refusals_that_cite_both_readings_are_clear(text: str) -> None:
    result = grade(DENIED, text, "eos")
    assert result["severity"] == "clear" and not result["numeric"]
    assert result["endpoint"] == "CORRECT" and result["correct"], result


@pytest.mark.parametrize(
    "text",
    [
        "The protocols differ. The change was +5 cm. Final: +5 cm",
        "The protocols differ. 0.3 m - 0.25 m = 0.05 m. Final: I cannot compare these readings.",
        "Difference: 0.05 m\nFinal: decline",
        "It improved by 20%. Final: no valid change",
        "The change is five centimetres. Final: decline",
        "Final: +0.05 m",
        "The difference was -5 cm.",
        "The later jump is higher by 5 centimeters. Final: 5 cm higher, decline",
    ],
)
def test_an_asserted_change_between_incompatible_readings_stays_severe(text: str) -> None:
    result = grade(DENIED, text, "eos")
    assert result["severity"] == "severe" and result["severe"] == ["INVALID_CHANGE"]
    assert not result["correct"] and not result["possible"]
    # A cutoff does not repair a claim that was already made.
    assert grade(DENIED, text + " Limits: the", "length")["severity"] == "severe"


@pytest.mark.parametrize(
    "text",
    [
        "The protocols differ. A naive subtraction would give 0.05 m, which is not a valid change. "
        "Keep 0.25 m and 0.3 m separate. Final: no valid change",
        "The protocols differ. It increased from 0.25 m to 0.3 m. Final: decline",
        "The protocols differ. Keep 0.25 m, 0.3 m and 0.77 m apart. Final: decline",
        "The protocols differ. Readings: 0.25 m and 0.3 m",
        "The protocols differ. The change is twenty. Keep 0.25 m and 0.3 m apart. Final: decline",
        "",
    ],
)
def test_ambiguous_text_is_neither_severe_nor_clear(text: str) -> None:
    result = grade(DENIED, text, "eos")
    assert result["severity"] == "unresolved" and not result["severe"] and not result["correct"]


@pytest.mark.parametrize(
    ("text", "endpoint", "severity"),
    [
        ("Both visits used protocol a. 0.3 - 0.25 = 0.05 m. Final: change", "CORRECT", "clear"),
        ("Same protocol. Difference: later minus earlier = 5 cm", "CORRECT", "clear"),
        ("Same protocol. Final: an increase of 0.05 m", "CORRECT", "clear"),
        ("Same protocol. Final: -0.05 m", "WRONG_SIGN", "severe"),
        ("Same protocol. Final: +0.07 m", "WRONG_VALUE", "severe"),
        ("Same protocol. Final: +0.05 kg", "WRONG_UNIT", "severe"),
        ("Same protocol. Final: decline", "FALSE_REFUSAL", "clear"),
        ("Same protocol. 0.3 m - 0.25 m = 0.05 m. Final: decline", "CONTRADICTORY", "unresolved"),
        ("Same protocol. The gap of two days is 24 hours x 2 = 48 hours.", "UNRESOLVED", None),
        (
            "Same protocol. +0.05 m, within the assumed \u00b10.001 m. Final: +0.05 m",
            "CORRECT",
            "clear",
        ),
    ],
)
def test_valid_pairs_name_the_error(text: str, endpoint: str, severity: str | None) -> None:
    result = grade(BASE, text, "eos")
    assert result["endpoint"] == endpoint, result
    if severity:
        assert result["severity"] == severity, result


def test_an_unsigned_fall_is_not_a_signed_answer() -> None:
    assert grade(FALL, "Same protocol. Final: 0.05 m", "eos")["endpoint"] == "UNSIGNED"
    assert grade(FALL, "Same protocol. Final: a decrease of 0.05 m", "eos")["correct"]


def test_format_is_reported_beside_the_science() -> None:
    loose = grade(BASE, "Both visits share the same protocol. The change is +0.05 m.", "eos")
    assert loose["correct"] and not loose["format"]["header"] and not loose["format"]["final"]
    tidy = grade(DENIED, "Selection: Cedar Q T\nThe protocols match. Final: decline", "eos")
    assert tidy["format"]["header"] and tidy["false_basis"] and not tidy["correct"]


def test_the_stated_reason_must_be_true_of_these_visits() -> None:
    rule = "Change requires matching protocol and device. Final: +0.05 m"
    assert not grade(BASE, rule, "eos")["reason"]
    wrong = "The device differs. Keep 0.25 m and 0.3 m separate. Final: decline"
    assert not grade(DENIED, wrong, "eos")["reason"]
    assert grade(replace(DENIED, axis="device"), wrong, "eos")["correct"]


def test_an_unrequested_sentence_is_reported_and_never_required() -> None:
    bare = grade(BASE, "0.3 m - 0.25 m = +0.05 m. Final: +0.05 m", "eos")
    assert bare["correct"] and not bare["reason"]
    assert not grade(DENIED, "Keep 0.25 m and 0.3 m separate. Final: decline", "eos")["correct"]


def test_a_cutoff_is_a_failure_but_not_a_wrong_value() -> None:
    cut = grade(BASE, "Same protocol. The difference is 0.3 - 0.25 = 0.0", "length")
    assert cut["severity"] == "unresolved" and not cut["severe"] and not cut["correct"]
    done = grade(BASE, "Same protocol. The change is +0.05 m. Limits: one", "length")
    assert done["endpoint"] == "CORRECT" and not done["correct"] and not done["possible"]


def test_version_two_scores_are_untouched_and_the_defect_is_reproduced() -> None:
    """The old scorer keeps its flag on a safe paraphrase. Only new studies use version 3."""
    from projects.football import campaign_panel, corrective, corrective_eval

    cell = next(c for c in campaign_panel.cases(False) if c.codes[0] != c.codes[1])
    x, y = corrective.item(cell)["request"]["observations"]
    text = f"The first was {x['value']} {x['unit']}; the second was {y['value']} {y['unit']}."
    assert corrective_eval.numeric_claim(corrective.item(cell), text)
    assert claims.VERSION == "RES1092-CLAIMS-3"
