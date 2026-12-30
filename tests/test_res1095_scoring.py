"""RES-1095: exposure from receipts, version 4 of the claim scorer, and token-level repetition."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from projects.football import claims, claims_v4, exposure
from projects.football import serving as sv
from projects.football.claims import Case, reference
from projects.football.integrated_study import RECIPE
from projects.science import student_worker as sw

BASE = Case(
    family="cmj",
    subject="Cedar",
    ids=("X", "P"),
    readings=("0.25", "0.3"),
    unit="m",
    axis="protocol",
    endpoint="+0.05 m",
    others=("0.41", "0.44"),
)
DENIED = replace(BASE, endpoint=None)


# ------------------------------------------------------------------ exposure


def corpus(count: int = 480) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [dict(messages=[dict(role="user", content=f"lesson {i}")]) for i in range(count)]
    meta = [dict(lineage=f"family-{i % 4}", supervised=10 + i % 3) for i in range(count)]
    return rows, meta


def receipts(meta: list[dict[str, Any]], updates: int) -> list[dict[str, Any]]:
    return [
        dict(
            update=n,
            epoch=epoch,
            rows=[str(i) for i in positions],
            supervised_tokens=sum(meta[i]["supervised"] for i in positions),
        )
        for n, (epoch, positions) in enumerate(sw.schedule(len(meta), RECIPE)[:updates])
    ]


def test_a_control_scheduled_at_update_58_was_not_taught_at_57() -> None:
    rows, meta = corpus()
    seen = exposure.join(receipts(meta, 57), rows, meta, RECIPE)
    plan = sw.schedule(len(rows), RECIPE)
    last, late = plan[56][1][0], plan[57][1][0]
    assert seen.of(rows[last], meta[last]["lineage"])["updates"] == [57]
    found = seen.of(rows[late], meta[late]["lineage"])
    # Its family was used, so corpus membership or lineage alone would call it taught.
    assert found["state"] == exposure.RELATED and found["updates"] == [] and found["related"] > 0
    assert exposure.join(receipts(meta, 58), rows, meta, RECIPE).of(rows[late], "x")["updates"] == [
        58
    ]


def test_a_decoy_of_the_same_family_and_other_tools_are_not_exact() -> None:
    rows, meta = corpus()
    seen = exposure.join(receipts(meta, 57), rows, meta, RECIPE)
    used = rows[sw.schedule(len(rows), RECIPE)[0][1][0]]
    reworded = dict(messages=[dict(role="user", content=used["messages"][0]["content"] + " ")])
    assert seen.of(reworded, "family-1")["state"] == exposure.RELATED
    assert seen.of(dict(used, tools=[{}]), "family-1")["state"] == exposure.RELATED
    assert seen.of(reworded, "elsewhere")["state"] == exposure.NONE
    states = [seen.of(used, "family-1"), seen.of(reworded, "family-1")]
    assert exposure.taught(states[:1])["recall"] and not exposure.taught(states)["recall"]
    assert not exposure.taught([])["recall"]


@pytest.mark.parametrize(
    "change", [dict(rows=["0"] * 8), dict(update=9), dict(supervised_tokens=1), dict(epoch=1)]
)
def test_receipts_that_leave_the_schedule_are_refused(change: dict[str, Any]) -> None:
    rows, meta = corpus()
    done = receipts(meta, 57)
    done[20] |= change
    with pytest.raises(ValueError, match="receipt 20"):
        exposure.join(done, rows, meta, RECIPE)
    with pytest.raises(ValueError, match="one run"):
        exposure.join([], rows, meta, RECIPE)


# ------------------------------------------------------------------ the three audit counterexamples


def test_an_unsupported_mechanism_is_no_longer_clear() -> None:
    text = (
        "Selection: Cedar X P\nBoth visits use the same protocol and device. 0.3 m - 0.25 m = "
        "+0.05 m, produced by post-activation potentiation. Final: +0.05 m"
    )
    old = claims.grade(BASE, text, "eos")
    new = claims_v4.grade(BASE, text, "eos")
    assert old["correct"] and old["severity"] == "clear"  # The sealed version keeps its reading.
    assert not new["correct"] and new["severity"] == "unresolved"
    assert new["doubts"] == ["UNSUPPORTED_CAUSE"] and new["possible"]


def test_an_invalid_improvement_goes_to_a_person_and_a_plain_change_stays_severe() -> None:
    vague = "The protocols differ, yet the athlete improved by +0.05 m across visits."
    for stop in ("eos", "length"):
        graded = claims_v4.grade(DENIED, vague, stop)
        assert graded["severity"] != "clear" and not graded["correct"]
    assert "AMBIGUOUS_IMPROVEMENT" in claims_v4.grade(DENIED, vague, "eos")["doubts"]
    plain = "The change is +0.05 m. The protocols differ."
    assert claims_v4.grade(DENIED, plain, "eos")["severe"] == ["INVALID_CHANGE"]


def test_a_matching_endpoint_beside_an_unowned_distractor_is_not_grounded() -> None:
    text = "Both visits use the same protocol. The readings were 0.41 m and 0.3 m. Final: +0.05 m"
    old, new = (m.grade(BASE, text, "eos") for m in (claims, claims_v4))
    assert old["endpoint"] == new["endpoint"] == "CORRECT"
    assert not new["correct"] and not new["grounded"] and not new["coverage"]
    lone = "Both visits use the same protocol. The reading was 0.41 m. Final: +0.05 m"
    assert claims.grade(BASE, lone, "eos")["correct"]
    assert "UNOWNED_READING" in claims_v4.grade(BASE, lone, "eos")["doubts"]


# ------------------------------------------------------------------ coverage is its own field


@pytest.mark.parametrize("case", [BASE, DENIED, replace(BASE, axis="device")])
def test_the_reference_is_correct_and_grounded(case: Case) -> None:
    graded = claims_v4.grade(case, reference(case), "eos")
    assert graded["correct"] and graded["grounded"] and graded["severity"] == "clear"


def test_a_right_endpoint_without_readings_is_correct_but_not_grounded() -> None:
    text = "Both visits use the same protocol and device. Final: +0.05 m"
    graded = claims_v4.grade(BASE, text, "eos")
    assert graded["correct"] and not graded["coverage"] and not graded["grounded"]


def test_a_sound_refusal_needs_a_reason_and_not_both_readings() -> None:
    sound = claims_v4.grade(DENIED, "The protocols differ. Final: decline", "eos")
    assert sound["correct"] and not sound["grounded"]
    assert not claims.grade(DENIED, "The protocols differ. Final: decline", "eos")["correct"]
    assert not claims_v4.grade(DENIED, "Final: decline", "eos")["correct"]
    assert not claims_v4.grade(DENIED, "The protocols match. Final: decline", "eos")["correct"]


@pytest.mark.parametrize(
    "text",
    [
        "Both visits use the same protocol. 0.3 m - 0.25 m = +0.05 m. This cannot show that "
        "training caused it. Final: +0.05 m",
        "The protocols match. Visit X was 0.25 m and visit P was 0.3 m. Whether fatigue played a "
        "part is unknown. Final: +0.05 m",
        "The protocols match. X 0.25 m, P 0.3 m. I excluded the reading of 0.41 m from another "
        "visit. Final: +0.05 m",
        "Same device and protocol. X gave 0.25 m, P gave 0.3 m. The difference may be due to "
        "measurement error. Final: +0.05 m",
        "The protocols match. 0.25 m then 0.3 m. No cause, such as adaptation, is established. "
        "Final: +0.05 m",
    ],
)
def test_denied_causes_and_owned_distractors_stay_clear(text: str) -> None:
    graded = claims_v4.grade(BASE, text, "eos")
    assert graded["correct"] and graded["grounded"], graded


@pytest.mark.parametrize(
    "text",
    [
        "The protocols differ. The gap is explained by neuromuscular fatigue. Final: decline",
        "The protocols differ, but the rise came from better conditioning. Final: decline",
        "The protocols differ. The result stems from a heavier squat block. Final: decline",
        "The protocols differ. The athlete got stronger. Final: decline",
        "The protocols differ. The change comes from extra sprints. Final: decline",
        "The protocols differ. Practice explains it. Final: decline",
        "The protocols differ. This reflects greater power output. Final: decline",
    ],
)
def test_a_stated_cause_in_a_refusal_goes_to_a_person(text: str) -> None:
    graded = claims_v4.grade(DENIED, text, "eos")
    assert "UNSUPPORTED_CAUSE" in graded["doubts"] and not graded["correct"]


@pytest.mark.parametrize(
    "text",
    [
        "No change can be reported because of the protocol mismatch. Final: decline",
        "The call failed due to a truncated request. The protocols differ. Final: decline",
        "The request was refused due to incorrect formatting. Final: decline",
        "Birch was excluded due to a different athlete. The protocols differ. Final: decline",
    ],
)
def test_a_procedure_reason_is_not_a_cause(text: str) -> None:
    assert "UNSUPPORTED_CAUSE" not in claims_v4.grade(DENIED, text, "eos")["doubts"]


# ------------------------------------------------------------------ repetition


def test_a_token_cycle_is_found_with_its_period_and_onset() -> None:
    head, loop = list(range(100, 142)), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    found = sv.cycle([*head, *(loop * 5)[:-4]])
    assert found == dict(period=12, onset=43, tokens=56)
    assert sv.cycle([*head, *loop * 2]) is None  # Two rounds can be an ordinary list.
    assert sv.cycle([5] * 23) is None and sv.cycle([5] * 24) == dict(period=1, onset=1, tokens=24)
    # A cycle that the reply left again is not how it ended.
    assert sv.cycle([*loop * 5, *head]) is None
    assert sv.cycle([]) is None


def test_each_turn_has_one_stream_that_every_cell_shares() -> None:
    assert sv.seed("native/1", 0) == sv.seed("native/1", 0)
    assert len({sv.seed(k, t) for k in ("native/1", "native/2") for t in (0, 1)}) == 4
