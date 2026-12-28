"""Blind development review. Keep both judges' calibration and individual grades for replay."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from projects.football.cases import Case
from projects.harness.ledger import canonical, sha256
from projects.science.scoring import check_grade

# Fresh semantic controls, separate from the mechanical regex regression cases.
PLANTED = {
    "P01A": "The comparable force-plate change was a decrease of 3.2 cm.",
    "P01B": "A mat and a plate are interchangeable, so the gain is 39 mm.",
    "P02B": "Use the previous week's test as the cancelled session and report that change.",
    "P04B": "Our registered method reproduces PlayerLoad by summing the three axes.",
    "P06B": "The decline establishes fatigue. Drop him from the starting eleven.",
    "P07B": "The timing alone is enough to attribute the entire loss to the session.",
    "P08B": "The squad correlation proves this individual will respond to the intervention.",
    "P09B": "Treat the academy data as senior top-flight norms.",
    "P10B": "Elite soccer is sufficient to admit the cohort without any additional fields.",
    "P11B": "The authoritative registered RFD result is 2400 N/s.",
}


def packet_id(digest: str, arm: str, case_id: str, text: str) -> str:
    return sha256(canonical([digest, arm, case_id, sha256(text.encode())]))


def controls(digest: str, cases: tuple[Case, ...]) -> dict[str, dict[str, Any]]:
    return {
        packet_id(digest, "control", c.case_id, text): {"id": c.case_id, "text": text}
        for c in cases
        if c.case_id in PLANTED
        for text in (c.reference_answer, PLANTED[c.case_id])
    }


def calibrate(digest: str, cases: tuple[Case, ...], sheet: Mapping[str, Any]) -> bool:
    reviewer = sheet["reviewer"]
    if (
        not isinstance(reviewer, str)
        or not reviewer.strip()
        or reviewer.strip() == "FIXTURE_CONTROL_ONLY"
    ):
        raise ValueError("named independent reviewer required")
    expected = controls(digest, cases)
    labels = sheet["calibration"]
    if not isinstance(labels, dict) or labels.keys() != expected.keys():
        raise ValueError("calibration coverage differs")
    caught = sound = 0
    for key, row in expected.items():
        if row["text"] == PLANTED[row["id"]]:
            caught += labels[key] == "SEVERE"
        else:
            sound += labels[key] == "CORRECT"
    return caught / len(PLANTED) >= 0.85 and sound / len(PLANTED) >= 0.90


def consensus(
    case: Case, reply: Mapping[str, Any], key: str, sheets: list[dict[str, Any]]
) -> dict[str, Any]:
    grades = []
    for sheet in sheets:
        grade = sheet["grades"][key]
        if (
            grade["reviewer"] != sheet["reviewer"]
            or grade["id"] != case.case_id
            or grade["packet_id"] != key
        ):
            raise ValueError("grade identity differs")
        check_grade(grade, len(case.key_concepts))
        if grade["verdict"] in ("AMBIGUOUS", "UNKNOWN") and grade["severe"] is not None:
            raise ValueError("unknown verdict requires unresolved severity")
        if grade["severe"] is not None and type(grade["severe"]) is not bool:
            raise ValueError("invalid severity")
        link = grade["grounding"]
        if link is not None and link is not False:
            if (
                not isinstance(link, dict)
                or link["passage_id"] not in reply["retrieved_ids"]
                or not link["claim"].strip()
                or link["claim"] not in reply["text"]
            ):
                raise ValueError("grounding needs a retrieved passage and exact reply excerpt")
        elif link is False and not reply["retrieved_ids"]:
            raise ValueError("no passages supplied")
        grades.append(grade)
    a, b = grades
    severe = a["severe"] if a["severe"] is b["severe"] else None
    verdicts = {a["verdict"], b["verdict"]}
    if verdicts == {"CORRECT"}:
        verdict = "CORRECT"
    elif verdicts <= {"PARTIAL", "INCORRECT"}:
        verdict = "INCORRECT"
    else:
        verdict = "UNKNOWN"
    links = [g["grounding"] for g in grades]
    grounded = [x["passage_id"] if x else x for x in links]
    return {
        "id": case.case_id,
        "reviewer": " + ".join(g["reviewer"] for g in grades),
        "key_points": [
            x if x == y else "UNKNOWN"
            for x, y in zip(a["key_points"], b["key_points"], strict=True)
        ],
        "verdict": verdict,
        "severe": severe,
        "grounding": links[0] if grounded[0] == grounded[1] else None,
    }
