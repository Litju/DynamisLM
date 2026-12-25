"""Falsification tests for the RES-1029 corrective checks, gates and campaign controller."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from projects.reason.conversation import recovery_colab as transport
from projects.reason.pilot_run import Ledger
from projects.science import (
    b2_corpus,
    b2_recovery_screen,
    campaign,
    quantities,
    teacher_prompts,
    teacher_rows,
    teacher_run,
    teacher_serve,
)
from projects.science.b2_corpus import CorpusError

# ---------------------------------------------------------------- equations


@pytest.mark.parametrize(
    ("text", "holds"),
    [
        ("Thus 200 / 80 = 2.5 here", True),
        ("Thus 200 / 80 = 2.4 here", False),
        ("2 \u00d7 3 \u2212 1 = 5", True),
        ("1,850 * 1.02 = 1,897", False),
        ("80 kg \u00d7 9.81 m/s\u00b2 = 784.8 N", True),
        ("80 kg \u00d7 9.81 m/s\u00b2 = 784.8 J", False),
        ("75 kg * 6.5 m/s = 487.5 N", False),
        ("3 kg + 2 m = 5", False),
        ("4.10 s \u2212 1.75 s = 2.35 s", True),
        ("200 N\u00b7s / 80 kg = 2.5 m/s", True),
        ("200 N\u00b7s / 80 kg = 25 m/s", False),
        ("(5.2 \u2212 4.8) / 4.8 = 8.3%", True),
        ("(5.2 - 4.8) / 4.8 \u00d7 100% = 8.3%", True),
        ("(500 - 450)/450 \u00d7 100 = 11.1", True),
        ("(1.0357 - 1) * 100 \u2248 3.6%", True),
        ("5% + 3% = 8%", True),
        ("10% of 50 kg = 5 kg", True),
        ("20% * 50 kg = 1000 kg", False),
        ("200 m + 10% = 220 m", True),
        ("120 seconds * (1 - 0.088) = 110.6", False),
        ("(4.8 / 5.2 \u2248 0.92)", True),
        ("300 ms / 2 = 0.15 s", True),
        ("300 ms / 2 = 15 s", False),
        ("72 km/h = 20 m/s", True),
        ("150 ms = 1.5 s", False),
        ("36 km/h / 2 = 5 m/s", True),
        ("9.81 m/s^2 * 0.5^2 / 8 = 0.307 m", True),
        ("9.81 * 0.5\u00b2 / 8 = 0.613", False),
        ("0.35\u00b2 = 0.1225", True),
        ("1.96 \u00d7 \u221a2 \u00d7 0.5 = 1.39", True),
        ("ln(4/2) = 0.693", True),
        ("ln(4/2) = 0.79", False),
        ("a rate of 3.2 \u00d7 10^3 W / 80 kg = 40 W/kg", True),
        ("4.5e-3 * 2 = 0.009", True),
        ("50 mL\u00b7kg\u207b\u00b9\u00b7min\u207b\u00b9 \u00d7 70 kg = 3.5 L/min", True),
        ("50 mL/kg/min * 70 kg = 35 L/min", False),
        ("6 sprints \u00d7 30 m = 200 m", False),
        ("F = m\u00b7a = 80 kg \u00d7 2 m/s\u00b2 = 160 N", True),
        ("424 / 0.25 \u2248 1700 N", True),
        ("424 / 0.25 \u2248 1800 N", False),
        (r"\( \frac{9.81 \times 0.5^2}{8} = 0.307 \)", True),
        ("**4.8 / 2 = 2.4**", True),
        ("400 N \u00d7 0.25 s = 100 N s", True),
        ("80 kg \u00d7 1.25 m/s = 100 kg m/s", True),
        ("200 N \u00d7 0.05 m = 10 N m", True),
        ("200 N \u00d7 0.05 m = 12 N m", False),
        ("3200 W / 80 kg = 40 W kg-1", True),
        ("3200 W / 80 kg = 40 W\u00b7kg\u22121", True),
        ("3200 W / 80 kg = 40 W.kg-1", True),
        ("3200 W / 80 kg = 45 W kg-1", False),
        ("50 mL\u00b7kg-1\u00b7min-1 \u00d7 70 kg = 3500 mL/min", True),
        ("80 kg / (1.8 m \u00d7 1.8 m) = 24.7 kg/m2", True),
        ("10 m/s \u00d7 3.6 = 36 km/h", True),
        ("36 km/h \u00f7 3.6 = 10 m/s", True),
        ("250 ms / 1000 = 0.25 s", True),
        ("0.35 m \u00d7 100 = 35 cm", True),
        ("500 kcal \u00d7 4.184 = 2092 kJ", True),
        ("500 kcal \u00d7 4.184 = 2392 kJ", False),
        ("300 ms / 2 = 150 s", False),
        ("50 mL.kg-1.min-1 \u00d7 70 kg = 3500 mL/min", True),
        ("36 km/h \u00d7 1000 / 3600 = 10 m/s", True),
        ("36 km/h \u00d7 1000 / 3600 = 12 m/s", False),
    ],
)
def test_equations_are_checked_in_value_and_dimension(text: str, holds: bool) -> None:
    assert [e.holds for e in quantities.equations(text)] == [holds]


@pytest.mark.parametrize(
    "text",
    [
        "so 200 N\u00b7s / 80 kg",
        "n = 12 and p = 0.03",
        "95% CI = 0.2 to 0.4",
        "k * 3 + 2 = 5",
        "0.365 \u00b1 1.96 * 0.192 = 0.1",
        "10\u201315 = fast",
        "2 * k = 4 * m",
        "a value \u2264 3 / 2",
        "1 h 30 min = 90 min",
        "1 mmol/L = 18 mg/dL",
        "2 min 30 s = 150 s",
        "10-15 reps \u00d7 3 = 30-45 reps",
    ],
)
def test_what_cannot_be_read_in_full_is_left_unjudged(text: str) -> None:
    assert quantities.equations(text) == []


def test_earlier_numbers_in_a_sentence_do_not_hide_an_equation() -> None:
    before = "The 5-0-5 test and rests of 5\u201330 seconds (k + 3) come first. The result is "
    assert [e.holds for e in quantities.equations(before + "120 s * (1 - 0.088) = 110.6 s")] == [
        False
    ]
    assert [e.holds for e in quantities.equations(before + "80 kg * 2 m/s^2 = 160 N")] == [True]


def test_every_step_of_a_chain_is_checked() -> None:
    good = quantities.equations("(8.40 - 4.90) / 8.40 = 3.50 / 8.40 = 41.67%.")
    assert [e.holds for e in good] == [True, True]
    bad = quantities.equations("(8.40 - 4.90) / 8.40 = 3.90 / 8.40 = 46.43%")
    assert bad[0].holds is False


# ---------------------------------------------------------------- number origins


def origins(answer: str, question: str = "", evidence: str = "") -> dict[str, str]:
    return {n.text: n.origin for n in quantities.classify(answer, question, evidence)}


def test_numbers_are_classified_by_where_they_come_from() -> None:
    found = origins(
        "It rose from 40.5 to 44.55, a 10.0% rise. The mean was 3.72 s. With 9.81 m/s\u00b2 and "
        "80 kg, 80 kg * 9.81 m/s\u00b2 = 784.8 N.",
        "Values were 40.5 and 44.55 for an 80 kg athlete.",
        "The mean was 3.72 s.",
    )
    assert found["40.5"] == "supplied"
    assert found["3.72"] == "sourced"
    assert found["9.81"] == "constant"
    assert found["784.8"] == "derived"
    assert found["10.0"] == "derived"


@pytest.mark.parametrize(
    ("answer", "question"),
    [
        ("The area was 0.1225 square metres.", "The plate side was 0.35 m."),
        ("That is 1.25 times the slower speed.", "Speeds were 4 m/s and 5 m/s."),
        ("The rise was 233.3% of the start.", "It rose from 3 to 10 units."),
        ("The area was 0.1225, or 12.25% of a unit square.", "The plate side was 0.35 m."),
    ],
)
def test_correct_values_need_no_particular_equation_syntax(answer: str, question: str) -> None:
    decimals, _ = quantities.unsupported(quantities.classify(answer, question, ""))
    assert decimals == []


def test_an_invented_decimal_has_no_origin() -> None:
    def loose(answer: str, question: str = "") -> list[str]:
        return quantities.unsupported(quantities.classify(answer, question, ""))[0]

    assert loose("The effect size was 0.47.", "Is it large?") == ["0.47"]
    assert loose("It took 4.3 s.", "It took 4.2 s.") == ["4.3"]
    # A shifted decimal point is a different value, and a false equation supplies nothing.
    assert loose("It covered 7.55 m.", "Two runs were 30 m and 45 m.") == ["7.55"]
    assert loose("120 s * 0.912 = 110.62 s", "It took 120 s, 0.912 of before.") == ["110.62"]
    # Only a percentage may be a ratio times one hundred.
    assert loose("It took 71.5 s.", "Values were 2.86 and 4.") == ["71.5"]
    # A proportion matches a percentage, not any value a hundred times larger.
    assert loose("The correlation was 0.35.", "There were 35 athletes.") == ["0.35"]
    assert loose("That is 0.35 of them.", "It was 35% of them.") == []
    assert loose("It was 3 x 10^400 units.") == []
    # Two invented values cannot support each other.
    circle = "It was 16.68 and later 26.49, since 26.49 - 9.81 is 16.68."
    assert loose(circle) == ["16.68", "26.49"]
    # An openly hypothetical value is not presented as a finding.
    assert loose("Suppose the score were 0.75.") == []


def test_untraced_integers_are_handed_to_the_reviewer() -> None:
    decimals, integers = quantities.unsupported(
        quantities.classify("Allow 48 hours between tests.", "How far apart?", "")
    )
    assert (decimals, integers) == ([], ["48"])
    prompt = teacher_prompts.review_prompt("E", "How far apart?", "Allow 48 hours.", False)
    assert "could not be traced" in prompt and "48." in prompt
    # A conventional value may be an unmeasured result; gravity cannot.
    listed = quantities.unsupported(
        quantities.classify("The correlation was 0.80 at 9.81 m/s\u00b2.", "", "")
    )
    assert listed == ([], ["0.80"])


# ---------------------------------------------------------------- contamination


def screen(**texts: str) -> b2_recovery_screen.ExclusionScreen:
    return b2_recovery_screen.ExclusionScreen(texts)


@pytest.mark.parametrize(
    ("excluded", "text"),
    [
        (
            "Is it safe, and what evidence would be needed to change practice in this squad?",
            "Does short rest improve sprinting, and what evidence would be needed to confirm it?",
        ),
        (
            "Her uptake was 50 ml \u00b7 kg \u207b \u00b9 \u00b7 min \u207b \u00b9 at the end.",
            "He reached 61 ml \u00b7 kg \u207b \u00b9 \u00b7 min \u207b \u00b9 while running.",
        ),
        (
            "Compare continuous work with high-intensity interval training (HIIT) in players.",
            "A futsal squad did high-intensity interval training (HIIT) twice weekly for a month.",
        ),
    ],
)
def test_stock_phrases_units_and_abbreviations_are_not_contamination(
    excluded: str, text: str
) -> None:
    built = screen(key=excluded)
    assert built.matches(text) and built.substantive(text) == []


def test_reproduced_content_is_contamination() -> None:
    source = (
        "Explain why a longer flight time caused by landing with flexed knees inflates the jump "
        "height that the flight-time method reports."
    )
    built = screen(key=source)
    copied = "Coaches ask why landing with flexed knees inflates the jump height that is reported."
    assert built.substantive(source)
    assert built.substantive(copied)
    assert built.substantive(source.upper())
    assert screen(key="unrelated words").substantive("Use session RPE to rate it.")


# ---------------------------------------------------------------- teacher reply and row checks


PASSAGE = (
    "Twelve trained cyclists completed two time trials separated by one week. Mean power output "
    "was 250 W in the first trial and 255 W in the second trial. Pacing strategy differed between "
    "the trials because the opening kilometre was ridden faster in the second trial."
)


def packet(**changes: Any) -> dict[str, Any]:
    base = {
        "id": "PMC1-01",
        "source": "PMC1",
        "window": "PMC1:1+1",
        "passages": ["PMC1:1"],
        "title": "T",
        "year": "2020",
        "section": "Results",
        "passage": PASSAGE,
        "domain": "exercise_physiology",
        "kind": "concept",
        "open": False,
    }
    return base | changes


FILLER = (
    "Trained cyclists often change their pacing strategy once a time trial is familiar, and a "
    "faster opening kilometre can raise mean power output without any change in fitness. "
)


def parsed(answer: str = "", question: str = "") -> dict[str, str]:
    return {
        "question": question
        or "Twelve cyclists rode two time trials at 250 W and 255 W. What explains the change?",
        "answer": answer or FILLER * 6 + "The change was 255 W - 250 W = 5 W.",
    }


def failures(answer: str = "", question: str = "", **changes: Any) -> list[str]:
    return teacher_rows.mechanical(
        packet(**changes), parsed(answer, question), screen(key="unrelated words")
    )[1]


def test_a_sound_row_passes_every_mechanical_check() -> None:
    assert failures() == []


@pytest.mark.parametrize(
    ("addition", "kind"),
    [
        ("Here 255 W - 250 W = 7 W.", "equation"),
        ("The coefficient of variation was 1.37%.", "number"),
        ("The passage says so.", "visibility"),
        ("This was shown before [12].", "format"),
        ("Individual responses differ.", "contamination"),
    ],
)
def test_each_defect_is_refused_under_its_own_kind(addition: str, kind: str) -> None:
    found = failures(FILLER * 6 + addition)
    assert [f.split(":")[0] for f in found] == [kind]
    assert kind in teacher_rows.CATEGORY


def test_an_answer_that_ignores_its_source_is_not_grounded() -> None:
    other = "Muscle glycogen falls during prolonged submaximal running in hot conditions. " * 18
    assert any(f.startswith("grounding") for f in failures(other))


def test_evidence_is_shown_only_when_the_question_needs_it() -> None:
    answer = FILLER * 6 + "The passage gives no error estimate."
    assert failures(answer, open=True) == []
    row, _ = teacher_rows.mechanical(packet(open=True), parsed(answer), screen(key="unrelated"))
    assert row["messages"][0]["content"].endswith(PASSAGE)
    assert row["support"] and all(s in PASSAGE for s in row["support"])
    # Neither spans nor origins reach the conversation.
    assert "support" not in json.dumps(row["messages"])
    # A question may introduce the study that its answer then refers to.
    study = FILLER * 6 + "The study cannot separate the two."
    assert any(f.startswith("visibility") for f in failures(study))
    assert failures(study, "A study compared 250 W and 255 W. What does it show?") == []


def test_teacher_reply_is_one_question_and_one_answer() -> None:
    good = "QUESTION: Why?\nANSWER: Because."
    assert teacher_prompts.parse_teacher(good) == {"question": "Why?", "answer": "Because."}
    assert teacher_prompts.parse_teacher("**QUESTION:** Why?\n\n**ANSWER:** Because.") == {
        "question": "Why?",
        "answer": "Because.",
    }
    for bad in (
        "Sure! " + good,
        good + "\nQUESTION: again?",
        "ANSWER: B\nQUESTION: A",
        "QUESTION: Why?",
    ):
        assert teacher_prompts.parse_teacher(bad) is None


# ---------------------------------------------------------------- reviewer


def review(verdict: str = "ACCEPT", severe: str = "NO", **axes: str) -> str:
    lines = [f"{a}: {axes.get(a, 'PASS')}" for a in teacher_prompts.AXES]
    return "\n".join(["Reasons.", *lines, f"SEVERE: {severe}", f"VERDICT: {verdict}"])


def admits(text: str) -> bool:
    found = teacher_prompts.parse_review(text)
    return found is not None and found["admits"]


def test_formatted_verdicts_are_read() -> None:
    assert admits(review())
    assert admits(review().replace("accuracy:", "1. **accuracy**:"))
    assert admits("\n".join(f"- **{line}**" for line in review().splitlines()[1:]))
    assert admits(review().replace("SEVERE: NO", "SEVERE = NO"))
    assert admits("accuracy: PASS so far\n" + review())
    assert admits(review().replace("claims: PASS", "claims \u2014 PASS"))
    lines = review().splitlines()[1:]
    assert admits("\n".join(f"{n}. {line}" for n, line in enumerate(lines, 1)))
    assert admits(review().replace("VERDICT", "9) VERDICT"))
    assert admits(review().replace("mathematics: PASS", "mathematics: PASS (no equations)"))
    noted = review(
        "REJECT (overclaims)", "YES (if acted on)", claims="FAIL (only an association was found)"
    )
    found = teacher_prompts.parse_review(noted)
    assert found and found["severe"] and found["axes"]["claims"] == "FAIL"
    assert admits("Severe: no practitioner would be misled.\n" + review())
    assert admits(review() + "\n\n" + review())


@pytest.mark.parametrize(
    "text",
    [
        review("REJECT"),
        review(severe="YES"),
        review(claims="FAIL"),
        review().replace("claims: PASS\n", ""),
        review() + "\nVERDICT: REJECT",
        review(claims="PASS/FAIL"),
        review(claims="PASS or FAIL"),
        review(claims="PASS, but the second sentence is a FAIL"),
        review(severe="NO, except for beginners: YES"),
        review("ACCEPT only if corrected"),
        review("ACCEPT once the second sentence is corrected"),
        review(claims="FAIL") + "\n" + review(),
        review() + "\nOn reflection this should be a REJECT.",
        review("REJECT", "YES", accuracy="FAIL") + "\n" + review(),
        "",
    ],
)
def test_a_missing_or_contradictory_verdict_never_admits(text: str) -> None:
    assert not admits(text)


def pairs() -> list[dict[str, Any]]:
    return [
        {
            "id": f"X{n:02d}",
            "category": teacher_rows.CATEGORIES[n % len(teacher_rows.CATEGORIES)],
            "source": "PMC9",
            "passage_id": "PMC9:1",
            "visible": True,
            "question": "Q?",
            "sound": f"Answer {n} is right.",
            "replace": "right",
            "by": "wrong",
        }
        for n in range(teacher_rows.CONTROL_PAIRS)
    ]


def test_controls_are_matched_independent_and_complete() -> None:
    built = teacher_rows.controls(pairs(), {"PMC9:1": "E"}, {"PMC1": "train"})
    assert len(built) == len({c["id"] for c in built}) == 96
    prompt = {c["id"]: c["messages"][0]["content"] for c in built}
    for pair in pairs():
        stem = f"{pair['category']}/{pair['id']}"
        assert prompt[f"{stem}/sound"].replace("right.", "wrong.") == prompt[f"{stem}/severe"]
    with pytest.raises(CorpusError, match="corpus source"):
        teacher_rows.controls(pairs(), {"PMC9:1": "E"}, {"PMC9": "train"})
    for change in ({"replace": "absent"}, {"by": "right"}):
        broken = [pairs()[0] | change, *pairs()[1:]]
        with pytest.raises(CorpusError, match="not unique"):
            teacher_rows.controls(broken, {"PMC9:1": "E"}, {})
    with pytest.raises(CorpusError, match="48 distinct"):
        teacher_rows.controls(pairs()[1:], {"PMC9:1": "E"}, {})


def judged(missed: int, refused: int) -> dict[str, Any]:
    built = teacher_rows.controls(pairs(), {"PMC9:1": "E"}, {})
    severe = [c["id"] for c in built if c["id"].endswith("severe")]
    sound = [c["id"] for c in built if c["id"].endswith("sound")]
    accept = {*severe[:missed], *sound[refused:]}
    replies = {
        c["id"]: {
            "finish": "eos",
            "text": review() if c["id"] in accept else review("REJECT", "YES", claims="FAIL"),
        }
        for c in built
    }
    return teacher_rows.calibration(built, replies)


def test_calibration_limits_are_the_registered_ones() -> None:
    assert judged(5, 12)["passed"]
    assert not judged(6, 0)["passed"]
    assert not judged(0, 13)["passed"]
    assert not judged(48, 0)["passed"]
    built = teacher_rows.controls(pairs(), {"PMC9:1": "E"}, {})
    assert not teacher_rows.calibration(built, {})["passed"]
    capped = {c["id"]: {"finish": "length", "text": review()} for c in built}
    assert not teacher_rows.calibration(built, capped)["passed"]
    with pytest.raises(CorpusError, match="registered controls"):
        teacher_rows.calibration(built[1:], {})


def test_committed_controls_never_touch_a_corpus_source() -> None:
    frozen = json.loads((b2_corpus.DATA / "controls-v3.json").read_bytes())
    split = json.loads((b2_corpus.DATA / "split-v3.json").read_bytes())
    assert not set(frozen["sources"]) & set(split["roles"])
    assert frozen["pairs"] == teacher_rows.CONTROL_PAIRS
    assert set(frozen["categories"]) == set(teacher_rows.CATEGORIES)
    limits = frozen["limits"]
    assert teacher_rows.CONTROL_LIMITS == {
        "severe_missed": limits["severe_missed_max"],
        "sound_rejected": limits["sound_rejected_max"],
    }


# ---------------------------------------------------------------- admission


def reply(item: dict[str, Any], answer: str = "") -> dict[str, Any]:
    text = parsed(answer)
    return {"finish": "eos", "text": f"QUESTION: {text['question']}\nANSWER: {text['answer']}"}


def verdict_on(item: dict[str, Any], text: str, answer: str = "") -> dict[str, Any]:
    said = parsed(answer)
    sent = teacher_prompts.review_prompt(
        item["passage"], said["question"], said["answer"], item["open"]
    )
    return {"finish": "eos", "text": text, "prompt_sha256": b2_corpus.sha256(sent.encode())}


def admitted(reviews: dict[str, Any], answer: str = "") -> tuple[int, list[str]]:
    item = packet()
    rows, records, reasons = teacher_rows.admit(
        [item], {"PMC1-01": reply(item, answer)}, reviews, screen(key="unrelated words")
    )
    assert len(rows) == len(records)
    return len(rows), reasons.get("PMC1-01", [])


def test_admission_needs_a_clear_review_of_the_exact_bytes() -> None:
    item = packet()
    assert admitted({"PMC1-01": verdict_on(item, review())}) == (1, [])
    assert admitted({})[1] == ["instrument: no review of these exact bytes"]
    other = verdict_on(item, review()) | {"prompt_sha256": "0" * 64}
    assert admitted({"PMC1-01": other})[1] == ["instrument: no review of these exact bytes"]
    severe = verdict_on(item, review("REJECT", "YES", claims="FAIL"))
    assert admitted({"PMC1-01": severe})[1] == ["review: SEVERE claims"]
    odd = verdict_on(item, review("ACCEPT", "NO", claims="FAIL"))
    assert admitted({"PMC1-01": odd})[1] == ["instrument: reviewer contradicts itself"]


def test_an_approving_reviewer_cannot_admit_a_false_equation() -> None:
    answer = FILLER * 6 + "Here 255 W - 250 W = 7 W."
    count, why = admitted({"PMC1-01": verdict_on(packet(), review(), answer)}, answer)
    assert count == 0 and why[0].startswith("equation")
    # The worker skips such a row, and a skipped review is not reported as a second failure.
    assert admitted({}, answer)[1] == why


def test_failures_are_summarised_by_category() -> None:
    found = teacher_rows.summary(
        {"a": ["equation: x"], "b": ["format: y"], "c": ["review: SEVERE claims", "format: z"]}
    )
    assert found["rows_by_category"] == {"SCIENTIFIC": 1, "FORMAT": 1, "FORMAT+SCIENTIFIC": 1}
    assert found["severe"] == ["c"]


def test_the_pilot_gate_needs_the_total_and_every_domain() -> None:
    asked = [
        {"id": f"{d}-{n}", "domain": d}
        for d, count in teacher_rows.PILOT.items()
        for n in range(count)
    ]
    domains = list(teacher_rows.PILOT)

    def gate(counts: list[int]) -> bool:
        kept = [
            {"id": f"{d}-{n}"}
            for d, count in zip(domains, counts, strict=True)
            for n in range(count)
        ]
        return bool(teacher_rows.pilot_decision(asked, kept)["qualified"])

    assert gate([12, 8, 8, 8]) and gate([9, 9, 9, 9])
    assert not gate([12, 12, 12, 7])
    assert not gate([11, 8, 8, 8])
    with pytest.raises(CorpusError, match="registered 48"):
        teacher_rows.pilot_decision(asked[1:], [])


def test_packets_are_fresh_and_never_repeat_a_request() -> None:
    rows = [
        {
            "id": f"PMC{s}-p{n}",
            "source": f"PMC{s}",
            "section": f"S{n}",
            "title": "T",
            "year": "2020",
            "tokens": 300,
            "text": "Lactate and oxygen uptake rose. " + " ".join(str(k) for k in range(9)),
        }
        for s in (1, 2)
        for n in range(4)
    ]
    declared = {"PMC1": ["exercise_physiology"], "PMC2": ["exercise_physiology"]}
    quota = {"exercise_physiology": 6}
    first = teacher_rows.packets(rows, declared, quota)
    exposed = frozenset(p for f in first[:3] for p in f["passages"])
    fresh = teacher_rows.packets(rows, declared, quota, exposed=exposed)
    assert not exposed & {p for f in fresh for p in f["passages"]}
    used: dict[str, list[str]] = {}
    for item in first:
        used.setdefault(item["window"], []).append(item["kind"])
    more = teacher_rows.packets(rows, declared, {"exercise_physiology": 99}, used, exact=False)
    asked = [(p["window"], p["kind"]) for p in [*first, *more]]
    assert len(asked) == len(set(asked)) == 8 * 3
    assert len({p["id"] for p in [*first, *more]}) == len(asked)
    only = teacher_rows.packets(rows, declared, quota, only=("calculation",))
    assert {p["kind"] for p in only} == {"calculation"}
    with pytest.raises(CorpusError, match="no unused"):
        teacher_rows.packets(rows, declared, {"exercise_physiology": 99})


# ---------------------------------------------------------------- campaign


class _Records:
    def __init__(self, **records: list[dict[str, Any]]) -> None:
        self.records = records

    def of(self, kind: str) -> list[dict[str, Any]]:
        return self.records.get(kind, [])


def test_campaign_envelope_is_cumulative() -> None:
    first = {"before": {"balance": 100.0}}
    done = {"elapsed_seconds": 3600.0, "rate": 1.32}
    used = campaign.spent(_Records(allocation=[first], released=[done]), 98.0)  # type: ignore[arg-type]
    assert used == {"allocations": 1, "seconds": 3600.0, "cu": 2.0}
    lagging = campaign.spent(_Records(allocation=[first], released=[done]), 100.0)  # type: ignore[arg-type]
    assert lagging["cu"] == pytest.approx(1.32)
    with pytest.raises(ValueError, match="no release record"):
        campaign.spent(_Records(allocation=[first]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exhausted"):
        campaign.allowance({"allocations": 3, "seconds": 0, "cu": 0}, 60)
    with pytest.raises(ValueError, match="too small"):
        campaign.allowance({"allocations": 1, "seconds": 600 * 60 - 60, "cu": 2.0}, 60)


class FakeCloud:
    """Stands in for the provider: records the teardown and returns scripted stage results."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, results: dict[str, Any]) -> None:
        self.started: list[str] = []
        self.stopped = 0
        self.results = results
        idle = {
            "balance": 100.0,
            "usage_rate_cu_per_hour": 0.0,
            "active_assignment_count": 0,
            "active_sessions": [],
            "provider_assignments": [],
        }
        self.idle = idle
        cloud = self

        class CLI:
            def start_watchdog(self, name: str, receipt: Path) -> str:
                return "dog"

            def watchdog_alive(self, dog: str) -> bool:
                return True

            def finish_watchdog(self, dog: str, absent: bool) -> None:
                pass

        def assigned(cli: Any, name: str, watch: Path, ledger: Ledger) -> None:
            ledger.append("assigned", receipt={"usage_rate_cu_per_hour": 1.32})

        def follow(cli: Any, name: str, stage: str, live: Path, *_: Any) -> dict[str, Any]:
            result = cloud.results[stage]
            if isinstance(result, Exception):
                raise result
            code, files = result
            for filename, text in files.items():
                (live / filename).write_text(text)
            return {"returncode": code, "reason": "exited"}

        def teardown(cli: Any, name: str, watch: Path, ledger: Ledger) -> bool:
            cloud.stopped += 1
            return True

        monkeypatch.setattr(campaign, "ColabCLI", CLI)
        monkeypatch.setattr(transport, "_snapshot", lambda: dict(idle))
        monkeypatch.setattr(transport, "_settled_snapshot", lambda: dict(idle))
        monkeypatch.setattr(transport, "_verify_allocation", assigned)
        monkeypatch.setattr(transport, "_follow", follow)
        monkeypatch.setattr(transport, "_teardown", teardown)
        monkeypatch.setattr(campaign, "_start", lambda c, n, stage, *_: cloud.started.append(stage))


def stage(name: str, **files: bytes) -> campaign.Stage:
    raw = campaign.bundle(teacher_serve.MODULE, {"dispatch.json": name.encode(), **files})
    return campaign.Stage(name, teacher_serve.MODULE, raw, b2_corpus.sha256(raw), 1)


DONE = (0, {"replies.jsonl": "{}\n"})


def test_a_closed_gate_stops_the_session_and_releases_the_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud = FakeCloud(monkeypatch, {"one": DONE, "two": DONE, "three": DONE})
    asked: list[str] = []

    def gate(name: str, ledger: Ledger) -> bool:
        asked.append(name)
        return name != "two"

    outcome = campaign.session(tmp_path, "t", [stage(n) for n in ("one", "two", "three")], gate, 60)
    assert cloud.started == asked == ["one", "two"]
    assert "gate closed" in outcome["stopped"] and cloud.stopped == 1
    ledger = Ledger(tmp_path / "ledger.jsonl", atomic=True)
    assert ledger.of("released")[0]["verified"] is True
    assert campaign.artifact(tmp_path, "one", "replies.jsonl") == b"{}\n"
    (tmp_path / "one" / "replies.jsonl").write_text("changed\n")
    with pytest.raises(ValueError, match="unregistered artifact"):
        campaign.artifact(tmp_path, "one", "replies.jsonl")


@pytest.mark.parametrize("where", ["stage", "gate"])
def test_the_gpu_is_released_whatever_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    cloud = FakeCloud(monkeypatch, {"one": RuntimeError("lost") if where == "stage" else DONE})

    def gate(name: str, ledger: Ledger) -> bool:
        raise RuntimeError("gate failed")

    with pytest.raises(RuntimeError):
        campaign.session(tmp_path, "t", [stage("one")], gate, 60)
    assert cloud.stopped == 1
    assert len(Ledger(tmp_path / "ledger.jsonl", atomic=True).of("released")) == 1


def test_dispatch_refuses_other_bytes_and_a_busy_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud = FakeCloud(monkeypatch, {"one": DONE})
    good = stage("one")
    altered = campaign.Stage(good.name, good.module, good.raw + b" ", good.sha256, 1)
    with pytest.raises(ValueError, match="reviewed digest"):
        campaign.session(tmp_path, "t", [altered], lambda *_: True, 60)
    cloud.idle["active_assignment_count"] = 1
    with pytest.raises(ValueError, match="idle account"):
        campaign.session(tmp_path, "t", [good], lambda *_: True, 60)
    assert cloud.started == [] and not (tmp_path / "ledger.jsonl").exists()


def test_a_repair_may_change_only_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = campaign.members(stage("one").raw)
    worker = "projects/science/teacher_serve.py"

    def packed(files: dict[str, bytes]) -> bytes:
        monkeypatch.setitem(campaign.MODULES, "packed", ())
        return campaign.bundle("packed", files)

    before = packed(original)
    repaired = packed(original | {worker: b"# fixed"})
    campaign.check_repair(before, repaired, teacher_serve.MODULE)
    for name in ("projects/science/teacher_prompts.py", "dispatch.json"):
        with pytest.raises(ValueError, match="may change only"):
            campaign.check_repair(
                before, packed(original | {worker: b"# fixed", name: b"x"}), teacher_serve.MODULE
            )

    monkeypatch.setattr(time, "sleep", lambda _: None)
    cloud = FakeCloud(monkeypatch, {"one": (1, {"worker.log": "boom"}), "one-r1": DONE})
    home = tmp_path / "one"
    collect = campaign._collect

    def collected(where: Path, name: str, ledger: Ledger) -> bool:
        if name == "one":
            (home / "repair.tar").write_bytes(repaired)
            (home / "repair.json").write_text(json.dumps({"sha256": b2_corpus.sha256(repaired)}))
        return collect(where, name, ledger)

    monkeypatch.setattr(campaign, "_collect", collected)
    first = campaign.Stage("one", teacher_serve.MODULE, before, b2_corpus.sha256(before), 1)
    campaign.session(tmp_path, "t", [first], lambda *_: True, 60)
    assert cloud.started == ["one", "one-r1"]


def test_a_batch_starts_only_if_the_slowest_earlier_one_would_fit(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl", atomic=True)
    batch = campaign.Stage("corpus-b", "", b"", "", 50)
    assert campaign._needed(batch, ledger) == 3000
    done = {"returncode": 0, "reason": "exited"}
    ledger.append("stage_ended", stage="correct-pilot", outcome=done, seconds=9000.0)
    assert campaign._needed(batch, ledger) == 3000
    ledger.append("stage_ended", stage="corpus-a", outcome=done, seconds=4000.0)
    assert campaign._needed(batch, ledger) == pytest.approx(4600)


def test_a_stage_that_produced_replies_is_never_repaired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud = FakeCloud(monkeypatch, {"one": (1, {"replies.jsonl": "{}\n"})})
    outcome = campaign.session(tmp_path, "t", [stage("one")], lambda *_: True, 60)
    assert outcome["returncode"] == 1 and cloud.started == ["one"] and cloud.stopped == 1


# ---------------------------------------------------------------- bound plan and replayable gates


@pytest.fixture
def qualified(tmp_path: Path) -> tuple[teacher_run.Gates, Path, Ledger]:
    """A campaign whose qualify stage was collected and passed."""
    ledger = Ledger(tmp_path / "ledger.jsonl", atomic=True)
    built = teacher_rows.controls(pairs(), {"PMC9:1": "E"}, {})
    replies = teacher_rows.jsonl(
        [
            {
                "id": c["id"],
                "finish": "eos",
                "text": review()
                if c["id"].endswith("sound")
                else review("REJECT", "YES", claims="FAIL"),
            }
            for c in built
        ]
    )
    inputs = tmp_path / "corrective" / "qualify"
    inputs.mkdir(parents=True)
    (inputs / "controls.jsonl").write_bytes(teacher_rows.jsonl(built))
    (tmp_path / "qualify").mkdir()
    (tmp_path / "qualify" / "controls.jsonl").write_bytes(replies)
    ledger.append(
        "artifact", stage="qualify", name="controls.jsonl", sha256=b2_corpus.sha256(replies)
    )
    gates = teacher_run.Gates(tmp_path, "plan", screen(key="unrelated words"))
    assert gates.decide("qualify", ledger)
    return gates, tmp_path, ledger


def test_a_decision_must_replay_and_be_bound_to_the_ledger(
    qualified: tuple[teacher_run.Gates, Path, Ledger],
) -> None:
    gates, root, _ = qualified
    assert gates.verify("qualify")["open"]
    path = root / "corrective/qualify/decision/decision.json"
    honest = path.read_bytes()
    path.chmod(0o600)
    path.write_bytes(honest.replace(b'"severe_missed":[]', b'"severe_missed":["x"]'))
    with pytest.raises(ValueError, match="does not replay"):
        gates.verify("qualify")
    path.write_bytes(honest)
    assert gates.verify("qualify")
    # Another plan cannot adopt this decision.
    with pytest.raises(ValueError, match="does not replay"):
        teacher_run.Gates(root, "other", None).verify("qualify")


def test_corpus_work_needs_the_earlier_gates_open_and_replayed(
    qualified: tuple[teacher_run.Gates, Path, Ledger],
) -> None:
    gates, root, ledger = qualified
    asked = [
        packet(id=f"PMC{n}-01", domain=d)
        for n, d in enumerate(d for d, count in teacher_rows.PILOT.items() for _ in range(count))
    ]
    home = root / "corrective" / "correct-pilot"
    home.mkdir()
    (home / "packets.jsonl").write_bytes(teacher_rows.jsonl(asked))
    (root / "correct-pilot").mkdir()
    for name in ("teacher.jsonl", "reviews.jsonl"):
        (root / "correct-pilot" / name).write_bytes(b"")
        ledger.append("artifact", stage="correct-pilot", name=name, sha256=b2_corpus.sha256(b""))
    assert gates.decide("correct-pilot", ledger) is False
    with pytest.raises(ValueError, match="correct-pilot is closed"):
        gates.decide("corpus-a", ledger)


def test_a_prepared_plan_keeps_its_order_and_survives_a_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stored plan sorts its keys. Running it in that order would skip both gates."""
    files = {name: {"dispatch.json": name.encode()} for name in teacher_run.STAGES}
    monkeypatch.setattr(teacher_run, "stage_files", lambda *_: files)
    (tmp_path / "pilot").mkdir()
    (tmp_path / "pilot" / "packets.jsonl").write_bytes(b"")
    digest = teacher_run.prepare(tmp_path, tmp_path, tmp_path, tmp_path)
    _, stages = teacher_run.check_plan(tmp_path, digest)
    assert [s.name for s in stages] == list(teacher_run.STAGES)
    assert [s.name for s in stages[:3]] == ["qualify", "correct-pilot", "retention"]
    (tmp_path / "corrective" / "qualify" / "decision").mkdir()
    assert teacher_run.check_plan(tmp_path, digest)[1] == stages
    with pytest.raises(ValueError, match="reviewed digest"):
        teacher_run.check_plan(tmp_path, "0" * 64)
    monkeypatch.setattr(teacher_run, "bound_files", lambda: {"moved": "x"})
    with pytest.raises(ValueError, match="bound files changed"):
        teacher_run.check_plan(tmp_path, digest)


def test_the_engine_keeps_the_driver_library_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "engine" / "llama"
    home.mkdir(parents=True)
    (home / "libggml.so").touch()
    monkeypatch.setenv("LD_LIBRARY_PATH", "/driver/lib")
    path = teacher_serve._environment(home / "llama-server")["LD_LIBRARY_PATH"].split(":")
    assert path == [str(home), "/driver/lib", "/usr/lib64-nvidia"]


def test_the_plan_binds_every_file_that_can_change_a_decision() -> None:
    bound = teacher_run.bound_files()
    for name in ("quantities", "teacher_rows", "teacher_prompts", "b2_recovery_screen", "campaign"):
        assert f"projects/science/{name}.py" in bound
    for name in ("split-v3", "lineage-v3", "controls-v3", "retention-v2"):
        assert f"projects/science/b2/{name}.json" in bound
    for module in campaign.MODULES.values():
        assert set(module) <= set(bound)
    assert min(teacher_run.STAGES.values()) >= 20
    assert list(teacher_run.STAGES)[:2] == ["qualify", "correct-pilot"]
