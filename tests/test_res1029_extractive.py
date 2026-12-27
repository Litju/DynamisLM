"""RES-1029 release 2: sentence roles, source-bound rows, engine problems and the release step."""

from __future__ import annotations

import json
import re

import pytest
from projects.science import (
    b2_corpus,
    computed,
    corpus_release,
    extractive,
    fact_corpus,
    quantities,
    sentence_roles,
    source_lessons,
)

R = sentence_roles


@pytest.mark.parametrize(
    ("role", "section", "sentence"),
    [
        (
            R.AIM,
            "Introduction",
            "The purpose of this study was to compare stance time between limbs.",
        ),
        (
            R.HYPOTHESIS,
            "Introduction",
            "We hypothesised that stance time would be shorter in the injured limb.",
        ),
        (
            R.METHOD,
            "Methods",
            "Kinematic data were recorded at 100 Hz throughout each sprint trial.",
        ),
        (
            R.FINDING,
            "Discussion",
            "This study demonstrated an increase in jump height following training.",
        ),
        (
            R.FINDING,
            "Results",
            "A significant difference was observed between the groups (p < 0.01).",
        ),
        (
            R.TENTATIVE,
            "Discussion",
            "However, early force values may be more susceptible to signal noise.",
        ),
        (
            R.LIMITATION,
            "Discussion",
            "The main limitation of the present study was the small sample size.",
        ),
        (
            R.EARLIER,
            "Introduction",
            "Losnegard et al. (2012) found that aerobic supply was 75% of the total.",
        ),
    ],
)
def test_explicit_wording_gives_a_role(role: str, section: str, sentence: str) -> None:
    assert R.classify(sentence, section)[0] == role


# Every sentence here was labelled wrongly by an earlier version of the rules.
@pytest.mark.parametrize(
    ("section", "sentence"),
    [
        ("Methods", "For the purpose of this review, a sidestep involves a lateral foot plant."),
        (
            "Discussion",
            "Conversely, when the aim is to execute sharper turns, deceleration is required.",
        ),
        (
            "Discussion",
            "We suggest that about 30 players is a practical minimum when the goal is precision.",
        ),
        (
            "Methods",
            "We note that the purpose of this review was not to undertake a meta-analysis.",
        ),
        (
            "Discussion",
            "Previous research in this review has revealed large effects of squat training.",
        ),
        (
            "Methods",
            "As there was a significant difference at baseline, a further analysis was used.",
        ),
        (
            "Discussion",
            "Both programmes improved sprint time, with possibly greater gains after 30 s rest.",
        ),
        (
            "Discussion",
            "Whilst oxygen cost may be sensitive to lipid use, energy cost is insensitive to it.",
        ),
        (
            "Discussion",
            "Critical power may be defined as the highest power without progressive loss.",
        ),
        (
            "Discussion",
            "The sensors have limits, e.g., they may lose contact, and only measure one muscle.",
        ),
        ("Discussion", "Their results suggested that short rests may be more effective for speed."),
        (
            "Discussion",
            "We only detected slight differences, most likely reflecting specific training.",
        ),
        (
            "Discussion",
            "Individual fatigability should be considered, as players in the present study showed.",
        ),
        ("Results", "There were small negative associations between the two errors (r = 0.16)."),
        ("Discussion", "Future studies may implement this approach after ligament injuries."),
        ("Methods", "No a priori power analysis was performed before the start of the study."),
    ],
)
def test_mixed_or_borrowed_wording_gives_none(section: str, sentence: str) -> None:
    assert R.classify(sentence, section) == ("", "")


def test_findings_of_reviews_and_simulations_are_not_labelled() -> None:
    sentence = "Our results showed that recovery took longer after the first protocol."
    assert R.classify(sentence, "Results")[0] == R.FINDING
    assert R.classify(sentence, "Results", primary=False) == ("", "")
    title = b"<article article-type='x'><article-title>%s</article-title></article>"
    assert extractive.is_primary(title % b"Effects of rest on sprints")
    assert not extractive.is_primary(
        title % b"Sprint training: a systematic <italic>review</italic>"
    )
    assert not extractive.is_primary(title % b"Reliability: a Monte Carlo study")
    assert not extractive.is_primary(b"<article/>")


def test_sentences_are_exact_parts_of_the_text() -> None:
    text = (
        "Smith et al. [12] found a gain of 3.5 cm (Fig. 2). It was small [3, 4]. "
        "\u201cQuoted\u201d words follow, i.e. these. The end."
    )
    parts = R.sentences(text)
    assert len(parts) == 4 and all(p in text for p in parts)
    assert parts[0].startswith("Smith et al. [12]") and parts[0].endswith("(Fig. 2).")


PASSAGE = (
    "The purpose of this study was to compare sprint time after short and long rest intervals. "
    "We hypothesised that long rest would produce the greater improvement in sprint time. "
    "Our results showed that sprint time improved after long rest in these soccer players. "
    "Longer rest may allow a more complete recovery between two consecutive sprints. "
    "The players had trained together for two seasons and knew each of the tests well."
)


def rows(text: str = PASSAGE) -> list[extractive.Row]:
    return extractive.passage_rows(
        text, "Discussion", name="source-PMC1-0001", lineage="g", domain="football_field"
    )


def test_a_row_quotes_the_passage_and_labels_only_what_is_marked() -> None:
    sort, check = rows()
    quoted = re.findall(r"- \u201c(.*?)\u201d This statement", sort.answer)
    assert len(quoted) == 4 and all(q in PASSAGE for q in quoted)
    assert "two seasons" not in sort.answer
    order = [sort.answer.index(f"**{extractive.LABELS[r]}**") for r in R.ROLES if r in sort.roles]
    assert order == sorted(order) and len(order) == 4
    # A finding is preferred for the yes-or-no question, and it is the only "yes".
    assert check.roles == (R.FINDING,) and check.answer.startswith("Yes.")
    (_, other) = rows(PASSAGE.replace("Our results showed that sprint", "In general, sprint"))
    assert other.answer.startswith("No.") and "{" not in other.question + other.answer
    assert "of the study" in check.question and check.question.endswith(PASSAGE)
    assert rows() == rows()


def test_a_passage_without_a_marked_sentence_or_with_formula_residue_gives_no_row() -> None:
    plain = "The players ran on grass and wore the same shoes in every session of the season. " * 4
    assert rows(plain) == [] and rows(PASSAGE + r" \\hbox {max}") == []


def test_every_phrase_in_use_is_word_for_word_from_the_open_model() -> None:
    document = json.loads(extractive.TEMPLATES.read_bytes())
    assert document["license"] == "Apache-2.0" and len(document["revision"]) == 40
    replies = {r["text"] for e in document["entries"].values() for r in e["replies"]}
    for name, chosen in extractive.templates().items():
        assert chosen, name
        for phrase in chosen:
            entry = document["entries"][name]
            shortened = set(replies)
            for passage in entry.get("drop", ()):
                assert any(passage in r["text"] for r in entry["replies"])
                shortened |= {r.replace(passage, "") for r in replies}
            assert any(phrase in reply for reply in shortened)
            assert not name.startswith("problem/") or phrase.count("ANSWER:") == 1
            assert name.startswith("problem/") or not re.search(r"\d", phrase)
    assert all("of the study" in q for q in extractive.templates()["question/check"])


def test_engine_problems_carry_only_computed_numbers() -> None:
    problems = extractive.engine_rows()
    records = {f"problem-{r.record_id}": r for r in fact_corpus.engine_records()}
    held = {i.record.lineage_group for i in fact_corpus.screen_items()}
    assert len(problems) == len({p.question for p in problems}) >= 14
    assert sum(p.id.startswith("problem-engine-rate") for p in problems) == extractive.RATE_ROWS
    for problem in problems:
        record = records[problem.id]
        assert problem.lineage == record.lineage_group and problem.lineage not in held
        known = [q.parsed for q in record.quantities]
        for stated in quantities.extract_quantities(problem.question + " " + problem.answer):
            if not stated.has_unit:
                continue  # "Two jump heights" counts words of the question.
            assert any(quantities._si_matches(stated, k) for k in known), (problem.id, stated.text)
        answered = any(q.role == "derived_endpoint" for q in record.quantities)
        declined = re.search(r"\bNo\b|\bcannot\b|\bcan't\b", problem.answer) is not None
        assert answered != declined


def test_the_choice_caps_articles_and_one_sided_answers() -> None:
    many = [
        extractive.Row(
            f"source-PMC{n % 3}-{n:04d}:check",
            "g",
            "d",
            "check",
            f"PMC{n % 3}",
            "q",
            f"No. {n}",
            (R.METHOD,),
        )
        for n in range(60)
    ]
    kept = extractive.choose(many)
    assert len(kept) == extractive.CHECKS_PER_KIND
    assert kept == extractive.choose(many[::-1])


def test_the_rights_record_and_grant_name_every_article() -> None:
    train = extractive.export(rows(), [{"id": "retention/x", "lineage": "o", "messages": []}])
    entry = {
        "doi": "10.1/x",
        "license_uri": "https://creativecommons.org/licenses/by/4.0/",
        "xml_sha256": "a" * 64,
    }
    record = corpus_release.rights(train, {"PMC1": entry})
    assert record["article_rows"] == 2 and record["general_rows"] == 1
    grant = json.loads(
        corpus_release.grant(
            train,
            record,
            not_before="2026-12-27T00:00:00+00:00",
            expires="2027-01-10T00:00:00+00:00",
        )
    )
    assert grant["source"]["content_sha256"] == f"sha256:{b2_corpus.sha256(train)}"
    assert "10.1/x" in grant["attribution"] and grant["synthetic"] is False


def test_the_salvage_names_what_a_rejected_answer_did() -> None:
    aims = "The purpose of this study was to compare sprint time after short and long rest."
    row = {
        "id": "jats-PMC1-0001:x",
        "messages": [
            {"role": "user", "content": f"Q?\n\nEvidence:\n{aims}"},
            {
                "role": "assistant",
                "content": 'The findings are clear: "rest improves every sprint". '
                "The evidence does not report the sample.",
            },
        ],
    }
    (found,) = corpus_release.salvage(json.dumps(row).encode(), rows())
    assert len(found["flags"]) == 3 and found["outcome"] == "dropped"


def pick(name: str, key: str) -> str:
    return "Q {term} this evidence?" if name.startswith("question/") else "Note."


def test_every_computed_problem_comes_from_an_operation_and_its_working_holds() -> None:
    made = computed.problems()
    assert made == computed.problems()
    assert len({p.kind for p in made}) == 13 and len(made) == 13 * computed.SETS
    assert len({p.operation for p in made}) == 9
    held = {i.record.lineage_group for i in fact_corpus.screen_items()}
    for problem in made:
        assert problem.lineage not in held
        equations = quantities.equations_strict(problem.working)
        assert all(e.holds for e in equations), problem
        assert equations or problem.kind == "window-median"
        (stated,) = quantities.extract_quantities(problem.result)
        assert problem.kind == "window-median" or any(
            abs(float(problem.result.split()[0]) - q.si_value) < 1e-9
            or quantities._si_matches(stated, q)
            for q in quantities.extract_quantities(problem.working)
        )


def test_registered_values_match_hand_arithmetic() -> None:
    from dynamislm.measurement.field_testing import rsa

    times = (7.0, 7.1, 7.2, 7.3, 7.4, 7.5)
    assert computed._repeated(times, rsa.calculate_rsa_total_time) == pytest.approx(43.5)
    decrement = computed._repeated(times, rsa.calculate_rsa_percent_decrement)
    assert decrement == pytest.approx(100 * (43.5 / 42 - 1))
    assert computed._deficit(2.4, 1.85) == pytest.approx(0.55)
    assert computed._interval(5.0, 10.0, 1.0, 1.8).source_time_seconds == pytest.approx(0.8)
    assert computed._window((0.35, 0.31, 0.33), "median") == 0.33
    with pytest.raises(ValueError, match="refused"):
        computed._interval(5.0, 10.0, 1.8, 1.0)


def test_computed_rows_state_the_working_and_no_other_number() -> None:
    rows = extractive.computed_rows()
    by_id = {f"problem-computed-{p.kind}-{p.number}": p for p in computed.problems()}
    assert set(by_id) == {r.id for r in rows}
    for row in rows:
        problem = by_id[row.id]
        assert problem.working in row.answer and problem.result.split()[0] in row.answer
        assert all(value.split()[0] in row.question for value in problem.inputs)
        rest = row.question + " " + row.answer
        values = (problem.working, problem.result, *problem.inputs)
        numbers = {v.split()[0] for v in values}
        for known in sorted({*values, *numbers}, key=len)[::-1]:
            rest = rest.replace(known, "")
        # Constants of the unit factor and of the flight-time equation.
        constants = {"3.6", "3600", "1000", "2", "8"}
        assert set(re.findall(r"\d+(?:\.\d+)?", rest)) <= constants, (row.id, rest)
        assert not re.search(r" (?:km|m|s|km/h|m/s) (?:kilomet|met|second)", rest)


@pytest.mark.parametrize(
    ("sentence", "topic"),
    [
        (
            "The term residual refers to the signal content that remains when filtered data is "
            "subtracted from the raw data (Robertson, 2005).",
            "residual",
        ),
        (
            "Neuromuscular fatigue is commonly defined as a decrement in voluntary force "
            "generating capabilities [2].",
            "neuromuscular fatigue",
        ),
        (
            "The performance capacity of an athlete depends on an optimal balance between "
            "training and recovery.",
            "the performance capacity of an athlete",
        ),
        (
            "Longer rest may allow athletes to perform each repetition with greater speed.",
            "longer rest",
        ),
    ],
)
def test_general_statements_become_knowledge(sentence: str, topic: str) -> None:
    (lesson,) = source_lessons.knowledge(sentence, pick)
    assert lesson.topic == topic and lesson.quotes == (sentence,)
    assert sentence in lesson.answer


@pytest.mark.parametrize(
    "sentence",
    [
        "The fixed exponents allow interpretations for initial acceleration and the angle at peak.",
        "The systematic shift of 1 cm represents a small and realistic learning effect for tests.",
        "Either scenario would result in misidentification of the initiation of the pull itself.",
        "Fatigue increases the risk of injury during sports training and later rehabilitation too.",
        "Velocity-oriented COD is characterized by rapid muscle actions, as occur in sprinting.",
        "Our protocol requires a careful compromise between signal attenuation and noise removal.",
        "Power output demand in sprinting increases exponentially with velocity.",
        "The countermovement jump (CMJ) is the test more frequently used to assess jumping.",
        "Active recovery was used to limit the oxidative potential for resynthesis in each sprint.",
    ],
)
def test_statements_that_lean_on_one_study_are_not_knowledge(sentence: str) -> None:
    assert source_lessons.knowledge(sentence, pick) == []


def test_method_limit_and_uncertainty_lessons_quote_the_evidence() -> None:
    text = (
        "Leg stiffness was calculated as the ratio between peak eccentric force and displacement. "
        "The main limitation of the present study was the small sample size of eleven players. "
        "Sprint time improved after the training in the group with long rest (p = 0.004). "
    )
    (method,) = source_lessons.methods(text, pick)
    (limit,) = source_lessons.limits(text, "Discussion", pick)
    (result,) = source_lessons.uncertainty(text, "Results", pick)
    for lesson in (method, limit, result):
        assert all(q in text and q in lesson.answer for q in lesson.quotes)
    assert method.topic == "leg stiffness"
    assert source_lessons.uncertainty(text, "Statistical analysis", pick) == []
    assert source_lessons.methods("Similar findings were obtained by the second group.", pick) == []
    for call in (
        "Future research should use larger samples to address this common limitation of the field.",
        "Whether the deficits are also present during sprinting in these athletes is unknown.",
    ):
        assert source_lessons.limits(call, "Discussion", pick) == []


@pytest.mark.parametrize("value", ["P = 0.012", "p<0.05", "P =  < 0.001", "p-value < 0.01"])
def test_a_p_value_is_found_in_every_usual_form(value: str) -> None:
    text = f"Sprint time improved after the training in the group with long rest ({value})."
    assert len(source_lessons.uncertainty(text, "Results", pick)) == 1


def test_every_article_lesson_shows_its_passage() -> None:
    text = (
        "Neuromuscular fatigue is commonly defined as a decrement in voluntary force. "
        "The main limitation of the present study was the small sample size of eleven players. "
        + "The players ran on grass and wore the same shoes in every session of the season. "
        * 3
    )
    made = extractive.lesson_rows(
        text, "Discussion", name="source-PMC1-0001", lineage="g", domain="football_field"
    )
    assert {r.kind for r in made} == {"knowledge", "limits"}
    assert all(r.question.endswith(f"Evidence:\n{text}") for r in made)
    (limit,) = (r for r in made if r.kind == "limits")
    assert "A complete list is not needed." in limit.question
    # Whether a limit undermines a finding depends on the limit.
    assert not re.search(r"invalidate|incorrect", limit.answer)


def test_a_value_fills_a_named_unit_only_if_it_is_one_value() -> None:
    assert extractive._fill("in {0} seconds", "{0}", "1.43 s") == "in 1.43 seconds"
    with pytest.raises(b2_corpus.CorpusError):
        extractive._fill("in {0} seconds", "{0}", "7.01 s, 7.08 s and 7.11 s")


def test_counts_that_do_not_add_up_remove_a_passage() -> None:
    wrong = (
        "Only 24 out of 45 variables were reliable: performance (3 out of 4), kinetic "
        "(12 out of 23) and kinematic variables (8 out of 18)."
    )
    assert source_lessons.miscounted(wrong)
    assert not source_lessons.miscounted(wrong.replace("24 out of 45", "23 out of 45"))
    # The parts are not the whole here, so their sum says nothing.
    assert not source_lessons.miscounted(wrong.replace("8 out of 18", "8 out of 17"))


def test_general_replies_stay_only_without_facts_to_get_wrong() -> None:
    def fits(prompt: str, answer: str) -> bool:
        return corpus_release.general_reply_fits(
            {"messages": [{"content": prompt}, {"content": answer}]}
        )

    calm = "the river ran on and the light grew soft over the fields and the quiet hills"
    assert fits("Write five lines about a river.", calm)
    assert not fits("What is en passant in chess", calm)
    assert not fits("Provide an argument for my yearly raise.", calm)
    assert not fits("Explain why paper falls, and write it down.", calm)
    assert not fits("Write about a card.", "it has 16 GB and not 8 GB like the Radeon by AMD")


def test_the_exposure_counts_tokens_by_kind() -> None:
    train = extractive.export(
        rows(), [{"id": "retention/x", "lineage": "o", "messages": [{"content": ""}] * 2}]
    )
    found = corpus_release.exposure(train, lambda row: 10)
    assert found["supervised_tokens"] == 30
    assert found["kinds"]["general"] == {"rows": 1, "tokens": 10, "share": 0.3333}
    assert set(found["kinds"]) == {"sort", "check", "general"}


def test_classification_is_capped_and_articles_take_turns() -> None:
    def row(kind: str, number: int, source: str) -> extractive.Row:
        return extractive.Row(
            f"source-{source}-{number:04d}:{kind}", "g", "d", kind, source, "q", "a", ()
        )

    long = [row("sort", n, "PMC1") for n in range(20)]
    given = [*long, row("sort", 50, "PMC2"), *(row("limits", n, "PMC3") for n in range(6))]
    kept = corpus_release.balance(given, [], lambda _row: 10)
    sorts = [r for r in kept if r.kind == "sort"]
    assert len(sorts) == 4 and {r.source for r in sorts} == {"PMC1", "PMC2"}
    assert [r for r in given if r in kept] == kept


def test_field_results_are_read_as_what_was_measured() -> None:
    """The audit of release 3 found three interpretations that went beyond their numbers."""
    made: dict[str, list[str]] = {}
    for row in extractive.computed_rows():
        made.setdefault(row.id.removeprefix("problem-computed-").rpartition("-")[0], []).append(
            row.answer
        )
    for answer in made["rsa-decrement"]:
        assert "longer than the ideal total time" in answer
        assert not re.search(r"slower|declin|loss of|fastest possible|theoretical", answer)
    for answer in made["flight-height"]:
        assert "If the centre of mass is lower at" in answer and "bent" not in answer
    # The sentence that states the assumption is screened out, so no question may ask for it.
    assert not any(
        "assum" in r.question for r in extractive.computed_rows() if "flight-height" in r.id
    )
    for answer in made["cod-deficit"]:
        assert "difference between two measured times" in answer
        assert "comparable in terms of timing, start" in answer and "does not isolate" in answer
        assert not re.search(r"\blost\b|due to", answer)


def test_other_spellings_of_unseen_topics_are_removed_and_nothing_replaces_them() -> None:
    def row(text: str) -> extractive.Row:
        return extractive.Row("source-PMC1-0001:sort", "g", "d", "sort", "PMC1", text, "a", ())

    for text, group in (
        ("Early RTD depends on the onset.", "N04"),
        ("The rate of torque development rose.", "N04"),
        ("They lifted 80% of 1-RM.", "S03"),
        ("The load\u2013velocity profile was linear.", "S03"),
        ("Lifting velocity fell.", "S04"),
        ("A linear encoder was used.", "S04"),
        ("Two encoders were compared.", "S04"),
        ("The initial rate of force production fell.", "N04"),
        ("Velocity came from integrating the acceleration.", "G03"),
        ("Integration errors grow with time.", "G03"),
        ("The standard error of the measurement was small.", "M05"),
        ("The SEM and MDC were small.", "M05"),
        ("Bodyweight was initially determined on the plate.", "B03"),
        ("Inter-individual variance was large.", "T03"),
    ):
        assert corpus_release.held_out(row(text)) == [group]
    assert corpus_release.held_out(row("Torque steadiness and jump height were measured.")) == []


def test_the_training_request_names_the_corpus_release() -> None:
    from pathlib import Path

    from projects.science import b3_run

    source = Path(b3_run.__file__).read_text()
    assert f'"{corpus_release.SOURCE_ID}", "{corpus_release.VERSION}"' in source
