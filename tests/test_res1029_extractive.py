"""RES-1029 release 2: sentence roles, source-bound rows, engine problems and the release step."""

from __future__ import annotations

import json
import re

import pytest
from projects.science import (
    b2_corpus,
    corpus_release,
    extractive,
    fact_corpus,
    fact_records,
    quantities,
    sentence_roles,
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
            assert any(phrase in reply for reply in replies)
            assert name.startswith("problem/") or not re.search(r"\d", phrase)
    assert all("of the study" in q for q in extractive.templates()["question/check"])


def test_engine_problems_carry_only_computed_numbers() -> None:
    problems = extractive.engine_rows()
    records = {f"problem-{r.record_id}": r for r in fact_corpus.engine_records()}
    records |= {
        f"problem-{r.record_id}": r
        for r in (fact_records.fact_record_rate(5000 + n) for n in range(extractive.ENGINE_SEEDS))
    }
    held = {i.record.lineage_group for i in fact_corpus.screen_items()}
    assert len(problems) == len({p.question for p in problems}) >= 20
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
