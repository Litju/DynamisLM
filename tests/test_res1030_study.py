"""RES-1030: the real B3 study is matched, disjoint from training and fits its envelope."""

from __future__ import annotations

import json
from typing import Any

import pytest
from projects.harness.charter import load, preflight
from projects.science import (
    b3_run,
    b3_study,
    benchmark,
    checkpoint_screen,
    fact_corpus,
    fact_records,
    student_worker,
    teacher_rows,
)

BANK = benchmark.load()
STUDY = b3_study.study(BANK)


def engine_rows() -> bytes:
    pairs = [(r, fact_records.build_instruction_specs(r)[0]) for r in fact_corpus.engine_records()]
    return teacher_rows.training_export(
        [fact_corpus._row(r, s, fact_records._default_native_answer(r, s)) for r, s in pairs]
    )


def plan(**changes: Any) -> dict[str, Any]:
    return {
        "budget": {
            "units": 4.3,
            "seconds": 9000,
            "allocations": 2,
            "max_rate": 1.5,
            "purchase": False,
        },
        "stage_seconds": {"base": 2400, "train": 3000, "screen": 600, "adapted": 2200},
        "authorization": {"gpu": None, "training_grant": None},
        "train_rights": "SYNTHETIC test rows",
        **changes,
    }


def test_the_study_holds_the_registered_questions() -> None:
    parts = [s.key.partition("/")[0] for s in STUDY.slots()]
    counts = {p: parts.count(p) for p in b3_run.CONDITIONS}
    assert counts == {
        "screen": 12,
        "retention": 24,
        "closed_book": 96,
        "evidence": 38,
        "taught": 15,
    }
    prompts = [s.prompt for s in STUDY.slots()]
    assert len(set(prompts)) == len(prompts)


def test_taught_questions_have_registered_answers_and_new_words() -> None:
    taught = [c for c in STUDY.cases if c.taught]
    trained = {r.lineage_group for r in fact_corpus.engine_records()}
    wording = {r.engine_setup + " " + r.engine_question for r in fact_corpus.engine_records()}
    assert len({c.cluster for c in taught}) == 7
    for case in taught:
        assert case.problem is not None
        record = case.problem.record
        assert record.lineage_group in trained and case.question not in wording
        assert not fact_records.validate_fact_record(record)
        spec = fact_records.build_instruction_specs(record)[0]
        answer = fact_records._default_native_answer(record, spec)
        reply = {"text": answer, "finish": "eos", "tokens": 9}
        assert checkpoint_screen.grade(case.problem, reply) == "CORRECT", case.question


def test_the_charter_freezes_the_study_and_names_what_is_missing() -> None:
    train = engine_rows()
    charter = load(b3_study.charter(BANK, train, **plan()))
    assert charter["purpose"] == "DEVELOPMENT"
    assert {b.code for b in preflight(charter)} == {"GPU_NOT_AUTHORIZED", "NO_TRAINING_GRANT"}
    (rule,) = [r for r in charter["decisions"] if r["decision"].startswith("FAVOURABLE")]
    assert ["all_closed_book.estimate", ">=", 8 / 96] in rule["when"]
    assert ["human_check.low", ">", 0] in rule["when"]
    assert charter["generation"]["backend"] == "native"


def test_a_question_of_the_study_may_not_be_a_training_prompt() -> None:
    row = {
        "id": "x",
        "lineage": "g",
        "messages": [
            {"role": "user", "content": STUDY.slots()[0].prompt},
            {"role": "assistant", "content": "A"},
        ],
    }
    with pytest.raises(ValueError, match="is a training prompt"):
        b3_study.charter(BANK, engine_rows() + json.dumps(row).encode() + b"\n", **plan())


def test_every_training_row_is_seen_once_per_epoch() -> None:
    updates = student_worker.schedule(300, b3_study.RECIPE)
    assert len(updates) == 3 * 38
    assert sorted(i for epoch, rows in updates if epoch == 0 for i in rows) == list(range(300))
