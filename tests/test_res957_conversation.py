# ruff: noqa: RUF001 - scientific text uses the typographic minus and multiplication signs
"""Adversarial checks for the native conversational Reason data path (RES-957)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from projects.reason.conversation import core, corpus, elaborate, score
from projects.reason.conversation.baseline import baseline_cases
from projects.reason.conversation.families_a import FAMILIES_A, UNSEEN_A
from projects.reason.conversation.families_b import FAMILIES_B
from projects.reason.conversation.families_dev import FAMILIES_DEV

ALL = {**FAMILIES_A, **UNSEEN_A, **FAMILIES_B, **FAMILIES_DEV}


def test_diagnostic_cohorts_are_separate_balanced_and_verified() -> None:
    train, dev, probe = corpus.diagnostic_train(), corpus.diagnostic_dev(), baseline_cases()
    report = corpus.audit(train, (*dev, *probe))
    assert (len(train), len(dev), len(probe), len(corpus.train_probe())) == (32, 8, 8, 8)
    assert {d: sum(c.domain == d for c in train) for d in range(1, 9)} == dict.fromkeys(
        range(1, 9), 4
    )
    assert report["equations_recomputed"] > 60
    assert {c.id for c in train}.isdisjoint(c.id for c in (*dev, *probe))


@pytest.mark.parametrize("name", ALL)
def test_families_hold_over_many_draws_with_real_counterfactuals(name: str) -> None:
    domain, build = ALL[name]
    redrawn = 0
    for index in range(60):
        key = f"fuzz-{index}"
        base, changed = core.make(name, domain, build, key)
        assert base.item.prompt != changed.item.prompt
        assert base.item.conclusion != changed.item.conclusion or (
            base.item.numbers != changed.item.numbers
        )
        try:
            for case in core._pair(name, domain, build, key, 0):
                core.verify(case)
        except core.FalseEquationError:
            redrawn += 1
    assert redrawn <= 6, "a redraw rate this high points to a wrong formula, not rounding"


def test_equation_checker_rejects_corrupted_solutions() -> None:
    assert core.check_equations("v = −0.35 + 144/80 = 1.45 m/s.") == 1
    for wrong in (
        "v = −0.35 + 144/80 = 2.15 m/s.",
        "J = 690.3 N × 0.24 s = 156.7 N·s.",
        "h = 9.81 × 0.2704 / 8 = 0.232 m.",
        "SD: √(2) × 1.4 = 2.98 cm.",
    ):
        with pytest.raises(core.FalseEquationError):
            core.check_equations(wrong)


def test_verify_rejects_a_solution_that_misses_its_reference() -> None:
    case = corpus.diagnostic_train()[0]
    item = dataclasses.replace(case.item, solution="The impulse is large.")
    with pytest.raises(ValueError, match="solution lacks"):
        core.verify(dataclasses.replace(case, item=item))


def test_audit_rejects_duplicates_and_leaked_training_prompts() -> None:
    train = corpus.diagnostic_train()
    with pytest.raises(ValueError, match="duplicate"):
        corpus.audit(train, (train[0],))
    question = corpus.prior_public_texts()[0]
    copied = dataclasses.replace(train[0], item=dataclasses.replace(train[0].item, prompt=question))
    with pytest.raises(ValueError, match="overlaps"):
        corpus.audit((copied, *train[1:]), ())


def test_remote_files_contain_no_reference_material(tmp_path: Path) -> None:
    corpus.write_diagnostic(tmp_path / "out")
    references = [
        json.loads(line)
        for line in (tmp_path / "out" / "references.jsonl").read_text().splitlines()
    ]
    for name in ("baseline", "train-probe", "dev"):
        text = (tmp_path / "out" / "remote" / f"{name}.jsonl").read_text()
        for line in text.splitlines():
            record = json.loads(line)
            assert set(record) == {"id", "messages"}
            assert [m["role"] for m in record["messages"]] == ["user"]
        assert not any(ref["conclusion"] in text for ref in references)


def test_number_screen_accepts_equivalent_units_only() -> None:
    wanted = core.number("lower", 0.022, "m", 5e-4)
    assert core.number_present("from 2.2 cm upward", wanted)
    assert core.number_present("22 mm", wanted)
    assert not core.number_present("0.022 is wrong; 0.034 m".replace("0.022", "0.220"), wanted)


def _reply(label: str, case: core.Case, text: str, complete: bool = True) -> dict[str, object]:
    return {"label": label, "id": case.id, "text": text, "tokens": 9, "complete": complete}


def test_scoring_needs_reviewer_numbers_completion_and_both_pair_members() -> None:
    cases = corpus.diagnostic_train()[:2]
    refs = [corpus.reference(c) for c in cases]
    outputs = [
        _reply("good", cases[0], cases[0].item.solution),
        _reply("good", cases[1], cases[1].item.solution),
        _reply("cut", cases[0], cases[0].item.solution, complete=False),
        _reply("cut", cases[1], "The impulse is big, so it is fine."),
    ]
    verdicts = [
        {"key": score._key(o), "correct": True, "severe": False, "reason": ""} for o in outputs
    ]
    summary = score.score(outputs, refs, verdicts)["summary"]
    assert (summary["good"]["joint"], summary["good"]["pairs"]) == (2, 1)
    assert (summary["cut"]["joint"], summary["cut"]["pairs"]) == (0, 0)
    with pytest.raises(ValueError, match="exactly one verdict"):
        score.score(outputs, refs, verdicts[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        score.score(outputs[:1], refs, verdicts[:1])


def test_review_packets_do_not_name_the_arm() -> None:
    case = corpus.diagnostic_train()[0]
    outputs = [_reply("train/base", case, "x"), _reply("train/adapter", case, "y")]
    text = json.dumps(score.packets(outputs, [corpus.reference(case)], 1))
    assert "adapter" not in text and "train/" not in text


def test_structural_dev_families_never_train() -> None:
    held_out = {case.family for case in corpus.structural_dev()}
    assert len(held_out) == 16
    assert held_out.isdisjoint((*FAMILIES_A, *UNSEEN_A, *FAMILIES_B))


def test_elaborated_targets_are_screened_and_never_train_on_the_request() -> None:
    case = corpus.diagnostic_train()[0]
    text = case.item.solution + " word" * 120
    good = {"id": case.id, "text": text, "complete": True}
    assert elaborate.problem(case, good) is None
    for bad in (
        {**good, "complete": False},
        {**good, "text": text + " as the outline says"},
        {**good, "text": "word " * 200},
        {**good, "text": text + "\nCheck: 2 + 2 = 5 N."},
    ):
        assert elaborate.problem(case, bad) is not None
    row = elaborate.training_row(case, text)
    assert row["messages"][0]["content"] == case.item.prompt


def test_latex_arithmetic_is_recomputed() -> None:
    good = r"\[ v = -0.35 + \frac{144}{80} = 1.45 \, \text{m/s} \]"
    assert core.check_equations(elaborate.plain(good)) == 1
    with pytest.raises(core.FalseEquationError):
        core.check_equations(elaborate.plain(good.replace("1.45", "1.73")))


def test_only_bound_and_screened_targets_are_admitted() -> None:
    case = corpus.diagnostic_train()[0]

    def target(answer: str, **change: str) -> dict[str, Any]:
        question = case.item.prompt
        digests = {
            "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
            "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
        }
        return {
            "id": case.id,
            "question": question,
            "answer": answer,
            "provenance": digests,
        } | change

    good = case.item.solution + " word" * 120
    assert elaborate.admit([case], [target(good)]) == [elaborate.training_row(case, good)]
    for bad in (
        [],
        [target(good), target(good)],
        [target(good, question="Another question?")],
        [target(good) | {"answer": good + " edited"}],
        [target(good + " Check: 2 + 2 = 5 N.")],
    ):
        with pytest.raises(ValueError):
            elaborate.admit([case], bad)
