# ruff: noqa: RUF001 - scientific text uses the typographic minus and multiplication signs
"""Adversarial checks for the native conversational Reason data path (RES-957)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from projects.reason.conversation import core, corpus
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
