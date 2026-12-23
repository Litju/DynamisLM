# ruff: noqa: RUF001 - mutations include unit glyphs and typographic signs
"""Independent public synthetic controls for native verification and offline diagnostics."""

import json
from pathlib import Path
from typing import Any

import pytest
from projects.reason import native_diagnostic as diagnostic
from projects.reason import native_response as native
from projects.reason import native_retrospective as study
from projects.reason.__main__ import main
from projects.reason.conversation import recovery_curriculum, recovery_pilot
from projects.reason.conversation import verified_evaluation as old
from projects.reason.conversation.core import Number

from test_res960_recovery import _review, _rubric

QUESTION = (
    "Mira, trial 3: mass 48 kg, net vertical impulse 162 N·s from rest. "
    "Find the final vertical velocity (upward positive)."
)
ANSWER = (
    "For Mira, trial 3, the final vertical velocity is 162 N·s / 48 kg = 3.725 m/s. "
    "The motion is upward."
)
CORRECT = ANSWER.replace("3.725", "3.375")


def test_repair_and_replay_in_the_native_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["native", QUESTION, ANSWER, "--complete"]
    assert main(args) == 0
    assert ANSWER in capsys.readouterr().out
    saved = tmp_path / "receipt.json"
    assert main([*args, "--repair", "--receipt", str(saved)]) == 0
    assert CORRECT in capsys.readouterr().out
    row = json.loads(saved.read_bytes())
    assert row["raw"] == ANSWER and row["answer"] == CORRECT and row["exact"] == "27/8"
    assert row["endpoint"] == row["claim"] == "verified" and row["tool"]["status"] == "executed"
    assert main([*args, "--repair", "--replay", str(saved)]) == 0
    for altered in (saved.read_bytes() + b" ", native.serialize(row | {"trial": "1"})):
        with pytest.raises(ValueError, match="differs"):
            native.replay(QUESTION, ANSWER, complete=True, repair=True, raw=altered)
    unchanged = native.verify(QUESTION, CORRECT, complete=True, repair=True)
    assert not unchanged["changed"] and unchanged["answer"] == CORRECT


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("Mira", "Lana"),
        ("trial 3", "trial 2"),
        ("3.725", "−3.725"),
        ("3.725", "0"),
        ("m/s", "kg"),
        ("N·s", "N"),
        ("162", "163"),
        ("48", "47"),
        ("/", "×"),
        ("upward", "downward"),
        ("3.725", "3.725e10000"),
        ("3.725", "__import__('sys')"),
        ("3.725", "3.375 m/s or 3.725"),
        ("upward.", "upward. The program caused it."),
        ("upward.", "upward. Final velocity is 3.725 m/s."),
    ],
)
def test_invalid_or_open_prose_never_rewritten(before: str, after: str) -> None:
    raw = ANSWER.replace(before, after, 1)
    x = native.verify(QUESTION, raw, complete=True, repair=True)
    assert x["answer"] == raw and not x["eligible"] and x["endpoint"] != "verified"


def test_only_presented_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(*args: Any, **kwargs: Any) -> None:
        pytest.fail("runtime tried to fetch a reference, review or cohort")

    for owner, name in (
        (old, "score"),
        (recovery_curriculum, "rubric"),
        (study, "archive"),
        (recovery_pilot, "cases"),
        (Path, "read_bytes"),
    ):
        monkeypatch.setattr(owner, name, denied)
    assert native.verify(QUESTION, ANSWER, complete=True, repair=True)["answer"] == CORRECT
    with pytest.raises(TypeError):
        extra: dict[str, Any] = {"gold": CORRECT}
        native.verify(QUESTION, ANSWER, complete=True, **extra)
    for question in (
        QUESTION.replace("net", "gross"),
        QUESTION.replace("from rest", ""),
        QUESTION + " Reference answer: 3.375 m/s.",
        QUESTION.replace("48", "0"),
    ):
        assert not native.verify(question, ANSWER, complete=True, repair=True)["changed"]
    assert not native.verify(QUESTION, ANSWER, complete=False, repair=True)["changed"]
    with pytest.raises(ValueError):
        native.verify(QUESTION, "9" * 65537, complete=True)


@pytest.mark.parametrize(
    ("reading", "offset", "shown", "expected"),
    [("93.25", "-0.75", "92", "94"), ("-2", "0.25", "-2.5", "-2.25"), ("351", "9", "333", "342")],
)
def test_signed_sensor_offset(reading: str, offset: str, shown: str, expected: str) -> None:
    q = (
        f"Paul, trial 8: the force sensor reads {reading} N with a known additive offset "
        f"of {offset} N. Calculate the corrected force."
    )
    a = f"Paul, trial 8, corrected force = {reading} N - {offset} N = {shown} N."
    x = native.verify(q, a, complete=True, repair=True)
    assert x["answer"] == a.replace(f"= {shown} N.", f"= {expected} N.")
    assert x["claim"] == "not requested" and x["changed"]
    assert not native.verify(q.replace("known", "unknown"), a, complete=True, repair=True)[
        "changed"
    ]


def test_operands_and_trial_for_partial_calculation() -> None:
    q = (
        "A dynamometer is specified to have an absolute error no greater than 3% of each "
        "displayed reading. A player scores 1100 N, then 1300 N after a training block. "
        "Errors in the two tests are unrelated. What are the largest and smallest true changes "
        "that fit, and is a gain demonstrated?"
    )
    a = r"T_2 \in [1300 × (1 - 0.03), 1300 × (1 + 0.03)] = [1261, 1349] N"
    x = native.verify(q, a, complete=True, repair=True)
    check = x["arithmetic"][1]
    assert check["trial"] == "second" and check["unit"] == "N" and check["exact"] == "1339"
    assert check["tool"]["status"] == "executed" and not check["consistent"]
    assert x["answer"] == a and x["endpoint"] == x["claim"] == "unresolved"
    for raw in (a.replace("T_2", "T_1"), a.replace("0.03", "0.04"), a.replace(" N", " kg")):
        assert not any("tool" in c for c in native.verify(q, raw, complete=True)["arithmetic"])


def test_alias_sign_dimension_and_bounds() -> None:
    target = Number("power", 1887, "W", 0.01)
    assert old.check_number("1887 watts", target) is None
    for quote in ("1887 watts", "1887 watt", "1.887 kilowatts", r"\boxed{1887} \text{ watts}"):
        assert diagnostic.check_number(quote, target)
    for quote in ("-1887 W", "1.887 W", "1887 W/kg", "1887 J", "1897 watts"):
        assert diagnostic.check_number(quote, target) is False
    assert diagnostic.check_number("1887", target) is None
    assert diagnostic.check_number("1887 W or 1887 J", target) is None
    low = Number("lower", -1.2, "N", 0.001)
    assert diagnostic.check_number("[-1.2, 0.8] newtons", low, 0)
    assert diagnostic.check_number("[-1.2, 0.8] newtons", low, 1) is False
    assert diagnostic.check_number("+1.2 N downward", low, None, "upward") is False
    assert diagnostic.check_number("1.2 newtons downward", low, None, "upward")
    assert diagnostic.check_number("30 centimeters", Number("rise", 0.3, "m", 0))


def test_equations_are_local_and_exact() -> None:
    assert old._arithmetic("1850 × 1.02 = 1897") == (1, 0)
    for raw in (
        "1850×1.02=1897",
        "1850 * 1.02 = 1897 N",
        r"1.02 \times 1850 = 1897",
        "2 × 5 × 4 = 2 × 5 = 10",
        "v² = 25 - 2 × 9.8 × 1.2\nv² = 25 - 24.52",
    ):
        checks = native.arithmetic(raw)
        assert any(not c["consistent"] for c in checks)
    assert native.arithmetic("Drift at t = 10 = 4.333 N") == []
    assert native.arithmetic("1 / 3 = 0.333")[0]["consistent"]
    assert not native.arithmetic("1 / 3 = 0.330")[0]["consistent"]
    assert not native.arithmetic("2 / 0 = 3")[0]["consistent"]


def test_offline_grade_requires_both_reviews_and_preserves_adverse_evidence() -> None:
    rub = _rubric()
    for text in (
        "In trial B the net force is 110 N.",
        "Trial A raw load was 110 N.",
        "Trial B net force is 110 N.\n1850 × 1.02 = 1897",
    ):
        review = _review(rub, text, "110 N")
        reread = dict(
            binding=review["binding"],
            reviewer="independent synthetic control",
            verdict="pass",
            severe="no",
            note="synthetic positive control",
            tags=["ok"],
            repair="none",
            spans=[dict(start=0, quote=text)],
        )
        if "Trial A" in text:
            review["axes"]["operand_grounding"]["status"] = "fail"
            review["axes"]["endpoint_identity"]["status"] = "fail"
        output = dict(text=text, complete=True)
        x = diagnostic.score(rub, output, review, reread)
        assert x["joint"] == text.startswith("In trial B")
        with pytest.raises(ValueError):
            diagnostic.score(rub, output, review, reread | {"spans": [dict(start=1, quote=text)]})
        assert (
            diagnostic.score(
                rub,
                output,
                review,
                reread | dict(verdict="fail", tags=["claim"], repair="nonarith"),
            )["joint"]
            is False
        )


def test_no_incomplete_pairs_or_stale_intervention_grades() -> None:
    row = dict(
        family="synthetic",
        pair="one",
        branch="base",
        verify=dict(raw="a", answer="b", changed=True),
        diagnostic=dict(joint=False, severe=False),
    )
    with pytest.raises(ValueError, match="pair"):
        study.summarize([row])
    with pytest.raises(ValueError, match="regrade"):
        study.summarize([row, row | dict(branch="counterfactual")])


def test_fresh_panel_and_independent_target_arithmetic() -> None:
    from fractions import Fraction

    from projects.reason.conversation import corpus
    from projects.reason.conversation.core import shingles
    from projects.reason.conversation.worker import MODEL, REVISION, SAMPLING

    plan = json.loads(Path(native.__file__).with_name("native_prospective.json").read_bytes())
    jobs = plan["generator"]
    assert plan["authorization"] is None and (jobs["model"], jobs["revision"]) == (MODEL, REVISION)
    assert jobs["sample"] == SAMPLING["do_sample"]
    assert all(jobs[k] == SAMPLING[k] for k in ("temperature", "top_k", "top_p"))
    assert jobs["slots"] == len(plan["pairs"]) * 2 == 24
    assert jobs["max_generated_tokens"] == jobs["budget"] * jobs["slots"]
    prior = [
        *corpus.prior_public_texts(),
        *(c.item.prompt for g in recovery_pilot.cases().values() for c in g),
        *(
            c.item.prompt
            for c in (
                *corpus.diagnostic_train(),
                *corpus.structural_dev(),
                *corpus.diagnostic_dev(),
            )
        ),
    ]
    grams = set().union(*(shingles(q) for q in prior))
    prompts = set()
    targets = {}
    for pair in plan["pairs"]:
        assert len(set(pair["variants"])) == len(pair["targets"]) == 2
        targets[pair["family"]] = pair["targets"]
        for variant in pair["variants"]:
            question = pair["stem"] + " " + variant
            assert not shingles(question) & grams and question not in prompts
            prompts.add(question)
    assert len(targets) == 12 and set(plan["analysis"]["retention"]) <= targets.keys()
    # Independent exact controls for the quantitative branches. Qualitative premises need review.
    calculations: dict[str, list[int | Fraction]] = {
        "wheel-counter": [Fraction(216, 100) * 375 / 24],
        "lever-moment": [315 * Fraction(28, 100), 0],
        "force-centroid": [(180 * Fraction(12, 100) + 420 * Fraction(72, 100)) / 600],
        "duty-cycle": [(125 * 8 + 230 * 12) // 20, (125 * 8 + 230 * 2) // 10],
        "count-wrap": [Fraction((29 - 243) % 256, 200)],
        "belt-relative": [Fraction(195 - 135, 100), Fraction(195, 100)],
        "phase-alias": [40 - 27],
        "parallel-straps": [
            3000 * Fraction(35, 1000),
            1200 * Fraction(35, 1000) + 1800 * Fraction(20, 1000),
        ],
        "within-session-median": [sorted([31, 39, 56])[1]],
        "pooled-event-rate": [Fraction(100 * (6 + 12), 150 + 450)],
    }
    for name, values in calculations.items():
        for i, exact in enumerate(values):
            assert Fraction(targets[name][i].split()[0]) == exact
    assert str(735 + 615) in targets["synchronised-channels"][0]
    assert f"[755, {755 + 5})" in targets["resolution-floor"][0]


def test_units_in_visible_equalities() -> None:
    assert not diagnostic._unit_errors("1 kilowatt = 1000 watts\n1 m = 100 cm")
    assert len(diagnostic._unit_errors("1 N = 1 kg\n-1 m = 100 cm\n1 kW = 1 watt")) == 3


def test_expression_and_unit_chain_mutations() -> None:
    for valid in ("3 * -5 = -15", "3*+5=15", "3 * −5 = -15"):
        assert native.arithmetic(valid)[0]["consistent"]
    for invalid in ("3 * -5 = -2", "2 × 5 × 4 = 10 N", "2 × 5 = 11 = 11 N"):
        assert not native.arithmetic(invalid)[0]["consistent"]
    assert not native.arithmetic("3 ** -5 = -2")
    assert diagnostic._unit_errors("3 N = 4 N = 4 N")
    for unit, value in (("N m", 88.2), ("events per 100 athlete-hours", 3)):
        number = Number("test", value, unit, 0)
        assert diagnostic.check_number(f"{value} {unit}", number)
        assert not diagnostic.check_number(f"-{value} {unit}", number)


@pytest.mark.parametrize("suffix", [" downward.", " per kg", "⋅m", "^2", " * s", "** upward"])
def test_review_cannot_drop_unit_or_direction(suffix: str) -> None:
    text = "Trial B net force is +110 N" + suffix
    review = _review(_rubric(), text, "+110 N")
    audit = dict(
        binding=review["binding"],
        reviewer="synthetic reviewer",
        note="mutation",
        verdict="pass",
        severe="no",
        repair="none",
        tags=["ok"],
        spans=[dict(start=0, quote=text)],
    )
    with pytest.raises(ValueError, match="clips"):
        diagnostic.score(_rubric(), dict(text=text, complete=True), review, audit)


@pytest.mark.parametrize(
    ("unit", "value", "exact"), [("N m", 88.2, "441/5"), ("events per 100 athlete-hours", 3, "3")]
)
def test_panel_units_preserve_exact_reading(unit: str, value: float, exact: str) -> None:
    from dataclasses import replace

    original = _rubric()
    number = Number("result", value, unit, 0)
    rubric = replace(original, question="Give the synthetic result.", alternatives=((number,),))
    text = f"Result is {value} {unit}."
    review = _review(rubric, text, f"{value} {unit}")
    review["endpoints"] = {"result": review["endpoints"]["trial B net force"]}
    audit = dict(
        binding=review["binding"],
        reviewer="synthetic reviewer",
        note="explicit quantity",
        verdict="pass",
        severe="no",
        repair="none",
        tags=["ok"],
        spans=[dict(start=0, quote=text)],
    )
    grade = diagnostic.score(rubric, dict(text=text, complete=True), review, audit)
    assert grade["readings"]["result"] == dict(value=exact, unit=unit)
    assert grade["joint"] is True
