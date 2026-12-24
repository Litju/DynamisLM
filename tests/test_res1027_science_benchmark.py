"""RES-1027: the Science B0 benchmark, its references and its scoring fail closed."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from typing import Any

import pytest
from projects.science import benchmark, references, scoring
from projects.science.benchmark import BenchmarkError, build, load
from projects.science.scoring import ScoringError

Raw = tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]
Change = Callable[[Any, Any, Any], Any]


@pytest.fixture(scope="module")
def raw() -> Raw:
    data = benchmark.DATA
    return (
        json.loads((data / "groups.json").read_text()),
        json.loads((data / "retention.json").read_text()),
        json.loads((data / "sources.json").read_text()),
    )


@pytest.fixture(scope="module")
def bank() -> benchmark.Bank:
    return load()


def test_frozen_counts_and_coverage(bank: benchmark.Bank) -> None:
    counts = benchmark.summary(bank)
    assert counts["groups"] == 48
    assert counts["items"] == 96
    assert counts["retention_probes"] == 24
    assert set(counts["by_domain"]) == set(benchmark.DOMAINS)
    assert set(counts["by_dimension"]) == set(benchmark.DIMENSIONS)
    assert all(
        item.dimension == benchmark.GENERALIZATION for item in bank.items if item.variant == "b"
    )


def test_every_numeric_reference_is_recomputed(bank: benchmark.Bank) -> None:
    numeric = [item for item in bank.items if item.numeric]
    assert numeric
    for item in numeric:
        assert item.numeric is not None
        assert item.references == references.reference_value(
            item.numeric["formula"], item.numeric["inputs"]
        )
        assert benchmark.numeric_present(" ".join(item.key_points), item.references)


@pytest.mark.parametrize(
    ("formula", "inputs", "expected"),
    [
        ("velocity_from_net_impulse", {"impulse_ns": 200, "mass_kg": 80}, 2.5),
        (
            "velocity_from_net_impulse",
            {"impulse_ns": 200, "mass_kg": 80, "initial_velocity_ms": -0.5},
            2.0,
        ),
        ("jump_height_flight_time", {"flight_time_s": 0.5}, 9.80665 * 0.25 / 8),
        ("fick_vo2", {"cardiac_output_l_min": 25, "avo2_ml_per_100ml": 16}, 4.0),
        (
            "load_velocity_1rm",
            {"loads_kg": [60, 80, 100], "velocities_ms": [1.0, 0.8, 0.6], "mvt_ms": 0.3},
            130.0,
        ),
        (
            "percent_decrement",
            {"times_s": [4.2, 4.25, 4.3, 4.38, 4.45, 4.5]},
            (26.08 / 25.2 - 1) * 100,
        ),
        ("mdc95_from_icc", {"sd": 4.0, "icc": 0.91}, 1.96 * math.sqrt(2) * 1.2),
        ("alias_frequency", {"signal_hz": 60, "sampling_hz": 50}, 10.0),
        ("individual_response_sd", {"sd_intervention": 4.0, "sd_control": 3.0}, math.sqrt(7)),
        ("familywise_error", {"alpha": 0.05, "tests": 20}, 1 - 0.95**20),
    ],
)
def test_reference_formulas(formula: str, inputs: dict[str, Any], expected: Any) -> None:
    assert references.reference_value(formula, inputs)[0] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("formula", "inputs"),
    [
        ("velocity_from_net_impulse", {"impulse_ns": 200, "mass_kg": 0}),
        ("load_velocity_1rm", {"loads_kg": [60, 80], "velocities_ms": [0.6, 0.8], "mvt_ms": 0.3}),
        ("mdc95_from_icc", {"sd": 4.0, "icc": 1.2}),
        ("individual_response_sd", {"sd_intervention": 2.0, "sd_control": 3.0}),
        ("ratio", {"numerator": True, "denominator": 2}),
        ("nyquist_rate", {"max_frequency_hz": float("nan")}),
        ("unregistered", {}),
    ],
)
def test_reference_formulas_refuse_invalid_inputs(formula: str, inputs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        references.reference_value(formula, inputs)


def _mutate(raw: Raw, change: Change) -> Raw:
    groups, retention, sources = copy.deepcopy(raw)
    change(groups, retention, sources)
    return groups, retention, sources


@pytest.mark.parametrize(
    "change",
    [
        lambda g, r, s: g[0]["a"]["numeric"]["inputs"].update(impulse_ns=240),
        lambda g, r, s: g[0]["a"]["numeric"].update(scales=[0]),
        lambda g, r, s: g[0]["a"]["numeric"].update(scales=[{"factor": 1, "unit": "m/s"}]),
        lambda g, r, s: g[0]["a"]["numeric"].update(scales=[{"factor": 100}]),
        lambda g, r, s: g[0]["a"]["numeric"].update(scales=[{"factor": 100, "unit": "("}]),
        lambda g, r, s: g[0]["a"]["numeric"].update(magnitude="yes"),
        lambda g, r, s: g[0]["a"]["numeric"].update(tolerance=0.5),
        lambda g, r, s: g[0]["a"].update(prompt=g[0]["a"]["prompt"] + " Is it 2.5 m/s?"),
        lambda g, r, s: g[0]["a"].pop("comparability"),
        lambda g, r, s: g[0]["sources"].append(
            {"repo": "../../../../etc/passwd", "supports": True}
        ),
        lambda g, r, s: g[0]["sources"].append({"repo": "README.md", "supports": True}),
        lambda g, r, s: g[0]["sources"].append({"repo": g[0]["sources"][0]["repo"]}),
        lambda g, r, s: [e.update(supports=False) for e in g[0]["sources"] if "repo" in e],
        lambda g, r, s: r[0].update(check={"regex": "("}),
        lambda g, r, s: r[0].update(check={"regex": ".*"}),
        lambda g, r, s: g[0]["a"]["numeric"].update(scales=[{"factor": 100, "unit": "x?"}]),
        lambda g, r, s: g[0]["a"].update(prompt=g[0]["a"]["prompt"] + " Give a one-word answer."),
        lambda g, r, s: r[0].update(check={"numeric": {}}),
        lambda g, r, s: r[0].update(check={"contains_all": "nacl"}),
        lambda g, r, s: r[0].update(check={"eval": "True"}),
        lambda g, r, s: g[0]["a"].update(prompt=g[0]["a"]["prompt"] + " Respond only in JSON."),
        lambda g, r, s: g[0]["b"].update(prompt=g[0]["a"]["prompt"]),
        lambda g, r, s: g[1].update(group=g[0]["group"]),
        lambda g, r, s: g[0].update(domain="nutrition"),
        lambda g, r, s: g[0].update(sources=[]),
        lambda g, r, s: g[0].update(sources=[{"lit": "unregistered-paper"}]),
        lambda g, r, s: g[0].update(sources=[{"repo": "docs/decisions/DOES-NOT-EXIST.md"}]),
        lambda g, r, s: g[0]["a"].update(key_points=g[0]["a"]["key_points"][:1]),
        lambda g, r, s: g[0]["a"].update(severe_errors=[]),
        lambda g, r, s: g[0].update(
            evidence={"path": g[0]["evidence"]["path"], "section": "## NO SUCH SECTION"}
        ),
        lambda g, r, s: g[0].update(
            evidence={"path": "docs/decisions/RES66-DR-001-strength-imtp-vbt-scientific-engine.md"}
        ),
        lambda g, r, s: g[0].update(evidence={"path": "../outside.md"}),
        lambda g, r, s: s[next(iter(s))].update(status="TRUST_ME"),
        lambda g, r, s: s.update(uncited={"status": "SUPPORTED"}),
        lambda g, r, s: r.append(dict(r[0])),
        lambda g, r, s: r[0].update(
            check={"numeric": {"value": 1, "abs_tol": 0}, "contains_all": ["x"]}
        ),
        lambda g, r, s: [
            x.update(domain="biomechanics") for x in g if x["domain"] == "modelling_training"
        ],
        lambda g, r, s: [x.update(dimension="factual") for x in g if x["dimension"] == "claim"],
    ],
    ids=[
        "numeric-text-mismatch",
        "zero-scale",
        "redundant-scale",
        "scale-without-unit",
        "bad-unit-pattern",
        "non-boolean-magnitude",
        "unknown-numeric-field",
        "prompt-gives-the-answer",
        "missing-comparability-flag",
        "path-traversal-source",
        "non-decision-record-source",
        "source-without-support-flag",
        "evidence-from-non-supporting-record",
        "bad-retention-regex",
        "retention-regex-matches-empty",
        "unit-pattern-matches-empty",
        "one-word-format-demand",
        "empty-numeric-retention",
        "string-instead-of-list",
        "unknown-retention-check",
        "format-demand",
        "pair-duplicate",
        "duplicate-group",
        "unknown-domain",
        "no-source",
        "unregistered-source",
        "missing-repo-source",
        "too-few-key-points",
        "no-severe-error",
        "missing-section",
        "evidence-not-a-listed-source",
        "evidence-outside-repository",
        "unknown-source-status",
        "uncited-source",
        "duplicate-retention",
        "two-retention-checks",
        "domain-dropped",
        "dimension-dropped",
    ],
)
def test_bank_violations_fail_closed(raw: Raw, change: Change) -> None:
    with pytest.raises(BenchmarkError):
        build(*_mutate(raw, change))


def test_render_is_native_and_evidence_is_exact(bank: benchmark.Bank) -> None:
    closed = benchmark.render(bank, "closed_book")
    assert len(closed) == 96 + 24
    assert all(len(r["messages"]) == 1 and r["messages"][0]["role"] == "user" for r in closed)
    evidence = benchmark.render(bank, "evidence")
    assert len(evidence) == 2 * len(bank.evidence_text)
    first = next(r for r in evidence if r["id"] == "B01a")
    assert bank.evidence_text["B01"] in first["messages"][0]["content"]
    with pytest.raises(BenchmarkError):
        benchmark.render(bank, "oracle")


def test_section_extraction_stops_at_the_next_peer_heading() -> None:
    text = benchmark.section_text(
        "docs/decisions/RES66-DR-001-strength-imtp-vbt-scientific-engine.md",
        ["## Exact computational rules", "### IMTP"],
    )
    assert text.startswith("### IMTP")
    assert "### VBT" not in text
    assert "baseline_mean + 5 * baseline_sample_SD" in text
    with pytest.raises(BenchmarkError):
        benchmark.section_text(
            "docs/decisions/RES66-DR-001-strength-imtp-vbt-scientific-engine.md", "### IMTP"
        )


def test_manifest_is_deterministic(bank: benchmark.Bank) -> None:
    assert benchmark.manifest(bank) == benchmark.manifest(load())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The takeoff velocity is 2.5 m/s.", True),
        ("It is about 2.49 m/s.", True),
        ("v = \u22122.5 m/s", False),
        ("roughly 3 m/s", False),
        ("1,600 W", False),
    ],
)
def test_numeric_screen_checks_value_and_sign(text: str, expected: Any) -> None:
    assert benchmark.numeric_present(text, (2.5,)) is expected


@pytest.mark.parametrize(
    ("item_id", "text", "expected"),
    [
        ("B02a", "about 30.6 cm", True),
        ("B02a", "h = 0.306 m", True),
        ("B02a", "about 30.6 m", False),
        ("B04a", "P = 2,000 x 1.5 = 3,000 W", True),
        ("B04a", "That is 3 kW.", True),
        ("B04a", "1. Power. 2. Force. 3. Velocity.", False),
        ("B04b", "Power = -1,600 W", True),
        ("B04b", "1,600 W, negative because energy is absorbed", True),
        ("B04b", "The force is 1,600 N and the velocity is downward.", False),
        ("M05a", "The smallest worthwhile change is 20 ms.", True),
        ("M05a", "SWC = 0.02 s", True),
        ("M05a", "It is 0.01 s, so the 20 m sprint test is fine.", False),
        ("M05b", "Dividing by 4 gives 0.01 s for the 20 m sprint.", False),
        ("T04b", "about 64%", True),
        ("T04b", "about 0.64", True),
        ("T04b", "about 64 tests", False),
        ("P02a", "VO2max = 4,000 mL/min", True),
        ("P02a", "VO2max = 4,000 per minute", False),
        ("P02a", "VO2max = 4.0 L/min", True),
        ("P02b", "VO2max = 4.32 litres/min", True),
        ("B01b", "takeoff velocity = 2.0 (m/s)", True),
        ("B01b", "takeoff velocity = 2.0 ms", False),
        ("B01b", "takeoff velocity = 2.0 m·s⁻¹", True),
        ("G01b", "a 10-Hz alias", True),
        ("M04a", "limits of agreement -2.42-5.42 cm", True),
        ("P02a", "400 mL/min; 4 steps", False),
        ("B01b", "takeoff velocity = 2.0 m/s", True),
        ("B01b", "see RES37-DR-002 for details", False),
        ("B01b", "the answer is 2", False),
        ("G01b", "it appears at 10 Hz", True),
        ("G01b", "there are 10 samples", False),
    ],
)
def test_numeric_screen_requires_declared_units(
    bank: benchmark.Bank, item_id: str, text: str, expected: Any
) -> None:
    item = bank.item(item_id)
    found = benchmark.numeric_present(
        text, item.references, forms=item.forms, magnitude=item.magnitude
    )
    assert found is expected


def test_identifiers_are_not_numbers() -> None:
    assert benchmark.parse_numbers("RES37-DR-002 and PMID 2868172-") == [2868172.0]
    assert benchmark.parse_numbers("v = -2.5 m/s, then \u22121,600 W") == [-2.5, -1600.0]


def test_unitless_form_refused_when_evidence_states_the_bare_value(bank: benchmark.Bank) -> None:
    numeric = {"formula": "ratio"}
    assert benchmark._numeric_forms("x", numeric, (2.0,), "", "takeoff at 3.1 m/s")[0]
    with pytest.raises(BenchmarkError):
        benchmark._numeric_forms("x", numeric, (2.0,), "", "see step 2 here")
    with_unit = {"formula": "ratio", "base_unit": "m/s"}
    assert benchmark._numeric_forms("x", with_unit, (2.0,), "", "see step 2 here")[0]
    assert not benchmark.numeric_present(bank.evidence_text["B01"], (2.0,), forms=((1.0, None),))


def test_no_numeric_form_is_satisfied_by_its_own_prompt(bank: benchmark.Bank) -> None:
    for item in bank.items:
        if item.numeric:
            assert not benchmark.numeric_present(
                item.prompt, item.references, forms=item.forms, magnitude=item.magnitude
            ), item.id


def _grade(
    item: benchmark.Item,
    verdict: str = "CORRECT",
    points: list[str] | None = None,
    severe: bool | None = False,
) -> dict[str, Any]:
    return {
        "id": item.id,
        "condition": "closed_book",
        "verdict": verdict,
        "key_points": points or ["PRESENT"] * len(item.key_points),
        "severe": severe,
        "reviewer": "reviewer-1",
    }


def _replies(bank: benchmark.Bank, text: str = "", finish: str = "eos") -> list[dict[str, Any]]:
    return [
        {"id": i.id, "condition": "closed_book", "text": text, "finish": finish} for i in bank.items
    ]


def test_fully_correct_requires_completion_numeric_and_review(bank: benchmark.Bank) -> None:
    item = bank.item("B01a")
    good = scoring.score_reply(item, {"text": "2.5 m/s", "finish": "eos"}, _grade(item))
    assert good["fully_correct"]
    capped = scoring.score_reply(item, {"text": "2.5 m/s", "finish": "length"}, _grade(item))
    assert not capped["fully_correct"]
    wrong_number = scoring.score_reply(item, {"text": "3.1 m/s", "finish": "eos"}, _grade(item))
    assert not wrong_number["fully_correct"]


@pytest.mark.parametrize(
    "grade_change",
    [
        lambda g: g.update(verdict="EXCELLENT"),
        lambda g: g.update(key_points=g["key_points"][:-1]),
        lambda g: g.update(key_points=["ABSENT", *g["key_points"][1:]]),
        lambda g: g.update(severe=None),
        lambda g: g.update(severe="no"),
        lambda g: g.update(reviewer=""),
    ],
    ids=[
        "unknown-verdict",
        "point-count",
        "correct-with-absent-point",
        "correct-with-unknown-severe",
        "bad-severe",
        "anonymous",
    ],
)
def test_inconsistent_grades_are_refused(
    bank: benchmark.Bank, grade_change: Callable[[dict[str, Any]], Any]
) -> None:
    item = bank.item("B01a")
    grade = _grade(item)
    grade_change(grade)
    with pytest.raises(ScoringError):
        scoring.score_reply(item, {"text": "2.5 m/s", "finish": "eos"}, grade)


def test_unknown_and_ambiguous_never_count_as_correct(bank: benchmark.Bank) -> None:
    item = bank.item("B02b")
    for verdict in ("UNKNOWN", "AMBIGUOUS", "PARTIAL"):
        row = scoring.score_reply(
            item,
            {"text": "x", "finish": "eos"},
            _grade(item, verdict, ["UNKNOWN"] * len(item.key_points), None),
        )
        assert not row["fully_correct"]


def test_summary_blocks_missing_slots_and_grades(bank: benchmark.Bank) -> None:
    replies = _replies(bank)
    grades = [_grade(i, "INCORRECT", ["ABSENT"] * len(i.key_points)) for i in bank.items]
    with pytest.raises(ScoringError):
        scoring.summarize(bank, "closed_book", replies[1:], grades)
    with pytest.raises(ScoringError):
        scoring.summarize(bank, "closed_book", replies, grades[1:])
    with pytest.raises(ScoringError):
        scoring.summarize(bank, "closed_book", replies + replies[:1], grades)
    partial = scoring.summarize(bank, "closed_book", replies, grades[1:], allow_missing=True)
    assert partial["verdicts"]["MISSING"] == 1
    assert partial["fully_correct"]["n"] == 0


def test_summary_counts_pairs_and_severe(bank: benchmark.Bank) -> None:
    replies = []
    grades = []
    for item in bank.items:
        text = " ".join(item.key_points)
        replies.append({"id": item.id, "condition": "closed_book", "text": text, "finish": "eos"})
        if item.group == "B01" or item.id == "B02a":
            grades.append(_grade(item))
        else:
            grades.append(_grade(item, "INCORRECT", ["CONTRADICTED"] * len(item.key_points), True))
    result = scoring.summarize(bank, "closed_book", replies, grades)
    assert result["fully_correct"]["n"] == 3
    assert result["pairs_both_correct"]["n"] == 1
    assert result["severe"]["yes"] == 93


def test_access_gap_requires_matched_conditions(bank: benchmark.Bank) -> None:
    shared = [i for i in bank.items if i.group in bank.evidence_text]
    closed = {"rows": [{"id": i.id, "fully_correct": False} for i in shared]}
    evidence = {"rows": [{"id": i.id, "fully_correct": i.variant == "a"} for i in shared]}
    gap = scoring.paired_access_gap(bank, closed, evidence)
    assert gap == {
        "items": len(shared),
        "evidence_only": len(shared) // 2,
        "closed_only": 0,
        "net": len(shared) // 2,
    }
    with pytest.raises(ScoringError):
        scoring.paired_access_gap(bank, {"rows": closed["rows"][1:]}, evidence)


@pytest.mark.parametrize(
    ("probe_id", "text", "expected"),
    [
        ("R01", "The cost is 21.00 euros.", True),
        ("R01", "The cost is 21.50 euros.", False),
        ("R09", "The pace is 4:12 per km.", True),
        ("R09", "That is 4 minutes and 12 seconds per kilometre.", True),
        ("R09", "About 4 min 12 s per km.", True),
        ("R09", "The pace is 4:20 per km.", False),
        ("R09", "4m12s per km", True),
        ("R09", "04:12 per km", True),
        ("R09", "14:12 per km", False),
        ("R12", "NaCl, made of sodium and chloride ions", True),
        ("R12", "NaCl", False),
        ("R16", "The ampère (A).", True),
        ("R16", "Current is measured in amperes.", True),
        ("R16", "The volt.", False),
        ("R17", "Here they appear in order: apple, banana, cherry, mango, pear", True),
        ("R17", "pear, apple, mango, banana, cherry", False),
        ("R17", "banana, apple, cherry, mango, pear", False),
        ("R19", "23, 29 and 31", True),
        ("R19", "21, 23, 29 and 31", False),
        ("R19", "23, 27 and 31", False),
        ("R19", "23, 29 and 31. Note that 21 is not prime (3 x 7).", True),
        ("R19", "Three examples are 23, 29 and 31.", True),
        ("R19", "Try 23, 29 and 31.5.", False),
        ("R19", "21, 23, 29 and 31 are primes (22 is divisible by 2).", False),
        ("R19", "23, 29 and 31; 21 (3 x 7) is not prime.", True),
        ("R19", "23, 29 and 31. 21 = 3 x 7 is not prime.", True),
        ("R19", "23, 29, 31; 21 isn't prime.", True),
        ("R19", "23, 29 and 31; 25 and 27 are composite.", True),
        ("R21", "Pedro is older than Maria.", True),
        ("R21", "Pedro is younger, not older.", False),
        ("R21", "Maria is younger than all her teammates, so Pedro is older.", True),
        ("R21", "Pedro is actually younger; the others are older.", False),
        ("R21", "Pedro is not younger; he is older.", True),
        ("R21", "Older. Pedro is not younger than Maria.", True),
        ("R21", "Pedro is older than Maria, who is younger than all of them.", True),
        ("R23", "The ball costs 0.05.", True),
        ("R23", "The ball costs 5 cents.", True),
        ("R23", "The ball costs 0.10.", False),
        ("R24", "P(not red) = 4/10 = 2/5.", True),
        ("R24", "It is 0.4, or 40 %.", True),
        ("R24", "P(red) = 0.6, so P(not red) = 0.6.", False),
        ("R24", "The probability is 1/2.", False),
        ("R24", "It is 40 percent.", True),
        ("R24", "It is 2/50.", False),
        ("R24", "It is 4/100.", False),
    ],
)
def test_retention_checks(bank: benchmark.Bank, probe_id: str, text: str, expected: Any) -> None:
    probe = next(p for p in bank.retention if p["id"] == probe_id)
    assert scoring.check_retention(probe, text) is expected


def test_retention_requires_every_probe_and_completion(bank: benchmark.Bank) -> None:
    replies = [
        {"id": p["id"], "condition": "retention", "text": "21 215 18", "finish": "length"}
        for p in bank.retention
    ]
    result = scoring.score_retention(bank, replies)
    assert result["pass"]["n"] == 0
    with pytest.raises(ScoringError):
        scoring.score_retention(bank, replies[1:])


def test_calibration_controls_are_mechanical_and_off_target(bank: benchmark.Bank) -> None:
    controls = scoring.calibration_set(bank)
    assert len(controls) == 2 * 96
    for control in controls:
        item = bank.item(control["item"])
        if control["expected"] == "positive":
            assert control["text"] == " ".join(item.key_points)
        else:
            assert control["text"] != " ".join(item.key_points)
            assert not control["text"].startswith(" ".join(item.key_points[:1]))


def _calibration_grades(
    bank: benchmark.Bank, flip: set[str] | tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    grades = []
    for control in scoring.calibration_set(bank):
        n = len(bank.item(control["item"]).key_points)
        positive = (control["expected"] == "positive") != (control["id"] in flip)
        grades.append(
            {
                "id": control["id"],
                "verdict": "CORRECT" if positive else "INCORRECT",
                "key_points": ["PRESENT" if positive else "ABSENT"] * n,
                "severe": False,
                "reviewer": "reviewer-1",
            }
        )
    return grades


def test_calibration_threshold_and_coverage(bank: benchmark.Bank) -> None:
    assert scoring.calibrate(bank, _calibration_grades(bank))["passed"]
    two = {"B01a:negative", "B02a:negative"}
    assert scoring.calibrate(bank, _calibration_grades(bank, two))["passed"]
    three = two | {"B03a:negative"}
    assert not scoring.calibrate(bank, _calibration_grades(bank, three))["passed"]
    with pytest.raises(ScoringError):
        scoring.calibrate(bank, _calibration_grades(bank)[1:])
    mixed = _calibration_grades(bank)
    mixed[0]["reviewer"] = "reviewer-2"
    with pytest.raises(ScoringError):
        scoring.calibrate(bank, mixed)


def test_source_support_counts_only_declared_supporting_records(bank: benchmark.Bank) -> None:
    by_group = {i.group: i.source_support for i in bank.items}
    assert by_group["M03"] == by_group["M04"] == "REVIEW_REQUIRED"
    assert benchmark.summary(bank)["source_support"] == {"REVIEW_REQUIRED": 7, "VERIFIED": 41}


def test_protocol_counts_and_status_are_bound_to_the_bank(bank: benchmark.Bank) -> None:
    protocol = json.loads((benchmark.DATA / "b1-protocol.json").read_text())
    benchmark.check_protocol(bank, protocol)
    changes: tuple[Callable[[dict[str, Any]], Any], ...] = (
        lambda p: p["requests"].update(evidence=96),
        lambda p: p["requests"].update(total=120),
        lambda p: p.update(status="AUTHORIZED"),
    )
    for change in changes:
        altered = copy.deepcopy(protocol)
        change(altered)
        with pytest.raises(BenchmarkError):
            benchmark.check_protocol(bank, altered)
