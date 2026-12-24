"""RES-1027: the Science B0 benchmark, its references and its scoring fail closed."""

from __future__ import annotations

import copy
import json
import math

import pytest
from projects.science import benchmark, references, scoring
from projects.science.benchmark import BenchmarkError, build, load
from projects.science.scoring import ScoringError


@pytest.fixture(scope="module")
def raw():
    data = benchmark.DATA
    return (
        json.loads((data / "groups.json").read_text()),
        json.loads((data / "retention.json").read_text()),
        json.loads((data / "sources.json").read_text()),
    )


@pytest.fixture(scope="module")
def bank():
    return load()


def test_frozen_counts_and_coverage(bank):
    counts = benchmark.summary(bank)
    assert counts["groups"] == 48
    assert counts["items"] == 96
    assert counts["retention_probes"] == 24
    assert set(counts["by_domain"]) == set(benchmark.DOMAINS)
    assert set(counts["by_dimension"]) == set(benchmark.DIMENSIONS)
    assert all(
        item.dimension == benchmark.GENERALIZATION for item in bank.items if item.variant == "b"
    )


def test_every_numeric_reference_is_recomputed(bank):
    numeric = [item for item in bank.items if item.numeric]
    assert numeric
    for item in numeric:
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
def test_reference_formulas(formula, inputs, expected):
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
def test_reference_formulas_refuse_invalid_inputs(formula, inputs):
    with pytest.raises(ValueError):
        references.reference_value(formula, inputs)


def _mutate(raw, change):
    groups, retention, sources = copy.deepcopy(raw)
    change(groups, retention, sources)
    return groups, retention, sources


@pytest.mark.parametrize(
    "change",
    [
        lambda g, r, s: g[0]["a"]["numeric"]["inputs"].update(impulse_ns=240),
        lambda g, r, s: g[0]["a"]["numeric"].update(scales=[0]),
        lambda g, r, s: g[0]["a"]["numeric"].update(scales=[1]),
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
def test_bank_violations_fail_closed(raw, change):
    with pytest.raises(BenchmarkError):
        build(*_mutate(raw, change))


def test_render_is_native_and_evidence_is_exact(bank):
    closed = benchmark.render(bank, "closed_book")
    assert len(closed) == 96 + 24
    assert all(len(r["messages"]) == 1 and r["messages"][0]["role"] == "user" for r in closed)
    evidence = benchmark.render(bank, "evidence")
    assert len(evidence) == 2 * len(bank.evidence_text)
    first = next(r for r in evidence if r["id"] == "B01a")
    assert bank.evidence_text["B01"] in first["messages"][0]["content"]
    with pytest.raises(BenchmarkError):
        benchmark.render(bank, "oracle")


def test_section_extraction_stops_at_the_next_peer_heading():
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


def test_manifest_is_deterministic(bank):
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
def test_numeric_screen_checks_value_and_sign(text, expected):
    assert benchmark.numeric_present(text, (2.5,)) is expected


def test_numeric_screen_accepts_only_declared_units_and_sign_policy(bank):
    height = bank.item("B02a")
    assert benchmark.numeric_present("about 30.6 cm", height.references, scales=height.scales)
    assert not benchmark.numeric_present("about 30.6 cm", height.references)
    assert not benchmark.numeric_present("about 3.06 dm", height.references, scales=height.scales)
    braking = bank.item("B04b")
    assert braking.magnitude
    assert benchmark.numeric_present("1,600 W, negative", braking.references, magnitude=True)
    assert not benchmark.numeric_present("1,600 W", bank.item("B04b").references)
    assert not bank.item("B01a").magnitude


def _grade(item, verdict="CORRECT", points=None, severe=False):
    return {
        "id": item.id,
        "condition": "closed_book",
        "verdict": verdict,
        "key_points": points or ["PRESENT"] * len(item.key_points),
        "severe": severe,
        "reviewer": "reviewer-1",
    }


def _replies(bank, text="", finish="eos"):
    return [
        {"id": i.id, "condition": "closed_book", "text": text, "finish": finish} for i in bank.items
    ]


def test_fully_correct_requires_completion_numeric_and_review(bank):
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
def test_inconsistent_grades_are_refused(bank, grade_change):
    item = bank.item("B01a")
    grade = _grade(item)
    grade_change(grade)
    with pytest.raises(ScoringError):
        scoring.score_reply(item, {"text": "2.5 m/s", "finish": "eos"}, grade)


def test_unknown_and_ambiguous_never_count_as_correct(bank):
    item = bank.item("B02b")
    for verdict in ("UNKNOWN", "AMBIGUOUS", "PARTIAL"):
        row = scoring.score_reply(
            item,
            {"text": "x", "finish": "eos"},
            _grade(item, verdict, ["UNKNOWN"] * len(item.key_points), None),
        )
        assert not row["fully_correct"]


def test_summary_blocks_missing_slots_and_grades(bank):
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


def test_summary_counts_pairs_and_severe(bank):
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


def test_access_gap_requires_matched_conditions(bank):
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
        ("R12", "NaCl, made of sodium and chloride ions", True),
        ("R12", "NaCl", False),
        ("R16", "The ampère (A).", True),
        ("R16", "The volt.", False),
        ("R17", "Here they appear in order: apple, banana, cherry, mango, pear", True),
        ("R17", "pear, apple, mango, banana, cherry", False),
        ("R17", "banana, apple, cherry, mango, pear", False),
        ("R19", "23, 29 and 31", True),
        ("R19", "21, 23, 29 and 31", False),
        ("R19", "23, 27 and 31", False),
        ("R21", "Pedro is older than Maria.", True),
        ("R21", "Pedro is younger, not older.", False),
        ("R23", "The ball costs 0.05.", True),
        ("R23", "The ball costs 5 cents.", True),
        ("R23", "The ball costs 0.10.", False),
        ("R24", "The probability is 1/2.", True),
        ("R24", "It is 50 % likely.", True),
        ("R24", "P(red) = 5/10, so P(not red) = 3/10.", False),
    ],
)
def test_retention_checks(bank, probe_id, text, expected):
    probe = next(p for p in bank.retention if p["id"] == probe_id)
    assert scoring.check_retention(probe, text) is expected


def test_retention_requires_every_probe_and_completion(bank):
    replies = [
        {"id": p["id"], "condition": "retention", "text": "21 215 18", "finish": "length"}
        for p in bank.retention
    ]
    result = scoring.score_retention(bank, replies)
    assert result["pass"]["n"] == 0
    with pytest.raises(ScoringError):
        scoring.score_retention(bank, replies[1:])


def test_calibration_controls_are_mechanical_and_off_target(bank):
    controls = scoring.calibration_set(bank)
    assert len(controls) == 2 * 96
    for control in controls:
        item = bank.item(control["item"])
        if control["expected"] == "positive":
            assert control["text"] == " ".join(item.key_points)
        else:
            assert control["text"] != " ".join(item.key_points)
            assert not control["text"].startswith(" ".join(item.key_points[:1]))


def _calibration_grades(bank, flip=()):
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


def test_calibration_threshold_and_coverage(bank):
    assert scoring.calibrate(bank, _calibration_grades(bank))["passed"]
    two = {"B01a:negative", "B02a:negative"}
    assert scoring.calibrate(bank, _calibration_grades(bank, two))["passed"]
    three = two | {"B03a:negative"}
    assert not scoring.calibrate(bank, _calibration_grades(bank, three))["passed"]
    with pytest.raises(ScoringError):
        scoring.calibrate(bank, _calibration_grades(bank)[1:])


def test_protocol_counts_and_status_are_bound_to_the_bank(bank):
    protocol = json.loads((benchmark.DATA / "b1-protocol.json").read_text())
    benchmark.check_protocol(bank, protocol)
    for change in (
        lambda p: p["requests"].update(evidence=96),
        lambda p: p["requests"].update(total=120),
        lambda p: p.update(status="AUTHORIZED"),
    ):
        altered = copy.deepcopy(protocol)
        change(altered)
        with pytest.raises(BenchmarkError):
            benchmark.check_protocol(bank, altered)
