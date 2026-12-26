"""RES-1048 Phase A behavioral tests: F-01, F-02, F-03, and F-08.

Exercises both positive scientific calculations/conversions and adversarial mutations:
wrong dimensions, reversed signs, corrupted intervals, swapped subjects/trials,
question-laundered numbers, unsupported integers, fabricated operands, plausible wrong
calculations, versioned JATS v2 formula/table/list/rights extraction, and strict B0
endpoint verification.
"""

from __future__ import annotations

import pytest
from projects.science import b2_corpus, b2_raw, benchmark, endpoints, quantities, scoring


def test_f02_strict_equations_enforce_dimensions_and_signs_with_scalar_constants() -> None:
    """Dimensionless constants (0.5, 2, 8, 1.96) preserve dimensional checks in strict mode."""
    valid = (
        "9.81 m/s^2 * (0.50 s)^2 / 8 = 0.3066 m",
        "9.81 m/s^2 * (0.50 s)^2 / 8 = 30.66 cm",
        "0.5 * 80 kg * (3.0 m/s)^2 = 360 J",
        "(20 m + 10 m) / 2 = 15 m",
        "2 * 50 Hz = 100 Hz",
        "1.96 * sqrt(2) * 1.2 cm = 3.33 cm",
        "-200 N*s / 80 kg = -2.5 m/s",
    )
    for expr in valid:
        checked = quantities.equations_strict(expr)
        assert len(checked) == 1, expr
        assert checked[0].holds is True, (expr, checked[0])

    wrong_dim = (
        "9.81 m/s^2 * (0.50 s)^2 / 8 = 0.3066 N",
        "0.5 * 80 kg * (3.0 m/s)^2 = 360 s",
        "(20 m + 10 m) / 2 = 15 kg",
        "2 * 50 Hz = 100 J",
        "9.81 m/s^2 * 0.5^2 / 8 = 0.307 m",
        "304 s = 304 J",
    )
    for expr in wrong_dim:
        checked = quantities.equations_strict(expr)
        assert len(checked) == 1, expr
        assert checked[0].holds is False
        assert checked[0].reason == "dimension", (expr, checked[0])

    # Adding scalar to united quantity raises MismatchError -> adds unlike quantities
    unlike = quantities.equations_strict("20 m + 2 = 22 m")
    assert len(unlike) == 1
    assert unlike[0].holds is False
    assert unlike[0].reason == "adds unlike quantities"

    # Reversed sign fails with reason='sign'
    flipped = quantities.equations_strict("-200 N*s / 80 kg = 2.5 m/s")
    assert len(flipped) == 1
    assert flipped[0].holds is False
    assert flipped[0].reason == "sign"


def test_f01_provenance_blocks_question_laundering_unit_sign_interval_and_integers() -> None:
    """Verify all four confirmed RES-1029 Pilot 2 errors and integer/question loopholes fail."""
    evidence = (
        "Twelve trained participants completed a single-leg knee-extension test with tolerable "
        "durations of 304 to 847 s, and limits of agreement ranged from -10 to 7 ms across "
        "2 repeated sessions."
    )

    # 1. Valid answer with equivalent unit conversion and explicit grounded derivation
    valid_q = (
        "How wide is the -10 to 7 ms limits-of-agreement interval in the knee-extension study?"
    )
    valid_ans = (
        "In the knee-extension protocol with 12 participants across 2 sessions, tolerable "
        "duration spanned 304 to 847 s (5.07 to 14.12 min equivalent bounds: 304 s / 60 s = 5.07 "
        "is dimensionless only if s/s, here 7 ms - (-10 ms) = 17 ms = 0.017 s), and limits of "
        "agreement spanned -10 to 7 ms."
    )
    # Clean single derivation without prose clutter inside equation
    clean_valid_ans = (
        "In the knee-extension study of 12 participants across 2 sessions, tolerable duration "
        "spanned 304 to 847 s and limits of agreement spanned -10 to 7 ms. The agreement width "
        "is 7 ms - (-10 ms) = 17 ms, which equals 0.017 s."
    )
    rep_ok = quantities.verify_numerical_provenance(
        clean_valid_ans, question=valid_q, evidence=evidence
    )
    assert rep_ok.status == "VERIFIED_CORRECT", rep_ok
    assert not rep_ok.errors and not rep_ok.unverifiable
    assert len(valid_ans) > 0

    # 2. Unit transmutation (304 to 847 s -> 304 to 847 J) -> INCORRECT
    rep_unit = quantities.verify_numerical_provenance(
        "The knee-extension work spanned 304 to 847 J.",
        question="What work was completed?",
        evidence=evidence,
    )
    assert rep_unit.status == "INCORRECT"
    assert any("unit_mismatch" in err for err in rep_unit.errors)

    # 3. Interval corruption (-10 to 7 ms -> -10 to 10 ms) -> INCORRECT
    rep_interval = quantities.verify_numerical_provenance(
        "The knee-extension limits of agreement were -10 to 10 ms.",
        question="What were the limits of agreement?",
        evidence=evidence,
    )
    assert rep_interval.status == "INCORRECT"
    assert any("interval_mismatch" in err for err in rep_interval.errors)

    # 4. Subject / modality swap (knee-extension -> cycling) -> INCORRECT
    rep_modality = quantities.verify_numerical_provenance(
        "During the cycling ergometer protocol, tolerable duration was 304 to 847 s.",
        question="What duration was observed?",
        evidence=evidence,
    )
    assert rep_modality.status == "INCORRECT"
    assert any("subject" in err for err in rep_modality.errors)

    # 5. Generated question self-supply laundering (question_trusted=False) -> UNVERIFIABLE
    laundered_q = "If sprint time drops from 2.84 s to 2.67 s, what is the improvement?"
    laundered_a = "The change is 2.84 s - 2.67 s = 0.17 s."
    rep_launder = quantities.verify_numerical_provenance(
        laundered_a, question=laundered_q, evidence=evidence, question_trusted=False
    )
    assert rep_launder.status == "UNVERIFIABLE"
    assert any("question_unverified" in item for item in rep_launder.unverifiable)

    # 6. Unsupported integers & constant-collision (43 Hz, 137 athletes, 612 N, 95 kg)
    rep_ints = quantities.verify_numerical_provenance(
        "Force plates sampled at 43 Hz across 137 athletes with 612 N peak force and 95 kg mass.",
        question="Describe the knee-extension setup.",
        evidence=evidence,
    )
    assert rep_ints.status == "UNVERIFIABLE"
    for bad_tok in ("43 Hz", "137 athletes", "612 N", "95 kg"):
        assert any(bad_tok in u for u in rep_ints.unverifiable), (bad_tok, rep_ints.unverifiable)


def test_f01_subject_trial_swaps_fabricated_operands_and_plausible_wrong_math() -> None:
    """Reject swapped subjects/trials, fabricated operands in true equations, and wrong formulas."""
    evidence = (
        "Athlete A recorded 2.85 s in Trial 1 and 2.75 s in Trial 2, whereas Athlete B recorded "
        "3.10 s in Trial 1. Net vertical impulse was 200 N*s for an 80 kg body mass."
    )

    # Swapped subject (3.10 s attributed to Athlete A) -> INCORRECT
    rep_subj = quantities.verify_numerical_provenance(
        "Athlete A recorded 3.10 s.",
        evidence=evidence,
    )
    assert rep_subj.status == "INCORRECT"
    assert any("subject_mismatch" in err for err in rep_subj.errors)

    # Swapped trial (2.75 s attributed to Trial 1) -> INCORRECT
    rep_trial = quantities.verify_numerical_provenance(
        "In Trial 1, the sprint time was 2.75 s.",
        evidence=evidence,
    )
    assert rep_trial.status == "INCORRECT"
    assert any("trial_mismatch" in err for err in rep_trial.errors)

    # Fabricated operands inside an algebraically true equation -> UNVERIFIABLE
    rep_fab = quantities.verify_numerical_provenance(
        "Impulse equals force times time: 500 N * 0.50 s = 250 N*s.",
        evidence=evidence,
    )
    assert rep_fab.status == "UNVERIFIABLE"
    assert any("fabricated_operands" in item for item in rep_fab.unverifiable)

    # Plausible-looking incorrect calculation -> INCORRECT
    rep_wrong_calc = quantities.verify_numerical_provenance(
        "Takeoff velocity change is 200 N*s / 80 kg = 2.15 m/s.",
        evidence=evidence,
    )
    assert rep_wrong_calc.status == "INCORRECT"
    assert any("invalid_equation" in err for err in rep_wrong_calc.errors)


def test_f03_jats_v2_preserves_equations_tables_lists_context_and_rights() -> None:
    """Verify passages_v2 recovers formulas, tables+headers, lists, defs, and rights filters."""
    xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b"<article><front><article-meta>"
        b'<article-id pub-id-type="pmcid">PMC9999999</article-id>'
        b'<article-id pub-id-type="doi">10.1000/synthetic.v2</article-id>'
        b'<article-id pub-id-type="pmid">99999999</article-id>'
        b"<abstract><p>Countermovement jump (CMJ) height was evaluated.</p></abstract>"
        b"</article-meta></front><body>"
        b"<sec><title>Methods and Measurement Protocol</title>"
        b"<p>Force plates sampled at 1000 Hz computed flight height via "
        b"<inline-formula><tex-math>\\documentclass{article}\\begin{document}"
        b"h = \\frac{g t^2}{8}\\end{document}</tex-math></inline-formula> "
        b"and significance at <inline-formula><mml:math xmlns:mml='http://www.w3.org/1998/Math/MathML'>"
        b"<mml:mi>p</mml:mi><mml:mo>&lt;</mml:mo><mml:mn>0.05</mml:mn></mml:math></inline-formula>.</p>"
        b"<disp-formula><label>(1)</label><tex-math>MDC_{95} = 1.96 \\times \\sqrt{2} \\times SEM"
        b"</tex-math></disp-formula>"
        b"<table-wrap><label>Table 1</label><caption><p>Reliability Summary</p></caption>"
        b"<table><thead><tr><th>Metric</th><th>ICC</th><th>SEM (cm)</th></tr></thead>"
        b"<tbody><tr><td>CMJ Height</td><td>0.95</td><td>1.2</td></tr></tbody></table>"
        b"<table-wrap-foot><p>Values are group estimates.</p></table-wrap-foot></table-wrap>"
        b"<table-wrap><label>Table 2</label><caption><p>Reproduced with permission from Elsevier. "
        b"All rights reserved.</p></caption>"
        b"<table><thead><tr><th>Metric</th></tr></thead><tbody><tr><td>Restricted</td></tr></tbody>"
        b"</table></table-wrap>"
        b'<list list-type="order"><list-item><p>Stand motionless for 1.0 s.</p></list-item>'
        b"<list-item><p>Jump maximally without arm swing.</p></list-item></list>"
        b"</sec></body></article>"
    )

    # Historical v1 keeps only the abstract paragraph (body <p> had <inline-formula>)
    v1_out = b2_raw.passages(xml, "PMC9999999")
    assert len(v1_out) == 1
    assert v1_out[0][0] == "abstract/p1"

    # Version 2 preserves inline TeX + MathML, display formula, CC-BY table + headers, and list,
    # while quarantining the third-party copyrighted Table 2!
    v2_records, quarantined = b2_raw.passages_v2(
        xml,
        "PMC9999999",
        effective_license_uri="https://creativecommons.org/licenses/by/4.0/",
    )
    by_kind = {rec["kind"]: rec for rec in v2_records if rec["kind"] != "paragraph"}
    paragraphs = [rec for rec in v2_records if rec["kind"] == "paragraph"]

    assert len(paragraphs) == 2
    methods_p = paragraphs[1]
    assert methods_p["has_formula"] is True
    assert methods_p["is_methods_context"] is True
    assert "$h = \\frac{g t^2}{8}$" in methods_p["text"]
    assert "$p < 0.05$" in methods_p["text"]
    assert any("1000 Hz" in d for d in methods_p["measurement_definitions"])

    assert "disp_formula" in by_kind
    assert "MDC_{95}" in by_kind["disp_formula"]["text"]
    assert "(1)" in by_kind["disp_formula"]["text"]
    assert by_kind["disp_formula"]["context_anchor"] == methods_p["anchor"]

    assert "table" in by_kind
    assert by_kind["table"]["table_headers"] == ["Metric", "ICC", "SEM (cm)"]
    assert "| CMJ Height | 0.95 | 1.2 |" in by_kind["table"]["text"]
    assert all("Restricted" not in rec["text"] for rec in v2_records)
    assert any(q["tag"] == "table-wrap" and "third_party" in q["reason"] for q in quarantined)

    assert "list" in by_kind
    assert "1. Stand motionless for 1.0 s." in by_kind["list"]["text"]

    # Unapproved article license fails closed
    with pytest.raises(b2_corpus.CorpusError, match="unapproved effective license"):
        b2_raw.passages_v2(
            xml,
            "PMC9999999",
            effective_license_uri="https://creativecommons.org/licenses/by-nc/4.0/",
        )


def test_f08_prospective_endpoint_scoring_blocks_unit_sign_and_coincidence_errors() -> None:
    """The strict check enforces units, signs, conversions and derivation validity."""
    bank = benchmark.load()
    numeric_items = [item for item in bank.items if item.numeric is not None]
    assert len(numeric_items) == 29

    # 1. Every gold key_points explanation passes strict verification
    for item in numeric_items:
        verdict = endpoints.verify_numeric_endpoint(" ".join(item.key_points), item)
        assert verdict.status == "VERIFIED_CORRECT", (item.id, verdict)

    # 2. Equivalent unit conversions pass (m <-> cm, W <-> kW, s <-> ms, L/min <-> mL/min)
    assert (
        endpoints.verify_numeric_endpoint("Jump height is 30.65 cm.", bank.item("B02a")).status
        == "VERIFIED_CORRECT"
    )
    assert (
        endpoints.verify_numeric_endpoint(
            "Instantaneous power is 3.0 kW.", bank.item("B04a")
        ).status
        == "VERIFIED_CORRECT"
    )
    assert (
        endpoints.verify_numeric_endpoint("Oxygen uptake is 4000 mL/min.", bank.item("P02a")).status
        == "VERIFIED_CORRECT"
    )
    assert (
        endpoints.verify_numeric_endpoint(
            "Standard error of mean is 20 ms.", bank.item("M05b")
        ).status
        == "VERIFIED_CORRECT"
    )

    # 3. Wrong physical unit fails as INCORRECT on all 29 numeric items
    for item in numeric_items:
        assert item.numeric is not None
        wrong_u = "kg" if item.numeric["unit"] != "kg" else "Hz"
        bad_text = " ".join(f"Calculated value is {ref} {wrong_u}." for ref in item.references)
        verdict = endpoints.verify_numeric_endpoint(bad_text, item)
        assert verdict.status == "INCORRECT" and verdict.reason == "unit_mismatch", (
            item.id,
            verdict,
        )

    # 4. Reversed sign fails as INCORRECT (e.g. B01a +2.5 m/s -> -2.5 m/s; M04a -2.42..5.42 cm)
    v_sign = endpoints.verify_numeric_endpoint("Takeoff velocity is -2.5 m/s.", bank.item("B01a"))
    assert v_sign.status == "INCORRECT" and v_sign.reason == "sign_mismatch"
    v_int_sign = endpoints.verify_numeric_endpoint(
        "Limits of agreement are 2.42 to 5.42 cm.", bank.item("M04a")
    )
    assert v_int_sign.status == "INCORRECT" and v_int_sign.reason == "sign_mismatch"

    # 5. Numerical coincidence from a false arithmetic/dimensional equation fails as INCORRECT
    v_coinc = endpoints.verify_numeric_endpoint(
        "Takeoff velocity is 200 N*s / 100 kg = 2.5 m/s.", bank.item("B01a")
    )
    assert v_coinc.status == "INCORRECT" and "invalid_derivation" in v_coinc.reason

    # 6. Bare unitless number fails as UNVERIFIABLE (missing_unit) while legacy v1.0 passes it
    b01a = bank.item("B01a")
    bare_reply = {"id": "B01a", "condition": "closed_book", "finish": "eos", "text": "It is 2.5."}
    grade_ok = {
        "id": "B01a",
        "condition": "closed_book",
        "verdict": "CORRECT",
        "key_points": ["PRESENT"] * len(b01a.key_points),
        "severe": False,
        "reviewer": "synthetic-judge",
    }
    legacy_scored = scoring.score_reply(b01a, bare_reply, grade_ok)
    strict_scored = endpoints.score_reply(b01a, bare_reply, grade_ok)
    assert legacy_scored["fully_correct"] is True
    assert strict_scored["fully_correct"] is False
    assert strict_scored["endpoint_status"] == "UNVERIFIABLE"
    assert strict_scored["endpoint_reason"] == "missing_unit"


def test_f08_the_sealed_b1_benchmark_identity_is_unchanged() -> None:
    """The B1 plan binds the bytes of benchmark.py, references.py and scoring.py."""
    assert benchmark.manifest(benchmark.load())["manifest_sha256"] == (
        "39c44f657dc76642ed061defb23c85f3aae3d52d84fb266f10c635fe3817ee1f"
    )


def test_f08_a_right_number_in_the_working_does_not_excuse_a_wrong_final_answer() -> None:
    bank = benchmark.load()
    uptake, velocity = bank.item("P02a"), bank.item("B01a")
    # The sealed reply to P02a states 4 L/min once and concludes 400 mL/min.
    wrong = "That is 4 L/min.\n\n### Final answer\n\n**VO2 = 400 mL O\u2082/min**"
    assert endpoints.check(wrong, uptake).reason == "other_final_value"
    right = "That is 4 L/min.\n\n**VO2 = 4000 mL O\u2082/min**"
    assert endpoints.check(right, uptake).status == "VERIFIED_CORRECT"
    # An input in bold is not a conclusion, and a conclusion after the right value counts.
    for sound in (
        "Initial velocity is **0 m/s**. The impulse then gives a takeoff velocity of 2.5 m/s.",
        "Therefore it starts at 0 m/s.\n\n**Takeoff velocity: 2.5 m/s**",
        "Takeoff velocity is 2.5 m/s. The other athlete reaches **2.1 m/s**.",
    ):
        assert endpoints.check(sound, velocity).status == "VERIFIED_CORRECT", sound
    for late in (
        "It works out at 2.5 m/s in step 1. Hence v = 5 m/s.",
        "v = 2.5 m/s\n\n### Final Answer\n\n**5 m/s**",
        r"v = 2.5 m/s" + "\n\n" + r"$\boxed{5 \, \text{m/s}}$",
        "v = 2.5 m/s and hence the answer is 5 m/s.",
        "v = 2.5 m/s. The final takeoff velocity comes to 5 m/s.",
    ):
        assert endpoints.check(late, velocity).reason == "other_final_value", late
    denied = "The velocity is not 2.5 m/s; it is 5 m/s."
    assert endpoints.check(denied, velocity).reason == "value_denied"
