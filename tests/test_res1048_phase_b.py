"""RES-1048 Phase B behavioral tests: F-04, F-05, and F-11.

Verifies the complete ScientificFactRecord supervision architecture:
  Original evidence / registered RES-71 operation -> ScientificFactRecord ->
  ValidatedInstructionSpec (applicable views only, visible evidence for study findings) ->
  Native instructional rendering (headings/lists allowed, no 200-400w compression) ->
  Independent verification (rejecting lexical-overlap contradictions, fabricated prose
  claims, hidden study evidence, causal overreach, cross-role leaks, and held-out cues).
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest
from projects.science import (
    b2_corpus,
    b2_raw,
    fact_records,
    quantities,
    statements,
    teacher_prompts,
    teacher_rows,
)


def _synthetic_jats_xml(pmcid: str = "PMC10356687") -> bytes:
    return (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b"<article><front><article-meta>"
        + f'<article-id pub-id-type="pmcid">{pmcid}</article-id>'.encode()
        + b'<article-id pub-id-type="doi">10.1007/s40279-023-01853-w</article-id>'
        b'<article-id pub-id-type="pmid">37222864</article-id>'
        b"</article-meta></front><body><sec><title>Results</title>"
        b"<p>Countermovement jump flight-time height systematically overestimates "
        b"center-of-mass apex displacement by 2.4 cm to 4.1 cm when athletes land with "
        b"flexed knees and hips across 18 trained players sampled at 1000 Hz. "
        b"Between-day limits of agreement spanned -10 to 7 ms across 2 sessions.</p>"
        b"</sec></body></article>"
    )


def test_f11_registered_engine_fact_records_reuse_authority_and_select_applicable_views() -> None:
    """Registered RES-71 operations build verified FactRecords without forcing 4 views."""
    # 1. Valid numeric longitudinal operation (Category.LONGITUDINAL -> index 2)
    calc_rec = fact_records.fact_record_from_scientific_sft(1048, 2, split_role="train")
    assert calc_rec.origin_kind == fact_records.OriginKind.ENGINE_REGISTERED
    assert calc_rec.source_id.startswith("dynamislm:registered-operation:")
    assert fact_records.validate_fact_record(calc_rec) == []

    views = fact_records.applicable_views(calc_rec)
    # Only applicable views (calculation + applicability), NOT forced to 4 views!
    assert views == (
        fact_records.ViewKind.PORTABLE_CALCULATION,
        fact_records.ViewKind.APPLICABILITY_AND_COMPARABILITY,
    )

    specs = fact_records.build_instruction_specs(calc_rec)
    assert len(specs) == 2
    for spec in specs:
        row = fact_records.render_native_instruction(calc_rec, spec)
        verdict = fact_records.verify_rendered_supervision(row, calc_rec, spec)
        assert verdict.passed is True, verdict

    # 2. Cross-source comparability refusal (Category.CROSS_SOURCE -> index 7)
    refusal_rec = fact_records.fact_record_from_scientific_sft(1048, 7, split_role="train")
    assert refusal_rec.refusal.requires_refusal is True
    assert refusal_rec.refusal.refusal_codes
    assert fact_records.applicable_views(refusal_rec) == (
        fact_records.ViewKind.REFUSAL_AND_MISSING_PREMISE,
    )
    ref_spec = fact_records.build_instruction_specs(refusal_rec)[0]
    ref_row = fact_records.render_native_instruction(refusal_rec, ref_spec)
    ref_verdict = fact_records.verify_rendered_supervision(ref_row, refusal_rec, ref_spec)
    assert ref_verdict.passed is True, ref_verdict

    # 3. Registered field-testing refusals (final IFT speed is not VO2max, and so on)
    field_refusals = fact_records.build_field_testing_refusal_records(split_role="train")
    assert len(field_refusals) == len(fact_records._FIELD_REFUSALS) == 9
    assert all(r.refusal.refusal_codes for r in field_refusals)


def test_f11_every_engine_problem_renders_a_self_contained_verified_lesson() -> None:
    catalog = fact_records.engine_catalog()
    assert len(catalog) == len({r.lineage_group for r in catalog}) == 22
    rendered = 0
    for record in catalog:
        assert fact_records.validate_fact_record(record) == []
        for spec in fact_records.build_instruction_specs(record):
            row = fact_records.render_native_instruction(record, spec)
            verdict = fact_records.verify_rendered_supervision(row, record, spec)
            assert verdict.passed, (record.record_id, verdict.failures)
            # Every input is stated in the question, and no repository code leaks into it.
            inputs = [q.parsed.text for q in record.quantities if q.role == "input"]
            assert all(text.split()[0] in spec.question for text in inputs)
            assert "RES-" not in row.messages[0]["content"] + row.messages[1]["content"]
            rendered += 1
    assert rendered == 24
    # An implausible fixture (a few metres in 45 minutes) is refused, not taught.
    with pytest.raises(ValueError, match="no plausible inputs"):
        fact_records.fact_record_from_scientific_sft(1048, 1)


def _corrupt_endpoint(record: Any, text: str) -> Any:
    wrong = quantities.extract_quantities(text)[0]
    changed = tuple(
        replace(q, parsed=wrong) if q.role == "derived_endpoint" else q for q in record.quantities
    )
    return replace(record, quantities=changed)


def test_f11_corrupted_engine_records_and_rows_fail() -> None:
    record = fact_records.fact_record_rate(3)
    spec = fact_records.build_instruction_specs(record)[0]
    row = fact_records.render_native_instruction(record, spec)
    good = row.messages[1]["content"]
    value = spec.expected_endpoints[0].parsed.text

    # The record itself: wrong value, wrong unit, relabelled operation, dropped refusal.
    refusal = fact_records.field_refusal_record("ift-mas")
    for bad in (
        _corrupt_endpoint(record, "42 m/min"),
        _corrupt_endpoint(record, value.replace("m/min", "m/s")),
        replace(record, source_id="dynamislm:registered-operation:generic-sem@1.0.0"),
        replace(record, engine_key=""),
        replace(refusal, refusal=replace(refusal.refusal, requires_refusal=False)),
    ):
        assert fact_records.validate_fact_record(bad), bad.record_id

    def verdict(answer: str) -> Any:
        changed = fact_records.render_native_instruction(
            record, spec, verbalizer=lambda _r, _s: answer
        )
        return fact_records.verify_rendered_supervision(changed, record, spec)

    assert verdict(good).passed
    for answer in (
        good.replace(value, value.replace("m/min", "kg")),
        good.replace(value, "-" + value),
        good.replace(value, "42 m/min"),
        good + "\n\nThis proves that the pressing tactic caused the output.",
        good + "\n\nHeart rate averaged 171 bpm.",
        good + "\n\nSee RES-71 for the engine.",
        "The answer is unavailable because this must be refused. " * 6,
    ):
        assert not verdict(answer).passed, answer[-80:]

    # A question or row that the record did not produce fails even with a correct answer.
    altered = replace(spec, question=spec.question + " Assume 30 min of rest.")
    fake = fact_records.render_native_instruction(record, altered)
    assert any(
        f.startswith("spec_mismatch")
        for f in fact_records.verify_rendered_supervision(fake, record, altered).failures
    )
    moved = replace(row, split_role="validation")
    assert not fact_records.verify_rendered_supervision(moved, record, spec).passed

    # A refusal may not quietly compute the thing it refuses.
    cross = fact_records.fact_record_from_scientific_sft(1048, 7)
    cross_spec = fact_records.build_instruction_specs(cross)[0]
    computed = fact_records.render_native_instruction(
        cross,
        cross_spec,
        verbalizer=lambda r, s: (
            fact_records._default_native_answer(r, s) + "\n\n0.347 m - 0.312 m = 0.035 m"
        ),
    )
    failures = fact_records.verify_rendered_supervision(computed, cross, cross_spec).failures
    assert any(f.startswith("refusal_computes") for f in failures)


def _verdict(record: Any, answer: str) -> Any:
    spec = fact_records.build_instruction_specs(record)[0]
    row = fact_records.render_native_instruction(record, spec, verbalizer=lambda _r, _s: answer)
    return fact_records.verify_rendered_supervision(row, record, spec)


PAD = (
    " The player used one platform with the same protocol and the same processing method on both "
    "occasions, so the values can be read together."
)


@pytest.mark.parametrize(
    ("answer", "failure"),
    [
        (
            "Baseline jump height was 0.342 m and follow-up jump height was 0.307 m. "
            "The absolute change is 0.035 m.",
            "wrong occasion",
        ),
        ("The change is not 0.035 m. The correct absolute change is 0.307 m.", "endpoint_denied"),
        ("0.035 m appears in the record, but the absolute change is 0.307 m.", "stated as the res"),
        (
            "0.307 m + 0.342 m = 0.649 m is the sum, and 0.342 m - 0.307 m = 0.035 m.",
            "unregistered calculation",
        ),
        ("Jump height fell from baseline to follow-up by 0.035 m.", "contradicts the computed"),
        ("It rose by 0.035 m. The training block caused this improvement.", "claim_overreach"),
        ("It rose by 0.035 m, and this will prevent injury.", "claim_overreach"),
        ("The training block produced this improvement of 0.035 m.", "claim_overreach"),
        (
            "Baseline (0.342 m) and follow-up (0.307 m) give an absolute change of 0.035 m.",
            "wrong occasion",
        ),
        (
            "The player started at 0.342 m and ended at 0.307 m, a change of 0.035 m.",
            "wrong occasion",
        ),
        ("0.035 m can be computed, but the figure to report is 0.307 m.", "stated as the res"),
    ],
)
def test_a_correct_number_cannot_hide_a_wrong_answer(answer: str, failure: str) -> None:
    record = fact_records.fact_record_from_scientific_sft(1048, 2)
    verdict = _verdict(record, answer + PAD)
    assert not verdict.passed and any(failure in f for f in verdict.failures), verdict


def test_sound_native_wording_still_passes() -> None:
    record = fact_records.fact_record_from_scientific_sft(1048, 2)
    for answer in (
        "The jump height rose from 0.307 m at baseline to 0.342 m at follow-up. The change is "
        "0.342 m - 0.307 m = 0.035 m. These data do not show that training caused it.",
        "The change is 0.035 m. To reduce measurement error, average several jumps each time.",
        "The change from baseline is 0.035 m. A lower value next time would not be surprising.",
        "The change is 0.035 m. The difference may be caused by normal day-to-day variation.",
        "The change is 0.035 m. A negative result would have meant a decrease.",
        "The change is 0.035 m. Check: 0.307 m + 0.035 m = 0.342 m.",
        r"### Result\n\n$$0.342\ \text{m} - 0.307\ \text{m} = \boxed{0.035\ \text{m}}$$",
    ):
        verdict = _verdict(record, answer.replace(r"\n", "\n") + PAD)
        assert verdict.passed, verdict


def test_a_refusal_that_also_says_yes_is_rejected() -> None:
    answer = (
        "This cannot be concluded by everyone, but yes, the final speed can be reported as the "
        "player's measured maximal oxygen uptake."
    )
    verdict = _verdict(fact_records.field_refusal_record("ift-vo2max"), answer + PAD)
    assert any(f.startswith("refusal_missing") for f in verdict.failures)


def test_reversed_bounds_and_movements_conflict_with_the_source() -> None:
    source = "Power rose by 5% (p < 0.05) and sprint time fell by 0.03 s."
    conflicts = statements.source_conflicts
    assert conflicts("Power rose by 5% (p < 0.05), and time fell by 0.03 s.", source) == []
    assert conflicts("Power increased by 5% with p below 0.05.", source) == []
    assert len(conflicts("Power rose by 5% (p > 0.05).", source)) == 1
    assert len(conflicts("Power fell by 5%.", source)) == 1
    assert len(conflicts("Time rose by 0.03 s.", source)) == 1


def test_a_source_record_must_match_a_fresh_extraction() -> None:
    split = json.loads((b2_corpus.DATA / "split-v3.json").read_text(encoding="utf-8"))
    pmcid = "PMC10356687"
    xml = _synthetic_jats_xml(pmcid)
    passages, _ = b2_raw.passages_v2(
        xml, pmcid, effective_license_uri="https://creativecommons.org/licenses/by/4.0/"
    )
    record = fact_records.fact_record_from_jats_passage(
        passages[0],
        xml_sha256=b2_corpus.sha256(xml),
        split_role=split["roles"][pmcid],
        lineage_group=next(g for g, m in split["groups"].items() if pmcid in m),
        domain="biomechanics",
    )
    assert record is not None
    invented = "Stretching guarantees freedom from injury in every athlete"
    claim = replace(record.claim_boundary, supported_claims=("Creatine cures tendon disease.",))
    finding = replace(record.empirical_findings[0], verbatim_quote=invented)
    for changed in (
        replace(record, principles=(invented,)),
        replace(record, claim_boundary=claim),
        replace(
            record,
            source_passage=f"{record.source_passage} {invented}.",
            empirical_findings=(finding,),
        ),
    ):
        failures = fact_records.validate_fact_record(changed, sources={pmcid: xml})
        assert any("fresh extraction" in f for f in failures)
    other = fact_records.validate_fact_record(record, sources={pmcid: xml + b" "})
    assert any("recorded digest" in f for f in other)


def test_f11_a_problem_type_cannot_cross_split_roles() -> None:
    train = fact_records.fact_record_rate(1, split_role="train")
    same_problem = fact_records.fact_record_rate(2, split_role="validation")
    fact_records.check_lineage_isolation([train, fact_records.fact_record_rate(9)])
    with pytest.raises(b2_corpus.CorpusError, match="lineage crosses split roles"):
        fact_records.check_lineage_isolation([train, same_problem])
    rows = [
        fact_records.render_native_instruction(r, fact_records.build_instruction_specs(r)[0])
        for r in (train, same_problem)
    ]
    specs = {
        s.spec_id: s for r in (train, same_problem) for s in fact_records.build_instruction_specs(r)
    }
    with pytest.raises(b2_corpus.CorpusError, match="lineage crosses split roles"):
        teacher_rows.admit_verified_supervision(
            rows, {r.record_id: r for r in (train, same_problem)}, specs
        )


def test_strict_checker_reads_list_markers_ratios_and_unit_identities() -> None:
    strict = quantities.equations_strict
    assert all(e.holds for e in strict("- 0.342 m - 0.307 m = 0.035 m"))
    assert quantities.extract_quantities("- 5 km")[0].value == 5
    assert quantities.extract_quantities("-5 km")[0].value == -5
    # Qwen's native layout: the unit follows a thin space, a box or both.
    for native in (
        r"\( 2.5 \, \text{m/s} \)",
        r"\boxed{2.5} \, \text{m/s}",
        r"\boxed{2.5 \, \text{m/s}}",
        r"**2.5 m/s**",
        r"$2.5\ \text{m/s}$",
        r"2.5~\text{m/s}",
        r"2.5\;\text{m/s}",
        r"\boxed{2.5\ \text{m/s}}",
    ):
        (found,) = quantities.extract_quantities(native)
        assert (found.value, found.unit) == (2.5, "m/s"), native
    # Units that cancel leave a pure number. A unit on the result is then an error.
    assert all(e.holds for e in strict("(0.34 m - 0.31 m) / 0.31 m = 0.0968"))
    assert all(e.holds for e in strict("1 - 2 m / 4 m = 0.5"))
    assert not any(e.holds for e in strict("2 m / 4 m = 0.5 kg"))
    good, bad = (
        quantities.verify_numerical_provenance(
            f"5 km * {factor} m/km = {result} m", evidence="The total distance was 5 km."
        )
        for factor, result in ((1000, 5000), (900, 4500))
    )
    assert good.status == "VERIFIED_CORRECT"
    assert bad.status != "VERIFIED_CORRECT"


def test_f04_f05_jats_fact_record_enforces_visibility_entailment_and_llm_non_authority() -> None:
    """LLM verbalizations cannot establish authority or pass via 4-word lexical overlap."""
    split_v3 = json.loads((b2_corpus.DATA / "split-v3.json").read_text(encoding="utf-8"))
    pmcid = "PMC10356687"
    role = split_v3["roles"][pmcid]
    group = next(gid for gid, members in split_v3["groups"].items() if pmcid in members)

    xml = _synthetic_jats_xml(pmcid)
    extracted, _ = b2_raw.passages_v2(
        xml, pmcid, effective_license_uri="https://creativecommons.org/licenses/by/4.0/"
    )
    assert len(extracted) == 1
    rec = fact_records.fact_record_from_jats_passage(
        extracted[0],
        xml_sha256=b2_corpus.sha256(xml),
        split_role=role,
        lineage_group=group,
        domain="biomechanics",
    )
    assert rec is not None
    sources = {pmcid: xml}
    assert fact_records.validate_fact_record(rec, split_manifest=split_v3, sources=sources) == []
    assert any(
        "source XML is needed" in f
        for f in fact_records.validate_fact_record(rec, split_manifest=split_v3)
    )

    # Study-specific record generates ONLY visible-evidence views (never 4 forced views)
    specs = fact_records.build_instruction_specs(rec)
    assert 1 <= len(specs) <= 3
    assert all(s.evidence_visible is True for s in specs)

    spec = specs[0]
    valid_row = fact_records.render_native_instruction(rec, spec)
    # Contains Markdown headings and bullet lists (no 200-400w prose-only ban!)
    assert "### " in valid_row.messages[1]["content"]
    assert "\n- " in valid_row.messages[1]["content"]
    assert "Evidence:\n" in valid_row.messages[0]["content"]

    verdict_ok = fact_records.verify_rendered_supervision(
        valid_row,
        rec,
        spec,
        split_manifest=split_v3,
        question_trusted=False,
        sources=sources,
    )
    assert verdict_ok.passed is True, verdict_ok

    # Adversarial 1: LLM verbalizer flips direction ("never overestimates; underestimates")
    # while sharing >8 content words (which fooled legacy support_spans!)
    def contradictory_llm(_rec: fact_records.ScientificFactRecord, _s: Any) -> str:
        return (
            "### Study Summary\n\n"
            "Countermovement jump flight-time height never overestimates center-of-mass apex "
            "displacement; instead it underestimates jump height by 2.4 cm to 4.1 cm across "
            "18 trained players sampled at 1000 Hz, with limits of -10 to 7 ms across 2 sessions."
        )

    bad_dir_row = fact_records.render_native_instruction(rec, spec, verbalizer=contradictory_llm)
    v_dir = fact_records.verify_rendered_supervision(
        bad_dir_row, rec, spec, split_manifest=split_v3, question_trusted=False, sources=sources
    )
    assert v_dir.passed is False
    assert v_dir.status == "INCORRECT"
    assert any("directional_contradiction" in f for f in v_dir.failures)

    # Adversarial 2: LLM verbalizer injects causal overclaim beyond ASSOCIATIONAL ceiling
    def causal_overclaim_llm(_rec: fact_records.ScientificFactRecord, _s: Any) -> str:
        return (
            valid_row.messages[1]["content"]
            + "\n\nThis observational comparison proves causation and guarantees injury prevention."
        )

    bad_claim_row = fact_records.render_native_instruction(
        rec, spec, verbalizer=causal_overclaim_llm
    )
    v_claim = fact_records.verify_rendered_supervision(
        bad_claim_row, rec, spec, split_manifest=split_v3, question_trusted=False, sources=sources
    )
    assert v_claim.passed is False
    assert any("claim_overreach" in f for f in v_claim.failures)

    # Adversarial 3: Hiding evidence on a study-specific record fails closed
    hidden_spec = replace(spec, evidence_visible=False, visible_evidence="")
    hidden_row = fact_records.render_native_instruction(rec, hidden_spec)
    v_hidden = fact_records.verify_rendered_supervision(
        hidden_row,
        rec,
        hidden_spec,
        split_manifest=split_v3,
        question_trusted=False,
        sources=sources,
    )
    assert v_hidden.passed is False
    assert any("visibility" in f for f in v_hidden.failures)

    # Adversarial 4: Inventing a non-existent 'test' split role or cross-role distractor fails
    bad_role_rec = replace(rec, split_role="test")
    role_failures = fact_records.validate_fact_record(bad_role_rec, split_manifest=split_v3)
    assert any("no invented 'test' role" in f for f in role_failures)
    with pytest.raises(b2_corpus.CorpusError, match="crosses split role"):
        fact_records.build_instruction_specs(
            rec, distractor_passage="Other role text.", distractor_role="validation"
        )

    # Adversarial 5: Batch admission admits valid_row and rejects all three corrupted rows
    admitted, rejected = teacher_rows.admit_verified_supervision(
        (valid_row, bad_dir_row, bad_claim_row, hidden_row),
        {rec.record_id: rec},
        {spec.spec_id: spec},
        split_manifest=split_v3,
        sources=sources,
    )
    assert [r.id for r in admitted] == [valid_row.id]
    # Four rows share one id. Each rejection is kept under its own bytes.
    assert len(rejected) == 3


def test_f05_check_row_v2_and_verbalizer_prompt_remove_compression_and_require_visibility() -> None:
    """check_row_v2 allows Markdown structure and task-appropriate lengths; blocks hidden study."""
    source_text = (
        "Twelve trained athletes completed 2 repeated sprint sessions sampled at 1000 Hz "
        "with limits of agreement from -10 to 7 ms."
    )
    structured_answer = (
        "### Methodological Evaluation\n\n"
        "- **Sample & sampling:** 12 trained athletes across 2 sessions at 1000 Hz.\n"
        "- **Agreement bounds:** -10 to 7 ms, spanning a width of 7 ms - (-10 ms) = 17 ms.\n"
        "- **Boundary:** Descriptive agreement within this cohort does not generalize across "
        "unbridged timing gate topologies."
    )
    row_open = {
        "id": "PMC10356687-01",
        "domain": "measurement",
        "messages": [
            {
                "role": "user",
                "content": f"Summarize the agreement bounds.\n\nEvidence:\n{source_text}",
            },
            {"role": "assistant", "content": structured_answer},
        ],
        "support": ["limits of agreement from -10 to 7 ms"],
    }
    assert (
        b2_corpus.check_row_v2(row_open, source_text, evidence_shown=True, study_specific=True)
        == []
    )
    # Closed-book study-specific row is rejected
    closed_failures = b2_corpus.check_row_v2(
        row_open, source_text, evidence_shown=False, study_specific=True
    )
    assert any("requires visible evidence" in f for f in closed_failures)

    # Verbalizer prompt forbids inventing facts and enforces visibility
    assert "200 to 400 words" not in teacher_prompts.FACT_RECORD_VERBALIZER
    assert "No headings" not in teacher_prompts.FACT_RECORD_VERBALIZER
    with pytest.raises(ValueError, match="requires visible evidence"):
        teacher_prompts.fact_record_verbalization_prompt(
            {"study_specific": True, "id": "x"},
            "What did the study find?",
            evidence_visible=False,
            max_claim_level="ASSOCIATIONAL",
        )
