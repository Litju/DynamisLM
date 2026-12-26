"""RES-1029: selecting, writing, checking, exporting and auditing the fact corpus, on a CPU."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from projects.harness.charter import load, preflight
from projects.harness.ledger import sha256
from projects.harness.runner import Run
from projects.harness.runtime import LocalRuntime
from projects.science import (
    b2_corpus,
    b3_run,
    checkpoint_screen,
    fact_corpus,
    fact_records,
    statements,
    teacher_prompts,
)

ACCEPT = "\n".join(
    ["Fine.", *(f"{axis}: PASS" for axis in teacher_prompts.AXES), "SEVERE: NO", "VERDICT: ACCEPT"]
)
REJECT = (
    ACCEPT.replace("accuracy: PASS", "accuracy: FAIL")
    .replace("NO", "YES")
    .replace("ACCEPT", "REJECT")
)
PASSAGE = (
    "Sprint time was recorded in trained players over a distance of 30 m on an indoor track. "
    "Mean sprint time was 4.21 s in the first test and the authors describe the sample as small. "
    "The players had completed at least two familiarisation visits before the first test, and "
    "every player wore the same shoes. The authors state that the results may not apply to "
    "players who train on grass, because the running surface was not varied in this study."
)


def source_record(text: str = PASSAGE, ordinal: int = 1, **changes: Any) -> Any:
    record = fact_records.fact_record_from_jats_passage(
        {
            "source": "PMC1",
            "license_uri": "https://creativecommons.org/licenses/by/4.0/",
            "text": text,
            "section": "Results",
            "anchor": "p1",
        },
        xml_sha256="0" * 64,
        split_role="train",
        lineage_group="g1",
        domain="football_field",
        record_ordinal=ordinal,
    )
    assert record is not None
    return replace(record, **changes)


def test_citation_numbers_are_not_measurements() -> None:
    cited = PASSAGE.replace(
        "indoor track.", "indoor track [19\u201330], as before [31, 34\u201335]."
    )
    texts = [q.parsed.text for q in source_record(cited).quantities]
    assert texts == [q.parsed.text for q in source_record().quantities]
    assert any("30 m" in t for t in texts) and not any("19" in t or "31" in t for t in texts)


def test_study_questions_are_fixed_wordings_without_numbers_or_domain_labels() -> None:
    document = json.loads((b2_corpus.DATA / "question-wordings.json").read_bytes())
    assert document["license"] == "Apache-2.0" and len(document["revision"]) == 40
    allowed = {q for found in fact_records._wordings().values() for q in found}
    for n in range(12):
        for spec in fact_records.build_instruction_specs(source_record(f"{PASSAGE} Note {n}.")):
            assert spec.question in allowed
            assert not any(c.isdigit() or c == "_" for c in spec.question)


def test_a_word_of_the_source_is_no_contradiction_but_a_reversal_still_is() -> None:
    text = PASSAGE + " Heart rate was higher in the second half and lower during recovery."
    record = source_record(text)
    record = replace(
        record,
        empirical_findings=(
            fact_records.VerbatimFinding("Heart rate was higher in the second half", "descriptive"),
        ),
    )
    spec = fact_records.build_instruction_specs(record)[0]

    def contradictions(answer: str) -> list[str]:
        row = fact_corpus._row(record, spec, answer)
        found = fact_records.verify_rendered_supervision(row, record, spec).failures
        return [f for f in found if f.startswith("directional_contradiction")]

    assert not contradictions("It was higher in the second half and lower during recovery.")
    assert contradictions("Heart rate decreased in the second half.")


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (PASSAGE, ""),
        (PASSAGE.replace("The authors state", "Analyses used SPSS. The authors state"), "software"),
        (PASSAGE + " See Fig. 1, Fig. 2 and Table 3.", "figures"),
        (PASSAGE + r" Here \hbox {max} applies.", "formula"),
        ("Sprint time was recorded in players over 30 m on an indoor track. " * 4, "length"),
    ],
)
def test_unsuitable_passages_are_named(text: str, reason: str) -> None:
    found = fact_corpus.unsuitable(source_record(text))
    assert reason in found and bool(reason) == bool(found)


def test_selection_is_capped_shared_between_lineages_and_independent_of_order() -> None:
    records = [
        source_record(f"{PASSAGE} Remark {n}.", n, lineage_group=f"g{0 if n < 60 else n}")
        for n in range(1, 71)
    ]
    chosen, dropped = fact_corpus.select(records)
    again, _ = fact_corpus.select(records[::-1])
    assert [s.spec_id for _, s in chosen] == [s.spec_id for _, s in again]
    study = [r for r, _ in chosen if r.study_specific]
    assert len(study) == fact_corpus.PER_DOMAIN["train"] and dropped["train"] == {"suitable": 70}
    # One long review does not crowd out the other lineages.
    assert {f"g{n}" for n in range(60, 71)} <= {r.lineage_group for r in study}


def test_no_screen_problem_type_is_taught() -> None:
    taught = {r.lineage_group for r in fact_corpus.engine_records()}
    screened = {i.record.lineage_group for i in fact_corpus.screen_items()}
    assert taught and screened and not taught & screened
    assert all(not fact_records.validate_fact_record(r) for r in fact_corpus.engine_records())


@pytest.mark.parametrize(
    ("text", "signs"),
    [
        ("Baseline was 0.035 m lower than follow-up.", [1]),
        ("The baseline jump height was 3.5 cm lower.", [1]),
        ("Baseline was 3 cm higher than the second test.", [-1]),
        ("The follow-up was 3 cm lower than baseline.", [-1]),
        ("Compared with baseline, jump height was 3 cm lower.", [-1]),
        ("From baseline to follow-up, jump height fell.", [-1]),
    ],
)
def test_a_lower_baseline_is_an_increase(text: str, signs: list[int]) -> None:
    assert [sign for sign, _ in statements.moves(text)] == signs


# ------------------------------------------------------------------ the whole study


@pytest.fixture
def open_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    """The private exclusion texts are not in Git, so rows are checked here without them."""

    def verify(pairs: Any, replies: Any, _evidence: Path, _workers: int) -> Any:
        out: dict[str, tuple[str, ...]] = {}
        for record, spec in pairs:
            reply = replies[spec.spec_id]
            out |= [fact_corpus._verify(((record, spec), fact_corpus.clean(reply), None))]
        return out

    monkeypatch.setattr(fact_corpus, "verify", verify)
    monkeypatch.setattr(fact_corpus, "PILOT_ACCEPTED", 6)


def writer(role: str, record: Any, spec: Any) -> str:
    return ACCEPT if role == "reviewer" else fact_records._default_native_answer(record, spec)


def make(tmp_path: Path, script: Any = writer) -> tuple[Run, Any]:
    prompts = [{"id": f"p{n}", "text": f"Say hello {n}."} for n in range(3)]
    study = fact_corpus.Study([], prompts, tmp_path, script=script)
    raw = fact_corpus.charter(
        study,
        backend="fixture",
        budget={
            "units": 0.0,
            "seconds": 2000,
            "allocations": 2,
            "max_rate": 0.0,
            "purchase": False,
        },
        stage_seconds=dict.fromkeys(fact_corpus.STAGES, 60),
        authorization={"gpu": None, "training_grant": None},
        minimum_rows=10,
        minimum_per_domain=0,
    )
    assert preflight(load(raw)) == []
    return Run.create(tmp_path / "run", raw, sha256(raw)), study


def execute(run: Run, study: Any, tmp_path: Path) -> dict[str, Any]:
    return run.execute(
        LocalRuntime(tmp_path / "work"),
        study.payload,
        validators=study.validators(),
        gate=study.gate,
    )


def test_the_study_runs_from_records_to_exact_bytes_and_replays(
    tmp_path: Path, open_screen: None
) -> None:
    wrong = fact_corpus.engine_records()[0].record_id
    refused = fact_corpus.engine_records()[1].record_id

    def script(role: str, record: Any, spec: Any) -> str:
        if role == "writer" and record.record_id == wrong:
            return writer(role, record, spec).replace(" m**", " kg**")
        if role == "reviewer" and record.record_id == refused:
            return REJECT
        return writer(role, record, spec)

    run, study = make(tmp_path, script)
    assert set(execute(run, study, tmp_path)["stages"].values()) == {"COMPLETED"}
    outcome = run.conclude(study.analyse)
    assert outcome["decision"] == "ENGINEERING_READY"
    assert run.replay(study.analyse) == outcome
    train = study.train_bytes(run)
    rows = [json.loads(line) for line in train.splitlines()]
    ids = {r["id"].partition(":")[0] for r in rows}
    # The machine rejects the wrong unit, so the reviewer never sees it.
    assert wrong not in ids and refused not in ids
    assert sum(r["id"].startswith("retention/") for r in rows) == 3
    metrics = json.loads((run.directory / "metrics.json").read_bytes())
    assert metrics["rejections"]["reviewer: SEVERE"] == 1
    assert metrics["train_sha256"] == sha256(train)
    # The exported bytes satisfy the next study: every row names its lineage.
    assert len(b3_run._lineages(train)) >= 5
    assert isinstance(fact_corpus.screen_items()[0], checkpoint_screen.Item)


def test_a_failed_pilot_stops_before_the_full_set(tmp_path: Path, open_screen: None) -> None:
    run, study = make(
        tmp_path, lambda role, r, s: "Too short." if role == "writer" and s else ACCEPT
    )
    # Nothing survives the checks, so there is nothing to review and no further stage starts.
    with pytest.raises(ValueError, match="no row"):
        execute(run, study, tmp_path)
    assert run.status()["stages"]["write"] == "PENDING"


# ------------------------------------------------------------------ the audit


def audit_bytes(count: int = 60) -> bytes:
    rows = [
        {
            "id": f"r{n:03d}",
            "lineage": "g",
            "messages": [
                {"role": "user", "content": f"Q{n}"},
                {"role": "assistant", "content": f"A{n}"},
            ],
        }
        for n in range(count)
    ]
    return b"".join(b2_corpus.canonical(r) + b"\n" for r in rows)


def test_the_audit_needs_one_person_every_row_and_the_registered_accuracy() -> None:
    train = audit_bytes()
    sample = fact_corpus.audit_sample(train)
    assert len(sample) == 48 and sample == fact_corpus.audit_sample(train)
    assert all(set(r) == {"id", "question", "answer"} for r in sample)
    assert {r["id"] for r in sample} != {
        r["id"] for r in fact_corpus.audit_sample(train + b"")[:40]
    }

    def review(wrong: int = 0, severe: int = 0, **changes: Any) -> dict[str, Any]:
        grades = [
            {"id": r["id"], "accurate": n >= wrong, "severe": n < severe}
            for n, r in enumerate(sample)
        ]
        base = {"kind": "human", "reviewer": "SYNTHETIC person", "train_sha256": sha256(train)}
        return {**base, "grades": grades, **changes}

    assert fact_corpus.audit_result(train, review(2))["passed"] is True
    assert fact_corpus.audit_result(train, review(3))["passed"] is False
    assert fact_corpus.audit_result(train, review(1, severe=1))["passed"] is False
    for bad in (
        review(kind="AI"),
        review(reviewer=""),
        review(train_sha256="0" * 64),
        review(grades=review()["grades"][1:]),
        review(grades=[{**g, "accurate": None} for g in review()["grades"]]),
    ):
        with pytest.raises(ValueError, match="one named person"):
            fact_corpus.audit_result(train, bad)
