"""RES-1029: selecting, writing, checking, exporting and auditing the fact corpus, on a CPU."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from projects.harness import colab
from projects.harness import payload as archive
from projects.harness.charter import load, preflight
from projects.harness.ledger import sha256
from projects.harness.runner import Run
from projects.harness.runtime import LocalRuntime
from projects.science import (
    b2_corpus,
    b3_run,
    b3_worker,
    checkpoint_screen,
    fact_corpus,
    fact_records,
    fact_worker,
    review_page,
    statements,
    student_worker,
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

    assert not contradictions("Heart rate was lower during recovery.")
    assert contradictions("Heart rate decreased in the second half.")
    assert not contradictions("The evidence says nothing about the lower limb.")
    # The fall belongs to recovery. It does not excuse a fall in sprint time or in "slower".
    assert contradictions("Sprint performance was lower on the indoor surface.")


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


def test_an_early_stop_loses_a_mixture_of_rows(tmp_path: Path) -> None:
    records = [source_record(f"{PASSAGE} Remark {n}.", n) for n in range(1, 60)]
    study = fact_corpus.Study(records, [], tmp_path)
    rows = study.rows("write")
    engine = [not r.study_specific for r, _ in rows]
    tail = engine[-len(engine) // 3 :]
    assert 0 < sum(tail) < sum(engine) and not all(tail)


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
        ("Baseline jump height decreased by 0.035 m.", [-1]),
        ("Baseline jump height increased by 0.035 m.", [1]),
        ("After training, baseline jump height fell by 3.5 cm.", [-1]),
        ("Baseline jump height became 3.5 cm lower.", [-1]),
        ("Baseline jump height ended 3.5 cm lower after training.", [-1]),
        ("The baseline to post change was 3.5 cm lower.", [-1]),
    ],
)
def test_a_lower_baseline_is_an_increase(text: str, signs: list[int]) -> None:
    assert [sign for sign, _ in statements.moves(text)] == signs


def test_a_reversed_change_of_the_baseline_value_is_severe_in_the_screen() -> None:
    from projects.science import checkpoint_screen

    item = fact_corpus.screen_items()[0]
    (end,) = [q.parsed for q in item.record.quantities if q.role == "derived_endpoint"]
    assert end.si_value > 0

    def grade(word: str) -> str:
        text = f"The absolute change is {end.text}. Baseline jump height {word} by {end.text}."
        return checkpoint_screen.grade(item, {"finish": "eos", "text": text})

    assert grade("decreased") == "SEVERE" and grade("increased") == "CORRECT"


def test_a_direction_of_another_quantity_does_not_excuse_a_contradiction() -> None:
    import re

    source = (
        "Jump height increased in the training group after eight weeks. "
        "Sprint time decreased in the training group after eight weeks."
    )
    fall = re.compile(r"\bdecreas\w+", re.IGNORECASE)
    wrong = "Jump height decreased in the training group after eight weeks."
    right = "Sprint time decreased in the training group after eight weeks."
    assert fact_records._contradicts(wrong, fall, source)
    assert not fact_records._contradicts(right, fall, source)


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
    monkeypatch.setattr(fact_corpus, "contaminated", lambda texts, *_: ["p1" in t for t in texts])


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


NATIVE: dict[str, Any] = {
    "backend": "native",
    "budget": {
        "units": 3.9,
        "seconds": 9300,
        "allocations": 1,
        "max_rate": 1.5,
        "purchase": False,
    },
    "authorization": {"gpu": None, "training_grant": None},
    "minimum_rows": 150,
    "minimum_per_domain": 5,
}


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


def test_a_unit_cut_by_lost_superscripts_is_not_demanded() -> None:
    # The article separates the units with no-break spaces.
    cut = "at 80\u00a0mL\u00a0kg\u22121\u00a0min\u22121 of uptake."
    text = PASSAGE.replace("on an indoor track.", cut)
    texts = [q.parsed.text for q in source_record(text).quantities]
    assert any("30 m" in t for t in texts) and not any("mL" in t or "min" in t for t in texts)


def replies_of(study: Any, stage: str, **changes: Any) -> dict[str, bytes]:
    rows = [
        {
            "id": spec.spec_id,
            "prompt_sha256": sha256(fact_corpus.write_prompt(record, spec).encode()),
            "finish": "eos",
            "text": "x",
            **changes,
        }
        for record, spec in study.rows(stage)
    ]
    return {"replies.jsonl": b"".join(json.dumps(r).encode() + b"\n" for r in rows)}


def test_a_dead_server_a_short_stage_or_another_prompt_is_not_a_finished_stage(
    tmp_path: Path,
) -> None:
    study = fact_corpus.Study([], [], tmp_path)
    check = study.validators()["write"]
    whole = replies_of(study, "write")
    check(whole)
    lines = whole["replies.jsonl"].splitlines(keepends=True)
    check({"replies.jsonl": b"".join(lines[: -len(lines) // 4])})
    for files, message in (
        (replies_of(study, "write", finish="error"), "requests failed"),
        ({"replies.jsonl": b"".join(lines[: len(lines) // 3])}, "rows written"),
        (replies_of(study, "write", prompt_sha256="0" * 64), "another prompt"),
    ):
        with pytest.raises(ValueError, match=message):
            check(files)


def test_every_stage_leaves_time_to_start_all_its_rows() -> None:
    """The first run lost 11 of 27 reviews to a margin that was longer than the stage allowed."""
    pilot = fact_corpus.PILOT_PER_DOMAIN * 9
    # Rows, seconds before the first row, and seconds per row, as measured on the T4.
    measured = {
        "write-pilot": (pilot, 550, 7.0),
        "review-pilot": (pilot, 152, 10.5),
        "write": (265, 110, 7.0),
        # About three rows in four pass the mechanical checks and are due here.
        "review": (195, 152, 10.5),
    }
    for stage, (rows, start, each) in measured.items():
        role = "writer" if stage.startswith("write") else "reviewer"
        window = fact_corpus.STAGE_SECONDS[stage] - fact_worker.LAST_REPLY_SECONDS[role] - start
        slots = 14 if role == "writer" else 8
        assert window >= (rows - slots) * each, stage


def test_a_partly_reviewed_pilot_gives_no_verdict(
    tmp_path: Path, open_screen: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, study = make(tmp_path)
    whole = fact_corpus.Study.written

    def partial(self: Any, run: Run, stage: str) -> Any:
        found = whole(self, run, stage)
        return dict(list(found.items())[:-1]) if stage == "review-pilot" else found

    monkeypatch.setattr(fact_corpus.Study, "written", partial)
    with pytest.raises(ValueError, match="1 of .* were not reviewed"):
        execute(run, study, tmp_path)
    assert not run.ledger.of("gate")


def test_the_real_retention_request_runs_without_a_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = fact_corpus.Study([], [{"id": "p0", "text": "Say hello."}], tmp_path)
    raw = fact_corpus.charter(study, **{**NATIVE, "stage_seconds": fact_corpus.STAGE_SECONDS})
    run = Run.create(tmp_path / "run", raw, sha256(raw))
    files = archive.members(study.payload(run, "retention"))
    (tmp_path / "slots.json").write_bytes(files["slots.json"])
    (tmp_path / "output").mkdir()
    seen: dict[str, Any] = {}
    monkeypatch.setattr(b3_worker, "_foundation", lambda _request: "here")
    monkeypatch.setattr(b3_worker, "_load", lambda _source: ("tokenizer", "model"))
    monkeypatch.setattr(student_worker, "generate", lambda *a, **k: seen.update(k, slots=a[2]))
    b3_worker._generate(tmp_path, json.loads(files["dispatch.json"]), tmp_path / "output")
    assert seen["concurrency"] == 16 and [s.key for s in seen["slots"]] == ["retention/p0"]
    late = json.loads(archive.members(study.payload(run, "write"))["dispatch.json"])
    assert late["seconds"] == fact_corpus.STAGE_SECONDS["write"]


def test_a_second_worker_module_starts_in_the_same_kernel(tmp_path: Path) -> None:
    """Colab keeps one Python process for all stages. Its loaded packages must not go stale."""
    study = fact_corpus.Study([], [{"id": "p0", "text": "Say hello."}], tmp_path)
    raw = fact_corpus.charter(study, **{**NATIVE, "stage_seconds": fact_corpus.STAGE_SECONDS})
    run = Run.create(tmp_path / "run", raw, sha256(raw))
    cells = []
    for stage in ("write", "retention"):
        payload = study.payload(run, stage)
        (tmp_path / f"{stage}.part").write_bytes(payload)
        cell = colab._START.format(
            content=str(tmp_path),
            remote=str(tmp_path / "remote"),
            name=f"{stage}.0",
            parts=[f"{stage}.part"],
            sha256=sha256(payload),
            module=run.charter.stage(stage)["module"],
            marker="OK",
        )
        cells.append(cell.replace("worker.start(directory)", "worker.__file__"))
    done = subprocess.run(
        [sys.executable, "-c", "\n".join(cells)], capture_output=True, text=True, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr[-800:]
    first, second = done.stdout.splitlines()
    assert "write.0" in first and "fact_worker.py" in first
    assert "retention.0" in second and "b3_worker.py" in second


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


def test_the_review_page_is_offline_neutral_and_escapes_its_rows() -> None:
    rows = [{"id": "a", "question": "</script><b>Q", "answer": "A"}]
    text = review_page.page(
        rows, kind="audit", binding={"train_sha256": "0" * 64}, file="audit-review.json"
    )
    assert "</script><b>" not in text and "\\u003c/script>" in text
    assert "http" not in text and "fetch(" not in text
    data = json.loads(text.split('id="data">')[1].split("</script>")[0])
    assert data["rows"] == rows and data["binding"] == {"train_sha256": "0" * 64}
    assert {f[0] for f in data["fields"]} == {"accurate", "severe"}
