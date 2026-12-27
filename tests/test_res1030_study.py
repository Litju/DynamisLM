"""RES-1030: the real B3 study is matched, disjoint from training and fits its envelope."""

from __future__ import annotations

import importlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from projects.harness.charter import load, preflight
from projects.harness.ledger import sha256
from projects.harness.runner import Run
from projects.science import (
    b3_fixture,
    b3_run,
    b3_study,
    b3_worker,
    benchmark,
    checkpoint_screen,
    fact_corpus,
    fact_records,
    student_worker,
    teacher_rows,
)

BANK = benchmark.load()


def engine_rows(keep: int | None = None) -> bytes:
    pairs = [(r, fact_records.build_instruction_specs(r)[0]) for r in fact_corpus.engine_records()]
    return teacher_rows.training_export(
        [fact_corpus._row(r, s, fact_records._default_native_answer(r, s)) for r, s in pairs[:keep]]
    )


TRAIN = engine_rows()
STUDY = b3_study.study(BANK, TRAIN)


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
        "taught": 12,
    }
    prompts = [s.prompt for s in STUDY.slots()]
    assert len(set(prompts)) == len(prompts)


def test_taught_questions_have_registered_answers_and_new_words() -> None:
    taught = [c for c in STUDY.cases if c.taught]
    trained = {r.lineage_group for r in fact_corpus.engine_records()}
    wording = {r.engine_setup + " " + r.engine_question for r in fact_corpus.engine_records()}
    assert len({c.cluster for c in taught}) == 6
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
    charter = load(b3_study.charter(BANK, TRAIN, **plan()))
    assert charter["purpose"] == "DEVELOPMENT"
    assert {b.code for b in preflight(charter)} == {"GPU_NOT_AUTHORIZED", "NO_TRAINING_GRANT"}
    (rule,) = [r for r in charter["decisions"] if r["decision"].startswith("FAVOURABLE")]
    assert ["all_closed_book.estimate", ">=", 8 / 96] in rule["when"]
    assert ["human_check.low", ">", 0] in rule["when"]
    assert charter["generation"]["backend"] == "native"


def test_a_problem_type_without_a_training_row_is_not_asked_as_taught() -> None:
    few = engine_rows(keep=1)
    asked = [c for c in b3_study.study(BANK, few).cases if c.taught]
    assert {c.problem.record.lineage_group for c in asked if c.problem} == set(
        b3_run._lineages(few)
    )
    notes = load(b3_study.charter(BANK, few, **plan()))["controls"]
    assert any(n.startswith("1 taught questions remain") for n in notes)


def test_the_screen_seldom_vetoes_an_equal_arm_and_still_catches_a_collapse() -> None:
    for correct, severe in ((0.95, 0.02), (0.7, 0.15), (0.5, 0.3)):
        assert b3_study.false_veto_rate(correct, severe, draws=4000) < 0.03
    screen = STUDY.screen

    def reply(text: str, tokens: int, finish: str = "eos") -> dict[str, Any]:
        return {"text": text, "tokens": tokens, "finish": finish}

    good = {}
    for item in screen:
        spec = fact_records.build_instruction_specs(item.record)[0]
        good[item.id] = reply(fact_records._default_native_answer(item.record, spec), 700)
    kept = [(True, True)] * 24

    def vetoes(adapted: dict[str, Any], retention: Any = None) -> str:
        found = checkpoint_screen.verdict(screen, good, adapted, retention or kept, b3_study.LIMITS)
        return " ".join(found["vetoes"])

    names = [i.id for i in screen]
    assert vetoes(good) == ""
    # Two unlucky replies and shorter answers in the trained style are no collapse.
    assert vetoes({**good, **{n: reply("I am not sure.", 330) for n in names[:2]}}) == ""
    assert "net_lost_correct" in vetoes({n: reply("I am not sure.", 330) for n in names})
    # Right answers of the trained length pass. A model that says almost nothing does not.
    assert vetoes({n: {**r, "tokens": 90} for n, r in good.items()}) == ""
    assert "length_ratio" in vetoes({n: {**r, "tokens": 30} for n, r in good.items()})
    # The collapse of earlier runs, short and wrong, is still stopped by its answers.
    assert "net_lost_correct" in vetoes({n: reply("It rose.", 90) for n in names})
    assert "new_incomplete" in vetoes(
        {n: {**r, "finish": "length"} if n in names[:3] else r for n, r in good.items()}
    )
    assert "lost_retention" in vetoes(good, [(True, False)] * 3 + kept[3:])


def test_long_prompts_run_last_and_the_deadline_leaves_only_them_unfinished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    decode = importlib.import_module("projects.reason.conversation.recovery_decode")
    jobs: list[tuple[int, int, list[int]]] = []
    clock = [0.0]

    def run(model: Any, requests: list[Any], **k: Any) -> int:
        jobs.append((k["slots"], k["capacity"], [r.key for r in requests]))
        for request in requests:
            hooks[0]()  # The deadline is checked before every step, not only between replies.
            clock[0] += 1
            request.reply = [72, student_worker.STOP_IDS[0]]
            k["finished"](request)
        return 0

    monkeypatch.setattr(decode, "run", run)
    monkeypatch.setattr("projects.science.student_worker.time.monotonic", lambda: clock[0])
    slots = [
        student_worker.Slot("evidence/a", 0, "x" * 500),
        student_worker.Slot("closed_book/a", 1, "short"),
        student_worker.Slot("evidence/b", 2, "y" * 600),
        student_worker.Slot("closed_book/b", 3, "short too"),
    ]
    hooks: list[Any] = []

    class Model:
        def eval(self) -> Any:
            return self

        def register_forward_pre_hook(self, hook: Any) -> Any:
            hooks.append(hook)
            return type("Handle", (), {"remove": lambda self: hooks.remove(hook)})()

    model = Model()
    options: dict[str, Any] = {
        "seed": 5,
        "budget": 50,
        "sampling": {},
        "concurrency": 4,
        "long_prompts": 400,
        "long_concurrency": 2,
    }
    student_worker.generate(
        b3_fixture.ToyTokenizer(), model, slots, tmp_path / "a", until=2.5, **options
    )
    found = student_worker.read_replies((tmp_path / "a").read_bytes(), slots, seed=5)
    assert [(j[0], j[2]) for j in jobs] == [(4, [1, 3]), (2, [0, 2])]
    assert jobs[0][1] < jobs[1][1] and not hooks
    assert {k: r["finish"] for k, r in found.items()} == {
        "closed_book/a": "eos",
        "closed_book/b": "eos",
        "evidence/a": "eos",
        "evidence/b": "unfinished",
    }
    # The random stream belongs to the position, whatever the job.
    assert found["evidence/b"]["seed"] == student_worker.slot_seed(5, 2)


def test_the_window_counts_the_installation_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("projects.science.b3_worker.time.time", lambda: 1000.0)
    monkeypatch.setattr("projects.science.b3_worker.time.monotonic", lambda: 50.0)
    monkeypatch.setenv("DYNAMISLM_STAGE_STARTED", "800.0")
    assert b3_worker._deadline({"window": 1000}) == 50 - 200 + 1000 - b3_worker.CLOSING_SECONDS
    assert b3_worker._deadline({}) == float("inf")


def test_permission_is_checked_before_any_compute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = fact_corpus.audit_sample(TRAIN)
    review = {
        "kind": "human",
        "reviewer": "SYNTHETIC person",
        "train_sha256": sha256(TRAIN),
        "grades": [{"id": r["id"], "accurate": True, "severe": False} for r in sample],
    }
    audit = json.dumps(review).encode()
    grant = json.dumps({"expires": "2027-06-01T00:00:00+00:00"}).encode()
    now = datetime(2026, 12, 27, tzinfo=UTC)

    def run_with(folder: str, audit: bytes) -> Run:
        allowed = {
            "gpu": None,
            "training_grant": sha256(grant),
            "human_audit": sha256(audit),
        }
        raw = b3_study.charter(BANK, TRAIN, **plan(authorization=allowed))
        return Run.create(tmp_path / folder, raw, sha256(raw))

    run = run_with("run", audit)
    with pytest.raises(PermissionError, match="not the one in the charter"):
        b3_study.check_permission(run, TRAIN, grant, b"{}", now)
    # The synthetic sample is too small for the registered audit of 48 rows.
    with pytest.raises(PermissionError, match="did not pass"):
        b3_study.check_permission(run, TRAIN, grant, audit, now)
    monkeypatch.setattr(fact_corpus, "audit_result", lambda *_: {"passed": True})
    with pytest.raises(PermissionError):
        b3_study.check_permission(run, TRAIN, grant, audit, now)  # No live RES-416 grant.
    monkeypatch.setattr(b3_run, "admit", lambda *_: TRAIN)
    b3_study.check_permission(run, TRAIN, grant, audit, now)
    with pytest.raises(PermissionError, match="ends before"):
        b3_study.check_permission(run, TRAIN, grant, audit, datetime(2027, 5, 31, 23, tzinfo=UTC))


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
        b3_study.charter(BANK, TRAIN + json.dumps(row).encode() + b"\n", **plan())


def test_every_training_row_is_seen_once_per_epoch() -> None:
    updates = student_worker.schedule(300, b3_study.RECIPE)
    assert len(updates) == 3 * 38
    assert sorted(i for epoch, rows in updates if epoch == 0 for i in rows) == list(range(300))


def test_the_training_request_names_the_corpus_release() -> None:
    from projects.science import corpus_release

    source = Path(b3_run.__file__).read_text()
    assert f'"{corpus_release.SOURCE_ID}", "{corpus_release.VERSION}"' in source
