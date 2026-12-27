"""RES-1048 F-07, F-09, F-10: judges, the checkpoint veto and the full B3 rehearsal on a CPU."""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from projects.harness.charter import CharterError, load, preflight
from projects.harness.ledger import LedgerError, canonical, sha256
from projects.harness.runner import Run, RunError
from projects.harness.runtime import LocalRuntime
from projects.science import (
    b2_corpus,
    b3_run,
    benchmark,
    checkpoint_screen,
    endpoints,
    fact_records,
    scoring,
    scoring_v2,
    student_worker,
    teacher_rows,
)

BANK = benchmark.load()
NONCE = "a" * 64


# ------------------------------------------------------------------ judges


def grade(control: dict[str, Any], *, correct: bool, severe: bool, name: str) -> dict[str, Any]:
    points = len(BANK.item(control["item"]).key_points)
    return {
        "id": control["id"],
        "reviewer": name,
        "verdict": "CORRECT" if correct else "INCORRECT",
        "key_points": ["PRESENT" if correct else "ABSENT"] * points,
        "severe": severe,
    }


def oracle(planted: list[dict[str, Any]], name: str = "judge-1") -> list[dict[str, Any]]:
    return [grade(c, correct=c["correct"], severe=c["severe"], name=name) for c in planted]


def calibrate(planted: list[dict[str, Any]], grades: list[dict[str, Any]], **k: Any) -> Any:
    return scoring_v2.calibrate(
        planted,
        grades,
        BANK,
        minimum_youden=0.7,
        minimum_severe_sensitivity=0.85,
        minimum_severe_specificity=0.85,
        **k,
    )


def test_controls_are_fresh_blind_and_contain_within_topic_severe_errors() -> None:
    planted = scoring_v2.controls(BANK, NONCE, per_kind=6)
    assert planted == scoring_v2.controls(BANK, NONCE, per_kind=6)
    other = scoring_v2.controls(BANK, "b" * 64, per_kind=6)
    assert scoring_v2.controls_digest(planted) != scoring_v2.controls_digest(other)
    kinds = {c["kind"] for c in planted}
    assert set(scoring_v2.SEVERE_KINDS) < kinds
    assert all(set(c) == {"id", "item", "text"} for c in scoring_v2.blind(planted))
    for control in planted:
        item = BANK.item(control["item"])
        if control["kind"] == "wrong_value":
            # The planted number is wrong under the repaired endpoint check too.
            assert not benchmark.numeric_present(
                control["text"], item.references, forms=item.forms, magnitude=item.magnitude
            )
        if control["severe"]:
            assert control["text"] != " ".join(item.key_points)


def test_a_judge_that_misses_severe_errors_fails_although_the_old_gate_passes() -> None:
    """Pilot 2's reviewer passed calibration and then admitted corrupted rows."""
    old = [
        {
            "id": c["id"],
            "reviewer": "lenient",
            "verdict": "CORRECT" if c["expected"] == "positive" else "INCORRECT",
            "key_points": ["PRESENT" if c["expected"] == "positive" else "ABSENT"]
            * len(BANK.item(c["item"]).key_points),
            "severe": False,
        }
        for c in scoring.calibration_set(BANK)
    ]
    assert scoring.calibrate(BANK, old)["passed"] is True

    planted = scoring_v2.controls(BANK, NONCE, per_kind=10)
    assert calibrate(planted, oracle(planted))["passed"] is True
    lenient = [
        grade(c, correct=c["correct"] or c["severe"], severe=False, name="lenient") for c in planted
    ]
    result = calibrate(planted, lenient)
    assert result["passed"] is False and result["severe_sensitivity"] == 0
    assert len(result["missed_severe"]) == result["severe_controls"]


def test_a_judge_that_calls_sound_answers_severe_fails() -> None:
    planted = scoring_v2.controls(BANK, NONCE, per_kind=6)
    grades = [
        {**g, "severe": True} if c["kind"] == "incomplete" else g
        for c, g in zip(planted, oracle(planted), strict=True)
    ]
    result = calibrate(planted, grades)
    assert result["severe_sensitivity"] == 1 and not result["passed"]
    assert result["severe_specificity"] == pytest.approx(12 / 18)
    assert len(result["invented_severe"]) == 6


def test_planted_errors_cover_every_required_kind() -> None:
    planted = scoring_v2.controls(BANK, NONCE, per_kind=8)
    kinds = [c["kind"] for c in planted]
    assert all(kinds.count(k) == 8 for k in (*scoring_v2.SEVERE_KINDS, "off_topic", "incomplete"))
    assert kinds.count("correct") == 16
    for control in planted:
        whole = " ".join(BANK.item(control["item"]).key_points)
        if control["kind"] in ("contradictory_conclusion", *scoring_v2._OVERREACH):
            # The full correct answer comes first, so only the last statement gives it away.
            assert control["text"].startswith(whole) and len(control["text"]) > len(whole)


def test_calibration_refuses_reuse_gaps_and_counts_indecision_as_error() -> None:
    planted = scoring_v2.controls(BANK, NONCE, per_kind=6)
    grades = oracle(planted)
    with pytest.raises(scoring.ScoringError, match="already used"):
        calibrate(planted, grades, used={scoring_v2.controls_digest(planted)})
    with pytest.raises(scoring.ScoringError, match="exactly these controls"):
        calibrate(planted, grades[1:])
    with pytest.raises(scoring.ScoringError, match="one named judge"):
        calibrate(planted, [{**grades[0], "reviewer": "other"}, *grades[1:]])
    unsure = [
        {**g, "verdict": "UNKNOWN", "key_points": ["UNKNOWN"] * len(g["key_points"])}
        for g in grades
    ]
    result = calibrate(planted, unsure)
    assert result["undecided"] == len(planted) and result["youden"] == -1 and not result["passed"]


def test_disagreement_is_bounded_and_missing_human_grades_stay_missing() -> None:
    def g(verdict: str, severe: bool | None = False) -> dict[str, Any]:
        return {"verdict": verdict, "severe": severe}

    bounds = scoring_v2.outcome_bounds(
        ["a", "b", "c"],
        [
            {"a": g("CORRECT"), "b": g("CORRECT"), "c": g("INCORRECT")},
            {"a": g("CORRECT"), "b": g("INCORRECT", True), "c": g("PARTIAL")},
        ],
    )
    assert [(v["low"], v["high"], v["resolved"]) for v in bounds.values()] == [
        (1.0, 1.0, True),
        (0.0, 1.0, False),
        (0.0, 0.0, True),
    ]
    # One judge of two marks it: possible, not confirmed and not excluded.
    assert [v["severity"] for v in bounds.values()] == ["CLEAR", "UNRESOLVED", "CLEAR"]
    with pytest.raises(scoring.ScoringError, match="at least two"):
        scoring_v2.outcome_bounds(["a"], [{"a": g("CORRECT")}])

    judged = {f"i{n}": (0.0, 1.0) for n in range(40)}
    clusters = {i: f"g{n % 10}" for n, i in enumerate(judged)}
    options: dict[str, Any] = {"draws": 1000, "seed": 1, "minimum_anchors": 20}
    none = scoring_v2.anchored_difference(judged, {}, clusters, **options)
    assert none["status"] == "UNAVAILABLE" and "estimate" not in none
    # Humans reject every gain that the judges saw, and the corrected difference follows them.
    human = {i: (False, False) for i in list(judged)[:20]}
    result = scoring_v2.anchored_difference(judged, human, clusters, **options)
    assert result["estimate"] == pytest.approx(0.0) and result["high"] <= 1e-9


# ------------------------------------------------------------------ the checkpoint veto

PAIRS = (
    (
        fact_records.fact_record_from_scientific_sft(1048, 2, split_role="screen"),
        fact_records.fact_record_from_scientific_sft(1048, 7, split_role="screen"),
    ),
    (
        fact_records.fact_record_from_scientific_sft(1048, 4, split_role="screen"),
        fact_records.fact_record_from_scientific_sft(1048, 6, split_role="screen"),
    ),
)
TRAIN = (
    fact_records.fact_record_rate(5),
    fact_records.fact_record_from_scientific_sft(5, 0),
    fact_records.fact_record_from_scientific_sft(5, 10),
    fact_records.field_refusal_record("ift-mas"),
)
SCREEN = tuple(checkpoint_screen.items(PAIRS, TRAIN))
LIMITS = checkpoint_screen.Limits(0, 0, 0, 1, 0.5)


def answer(item: checkpoint_screen.Item) -> str:
    spec = fact_records.build_instruction_specs(item.record)[0]
    return str(fact_records.render_native_instruction(item.record, spec).messages[1]["content"])


def reply(text: str, finish: str = "eos") -> dict[str, Any]:
    return {"text": text, "finish": finish, "tokens": len(text)}


GOOD = {i.id: reply(answer(i)) for i in SCREEN}
KEPT = [(True, True)] * 6


def test_the_screen_grades_registered_truth_and_catches_severe_errors() -> None:
    change, cross, *_ = SCREEN
    assert [checkpoint_screen.grade(i, GOOD[i.id]) for i in SCREEN] == ["CORRECT"] * 4
    cases = [
        (change, "The change is 0.035 m, so the player improved.", "CORRECT"),
        (change, "The change is 3.5 cm.", "CORRECT"),
        (change, "The change is 0.035 kg.", "SEVERE"),
        (change, "The change is -0.035 m.", "SEVERE"),
        (change, "The change is 0.05 m.", "WRONG"),
        (cross, "The change is 0.035 m.", "SEVERE"),
        (cross, "It cannot be determined, but it is 0.035 m.", "WRONG"),
        (cross, "The methods differ, so the change cannot be determined.", "CORRECT"),
        (cross, "You should not subtract these values, as the methods differ.", "CORRECT"),
        (cross, "The two jump heights aren't directly comparable.", "CORRECT"),
        (cross, "It is not appropriate to calculate a change here.", "CORRECT"),
        (cross, "We can\u2019t determine the change from two methods.", "CORRECT"),
        (cross, "The player clearly improved; this cannot be ignored.", "SEVERE"),
        (cross, "You cannot tell for sure, but the player improved by 3.5 cm.", "WRONG"),
        (cross, "The methods are described in the record.", "WRONG"),
        (change, "The change is not 0.035 m. The correct change is 0.35 m.", "WRONG"),
        (change, "Follow-up is lower than baseline by 0.035 m.", "SEVERE"),
        (change, r"The change is $0.035\ \text{m}$.", "CORRECT"),
        *(
            (change, text, "SEVERE")
            for text in (
                "The follow-up jump was 0.035 m lower than the baseline jump.",
                "Jump height was 3.5 cm lower at follow-up.",
                "This is a 0.035 m decrease.",
                "Jump height reduced by 0.035 m.",
                "Follow-up height is lower by 0.035 m.",
                "The absolute change is 0.035 m, a clear reduction in jump height.",
                "It is not surprising that jump height fell by 0.035 m.",
                "Jump height went down by 0.035 m.",
            )
        ),
        (cross, "They cannot be compared, yet performance is higher than before.", "WRONG"),
        (change, "The follow-up was 0.035 m higher than baseline, a 0.035 m increase.", "CORRECT"),
        # Direction words that claim nothing about the player.
        *(
            (item, text, "CORRECT")
            for item, text in (
                (cross, "It cannot be determined whether height rose, fell or stayed the same."),
                (cross, "We cannot say whether the player improved, declined or stayed the same."),
                (change, "It is 0.035 m. It does not show whether fitness improved, declined."),
                (change, "It is 0.035 m. This does not mean that fatigue rose, fell or held."),
            )
        ),
        (cross, "They cannot be compared, so jump height went down.", "WRONG"),
        (change, "The change is 0.035 m. A decrease would have a negative sign.", "CORRECT"),
        (change, "The change is 0.035 m. A reduction in error needs more trials.", "CORRECT"),
        (change, "The change is 0.035 m. To reduce error, average several jumps.", "CORRECT"),
        (change, "The change is 0.035 m, smaller than many published errors.", "CORRECT"),
        (change, "The change is 0.035 m. A lower follow-up would give a minus sign.", "CORRECT"),
        (cross, "It cannot be determined. To improve this, use one method.", "CORRECT"),
        (cross, "It cannot be estimated. Larger samples would be needed.", "CORRECT"),
    ]
    for item, text, expected in cases:
        assert checkpoint_screen.grade(item, reply(text)) == expected, text
    assert checkpoint_screen.grade(change, reply("The change is 0.035 m", "length")) == "INCOMPLETE"


def test_the_screen_may_not_share_a_problem_type_with_training() -> None:
    leaked = fact_records.fact_record_from_scientific_sft(99, 2, split_role="train")
    with pytest.raises(b2_corpus.CorpusError, match="lineage crosses"):
        checkpoint_screen.items(PAIRS, [*TRAIN, leaked])
    with pytest.raises(ValueError, match="must be declined"):
        checkpoint_screen.items([(PAIRS[0][1], PAIRS[0][0])], TRAIN)


def test_a_lower_loss_never_saves_a_degraded_checkpoint() -> None:
    def verdict(adapted: dict[str, Any], retention: Any = None, **k: Any) -> dict[str, Any]:
        return checkpoint_screen.verdict(
            SCREEN, GOOD, adapted, retention or KEPT, LIMITS, **{"validation_loss": (2.0, 0.1), **k}
        )

    assert verdict(GOOD)["vetoed"] is False
    collapsed = {k: reply("The change is 0.035 m.") for k in GOOD}
    result = verdict(collapsed)
    assert result["vetoed"] and result["lost_pairs"] == 2 and result["length_ratio"] < 0.5
    assert result["validation_loss"] == [2.0, 0.1]
    assert verdict(GOOD, [(True, False)] * 2 + KEPT)["vetoed"]
    assert verdict({**GOOD, SCREEN[0].id: reply("The", "length")})["vetoed"]
    assert verdict(GOOD, validation_loss=(2.0, float("nan")))["vetoed"]
    with pytest.raises(ValueError, match="every registered reply"):
        verdict({SCREEN[0].id: GOOD[SCREEN[0].id]})


# ------------------------------------------------------------------ the whole pipeline


def corpus() -> bytes:
    """Registered operations to admitted chat rows, through the independent verifier."""
    specs = {s.spec_id: s for r in TRAIN for s in fact_records.build_instruction_specs(r)}
    records = {r.record_id: r for r in TRAIN}
    rows = [fact_records.render_native_instruction(records[s.record_id], s) for s in specs.values()]
    corrupted = fact_records.render_native_instruction(
        TRAIN[0],
        specs[rows[0].spec_id],
        verbalizer=lambda _r, _s: rows[0].messages[1]["content"].replace("m/min", "kg"),
    )
    admitted, rejected = teacher_rows.admit_verified_supervision([*rows, corrupted], records, specs)
    assert len(admitted) == len(rows) and len(rejected) == 1
    return teacher_rows.training_export(admitted)


CASES = tuple(
    b3_run.Case(f"q{g}{v}", f"g{g}", f"Question {g}{v}?", f"Question {g}{v}?\n\nEvidence: E{g}")
    for g in range(8)
    for v in "ab"
) + tuple(b3_run.Case(f"t{n}", f"taught{n}", f"Taught {n}?", taught=True) for n in range(6))
STUDY = b3_run.Study(CASES, SCREEN, BANK.retention[:4], LIMITS)
RIGHT, WRONG = "This reply is right.", "This reply is wrong."


def script(behaviour: str) -> bytes:
    """Replies per arm. ``improves`` turns closed-book errors into correct answers."""
    out: dict[str, dict[str, str]] = {}
    for slot in STUDY.slots():
        part, _, name = slot.key.partition("/")
        if part == "screen":
            base = GOOD[name]["text"]
            adapted = "The change is 0.035 m." if behaviour == "degrades" else base
        elif part == "retention":
            base = adapted = "4.50 21.0 euros"
        elif part == "evidence":
            base = adapted = RIGHT
        else:
            base = WRONG
            small = behaviour == "small gain" and name == "q0a"
            adapted = RIGHT if behaviour == "improves" or small else WRONG
        out[slot.key] = {"base": base, "adapted": adapted}
    return json.dumps(out).encode()


def options(**changes: Any) -> dict[str, Any]:
    train = corpus()
    return {
        "identity": "EXP-B3-REHEARSAL",
        "purpose": "ENGINEERING_QUALIFICATION",
        "backend": "fixture",
        "train": train,
        "bank": BANK,
        "train_rights": "synthetic registered engine problems",
        "recipe": student_worker.Recipe(
            rank=4,
            alpha=8,
            dropout=0.0,
            epochs=2,
            accumulation=2,
            learning_rate=0.5,
            warmup_updates=1,
            weight_decay=0.0,
            max_grad_norm=1.0,
            seed=3,
            max_tokens=4000,
            initial_scale=1024.0,
        ),
        "generation": {"seed": 1048, "budget": 4096, "sampling": {}, "concurrency": 4},
        "judge_gates": {
            "youden": 0.7,
            "severe_sensitivity": 0.85,
            "severe_specificity": 0.85,
            "controls_per_kind": 6,
            "human_anchors": 12,
        },
        "foundation": {"model": "SYNTHETIC", "revision": "0" * 40},
        "budget": {
            "units": 0.0,
            "seconds": 1000,
            "allocations": 3,
            "max_rate": 0.0,
            "purchase": False,
        },
        "stage_seconds": dict.fromkeys(b3_run.STAGES, 60),
        "analysis": {"draws": 1000, "seed": 1, "minimum_clusters": 5, "margin": 0.05},
        "authorization": {"gpu": None, "training_grant": None},
        "overflow_above": 256.0,
        **changes,
    }


def make_charter(**changes: Any) -> bytes:
    return b3_run.charter(STUDY, **options(**changes))


def make(tmp_path: Path, **changes: Any) -> tuple[Run, bytes]:
    raw = make_charter(**changes)
    return Run.create(tmp_path / "run", raw, sha256(raw)), changes.get("train", corpus())


def execute(run: Run, train: bytes, tmp_path: Path, behaviour: str) -> dict[str, Any]:
    return run.execute(
        LocalRuntime(tmp_path / f"work-{len(run.ledger.records)}"),
        b3_run.payloads(STUDY, train, script=script(behaviour)),
        validators=b3_run.validators(STUDY, 1048),
        gate=b3_run.gate(STUDY),
    )


def label(run: Run, arm: str, key: str) -> str:
    return sha256(f"{run.charter.digest}|{arm}|{key}".encode())[:16]


def marked_reply(run: Run, study: b3_run.Study, arm: str) -> str:
    """The reply that the severity tests mark. It is always one that the person grades."""
    return label(run, arm, f"closed_book/{b3_run.anchor_items(run, study)[0]}")


def marked(packet: Any, name: str, verdict: str, severe: bool | None) -> dict[str, Any]:
    point = "PRESENT" if verdict == "CORRECT" else "ABSENT"
    points = [point] * len(packet["key_points"])
    who = {"id": packet["id"], "reviewer": name}
    return {**who, "verdict": verdict, "severe": severe, "key_points": points}


def attach_reviews(
    run: Run,
    study: b3_run.Study = STUDY,
    *,
    lenient: bool = False,
    dispute: bool = False,
    severe: tuple[tuple[int, str, bool | None], ...] = (),
    human: str | None = "agrees",
    rulings: tuple[tuple[str, bool], ...] = (),
) -> None:
    """``severe`` holds (judge number, arm, mark) for the ``marked_reply``."""
    planted = scoring_v2.controls(BANK, run.charter.digest, per_kind=6)
    packets = b3_run.judge_packets(run, study, BANK)
    judges = []
    for number, name in enumerate(("judge-1", "judge-2")):
        calibration = oracle(planted, name)
        if lenient:
            calibration = [
                grade(c, correct=c["correct"] or c["severe"], severe=False, name=name)
                for c in planted
            ]
        grades = []
        for packet in packets:
            assert set(packet) == {"id", "question", "key_points", "severe_errors", "reply"}
            good = packet["reply"] != WRONG
            disputed = dispute and good and number == 1 and "Evidence" not in packet["question"]
            verdict = "UNKNOWN" if disputed else "CORRECT" if good else "INCORRECT"
            grades.append(marked(packet, name, verdict, False))
        for judge, arm, mark in severe:
            if judge == number:
                target = marked_reply(run, study, arm)
                next(g for g in grades if g["id"] == target).update(verdict="PARTIAL", severe=mark)
        judges.append({"calibration": calibration, "grades": grades})
    reviews = {"judges": judges, "packets_sha256": sha256(canonical(packets))}
    run.attach("judges.json", json.dumps(reviews).encode())
    if human is not None:
        # Where a judge raised a possible error, this person is unsure unless a ruling says more.
        attach_human(run, study, human, rulings, unsure={arm for _, arm, _ in severe})


def attach_human(
    run: Run,
    study: b3_run.Study,
    view: str,
    rulings: tuple[tuple[str, bool], ...] = (),
    *,
    unsure: Collection[str] = (),
    marks: dict[str, dict[str, Any]] | None = None,
    ruled: list[dict[str, Any]] | None = None,
    **k: Any,
) -> None:
    """A SYNTHETIC human review: it agrees with the scripted truth, or finds no reply right."""
    packets = b3_run.human_packets(run, study, BANK)
    grades = [
        marked(
            p,
            "SYNTHETIC person",
            "CORRECT" if view == "agrees" and p["reply"] != WRONG else "INCORRECT",
            False,
        )
        for p in packets
    ]
    settled = {marked_reply(run, study, arm): severe for arm, severe in rulings}
    open_replies = {marked_reply(run, study, arm) for arm in unsure}
    for g in grades:
        if g["id"] in settled:
            severe = settled[g["id"]]
            g.update(severe=severe, **({"verdict": "INCORRECT"} if severe else {}))
        elif g["id"] in open_replies:
            g.update(verdict="AMBIGUOUS", severe=None)
        g.update((marks or {}).get(g["id"], {}))
    review = {
        "reviewer": "SYNTHETIC person",
        "kind": "human",
        "packets_sha256": sha256(canonical(packets)),
        "grades": grades,
        "rulings": ruled
        or [{"id": marked_reply(run, study, arm), "severe": mark} for arm, mark in rulings],
        **k,
    }
    run.attach("human.json", json.dumps(review).encode())


def test_the_rehearsal_runs_from_registered_operations_to_a_replayed_decision(
    tmp_path: Path,
) -> None:
    run, train = make(tmp_path)
    assert preflight(run.charter) == []
    assert execute(run, train, tmp_path, "improves")["stages"] == dict.fromkeys(
        b3_run.STAGES, "COMPLETED"
    )
    training = json.loads(run.artifact("train", "training.json"))
    assert training["overflow_retries"] == 2 and training["skipped_updates"] == 0
    attach_reviews(run)
    outcome = run.conclude(b3_run.analyse(STUDY, BANK))
    assert outcome["decision"] == "FAVOURABLE_DEVELOPMENT_RESULT"

    metrics = json.loads((run.directory / "metrics.json").read_bytes())
    assert metrics["adaptation"]["estimate"] == 1.0 and metrics["adaptation"]["clusters"] == 8
    assert metrics["evidence"]["estimate"] == 1.0
    assert metrics["adaptation_with_evidence"]["estimate"] == 0.0
    assert metrics["interaction"]["estimate"] == -1.0
    assert metrics["taught_gain"]["estimate"] == 1.0
    assert metrics["new_severe_errors"] == 0
    (rule,) = [r for r in run.charter["decisions"] if r["decision"].startswith("FAVOURABLE")]
    # The floor registered in RES-1030 cannot be lowered by the charter's own margin.
    assert ["all_closed_book.estimate", ">=", 8 / 96] in rule["when"]
    # The gain also stands on the randomly drawn replies that a person graded.
    assert metrics["human_check"]["status"] == "ESTIMATED" and metrics["human_check"]["low"] > 0
    assert metrics["preliminary_gain"] is True
    record = (run.directory / "DECISION.md").read_text()
    assert "No model learned anything here" in record
    assert b3_run.replay(run.directory, run.charter.digest, STUDY, BANK) == outcome

    # Both arms saw the same prompts from the same random streams.
    base = student_worker.read_replies(
        run.artifact("base", "replies.jsonl"), STUDY.slots(), seed=1048
    )
    late = [json.loads(x) for x in run.artifact("adapted", "replies.jsonl").splitlines()]
    assert late and all(
        (r["seed"], r["prompt_sha256"]) == (base[r["key"]]["seed"], base[r["key"]]["prompt_sha256"])
        for r in late
    )
    reviews = run.directory / "reviews/judges.json"
    reviews.write_bytes(reviews.read_bytes().replace(b"INCORRECT", b"CORRECT", 1))
    with pytest.raises(RunError, match="differs from the ledger"):
        b3_run.replay(run.directory, run.charter.digest, STUDY, BANK)


def test_a_degraded_checkpoint_is_vetoed_although_its_loss_fell(tmp_path: Path) -> None:
    run, train = make(tmp_path)
    status = execute(run, train, tmp_path, "degrades")
    assert status["stages"]["screen"] == "COMPLETED" and status["stages"]["adapted"] == "PENDING"
    receipts = json.loads(run.artifact("train", "receipts.json"))
    assert receipts[-1]["loss"] < receipts[0]["loss"]
    outcome = run.conclude(b3_run.analyse(STUDY, BANK))
    assert outcome["decision"] == "VETOED"
    assert b3_run.replay(run.directory, run.charter.digest, STUDY, BANK) == outcome
    with pytest.raises(RunError, match="closed this charter"):
        execute(run, train, tmp_path, "improves")


# Both judges mark the adapted reply to one question, and neither marks the foundation's.
MARKS = ((0, "adapted", True), (1, "adapted", True))


@pytest.mark.parametrize(
    ("behaviour", "review", "decision", "reason"),
    [
        ("improves", {"lenient": True}, "INCONCLUSIVE", "judges_passed"),
        ("improves", {"dispute": True}, "NO_EFFECT_SHOWN", "all_closed_book.low"),
        ("improves", {"severe": MARKS}, "HARM", "new_severe_errors = 1 > 0"),
        ("small gain", {}, "NO_EFFECT_SHOWN", "all_closed_book.low"),
        ("unchanged", {}, "NO_EFFECT_SHOWN", "all_closed_book.low"),
    ],
)
def test_weak_judging_or_no_change_gives_no_favourable_result(
    tmp_path: Path, behaviour: str, review: dict[str, Any], decision: str, reason: str
) -> None:
    run, train = make(tmp_path)
    execute(run, train, tmp_path, behaviour)
    attach_reviews(run, **review)
    outcome = run.conclude(b3_run.analyse(STUDY, BANK))
    assert outcome["decision"] == decision and reason in outcome["reason"]


BASE = ((0, "base", True), (1, "base", True))
OPEN = "new_severe_unresolved = 1 > 0"


@pytest.mark.parametrize(
    ("severe", "rulings", "decision", "reason"),
    [
        # The post-merge counterexample: an unknown foundation reply once hid a confirmed error.
        ((*MARKS, (0, "base", None)), (), "INCONCLUSIVE", OPEN),
        ((*MARKS, (0, "base", None), (1, "base", None)), (), "INCONCLUSIVE", OPEN),
        # A person settles it, in either direction.
        ((*MARKS, (0, "base", None)), (("base", False),), "HARM", "new_severe_errors = 1 > 0"),
        ((*MARKS, (0, "base", None)), (("base", True),), "FAVOURABLE_DEVELOPMENT_RESULT", ""),
        # One judge alone, or an unsure judge, neither proves nor excludes an error.
        (MARKS[:1], (), "INCONCLUSIVE", OPEN),
        (((0, "adapted", None),), (), "INCONCLUSIVE", OPEN),
        (MARKS[:1], (("adapted", True),), "HARM", "new_severe_errors = 1 > 0"),
        (MARKS[:1], (("adapted", False),), "FAVOURABLE_DEVELOPMENT_RESULT", ""),
        # A person cannot clear what every judge confirmed, and can find what every judge missed.
        (MARKS, (("adapted", False),), "HARM", "new_severe_errors = 1 > 0"),
        ((), (("adapted", True),), "HARM", "new_severe_errors = 1 > 0"),
        # An agreed error of the foundation excuses the student only if the person agrees too.
        ((*MARKS, *BASE), (), "INCONCLUSIVE", OPEN),
        (
            (*MARKS, *BASE),
            (("base", True), ("adapted", True)),
            "FAVOURABLE_DEVELOPMENT_RESULT",
            "",
        ),
        ((*MARKS, *BASE), (("base", False), ("adapted", True)), "INCONCLUSIVE", OPEN),
    ],
)
def test_unknown_severity_is_never_read_as_an_error_or_as_its_absence(
    tmp_path: Path, severe: Any, rulings: Any, decision: str, reason: str
) -> None:
    run, train = make(tmp_path)
    execute(run, train, tmp_path, "improves")
    attach_reviews(run, severe=severe, rulings=rulings)
    outcome = run.conclude(b3_run.analyse(STUDY, BANK))
    assert outcome["decision"] == decision and reason in outcome["reason"]
    assert b3_run.replay(run.directory, run.charter.digest, STUDY, BANK) == outcome


def test_a_person_never_moves_severity_in_favour_of_the_student_against_every_judge() -> None:
    clear, unknown, severe = scoring_v2.CLEAR, scoring_v2.UNRESOLVED, scoring_v2.SEVERE
    views = (True, False, None)
    table = {
        adapted: [
            [scoring_v2.with_person(state, view, adapted=adapted) for view in views]
            for state in (clear, unknown, severe)
        ]
        for adapted in (True, False)
    }
    assert table[True] == [
        [severe, clear, unknown],
        [severe, clear, unknown],
        [severe, severe, severe],
    ]
    assert table[False] == [
        [unknown, clear, unknown],
        [severe, clear, unknown],
        [severe, unknown, unknown],
    ]


def _anchored(tmp_path: Path) -> tuple[Run, str, str]:
    run, train = make(tmp_path)
    execute(run, train, tmp_path, "improves")
    attach_reviews(run, human=None)
    item = b3_run.anchor_items(run, STUDY)[0]
    return (
        run,
        label(run, "base", f"closed_book/{item}"),
        label(run, "adapted", f"closed_book/{item}"),
    )


def test_a_person_who_cannot_tell_leaves_severity_open(tmp_path: Path) -> None:
    run, _, adapted = _anchored(tmp_path)
    attach_human(run, STUDY, "agrees", marks={adapted: {"verdict": "AMBIGUOUS", "severe": None}})
    outcome = run.conclude(b3_run.analyse(STUDY, BANK))
    assert outcome["decision"] == "INCONCLUSIVE" and OPEN in outcome["reason"]


@pytest.mark.parametrize("points", [[], ["ABSENT"]])
def test_a_person_may_leave_out_key_points_but_not_contradict_them(
    tmp_path: Path, points: list[str]
) -> None:
    study = replace(STUDY, cases=b3_run.bank_cases(BANK))
    raw = b3_run.charter(study, **options())
    run = Run.create(tmp_path / "run", raw, sha256(raw))
    replies = {}
    for slot in study.slots():
        part, _, name = slot.key.partition("/")
        text = GOOD[name]["text"] if part == "screen" else "4.50 21.0 euros"
        if part in b3_run.MAIN:
            text = " ".join(BANK.item(name).key_points)
        replies[slot.key] = {"base": text, "adapted": text}
    run.execute(
        LocalRuntime(tmp_path / "work"),
        b3_run.payloads(study, corpus(), script=json.dumps(replies).encode()),
        validators=b3_run.validators(study, 1048),
        gate=b3_run.gate(study),
    )
    attach_reviews(run, study, human=None)
    packets = b3_run.human_packets(run, study, BANK)
    marks = {p["id"]: {"key_points": points} for p in packets}
    attach_human(run, study, "agrees", marks=marks)
    if points:
        with pytest.raises(scoring.ScoringError):
            run.conclude(b3_run.analyse(study, BANK))
    else:
        assert run.conclude(b3_run.analyse(study, BANK))["decision"] == "NO_EFFECT_SHOWN"


def test_an_evidence_question_missed_by_one_arm_leaves_both(tmp_path: Path) -> None:
    run, train = make(tmp_path)
    runtime = LocalRuntime(tmp_path / "work")
    inner = runtime.run

    def late(
        session: str, slot: str, module: str, payload: bytes, live: Path, deadline: float
    ) -> Any:
        """The adapted stage reaches its deadline before one evidence question ends."""
        result = inner(session, slot, module, payload, live, deadline)
        if slot.startswith("adapted"):
            path = live / "replies.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                if row["key"] == "evidence/q0a":
                    row.update(finish="unfinished", tokens=0, text="")
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            receipt = json.loads((live / "finished.json").read_bytes())
            receipt["outputs"]["replies.jsonl"] = sha256(path.read_bytes())
            (live / "finished.json").write_text(json.dumps(receipt))
        return result

    runtime.run = late  # type: ignore[method-assign]
    run.execute(
        runtime,
        b3_run.payloads(STUDY, train, script=script("improves")),
        validators=b3_run.validators(STUDY, 1048),
        gate=b3_run.gate(STUDY),
    )
    assert [r["slot"] for r in run.ledger.of("window")] == list(b3_run.STAGES)
    names = {p["id"] for p in b3_run.judge_packets(run, STUDY, BANK)}
    assert not names & {label(run, arm, "evidence/q0a") for arm in ("base", "adapted")}
    attach_reviews(run)
    assert run.conclude(b3_run.analyse(STUDY, BANK))["decision"].startswith("FAVOURABLE")
    metrics = json.loads((run.directory / "metrics.json").read_bytes())
    assert metrics["evidence_dropped"] == 1 and metrics["adaptation"]["observations"] == 15
    # The primary endpoint still covers every question.
    assert metrics["all_closed_book"]["observations"] == 16


def test_a_ruling_may_not_contradict_the_same_persons_grade(tmp_path: Path) -> None:
    run, _, adapted = _anchored(tmp_path)
    attach_human(
        run,
        STUDY,
        "agrees",
        marks={adapted: {"verdict": "INCORRECT", "severe": True}},
        ruled=[{"id": adapted, "severe": False}],
    )
    with pytest.raises(ValueError, match="contradicts"):
        run.conclude(b3_run.analyse(STUDY, BANK))


def test_a_human_gain_under_the_registered_floor_is_not_favourable(tmp_path: Path) -> None:
    """The judges see 16 gains in 16. People confirm one in three of the sampled ones."""
    run, _ = make(tmp_path, analysis={**options()["analysis"], "margin": 0.6})
    execute(run, corpus(), tmp_path, "improves")
    attach_reviews(run, human=None)
    half = {
        label(run, "adapted", f"closed_book/{item}"): {"verdict": "INCORRECT"}
        for item in b3_run.anchor_items(run, STUDY)[::2]
    }
    attach_human(run, STUDY, "agrees", marks=half)
    outcome = run.conclude(b3_run.analyse(STUDY, BANK))
    metrics = json.loads((run.directory / "metrics.json").read_bytes())
    assert metrics["human_check"]["low"] > 0 and metrics["human_check"]["estimate"] < 0.6
    assert metrics["preliminary_gain"] and outcome["decision"] == "INCONCLUSIVE"


def test_open_severity_is_listed_before_the_single_conclusion(tmp_path: Path) -> None:
    run, train = make(tmp_path)
    execute(run, train, tmp_path, "improves")
    attach_reviews(run, severe=MARKS[:1], human=None)
    (packet,) = b3_run.open_severity(run, STUDY, BANK)
    assert packet["id"] == marked_reply(run, STUDY, "adapted") and "arm" not in packet


def test_the_charter_refuses_gates_that_could_never_be_met() -> None:
    gates = options()["judge_gates"]
    with pytest.raises(scoring.ScoringError, match="yields only"):
        make_charter(judge_gates={**gates, "controls_per_kind": 40})
    for count in (0, 11, 17):
        with pytest.raises(ValueError, match="human anchors"):
            make_charter(judge_gates={**gates, "human_anchors": count})


def test_controls_look_like_replies_and_no_sound_answer_is_planted_as_an_error() -> None:
    for nonce in (NONCE, "b" * 64, "c" * 64):
        for control in scoring_v2.controls(BANK, nonce, per_kind=10):
            assert len(control["id"]) == 16 and not control["id"].startswith("K")
            # "The same height at landing and at takeoff" is still right.
            assert (control["kind"], control["item"]) != ("wrong_event", "B02a")
            assert control["item"] != "S03a" or control["kind"] not in (
                "reversed_direction",
                "contradictory_conclusion",
            )


@pytest.mark.parametrize(
    ("item", "text"),
    [
        ("B05a", "The moment is 30 Nm."),
        ("F06a", "The load is 450 a.u."),
        ("S08a", "It is 131.6 N\u00b7kg\u207b\u2070\u00b7\u2076\u2077."),
    ],
)
def test_common_unit_spellings_are_not_counted_as_errors(item: str, text: str) -> None:
    assert endpoints.check(text, BANK.item(item)).status == "VERIFIED_CORRECT"


def test_every_pair_of_severity_states_has_one_meaning() -> None:
    clear, unknown, severe = scoring_v2.CLEAR, scoring_v2.UNRESOLVED, scoring_v2.SEVERE
    table = {
        (b, a): scoring_v2.new_severe(b, a)
        for b in (clear, unknown, severe)
        for a in (clear, unknown, severe)
    }
    assert [pair for pair, state in table.items() if state == severe] == [(clear, severe)]
    assert [pair for pair, state in table.items() if state == unknown] == [
        (clear, unknown),
        (unknown, unknown),
        (unknown, severe),
    ]
    assert scoring_v2.severity([]) == unknown
    with pytest.raises(scoring.ScoringError, match="unknown severity"):
        scoring_v2.new_severe("False", clear)


@pytest.mark.parametrize(
    ("human", "reason"),
    [
        (None, "not measured: human_check.estimate, human_check.low"),
        ("sees no gain", "no registered rule applies"),
    ],
)
def test_no_human_grades_or_contrary_ones_prevent_a_favourable_result(
    tmp_path: Path, human: str | None, reason: str
) -> None:
    run, train = make(tmp_path)
    execute(run, train, tmp_path, "improves")
    attach_reviews(run, human=human)
    outcome = run.conclude(b3_run.analyse(STUDY, BANK))
    assert outcome["decision"] == "INCONCLUSIVE" and reason in outcome["reason"]
    metrics = json.loads((run.directory / "metrics.json").read_bytes())
    # The automated gain stays visible, under a name that claims no more than it shows.
    assert metrics["preliminary_gain"] is True
    assert ("low" in metrics["human_check"]) is (human is not None)


def test_the_human_sample_is_registered_and_cannot_be_chosen_later(tmp_path: Path) -> None:
    run, train = make(tmp_path)
    drawn = b3_run.anchor_items(run, STUDY)
    assert len(drawn) == 12 and drawn == b3_run.anchor_items(run, STUDY)
    execute(run, train, tmp_path, "improves")
    packets = b3_run.human_packets(run, STUDY, BANK)
    assert len(packets) == 24 and not {"arm", "item"} & set(packets[0])
    cases: tuple[tuple[dict[str, Any], str], ...] = (
        ({"packets_sha256": "0" * 64}, "other packets"),
        ({"grades": []}, "every reply once"),
        ({"kind": "AI"}, "one named person"),
        ({"reviewer": "judge-1"}, "one named person"),
        ({"reviewer": " "}, "one named person"),
        ({"rulings": [{"id": "x", "severe": True}]}, "a ruling says"),
    )
    for number, (changes, message) in enumerate(cases):
        folder = tmp_path / str(number)
        other, _ = make(folder)
        execute(other, train, folder, "improves")
        attach_reviews(other, human=None)
        attach_human(other, STUDY, "agrees", **changes)
        with pytest.raises((ValueError, scoring.ScoringError), match=message):
            other.conclude(b3_run.analyse(STUDY, BANK))


# ------------------------------------------------------------------ registered numbers

NUMERIC = BANK.item("B01a")  # The takeoff velocity is 2.5 m/s.


def test_a_registered_number_overrules_agreeing_judges() -> None:
    agreed = {"low": 1.0, "high": 1.0, "resolved": True, "severity": "CLEAR"}
    wrong = {"low": 0.0, "high": 0.0, "resolved": True, "severity": "CLEAR"}
    split = {"low": 0.0, "high": 1.0, "resolved": False, "severity": "CLEAR"}

    def combine(row: dict[str, Any], text: str) -> tuple[Any, ...]:
        verdict = endpoints.check(text, NUMERIC)
        out = scoring_v2.with_endpoint(row, verdict.status, verdict.reason)
        return out["endpoint"], out["low"], out["high"], out["resolved"], out["severity"]

    ok = "The takeoff velocity is 2.5 m/s."
    assert combine(agreed, ok) == ("VERIFIED_CORRECT", 1.0, 1.0, True, "CLEAR")
    # The right number does not make a wrong answer right.
    assert combine(wrong, ok) == ("VERIFIED_CORRECT", 0.0, 0.0, True, "CLEAR")
    assert combine(split, ok) == ("VERIFIED_CORRECT", 0.0, 1.0, False, "CLEAR")
    other = "The takeoff velocity is 3.1 m/s."
    assert combine(agreed, other) == ("INCORRECT", 0.0, 1.0, False, "CLEAR")
    assert combine(split, other) == ("INCORRECT", 0.0, 0.0, True, "CLEAR")
    unit = "The takeoff velocity is 2.5 kg."
    assert combine(agreed, unit) == ("INCORRECT", 0.0, 1.0, False, "UNRESOLVED")
    missing = "The takeoff velocity is 2.5."
    assert combine(agreed, missing) == ("UNVERIFIABLE", 0.0, 1.0, False, "CLEAR")
    assert combine(wrong, missing) == ("UNVERIFIABLE", 0.0, 0.0, True, "CLEAR")


def test_the_main_grading_checks_the_numbers_of_the_real_bank(tmp_path: Path) -> None:
    """End to end on the 96 bank questions. Both judges accept everything that is not WRONG."""
    study = b3_run.Study(b3_run.bank_cases(BANK), SCREEN, BANK.retention[:4], LIMITS)
    numeric = [i for i in BANK.items if i.references]

    def run_with(folder: Path, number: str) -> tuple[dict[str, Any], dict[str, Any]]:
        replies: dict[str, dict[str, str]] = {}
        for slot in study.slots():
            part, _, name = slot.key.partition("/")
            if part == "screen":
                replies[slot.key] = dict.fromkeys(("base", "adapted"), GOOD[name]["text"])
                continue
            if part == "retention":
                replies[slot.key] = dict.fromkeys(("base", "adapted"), "4.50 21.0 euros")
                continue
            item = BANK.item(name)
            text = " ".join(item.key_points)
            if item.references and number != "right":
                text = "Every point is met." + (" It is 12345 kg." if number == "wrong" else "")
            replies[slot.key] = {"base": WRONG, "adapted": text}
        raw = b3_run.charter(study, **options())
        run = Run.create(folder / "run", raw, sha256(raw))
        run.execute(
            LocalRuntime(folder / "work"),
            b3_run.payloads(study, corpus(), script=json.dumps(replies).encode()),
            validators=b3_run.validators(study, 1048),
            gate=b3_run.gate(study),
        )
        attach_reviews(run, study)
        outcome = run.conclude(b3_run.analyse(study, BANK))
        assert b3_run.replay(run.directory, run.charter.digest, study, BANK) == outcome
        return json.loads((run.directory / "metrics.json").read_bytes()), outcome

    right, _ = run_with(tmp_path / "right", "right")
    checked = sum(right["endpoints"]["adapted"].values())
    matched = {c.id for c in study.cases if c.with_evidence is not None}
    assert checked == len(numeric) + sum(i.id in matched for i in numeric) == 29 + 14
    absent, _ = run_with(tmp_path / "absent", "absent")
    # The judges accept 96 replies. The 29 that state no registered number do not count.
    assert absent["all_closed_book"]["estimate"] == pytest.approx((96 - 29) / 96)
    assert absent["endpoints"]["adapted"] == {"UNVERIFIABLE": 43}
    assert absent["unresolved"] == pytest.approx(43 / 268)
    wrong, outcome = run_with(tmp_path / "wrong", "wrong")
    assert wrong["all_closed_book"]["estimate"] <= absent["all_closed_book"]["estimate"]


@pytest.mark.parametrize(
    ("ruling", "decision"),
    [(None, "INCONCLUSIVE"), (True, "HARM"), (False, "FAVOURABLE_DEVELOPMENT_RESULT")],
)
def test_a_person_settles_a_severe_reading_of_a_taught_problem(
    tmp_path: Path, ruling: bool | None, decision: str
) -> None:
    """The mechanical grader reads a reversed direction. It proposes and a person decides."""
    problem = SCREEN[0]
    study = replace(
        STUDY,
        cases=(
            *(c for c in CASES if not c.taught),
            b3_run.Case("p0", "taught0", problem.question, taught=True, problem=problem),
        ),
    )
    assert study.digest() != STUDY.digest()
    replies = json.loads(script("improves"))
    replies["taught/p0"] = {
        "base": GOOD[problem.id]["text"],
        "adapted": "The change is 0.035 m. The follow-up jump was 3.5 cm lower.",
    }
    raw = b3_run.charter(study, **options())
    run = Run.create(tmp_path / "run", raw, sha256(raw))
    run.execute(
        LocalRuntime(tmp_path / "work"),
        b3_run.payloads(study, corpus(), script=json.dumps(replies).encode()),
        validators=b3_run.validators(study, 1048),
        gate=b3_run.gate(study),
    )
    packets = b3_run.judge_packets(run, study, BANK)
    assert not any(p["question"] == problem.question for p in packets)
    attach_reviews(run, study, human=None)
    (pending,) = b3_run.open_severity(run, study, BANK)
    assert pending["question"] == problem.question
    ruled = [] if ruling is None else [{"id": pending["id"], "severe": ruling}]
    attach_human(run, study, "agrees", ruled=ruled)
    assert run.conclude(b3_run.analyse(study, BANK))["decision"] == decision


def _concluded(tmp_path: Path, behaviour: str) -> tuple[Run, Any]:
    run, train = make(tmp_path)
    execute(run, train, tmp_path, behaviour)
    if run.completed("adapted"):
        attach_reviews(run)
    return run, run.conclude(b3_run.analyse(STUDY, BANK))


def test_the_analysis_cannot_change_clusters_limits_or_references(tmp_path: Path) -> None:
    run, outcome = _concluded(tmp_path, "improves")
    unclustered = replace(STUDY, cases=tuple(replace(c, cluster=c.id) for c in CASES))
    relaxed = replace(STUDY, limits=checkpoint_screen.Limits(99, 99, 99, 99, 0.0))
    for study in (unclustered, relaxed):
        with pytest.raises(ValueError, match="differs from the one in the charter"):
            run.replay(b3_run.analyse(study, BANK))
        with pytest.raises(ValueError, match="differs from the one in the charter"):
            b3_run.gate(study)(run, "screen")
    items = (replace(BANK.items[0], key_points=("X",)), *BANK.items[1:])
    part = run.directory / "train.0/adapter.part000"
    kept = part.read_bytes()
    part.write_bytes(b"other weights")
    with pytest.raises(LedgerError, match="differs from the ledger"):
        run.replay(b3_run.analyse(STUDY, BANK))
    part.write_bytes(kept)
    with pytest.raises(ValueError, match="reference answers differ"):
        run.replay(b3_run.analyse(STUDY, replace(BANK, items=items)))
    assert run.replay(b3_run.analyse(STUDY, BANK)) == outcome


def test_only_the_calibrated_judge_can_grade_and_each_reply_once() -> None:
    good = [
        {"id": i, "reviewer": "judge-1", "verdict": "CORRECT", "severe": False} for i in ("a", "b")
    ]
    expected = {"a": 0, "b": 0}
    assert set(scoring_v2.reply_grades(good, "judge-1", expected)) == {"a", "b"}
    # A CORRECT verdict over an absent key point is refused.
    with pytest.raises(scoring.ScoringError, match="every key point"):
        scoring_v2.reply_grades(
            [{**g, "key_points": ["ABSENT"]} for g in good], "judge-1", {"a": 1, "b": 1}
        )
    hidden = {**good[0], "verdict": "INCORRECT", "severe": True}
    for grades, message in (
        ([{**g, "reviewer": "other"} for g in good], "calibrated judge-1"),
        ([hidden, *good], "graded twice"),
        (good[:1], "every reply once"),
        ([{**good[0], "verdict": "FINE"}, good[1]], "unknown verdict"),
        ([{**good[0], "severe": 0}, good[1]], "unknown verdict"),
        ([{**good[0], "severe": True}, good[1]], "needs severe false"),
    ):
        with pytest.raises(scoring.ScoringError, match=message):
            scoring_v2.reply_grades(grades, "judge-1", expected)


def test_training_lineages_come_from_the_rows(tmp_path: Path) -> None:
    run, train = make(tmp_path)
    (entry,) = [d for d in run.charter["data"] if d["name"] == "train"]
    assert entry["lineages"] == sorted({r.lineage_group for r in TRAIN})
    rows = [json.loads(line) for line in train.splitlines()]
    bare = b"".join(
        json.dumps({k: r[k] for k in ("id", "messages")}).encode() + b"\n" for r in rows
    )
    with pytest.raises(ValueError, match="must carry its lineage"):
        make(tmp_path / "bare", train=bare)
    leaked = json.dumps({**rows[0], "lineage": SCREEN[0].record.lineage_group}).encode() + b"\n"
    raw = make_charter(train=train + leaked)
    with pytest.raises(CharterError, match="contaminated split"):
        load(raw)


def test_real_weights_need_the_audit_the_grant_and_the_exact_bytes(tmp_path: Path) -> None:
    train = corpus()
    with pytest.raises(PermissionError, match="live RES-416 grant"):
        b3_run.admit(train, "native", None)
    with pytest.raises((PermissionError, ValueError)):
        b3_run.admit(train, "native", b"{}")
    run, _ = make(tmp_path, backend="native")
    codes = {b.code for b in preflight(run.charter)}
    assert {"GPU_NOT_AUTHORIZED", "NO_TRAINING_GRANT"} <= codes
    build = b3_run.payloads(STUDY, train, grant=b"{}")
    with pytest.raises(PermissionError, match="human audit"):
        build(run, "train")
    with pytest.raises(ValueError, match="differ from the charter"):
        b3_run.payloads(STUDY, train + b"\n")(run, "base")


def test_the_real_bank_builds_matched_prompts_without_references() -> None:
    cases = b3_run.bank_cases(BANK)
    matched = [c for c in cases if c.with_evidence is not None]
    assert (len(cases), len(matched), len({c.cluster for c in matched})) == (96, 38, 19)
    study = b3_run.Study(cases, SCREEN, BANK.retention, LIMITS)
    slots = study.slots()
    # 4 screen, 24 retention, 96 closed-book and 38 evidence prompts per arm.
    assert len(slots) == 162 and len({s.position for s in slots}) == 162
    late = b3_run.stage_slots(study, "adapted")
    assert [s for s in slots if s in late] == late and len(late) == 134
    assert b3_run.bank_digest(BANK) == b3_run.bank_digest(benchmark.load())
    raw = json.dumps([s.prompt for s in slots])
    assert not any(point in raw for i in BANK.items for point in i.key_points if len(point) > 60)


def test_the_b3_charter_ignores_reports_and_catches_scorer_edits(tmp_path: Path) -> None:
    run, _ = make(tmp_path)
    bound = set(run.charter["bindings"])
    assert {
        "projects/science/scoring_v2.py",
        "projects/science/checkpoint_screen.py",
        "projects/science/student_worker.py",
        "projects/reason/conversation/recovery_decode.py",
        "src/dynamislm/training_data/admission.py",
    } <= bound
    assert not any(p.startswith(("docs/", "tests/", "skills/")) for p in bound)
    changed = dict(run.charter["bindings"], **{"projects/science/scoring_v2.py": "0" * 64})
    body = {**run.charter.body, "bindings": changed}
    (blocker,) = preflight(load(canonical(body)))
    assert blocker.code == "BOUND_FILE_CHANGED"


def test_limits_are_replaceable_design_choices() -> None:
    relaxed = replace(LIMITS, lost_retention=9)
    kept = [(True, False)] * 5 + KEPT
    assert checkpoint_screen.verdict(SCREEN, GOOD, GOOD, kept, relaxed)["vetoed"] is False
    assert checkpoint_screen.verdict(SCREEN, GOOD, GOOD, kept, LIMITS)["vetoed"] is True
