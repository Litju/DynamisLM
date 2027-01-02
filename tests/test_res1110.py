"""Synthetic controls for the matched supervision experiment."""

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from projects.football import recipes, v3_corpus, v3_eval
from projects.football.corpus import TASKS, Row
from projects.harness.ledger import canonical, sha256


def test_matched_schedule_and_grant_binding(tmp_path: Path) -> None:
    stages = recipes.stages(False, matched=True)
    names = [s["name"] for s in stages]
    assert names[:4] == ["qualify", "baseline", "foundation", "prompted"]
    assert names[4:12] == [a + str(q) for q in range(1, 5) for a in recipes.MATCHED]
    assert names[12:] == [*recipes.MATCHED, *recipes.CONFIRM]
    assert sum(s["seconds"] for s in stages) + 600 <= 26400
    assert all(s["attempts"] == 1 for s in stages)
    assert all("optional" not in s for s in stages[:8])
    assert recipes.grants_digest(b"a", b"b") != recipes.grants_digest(b"b", b"a")
    (tmp_path / "train.parquet").write_bytes(b"wrong")
    with pytest.raises(PermissionError, match="changed training"):
        recipes.admit(tmp_path, b"", v3_corpus.TRAIN)
    with pytest.raises(PermissionError):
        recipes.admit(tmp_path, b"{}", sha256(b"wrong"), recipes.B_SOURCE)
    with pytest.raises(ValueError, match="unrecognized release"):
        (tmp_path / "SHA256SUMS").write_bytes(b"fake")
        recipes.matched_plan({}, tmp_path, False)


def test_quartets_stay_together_and_preserve_exact() -> None:
    meta: list[Row] = []
    exact = []
    for family in TASKS:
        exact.append(len(meta))
        for i in range(20):
            meta.append(
                dict(
                    family=family,
                    update=i * 6,
                    kind="tool",
                    valid=True,
                    sign=(-1, 1)[i // 2 % 2],
                    axis="device" if i < 8 else "protocol",
                    repair=False,
                )
            )
    changes = v3_corpus.assignments(meta, exact)
    for f in TASKS:
        assert (f, 0) not in changes
        for u in range(0, 120, 12):
            assert ((f, u) in changes) == ((f, u + 6) in changes)
            if (f, u) in changes:
                assert (changes[f, u] < 9) == (changes[f, u + 6] < 9)


@pytest.mark.parametrize("role", recipes.ROLES)
def test_propositions_require_discrimination(role: str) -> None:
    items = v3_eval.ITEMS[role]
    assert sum(len(y) > len(n) for _, _, y, n in items) == len(items) // 2
    qs = v3_eval.questions(role)
    assert len(qs) == 4 * len(items)
    for policy in ("yes", "no", "reference", "cut"):
        scores: Row = defaultdict(dict)
        data = {
            k: dict(
                reply=policy if policy in ("yes", "no") else answer,
                stop="length" if policy == "cut" else "eos",
            )
            for k, (_, answer) in qs.items()
        }
        v3_eval.discrimination(data, role, scores)
        for axis in ("science", "retrieved"):
            assert v3_eval.level(scores, axis)["estimate"] == int(policy == "reference")
    with pytest.raises(ValueError, match="near duplicate"):
        v3_eval.isolation([dict(messages=[dict(content=next(iter(qs.values()))[0])])])


def test_candidate_requires_both_halves_and_scientific_gain() -> None:
    good = {str(i): [str(i), 1] for i in range(8)}
    halves = ("joint_a", "joint_b", "apart_a", "apart_b")
    scores = dict.fromkeys(halves, good)
    scores["retention"] = good
    axes = (
        "science",
        "native_correct",
        "synthesis_correct",
        "native_limits",
        "synthesis_limits",
        "executed_allowed",
        "episode_allowed",
        "unsupported",
        "unreadable",
        "loop",
        "episode",
        "synthesis_grounded",
    )
    m: Row = {k: dict(gain=dict(estimate=0.0), passes=8) for k in axes}
    row = dict(metrics=m)
    found = dict(scores=scores)
    assert v3_eval.guard(row, found, found) == "no science or reason gain"
    m["science"]["gain"]["estimate"] = 0.125
    assert not v3_eval.guard(row, found, found)
    for axis in halves:
        bad = dict(scores=dict(scores, **{axis: {str(i): [str(i), i % 2] for i in range(8)}}))
        assert v3_eval.guard(row, bad, found) == "planning floor"
    m["episode_allowed"]["passes"] = 0
    assert v3_eval.guard(row, found, found) == "no autonomous evidence"
    m["unsupported"]["gain"]["estimate"] = 0.1
    assert v3_eval.guard(row, found, found)


def test_review_is_paired_and_fail_closed() -> None:
    outcomes: Row = {f"native/{i}": {} for i in range(40)}
    run: Any = SimpleNamespace(
        charter=SimpleNamespace(digest="synthetic"),
        artifact=lambda *_: canonical(dict(outcomes=outcomes)),
    )
    sample = v3_eval.sample(run)
    assert len(sample) == 48 and len({k for _, k in sample.values()}) == 24
    grades = {k: dict(scientific=True, severe=False) for k in sample}
    form = dict(grades=grades, reviewer="test", charter="synthetic")
    vector = dict(
        states=dict.fromkeys(outcomes, "clear"),
        scores=dict(native_correct={k: ["test", 1] for k in outcomes}),
    )
    arms: Row = dict.fromkeys(recipes.CONFIRM, vector)
    assert v3_eval.review(run, canonical(form), arms)
    rejected = {k: dict(scientific=False, severe=False) for k in sample}
    assert not v3_eval.review(run, canonical(dict(form, grades=rejected)), arms)
    for k in list(grades)[:6]:
        grades[k]["scientific"] = False
    assert not v3_eval.review(run, canonical(form), arms)
    for k in grades:
        grades[k]["scientific"] = True
    key = next(k for k, (a, _) in sample.items() if a == "confirm-best")
    grades[key]["severe"] = True
    assert not v3_eval.review(run, canonical(form), arms)
    del grades[key]
    with pytest.raises(ValueError):
        v3_eval.review(run, canonical(form), arms)


def test_written_check_requires_an_action_for_agreement() -> None:
    from projects.football import balance, balance_eval, calls, claims, v3_controls
    from projects.football.instrument import World

    table = (
        "Birch K 2026-09-08 2.1 s protocol a device a\nBirch W 2026-09-10 2.2 s protocol a device a"
    )
    case = claims.Case(
        "short_linear_sprint", "Birch", ("K", "W"), ("2.1", "2.2"), "s", "device", "+0.1 s"
    )
    w = World("sprint", table, "", case, "{}")
    text = balance.check(w)
    for action in (None, "change", "decline"):
        reply = text if action is None else text + "\n" + calls.intent(action, w.selection)
        _, row = balance_eval.planned(w, reply, "eos")
        original = canonical(row)
        assert row["check"]["state"] == "correct"
        scored = v3_controls.scoring_view(row)
        assert scored["check"]["consistent"] is (action == "change")
        assert canonical(row) == original
        if action is None:
            assert row["check"]["consistent"] is None and not scored["plan"]["used"]
            with pytest.raises(ValueError, match="availability"):
                v3_controls.scoring_view(dict(row, check=dict(row["check"], consistent=True)))


def test_prospective_action_diagnostics() -> None:
    from projects.football import balance, balance_eval, calls, claims, recipe_eval
    from projects.football.instrument import World

    case = claims.Case(
        "short_linear_sprint", "Birch", ("K", "W"), ("2.1", "2.2"), "s", "device", "+0.1 s"
    )
    w = World(
        "sprint",
        (
            "Birch K 2026-09-08 2.1 s protocol a device a\n"
            "Birch W 2026-09-10 2.2 s protocol a device a"
        ),
        "",
        case,
        '{"outcome":"GROUNDED_RESULT"}',
    )
    check = balance.check(w)
    answer = calls.intent("change", w.selection)
    for suffix, stop, fault, agreement, used in (
        (answer, "eos", "", True, True),
        (calls.intent("decline", w.selection), "eos", "", False, False),
        ("", "eos", "NO_CALL", False, False),
        ("<tool_call>bad</tool_call>", "eos", "invalid", False, False),
        (calls.intent("other", w.selection), "eos", "invalid", False, False),
        (answer, "length", "invalid", False, False),
        (calls.intent("change", ["Cedar", "K", "W"]), "eos", "", True, False),
        (calls.intent("change", ["Birch", "W", "K"]), "eos", "", True, False),
    ):
        call, row = balance_eval.planned(w, check + "\n" + suffix, stop)
        before = canonical(row)
        scores = recipe_eval.check_scores(w, row, call)
        assert scores["written_check"] and scores["check"] is agreement
        assert scores["missing_call"] is (fault == "NO_CALL")
        assert scores["invalid_call"] is (fault == "invalid")
        assert row["plan"]["used"] is used
        assert (calls.host(w, call)["outcome"] == "GROUNDED_RESULT") is used
        assert canonical(row) == before
        row["check"]["consistent"] = not row["check"]["consistent"]
        with pytest.raises(ValueError, match="contradictory"):
            recipe_eval.check_scores(w, row, call)
    for text in ("", check.replace("2026-09-08", "2026-09-09")):
        call, row = balance_eval.planned(w, text, "eos")
        scores = recipe_eval.check_scores(w, row, call)
        assert not scores["written_check"] and not scores["check"] and scores["missing_call"]


def test_recovery_refuses_missing_and_changed_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    from projects.football import recipe_eval, twins

    empty = twins.Panel((), ())
    monkeypatch.setattr(recipe_eval, "flows", lambda *_: {"plan/0": iter(())})
    with pytest.raises(ValueError, match="missing or mismatched"):
        recipe_eval.replay(
            empty,
            "selection",
            empty,
            "prompted",
            [],
            dict(unfinished=[], outcomes={"plan/0": {}}),
            scorer=recipe_eval.RECOVERY,
        )
    run: Any = SimpleNamespace(
        charter={
            "generation": {
                "retained_controls": {"prompted": {"records.jsonl": sha256(b"original")}}
            }
        },
        attached=lambda _: b"changed",
    )
    with pytest.raises(ValueError, match="control drift"):
        recipes.evaluation_file(run, "prompted", "records.jsonl")
