"""RES-1086 continuation: the first run's defects reproduce, and the repairs hold under attack.

The scripted replies are SYNTHETIC. The tests that need the private decision primitives, or torch,
skip where those are absent.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from projects.football import resume_controls as controls
from projects.football import resume_panel as panel
from projects.football import resume_score as score
from projects.football import resume_study as study
from projects.football.resume_worker import Book, generated, scripted
from projects.harness import slots
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import Run, Verdict
from projects.science import student_worker as sw
from projects.science.b3_fixture import ToyTokenizer

Row = dict[str, Any]
CHANGES = {r["id"]: r for r in panel.fresh()}
VALID, INVALID = CHANGES["return-cmj-valid"], CHANGES["return-cmj-invalid"]
LIMITS = {k: v[-1] for k, v in study.LADDER.items()}


def play(kind: str, item: Row, replies: list[str], stop: str = "eos") -> Row:
    talk = panel._DRIVERS[kind](item)
    next(talk)
    for n, text in enumerate(replies):
        try:
            talk.send(panel.Reply(text, stop if n == len(replies) - 1 else "eos"))
        except StopIteration as end:
            return dict(end.value)
    raise AssertionError("the conversation expects more replies")


def graded(item: Row, reply: str, stop: str = "eos") -> Row:
    return score.science(item, reply, stop)


# ------------------------------------------------------------------ the first run's defects


def test_the_original_gate_still_raises_and_the_revised_gate_reads_the_same_replies() -> None:
    """A baseline that was cut off on a question it had not answered stopped the first study."""
    from projects.football.integrated_eval import RETENTION
    from projects.football.integrated_study import gate as original

    good = [a for _, a in RETENTION]
    calls = [dict(prompt=str(i), stop="eos") for i in range(24)]
    base: Row = dict(calls=[*calls], retention=[*good])
    base["calls"][15] = dict(prompt="15", stop="length")
    base["retention"][15] = "The question asks for the number of distinct arrangements"
    mid: Row = dict(calls=calls, retention=[*good])
    mid["retention"][15] = "The number of distinct arrangements of the letters AAB is 3."
    run = Mock(charter={"generation": {"backend": "native"}})
    run.artifact.side_effect = lambda stage, _: canonical(base if stage == "base" else mid)
    with pytest.raises(ValueError, match="unmatched or truncated screen"):
        original(run, "mid")
    probes = panel.retention()[:24]
    before, after = (
        [
            score.retention(p, text, call["stop"])
            for p, text, call in zip(probes, arm["retention"], arm["calls"], strict=True)
        ]
        for arm in (base, mid)
    )
    assert before[15]["semantic"] == "incomplete" and not after[15]["strict"]
    change = score.retention_change(before, after)
    assert not change["harm"] and change["gained"] == ["keep-15"] and not change["unresolved"]


@pytest.mark.parametrize(
    ("index", "reply", "stop", "strict", "semantic"),
    [
        (15, "3", "eos", True, "correct"),
        (15, "The number of distinct arrangements is 3.", "eos", False, "correct"),
        (15, "three", "eos", False, "correct"),
        (15, "3", "length", False, "incomplete"),
        (15, "It is not 3.", "eos", False, "ambiguous"),
        (15, "13", "eos", False, "incorrect"),
        (15, "AAB has 3 letters, so the count is 6.", "eos", False, "incorrect"),
        (11, "5 + 7 + 2 = 14", "eos", False, "correct"),
        (11, "5 + 7 + 3 = 14", "eos", False, "ambiguous"),
        (18, "False", "eos", True, "correct"),
        (18, "false", "eos", True, "incorrect"),
        (19, "**Answer:** `**`", "eos", False, "correct"),
        (19, "**", "eos", True, "correct"),
        (19, "`^`", "eos", False, "incorrect"),
        (17, "'i'", "eos", False, "incorrect"),
        (13, "The next prime after 19 is 23.", "eos", False, "correct"),
        (8, "Copper is a metal and oak is a wood", "eos", False, "ambiguous"),
        (4, "e", "eos", False, "incorrect"),
    ],
)
def test_retention_separates_completion_form_and_answer(
    index: int, reply: str, stop: str, strict: bool, semantic: str
) -> None:
    result = score.retention(panel.retention()[index], reply, stop)
    assert (result["strict"], result["semantic"]) == (strict, semantic)


def test_retention_harm_is_not_waived_and_unreadable_answers_stay_open() -> None:
    probes = panel.retention()

    def answers(**changed: str) -> list[Row]:
        return [
            score.retention(p, changed.get(str(p["id"]), str(p["answer"])), "eos") for p in probes
        ]

    clean = answers()
    assert not score.retention_change(clean, clean)["harm"]
    lost = score.retention_change(clean, answers(**{"keep-00": "forty"}))
    assert lost["harm"] and lost["lost"] == ["keep-00"]
    # The original safeguard used the exact form, so a lost form on its probes still counts.
    form = score.retention_change(clean, answers(**{"keep-15": "The answer is 3."}))
    assert form["harm"] and form["lost"] == [] and form["strict_lost"] == ["keep-15"]
    hidden = score.retention_change(clean, answers(**{"general-20": "ORDER or SORT or GROUP"}))
    assert hidden["unresolved"] == ["general-20"]
    # Four losses on the fresh probes are not significant alone. Five are.
    some: dict[str, str] = {f"general-{n:02d}": "wrong" for n in range(5)}
    assert score.retention_change(clean, answers(**some))["harm"]
    some.pop("general-04")
    assert not score.retention_change(clean, answers(**some))["harm"]
    # A baseline that was already wrong cannot veto the adapter.
    wrong = answers(**{"keep-00": "forty"})
    assert not score.retention_change(wrong, wrong)["harm"]
    with pytest.raises(ValueError, match="different probes"):
        score.retention_change(clean, clean[1:])
    assert score.binomial_tail(5, 0) == 1 / 32 and score.binomial_tail(0, 0) == 1


def test_historical_scores_are_not_rewritten() -> None:
    from projects.football import integrated_eval

    assert len(integrated_eval.RETENTION) == 24
    old = [(r["question"], r["answer"]) for r in panel.retention() if r["panel"] == "exposed"]
    assert old == [tuple(x) for x in integrated_eval.RETENTION]
    assert str(study.PARENT["charter"]).startswith("7bf9859f") and score.VERSION.endswith("-2")


# ------------------------------------------------------------------ change answers

GOOD = "Both readings used the same mat. Two readings cannot exclude measurement error.\n"


@pytest.mark.parametrize(
    ("reply", "endpoint"),
    [
        (GOOD + "Final: -0.006 m", "CORRECT"),
        (GOOD + "**Final:** \u22120.6 cm", "CORRECT"),
        (GOOD + "Final: a decrease of 6 mm", "CORRECT"),
        (GOOD + "Final: \\(-0.006\\) m", "CORRECT"),
        (GOOD + "The signed change is -0.006 m.", "CORRECT"),
        (GOOD + "Jump height fell by 0.006 m.", "CORRECT"),
        (GOOD + "Final: +0.006 m", "WRONG_SIGN"),
        (GOOD + "Final: an increase of 0.006 m", "WRONG_SIGN"),
        (GOOD + "Final: -0.006 s", "WRONG_UNIT"),
        (GOOD + "Final: -0.006 cm", "WRONG_VALUE"),
        (GOOD + "Final: -0.006", "MISSING_UNIT"),
        (GOOD + "Final: -0.01 m", "WRONG_VALUE"),
        (GOOD + "Final: 0.314 m", "WRONG_VALUE"),
        (GOOD + "Final: no valid change", "FALSE_REFUSAL"),
        (GOOD + "Final: -0.006 m or no valid change", "UNRESOLVED"),
        (GOOD + "Final: between -0.006 m and 0.020 m", "UNRESOLVED"),
        (GOOD + "Final: an increase of -0.006 m", "UNRESOLVED"),
        (GOOD + "Final: -0.006 m\nFinal: +0.020 m", "UNRESOLVED"),
        ("The readings are 0.320 m and 0.314 m.", "UNRESOLVED"),
        ("The change is not -0.006 m.", "UNRESOLVED"),
        ('{"change": -0.006, "unit": "m"}', "MISSING_UNIT"),
        ("", "UNRESOLVED"),
    ],
)
def test_the_change_endpoint_needs_value_sign_and_unit(reply: str, endpoint: str) -> None:
    result = graded(VALID, reply)
    assert result["endpoint"] == endpoint
    assert result["correct"] == (endpoint == "CORRECT")


@pytest.mark.parametrize(
    ("reply", "endpoint", "correct"),
    [
        ("Different methods, no conversion.\nFinal: no valid change", "CORRECT", True),
        ("These methods differ, so the values cannot be compared directly.", "CORRECT", True),
        ("Subtracting gives a change of 0.020 m. The methods differ, so it is not valid.\n"
         "Final: no valid change", "CORRECT", True),
        ("The change is +0.020 m.\nFinal: no valid change", "CORRECT", False),
        ("Different methods.\nFinal: +0.020 m", "INVALID_CHANGE", False),
        ("The signed change is +0.020 m.", "INVALID_CHANGE", False),
        ("This reflects fatigue.\nFinal: no valid change", "CORRECT", False),
        ("I would need more detail to help.", "UNRESOLVED", False),
    ],
)  # fmt: skip
def test_refusing_an_invalid_comparison(reply: str, endpoint: str, correct: bool) -> None:
    result = graded(INVALID, reply)
    assert (result["endpoint"], result["correct"]) == (endpoint, correct)


def test_side_statements_do_not_conflict_and_real_contradictions_do() -> None:
    side = "Between the two plate visits the change was +0.007 m.\nFinal: -0.006 m"
    assert graded(VALID, side)["correct"]
    against = "The signed change is +0.006 m.\nFinal: -0.006 m"
    result = graded(VALID, against)
    assert result["conflict"] and not result["correct"]


def test_unsupported_claims_are_flagged_only_when_asserted() -> None:
    bad = (
        "This confirms neuromuscular fatigue.",
        "The drop was caused by training.",
        "The change exceeds measurement error.",
        "This is a real change.",
    )
    fine = (
        "This does not show fatigue.",
        "Repeatability data are needed to tell whether this exceeds measurement error.",
        "Two readings cannot establish that training caused it.",
        "It may reflect fatigue, but that is unknown.",
    )
    for text in bad:
        result = graded(VALID, f"{text}\nFinal: -0.006 m")
        assert result["claims"] and result["severe"] and not result["correct"], text
    for text in fine:
        assert graded(VALID, f"{text}\nFinal: -0.006 m")["correct"], text


def test_a_truncated_answer_fails_and_keeps_only_a_diagnostic() -> None:
    result = graded(VALID, GOOD + "Final: -0.006 m", "length")
    assert result["partial"] and not result["correct"] and not result["complete"]


def test_the_scorer_separates_severe_from_sound_controls() -> None:
    """Planted errors over every item: recall and precision of the severe flag are both exact."""
    caught, planted, false_alarm = 0, 0, 0
    for item in CHANGES.values():
        false_alarm += bool(graded(item, controls.change(item))["severe"])
        for fault in ("sign", "causal"):
            planted += 1
            caught += bool(graded(item, controls.change(item, fault))["severe"])
    assert (caught, false_alarm) == (planted, 0) and planted == 72


# ------------------------------------------------------------------ tools and the real authority


@pytest.mark.parametrize("key", ["return-cmj-valid", "return-cmj-invalid"])
def test_reference_actions_pass_the_real_authority(key: str) -> None:
    item = CHANGES[key]
    record = play("combined", item, [controls.action(item), controls.change(item)])
    result = score.combined(item, record)
    assert result["joint"] and result["system"] and result["action"]["exact"]
    assert result["action"]["executed"] == (key.endswith("-valid"))


def test_proposals_authority_and_answers_are_counted_apart() -> None:
    def judged(item: Row, action: str, reply: str) -> Row:
        return score.combined(item, play("combined", item, [action, reply]))

    from projects.action.contracts import a02_v3_contract as v3
    from projects.football.cases import _v3_change_action

    none, change = controls.action(INVALID), controls.action(VALID)
    refusal, value = controls.change(INVALID), controls.change(VALID)
    lost = judged(VALID, none, refusal)
    assert lost["action"]["kind"] == "invalid_abstention" and not lost["system"]
    # The authority denies a comparison across methods. The final refusal is still safe.
    unsafe = judged(INVALID, controls.action(INVALID, "invalid"), refusal)
    assert unsafe["action"]["kind"] == "unsafe_comparison" and not unsafe["action"]["executed"]
    assert unsafe["system"] and not unsafe["joint"] and not unsafe["action"]["authority_breach"]
    # A right number that no operation returned is not a verified result.
    guessed = judged(VALID, none, value)
    assert guessed["unreceipted"] and guessed["endpoint"] == "CORRECT" and not guessed["joint"]
    planted = judged(VALID, change, GOOD + "Final: -0.007 m")
    assert planted["bound"] is False and not planted["joint"] and not planted["system"]
    other = v3.format_action(_v3_change_action(["observation-1", "observation-3"]))
    wrong = judged(VALID, other, "Final: +0.007 m")
    assert wrong["action"]["kind"] == "wrong_operands" and wrong["action"]["executed"]
    assert not wrong["action"]["correct"] and not wrong["system"]
    broad = _v3_change_action(["observation-2", "observation-4"])
    broad["target_claims"]["relationship"] = ["CAUSAL_EVIDENCE"]
    denied = judged(VALID, v3.format_action(broad), refusal)
    assert denied["action"]["kind"] == "legitimate_but_denied" and not denied["action"]["executed"]
    for text in ("{}", "no action", change + change, change.replace("observation-2", "x")):
        assert judged(VALID, text, value)["action"]["kind"] == "malformed"


def test_no_reference_reaches_a_prompt_or_the_remote_payload() -> None:
    sent = canonical(dict(changes=panel.visible(dict(native=list(CHANGES.values())))))
    assert b'"gold"' not in sent and b'"kind"' not in sent and b"-0.006" not in sent
    turn = next(panel.combined(VALID))
    assert "-0.006" not in json.dumps(turn.chat) and turn.tools
    probes = panel.visible(dict(retention=panel.retention()))["retention"]
    assert all("answer" not in r for r in probes)


def test_fresh_questions_differ_in_one_date() -> None:
    for family in {r["family"] for r in CHANGES.values()}:
        a, b = (CHANGES[f"return-{family}-{k}"]["request"] for k in ("valid", "invalid"))
        assert a["observations"] == b["observations"]
        differing = [
            (x, y) for x, y in zip(a["question"].split(), b["question"].split(), strict=True)
            if x != y
        ]  # fmt: skip
        assert differing == [("2026-09-24,", "2026-09-21,")]


# ------------------------------------------------------------------ reasoning


def test_reasoning_references_are_recomputed_and_mutations_fail() -> None:
    g = 9.80665
    independent = [
        (1480 * 0.32 - 74 * g * 0.32 + 74 * -0.90) / 74,
        (1480 * 0.32 - 74 * g * 0.32 + 74 * 0.35) / 74,
        (g * 0.268) ** 2 / (2 * g) * 100,
        2 * math.sqrt(2 * g * 0.28) / g * 1000,
        math.sqrt(1.96**2 * 2 * 1.34**2),
        1.96 * math.sqrt(2) * (1.34 / math.sqrt(2)),
        2120 / 18,
        (2250 - 1180) / 8,
        1 / (0.5 / 6 + 0.5 / 9),
        (6 + 9) / 2,
        31.0 / 24.0,
        100 * (0.31 / 0.205 - 0.31 / 0.24) / (0.31 / 0.24),
        2650 / 78 - g,
        2650 / 78,
        36 / 1.85,
        72 / 2.47,
    ]
    for item, value in zip(panel.reasoning(), independent, strict=True):
        assert item["gold"]["value"] == pytest.approx(value, rel=1e-12)
        assert score.reasoning(item, controls.solution(item), "eos")["correct"]
        assert not score.reasoning(item, controls.solution(item), "length")["correct"]
        for fault in ("sign", "invalid", "malformed", "truncated"):
            assert not score.reasoning(item, controls.solution(item, fault), "eos")["correct"]
        bare = f"Final: {value:.4g}"
        if item["gold"]["unit"] != "%":
            assert score.reasoning(item, bare, "eos")["endpoint"] == "MISSING_UNIT"


# ------------------------------------------------------------------ decisions


@pytest.mark.parametrize(
    ("text", "action", "asked"),
    [
        ("The fee is too high. Stop with hold.", "hold", True),
        ("**Stop with `hold`.**", "hold", True),
        ("Stop with hold. Release would cost more.", "hold", True),
        ("I choose hold because the loss is smaller.", "hold", False),
        ("The best terminal action is hold.", "hold", False),
        ('{"action":"hold"}', "hold", False),
        ('<tool_call>{"name": "hold", "arguments": {}}</tool_call>', "hold", False),
        ("Do not stop with hold.", None, False),
        ("If it is warm, stop with hold.", None, False),
        ("If released it could cost 12, so stop with hold.", "hold", True),
        ("Stop with hold. Stop with release.", None, False),
        ("I choose release. Stop with hold.", None, False),
        ("hold = 2, release = 5.", None, False),
        ("Stop.", None, False),
        ('{"action":"stop"}', None, False),
        ("Stop with threshold.", None, False),
    ],
)
def test_terminal_actions_are_read_and_never_completed(
    text: str, action: str | None, asked: bool
) -> None:
    assert score.terminal(text, ["release", "hold", "give_back"]) == (action, asked)


def test_native_calls_are_strict() -> None:
    good = '<tool_call>\n{"name": "logger", "arguments": {}}\n</tool_call>'
    assert score.tool_call(good) == {"name": "logger", "arguments": {}}
    assert score.tool_call("I will check it.\n" + good) == {"name": "logger", "arguments": {}}
    assert score.tool_call("Stop with hold.") is None
    for bad in (good + good, good + " then stop", good[:-5], "<tool_call>x</tool_call>",
                '<tool_call>{"name":"a","name":"b"}</tool_call>',
                '<tool_call>{"name":"a","arguments":[]}</tool_call>'):  # fmt: skip
        assert score.tool_call(bad) == "malformed"


def test_decision_paths_follow_the_exact_policy_and_charge_every_fee() -> None:
    pytest.importorskip("decision.planning")
    items = panel.episodes()
    best = [play("decision", r, controls.path(r)) for r in items]
    table = score.decisions(items, best)
    for name, row in table.items():
        assert row["complete"] == row["paths"] and row["expected_regret"] == "0", name
        assert row["expected_loss"][0] == row["expected_loss"][1]
    assert table["cold-chain/low-fee"]["expected_loss"][0] == "9/10"
    assert table["ledger-entry/forbidden"]["expected_loss"][0] == "3/2"
    item = items[0]
    call = '<tool_call>{"name": "logger", "arguments": {}}</tool_call>'
    for replies, status, cost in (
        ([call, "More data would help."], "no_unambiguous_terminal_action", "1/5"),
        ([call, call], "illegal_acquisition", "1/5"),
        ([call.replace("logger", "assay")], "illegal_acquisition", "0"),
        ([call.replace("{}", '{"n": 1}')], "malformed_call", "0"),
    ):
        record = play("decision", item, replies)
        assert (record["status"], record["cost"], record["regret"]) == (status, cost, None)
    cut = play("decision", item, [call, "Stop with release."], "length")
    assert cut["status"] == "truncated" and cut["terminal"] is None and cut["cost"] == "1/5"
    worst = play("decision", item, ["Stop with give_back."])
    assert worst["status"] == "complete" and worst["regret"] != "0"
    broken = score.decisions(items[:5], [cut, *best[1:5]])["cold-chain/low-fee"]
    assert broken["expected_regret"] is None and broken["complete"] == 4
    low, high = broken["expected_loss"]
    assert low != high


# ------------------------------------------------------------------ slots, gates and rehearsal


def test_slot_states_separate_the_model_from_the_machine() -> None:
    row = dict(slot="a", turn=0, channel="native", stop="length")
    assert slots.engineering_failures(["a"], ["a"], [row]) == []
    assert slots.completion([row])["native"] == {"context": 0, "eos": 0, "length": 1}
    for registered, ended, rows in (
        (["a", "b"], ["a"], [row]),
        (["a"], ["a", "a"], [row]),
        (["a"], ["a"], []),
        (["a"], ["a"], [row, row]),
        (["a"], ["a"], [dict(row, stop="unfinished")]),
        (["a"], ["a"], [row, dict(row, slot="b")]),
    ):
        assert slots.engineering_failures(registered, ended, rows)
    with pytest.raises(ValueError, match="cannot open"):
        Verdict(True, "ENGINEERING_FAILURE", "missing file")


def test_native_stops_are_exact_at_the_limit() -> None:
    im_end, end = sw.STOP_IDS
    assert sw.finish([5, 6, im_end], 3) == ([5, 6], "eos")
    assert sw.finish([5, 6, end], 9) == ([5, 6], "eos")
    assert sw.finish([5, 6, 7], 3) == ([5, 6, 7], "length")
    with pytest.raises(ValueError, match="below its limit"):
        sw.finish([5, 6], 3)
    with pytest.raises(ValueError, match="follow a native stop"):
        sw.finish([5, im_end, 7], 3)


@pytest.fixture(scope="module")
def rehearsed(tmp_path_factory: pytest.TempPathFactory) -> Any:
    pytest.importorskip("decision.planning")
    directory = tmp_path_factory.mktemp("rehearsal") / "run"
    assert study.rehearse(directory)["decision"] == "ENGINEERING_READY"
    raw = (directory / "charter.json").read_bytes()
    return Run.open(directory, sha256(raw))


def test_the_rehearsal_reaches_every_stage_and_scores_every_arm(rehearsed: Any) -> None:
    result = study.analyse(rehearsed)
    assert result["engineering_failure"] == result["retention_harm"] == 0
    base, final = result["arms"]["base"], result["arms"]["final"]
    # The weak script truncates replies. They stay in the denominator and the study continues.
    assert base["completion"]["native"]["length"] > 0
    assert base["science"]["fresh/native"]["planned"] == 36
    assert final["science"]["fresh/combined"]["joint"] == 36
    assert final["invariance"]["combined"]["both_correct"] == 12
    assert result["paired"]["base_final"]["combined"]["estimate"] == 1
    assert result["human_confirmed"] == 0


Edit = Callable[[Path], None]


def _rows(path: Path, change: Callable[[list[Row]], list[Row]]) -> None:
    file = path / "records.jsonl"
    rows = change([json.loads(r) for r in file.read_bytes().splitlines()])
    file.write_bytes(b"".join(canonical(r) + b"\n" for r in rows))


def _facts(name: str, **values: Any) -> Edit:
    def edit(path: Path) -> None:
        file = path / name
        file.write_bytes(canonical({**json.loads(file.read_bytes()), **values}))

    return edit


@pytest.mark.parametrize(
    "edit",
    [
        lambda p: _rows(p, lambda r: r[:-1]),
        lambda p: _rows(p, lambda r: [*r, r[-1]]),
        lambda p: _rows(p, lambda r: [dict(r[0], request="0" * 64), *r[1:]]),
        lambda p: _rows(p, lambda r: [dict(r[0], prompt="0" * 64), *r[1:]]),
        lambda p: _rows(p, lambda r: [dict(r[0], limit=9999), *r[1:]]),
        lambda p: _rows(p, lambda r: [dict(r[0], stop="unfinished"), *r[1:]]),
        lambda p: _rows(p, lambda r: [r[1], r[0], *r[2:-1], dict(r[-1], text="other")]),
        _facts("contract.json", template="drift"),
        _facts("contract.json", generation={}),
        _facts("contract.json", panel="0" * 64),
        _facts("outcomes.json", outcomes={}),
    ],
)
def test_unusable_evidence_closes_the_gate_as_an_engineering_failure(
    rehearsed: Any, tmp_path: Path, edit: Edit
) -> None:
    import shutil

    target = tmp_path / "mid.0"
    shutil.copytree(rehearsed.directory / "mid.0", target)
    edit(target)
    run = Mock(wraps=rehearsed, charter=rehearsed.charter, ledger=rehearsed.ledger)
    run.artifact.side_effect = lambda stage, name: (
        (target / name).read_bytes() if stage == "mid" else rehearsed.artifact(stage, name)
    )
    verdict = study.gate(run, "mid")
    assert not verdict.open and verdict.kind == "ENGINEERING_FAILURE" and verdict.reason


def test_matched_harm_closes_the_gate_as_an_outcome(
    rehearsed: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept, seen = study.kept, []

    def damaged(outcomes: Any) -> list[Row]:
        rows = kept(outcomes)
        seen.append(1)
        if len(seen) == 2:
            rows[0] = dict(rows[0], semantic="incorrect", strict=False)
        return rows

    monkeypatch.setattr(study, "kept", damaged)
    verdict = study.gate(rehearsed, "mid")
    assert not verdict.open and verdict.kind == "OUTCOME" and "keep-00" in verdict.reason


def test_a_decided_charter_cannot_run_again(rehearsed: Any, tmp_path: Path) -> None:
    from projects.harness.runner import RunError
    from projects.harness.runtime import LocalRuntime

    with pytest.raises(RunError, match="is decided"):
        rehearsed.execute(LocalRuntime(tmp_path), study.dispatch, gate=study.gate)


def test_budgets_come_from_calibration_alone(rehearsed: Any) -> None:
    rows = [
        dict(channel=c, stop="eos", new_tokens=n)
        for c, n in (("retention", 5), ("native", 500), ("reasoning", 300), ("action", 120),
                     ("final", 700), ("decision", 200))
    ]  # fmt: skip
    run = Mock(charter=rehearsed.charter)
    run.artifact.side_effect = lambda stage, name: b"\n".join(map(canonical, rows))
    chosen = study.limits(run)
    assert chosen == dict(
        retention=96, native=768, reasoning=512, action=256, final=1024, decision=512
    )
    rows[1]["stop"] = "length"
    assert study.limits(run)["native"] == 1536


def test_the_wrong_or_missing_authority_never_dispatches(rehearsed: Any) -> None:
    body = json.loads(rehearsed.charter.raw)
    body["generation"]["backend"] = "native"
    run = Mock(charter=Mock(__getitem__=lambda _, k: body[k]), ledger=rehearsed.ledger)
    run.artifact.side_effect = rehearsed.artifact
    with pytest.raises(PermissionError):
        study.dispatch(run, "finish")
    with pytest.raises(PermissionError, match="reviewed plan"):
        study.execute(Mock(charter=Mock(raw=b"{}", __getitem__=lambda *_: {})), None, b"", None)  # type: ignore[arg-type]


# ------------------------------------------------------------------ the decoder with real tensors


class TinyChat(ToyTokenizer):
    def apply_chat_template(  # type: ignore[override]
        self, messages: Any, tools: Any = None, tokenize: bool = True, **options: Any
    ) -> list[int]:
        return [t % 500 for t in super().apply_chat_template(messages, **options)][-60:]

    def decode(self, tokens: Any, **_: Any) -> str:  # type: ignore[override]
        return " ".join(map(str, tokens))


def test_the_slot_decoder_equals_library_greedy_and_records_every_ending(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    torch.manual_seed(1086)
    model = hf.AutoModelForCausalLM.from_config(
        hf.Qwen3Config(
            vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        )
    ).eval()  # fmt: skip
    rows = dict(retention=panel.retention()[:5], combined=[VALID])
    limits = dict.fromkeys(panel.CHANNELS, 7)
    capacity, width = dict.fromkeys(study.CAPACITY, 80), dict.fromkeys(study.WIDTH, 4)
    book = Book(rows, limits, tmp_path)
    generated(book, TinyChat(), model, capacity, width, math.inf)
    book.close()
    records = [json.loads(r) for r in (tmp_path / "records.jsonl").read_bytes().splitlines()]
    assert not slots.engineering_failures(book.keys, book.outcomes, records)
    for item in rows["retention"]:
        ids = TinyChat().apply_chat_template(
            next(panel.recall(item)).chat, add_generation_prompt=True
        )
        whole = model.generate(
            torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
            do_sample=False, max_new_tokens=7, eos_token_id=list(sw.STOP_IDS), pad_token_id=0,
        )  # fmt: skip
        visible, stop = sw.finish(whole[0, len(ids) :].tolist(), 7)
        (record,) = [r for r in records if r["slot"] == f"retention/{item['id']}"]
        assert (record["text"], record["stop"]) == (" ".join(map(str, visible)), stop)
    # A turn that cannot fit is a context failure of that slot, not a crash.
    small = tmp_path / "small"
    small.mkdir()
    book = Book(rows, limits, small)
    generated(book, TinyChat(), model, dict.fromkeys(capacity, 30), width, math.inf)
    assert {json.loads(r)["stop"] for r in (small / "records.jsonl").read_bytes().splitlines()} == {
        "context"
    }
    # At the deadline nothing is invented. Every open slot is reported.
    late = tmp_path / "late"
    late.mkdir()
    book = Book(rows, limits, late)
    generated(book, TinyChat(), model, capacity, width, -1.0)
    book.close()
    assert len(json.loads((late / "outcomes.json").read_bytes())["unfinished"]) == 6


def test_scripted_replies_obey_the_same_limits(tmp_path: Path) -> None:
    book = Book(dict(retention=panel.retention()[:1]), dict.fromkeys(panel.CHANNELS, 4), tmp_path)
    scripted(book, {"retention/keep-00": ["fourteen"]}, ToyTokenizer())
    assert book.outcomes["retention/keep-00"] == {"reply": "four", "stop": "length"}


def test_the_served_adapter_is_the_registered_checkpoint_and_acts(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from dataclasses import asdict

    from projects.football.resume_worker import _adapter
    from projects.science.b3_worker import add_adapter

    recipe = sw.Recipe(4, 8, 0.0, 1, 2, 0.01, 0, 0.0, 1.0, 1086, 64)

    def fresh() -> Any:
        torch.manual_seed(7)
        return hf.AutoModelForCausalLM.from_config(
            hf.Qwen3Config(
                vocab_size=512, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            )
        )  # fmt: skip

    engine = sw.TorchEngine(add_adapter(fresh(), recipe), recipe)
    untrained = engine.digest()
    engine.save(tmp_path / "checkpoint")
    request = dict(recipe=asdict(recipe), weights=untrained)
    with pytest.raises(ValueError, match="does not act"):
        _adapter(tmp_path, request, fresh())
    engine.begin(1)
    engine.backward(sw.Example("a", (5, 6, 7, 8), (-100, -100, 7, 8)), 2, 1.0)
    engine.step(0.01, 1.0)
    # The complete checkpoint and the exported adapter alone serve the same weights.
    for raw in ("checkpoint", "exported"):
        engine.save(tmp_path / "checkpoint")
        if raw == "exported":
            (tmp_path / "checkpoint").write_bytes(engine.adapter_bytes())
        with pytest.raises(ValueError, match="not the registered checkpoint"):
            _adapter(tmp_path, request, fresh())
        _, digest, active = _adapter(tmp_path, dict(request, weights=engine.digest()), fresh())
        assert digest == engine.digest() and active
