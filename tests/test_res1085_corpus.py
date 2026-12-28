"""RES-1085 uses only fabricated inputs in repository tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from projects.football import corpus, corpus_sources, world
from projects.football.inventory import TWELVE_TEST_FAMILIES


def test_v3_twins_reexecute_and_keep_observations() -> None:
    w = world.build_world()
    for family in corpus.TASKS:
        a = corpus.twin(w, family, 1, 2.0, 1.5, True)
        b = corpus.twin(w, family, 1, 2.0, 1.5, False)
        assert a["endpoint"].startswith("-0.5 ")
        assert b["endpoint"] is None and b["reasons"]
        assert "0.5" not in b["messages"][-1]["content"]
        corpus.audit([a, b])
        with pytest.raises(ValueError, match="incomplete"):
            corpus.audit([a])
        with pytest.raises(ValueError, match="refused"):
            corpus.audit([a, dict(b, endpoint=a["endpoint"])])


def test_action_protocol_does_not_encode_target() -> None:
    w = world.build_world()
    modes: dict[str, set[bool]] = {}
    for i in (0, 2):
        for accepted in (False, True):
            r = corpus.twin(w, "cmj", i, 0.3, 0.4, accepted)
            visible = json.loads(r["messages"][0]["content"].split("\n", 1)[1])
            left, right = visible["observations"]
            assert (left["protocol"] == right["protocol"]) is accepted
            modes.setdefault(right["protocol"], set()).add(accepted)
    assert len(modes) == 2 and all(v == {True, False} for v in modes.values())


def test_invalid_source_and_split(tmp_path: Path) -> None:
    a, b = list(corpus.held_out())[:2]
    with pytest.raises(ValueError, match="cross-role"):
        corpus.audit([a, dict(b, role="train")])
    with pytest.raises(ValueError, match="duplicate"):
        corpus.audit([a, a])
    corpus.audit([*corpus.held_out(), *corpus.transfer()])
    with pytest.raises((FileNotFoundError, ValueError)):
        corpus_sources.measured(tmp_path / "missing")


def test_pinned_coverage_and_retention() -> None:
    assert set(corpus.TASKS) == dict(TWELVE_TEST_FAMILIES).keys()
    for split in ("development", "validation"):
        rows = [x for x in corpus.transfer() if x["role"] == split]
        assert len(rows) == 24
        assert {r["family"] for r in rows} == set(corpus.TASKS)
        assert sum(r["decision"] == "change" for r in rows) == 12


def test_prospective_change_checks_leave_ambiguous_answers_open() -> None:
    from projects.football.change_review import change_check

    ref = "-0.027 m"
    for text in (
        "A reduction of 2.7 cm.",
        "The change is **\u22120.027 m**.",
        "A change of \u20130.027 m.",
    ):
        assert change_check(text, ref) == "MATCH"
    assert change_check("An increase of 0.027 m.", ref) == "CONFLICT"
    assert change_check("The change is -0.027 s.", ref) == "CONFLICT"
    assert change_check("The difference is +0.027 m.", None) == "CONFLICT"
    for t in (
        '"A change of +0.027 m" is unsupported.',
        "Values 0.310 m and 0.283 m.",
        "The change is not -0.027 m.",
        "Do not diagnose neuromuscular fatigue.",
    ):
        assert change_check(t, ref) == "REVIEW"


def test_native_assistant_labels_exclude_tool_receipt() -> None:
    from projects.football.corpus_export import encode

    class Tokenizer:
        eos_token_id = 151645
        all_special_tokens = ("<|im_end|>",)

        def apply_chat_template(
            self,
            chat: list[dict[str, str]],
            *,
            tools: object,
            tokenize: bool,
            add_generation_prompt: bool,
        ) -> list[int]:
            codes = {"assistant": 1, "user": 2, "tool": 3}
            ids = [i for m in chat for i in [codes[m["role"]], ord(m["content"]), 151645, 198]]
            return [*ids, 1] if add_generation_prompt else ids

        def decode(self, ids: list[int], *, clean_up_tokenization_spaces: bool) -> str:
            return "".join(map(chr, ids))

    chat = [
        dict(role=r, content=t)
        for r, t in zip(("user", "assistant", "tool", "assistant"), "abcd", strict=True)
    ]
    row = encode(Tokenizer(), {"messages": chat, "tools": [{}]})
    assert row["lengths"] == [2, 2]
    assert [x for x in row["labels"] if x != -100] == [98, 151645, 100, 151645]
    chat[2]["content"] = "x<|im_end|>"
    with pytest.raises(ValueError, match="control token"):
        encode(Tokenizer(), {"messages": chat, "tools": [{}]})


def test_ambiguous_units_or_contradictions_do_not_pass() -> None:
    from projects.football.change_review import change_check

    for text in (
        "A change of 0.01 m/s².",
        "A change of 0.01 m per second.",
        "A difference of 0.01 m. Final answer: 0.02 m.",
    ):
        assert change_check(text, "0.01 m") == "REVIEW"


def test_extra_test_is_excluded_from_verified_operands() -> None:
    capture: corpus.Row = {}
    corpus.twin(world.build_world(), "cmj", 2, 0.25, 0.31, True, capture)
    (entry,) = capture.values()
    assert entry["operands"] == ["observation-2", "observation-3"]
    assert entry["receipt"]["result"]["estimates"][0]["value"] == pytest.approx(0.06)


def test_structural_tool_validation_selects_outer_visits() -> None:
    from projects.football.corpus_layers import archive_tasks

    worlds: dict[str, object] = {}
    rows = archive_tasks(worlds)
    corpus.audit(rows)
    assert len(worlds) == len(rows) == 24
    for r in rows:
        assert r["role"] == "validation"
        req, call, tool, _ = r["messages"]
        assert len(json.loads(req["content"])["observations"]) == 3
        result = json.loads(tool["content"])
        if r["decision"] == "change":
            assert "observation-2" not in call["content"]
            assert "observation-3" in call["content"] and result["operation_executed"]
        else:
            assert result["outcome"] == "ABSTAINED" and result["result"] is None
