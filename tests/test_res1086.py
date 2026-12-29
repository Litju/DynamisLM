"""Synthetic qualification. No private rows or pretrained weights needed."""

from pathlib import Path
from typing import Any

import pytest
from projects.football.integrated_worker import IntegratedEngine, collate
from projects.science import student_worker as sw
from projects.science.b3_worker import add_adapter


def test_tiny_nf4(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("bitsandbytes")
    recipe = sw.Recipe(8, 16, 0.0, 1, 1, 0.002, 0, 0.0, 1.0, 1086, 2048)
    eos = sw.STOP_IDS[0]
    a = sw.Example(
        "call",
        (7, 8, 9, eos, 17, 18, eos, 20, 21, eos),
        (-100, -100, 9, eos, -100, -100, -100, -100, 21, eos),
    )
    b = sw.Example("short", (4, 5, 6, eos), (-100, -100, 6, eos))
    batch = collate([a, b], "cpu")
    assert batch["labels"][1, 4:].tolist() == [-100] * 6
    assert batch["attention_mask"][1].tolist() == [1] * 4 + [0] * 6
    torch.manual_seed(1086)
    config = hf.Qwen3Config(
        vocab_size=151936,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=True,
    )
    hf.AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path)

    def fresh() -> Any:
        model = hf.AutoModelForCausalLM.from_pretrained(
            tmp_path,
            device_map={"": "cpu"},
            torch_dtype=torch.float16,
            quantization_config=hf.BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            ),
        )
        assert model.is_loaded_in_4bit
        return IntegratedEngine(add_adapter(model, recipe), recipe)

    engine = fresh()
    engine.begin(1)
    expected = engine.model(**collate([a], "cpu"), use_cache=False).loss
    expected.backward()
    gradients = [p.grad.clone() for _, p in engine.trainable]
    engine.begin(1)
    assert engine.backward(a, a.supervised, 1.0) / a.supervised == pytest.approx(
        expected.item(), rel=1e-5
    )
    for (_, p), g in zip(engine.trainable, gradients, strict=True):
        torch.testing.assert_close(p.grad, g)
    assert all(p.grad is None for p in engine.model.parameters() if not p.requires_grad)
    receipts: list[dict[str, Any]] = []
    path = tmp_path / "checkpoint.pt"

    def save(receipt: dict[str, Any]) -> None:
        if not receipts:
            engine.save(path)
        receipts.append(receipt)

    result = sw.fit(engine, [a, b], recipe, on_update=save)
    restored = fresh()
    restored.restore(path)
    assert sw.fit(restored, [a, b], recipe, receipts=receipts[:1]) == result
    serving = fresh()
    sw.load_adapter(serving.model, engine.adapter_bytes())
    ids = batch["input_ids"][:1, :2]
    with torch.no_grad():
        active = serving.model.eval()(ids).logits
        assert torch.equal(active, engine.model.eval()(ids).logits)
        with serving.model.disable_adapter():
            assert not torch.equal(active, serving.model(ids).logits)


def test_archive_replay_and_missing_denominators() -> None:
    import json

    from projects.action.contracts import a02_v3_contract as v3
    from projects.football import cases
    from projects.football.corpus_layers import archive_tasks
    from projects.football.integrated_eval import dispatch, paired, panel

    tasks = archive_tasks({})
    items = panel(tasks)
    for task, item in zip(tasks, items, strict=True):
        assert dispatch(item, task["messages"][1]["content"]) == json.loads(
            task["messages"][2]["content"]
        )
    assert not dispatch(items[1], tasks[0]["messages"][1]["content"])["operation_executed"]
    wrong = v3.format_action(cases._v3_change_action(["observation-2", "observation-3"]))
    assert not dispatch(items[1], wrong)["operation_executed"]
    extra = cases._v3_change_action(["observation-1", "observation-3"])
    extra["target_claims"]["measurement"].insert(0, "OBSERVED_VALUE")
    assert not dispatch(items[0], v3.format_action(extra))["operation_executed"]
    assert not dispatch(items[0], "{}")["operation_executed"]
    good = {r["id"]: True for r in items}
    grades = {"adapted": good, "base": dict.fromkeys(good, False)}
    assert paired(items, grades)["low"] == 1
    good.pop(items[0]["id"])
    with pytest.raises(ValueError, match="missing"):
        paired(items, grades)


def test_decision_interface() -> None:
    pytest.importorskip("decision.planning")
    from projects.football.integrated_decisions import episode
    from projects.football.integrated_eval import decision_trial, development

    for spec in development():
        for atom in range(len(spec["joint"])):
            optimal = episode(spec, atom)
            actions = iter(r["action"] for r in optimal["trace"])
            result = decision_trial(
                spec,
                atom,
                lambda chat: '{"action":"' + next(actions) + '"}',  # noqa: B023
            )
            assert result["trace"] == optimal["trace"] and result["regret"] == "0"
            assert decision_trial(spec, atom, lambda chat: '{"action":"discard"}')["regret"] != "0"
            assert episode(spec, atom, ['{"action":"bogus"}'])["status"] == "denied"
            for replies in (
                [],
                ['{"action":"use","action":"discard"}'],
                ['{"action":"use"}', "{}"],
                ['{"action":"use","posterior":1}'],
            ):
                assert episode(spec, atom, replies)["status"] == "schema_failure"


def test_exact_bytes(tmp_path: Path) -> None:
    from projects.football.integrated_audit import verify
    from projects.harness.ledger import sha256

    (tmp_path / "data").write_bytes(b"original")
    sums = (sha256(b"original") + "  data\n").encode()
    (tmp_path / "SHA256SUMS").write_bytes(sums)
    verify(tmp_path, sha256(sums))
    for mutation in (b"wrong unit", b"wrong operands", b"unsupported posterior", b"extra claim"):
        (tmp_path / "data").write_bytes(mutation)
        with pytest.raises(ValueError, match="changed artifact"):
            verify(tmp_path, sha256(sums))


def test_midpoint_gate_requires_complete_matched_generations() -> None:
    from unittest.mock import Mock

    from projects.football.integrated_eval import RETENTION
    from projects.football.integrated_study import gate
    from projects.harness.ledger import canonical

    run = Mock(charter={"generation": {"backend": "native"}})
    calls = [dict(prompt=str(i), stop="eos") for i in range(len(RETENTION))]
    base = dict(calls=calls, retention=[a for _, a in RETENTION])
    mid = dict(base)
    run.artifact.side_effect = lambda stage, name: canonical(base if stage == "base" else mid)
    assert gate(run, "mid")
    for bad in ([], [dict(calls[0], stop="length"), *calls[1:]], list(reversed(calls))):
        mid["calls"] = bad
        with pytest.raises(ValueError, match="screen"):
            gate(run, "mid")
