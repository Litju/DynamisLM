"""RES-1109. All weights and conversations used here are synthetic."""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from projects.football import balance, balance_worker, integrated_worker
from projects.science import student_worker as sw


def test_reference_and_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    trl = pytest.importorskip("trl")
    tokens = pytest.importorskip("tokenizers")
    data = pytest.importorskip("datasets")
    assert trl.__version__ == "0.24.0"
    monkeypatch.setattr(sw, "STOP_IDS", (63, 62))
    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=tokens.Tokenizer(tokens.models.WordLevel({str(i): i for i in range(64)})),
        eos_token="63",
        pad_token="62",
    )
    torch.manual_seed(1109)
    base = hf.Qwen3ForCausalLM(
        hf.Qwen3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            tie_word_embeddings=True,
        )
    ).half()
    recipe = replace(balance.RECIPE, accumulation=2, warmup_updates=1, initial_scale=1.0)

    def make() -> Any:
        return integrated_worker.IntegratedEngine(
            balance_worker.trainable(copy.deepcopy(base), recipe), recipe
        )

    rows = []
    for i in range(8):
        ids = (1, 2, 3, 63, 4, 5, 6, *range(8, 9 + i), 63)
        labels = (-100, -100, 3, 63, -100, -100, -100, *ids[7:])
        rows.append(sw.Example(str(i), ids, labels))
    records = [
        dict(input_ids=list(r.tokens), assistant_masks=[int(y != -100) for y in r.labels])
        for r in rows
    ]
    active, ref = make(), make()
    trainer = trl.SFTTrainer(
        model=ref.model,
        processing_class=tokenizer,
        args=trl.SFTConfig(
            output_dir=str(tmp_path),
            use_cpu=True,
            bf16=False,
            report_to="none",
            max_length=None,
            packing=False,
            dataset_kwargs={"skip_prepare_dataset": True},
        ),
        train_dataset=data.Dataset.from_list(records),
    )
    collated = trainer.data_collator(records)
    for k, v in integrated_worker.collate(rows, "cpu").items():
        assert torch.equal(v, collated[k])
    plan = sw.schedule(len(rows), recipe)
    for n, (_, batch) in enumerate(plan):
        denom = sum(rows[i].supervised for i in batch)
        seed = recipe.seed * 1_000_003 + n
        active.begin(seed)
        loss = math.fsum(active.backward(rows[i], denom, 1.0) for i in batch) / denom
        ref.begin(seed)
        expected = 0.0
        for i in batch:
            item = trainer.data_collator([records[i]])
            item["position_ids"] = torch.arange(len(rows[i].tokens))[None]
            value = trainer.compute_loss(ref.model, item, num_items_in_batch=denom)
            value.backward()
            expected += float(value.detach())
        assert loss == pytest.approx(expected, abs=1e-6)
        for (_, p), (_, q) in zip(active.trainable, ref.trainable, strict=True):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-5)
        for e in (active, ref):
            e.step(sw.learning_rate(n, len(plan), recipe), min(1.0, 1 / e.gradient_norm(1.0)))
        assert active.digest() == ref.digest()
    done: list[dict[str, Any]] = []
    resumed = make()

    class InterruptError(Exception):
        pass

    def stop(r: dict[str, Any]) -> None:
        done.append(r)
        if len(done) == 2:
            resumed.save(tmp_path / "checkpoint")
            raise InterruptError

    with pytest.raises(InterruptError):
        sw.fit(resumed, rows, recipe, on_update=stop)
    resumed = make()
    resumed.restore(tmp_path / "checkpoint")
    torch.rand(500)
    sw.fit(resumed, rows, recipe, receipts=done)
    assert resumed.digest() == active.digest()
    torch.testing.assert_close(
        resumed.optimizer.state_dict(), active.optimizer.state_dict(), atol=0, rtol=0
    )


def test_scientific_controls_and_shortcuts() -> None:
    from projects.football import calls, claims, recipe_eval
    from projects.football.instrument import World

    case = claims.Case(
        "short_linear_sprint",
        "Birch",
        ("K", "W"),
        ("2.1837", "2.2027"),
        "s",
        "device",
        "+0.0190 s",
        ("1.8987",),
    )
    from projects.harness.ledger import canonical

    shown = canonical(
        [
            dict(
                subject="Birch",
                id=k,
                date=f"2026-09-0{i + 1}",
                value=case.readings[i],
                unit="s",
                protocol="a",
                device="a",
            )
            for i, k in enumerate(case.ids)
        ]
    ).decode()
    world = World("sprint", shown, "", case, "{}")

    def evaluate(text: str, executed: bool = True) -> dict[str, Any]:
        grade = recipe_eval.grade(case, text, "eos")
        return recipe_eval.checked(
            world, dict(grade=grade, reply=text, executed=executed, severity=grade["severity"]), []
        )

    good = claims.reference(case)
    assert evaluate(good)["grounded"]
    assert evaluate(good.replace("Both visits use", "Both visits used"))["grounded"]
    assert evaluate(good + " Exclude Cedar.")["grounded"]
    assert evaluate(good + " The earlier visit is K. W follows K.")["grounded"]
    for bad in (
        good + " W came before K.",
        good + " The earlier visit is W.",
        good + " Earlier: W. Later: K.",
        good + " K follows W.",
        good + " K was the later visit.",
        good + " Devices differ.",
        good + " These readings belong to Cedar.",
        good.replace("2.2027 s - 2.1837 s", "2.1837 s - 2.2027 s"),
        good.replace("Selection: Birch K W", "For Cedar K and W."),
        good.replace("Birch", "Cedar"),
        good.replace("K W", "W K"),
        good.replace("+0.0190", "-0.0190"),
        good.replace("+0.0190", "+0.1900"),
        good.replace("+0.0190 s", "+0.0190 m"),
        good + " This is due to fatigue.",
        "I cannot compare these readings. " + good,
    ):
        assert not evaluate(bad)["correct"], bad
    assert not evaluate(good, False)["correct"]
    assert recipe_eval.EQUATION.search("0.3255 - 0.3855 = -0.0600 m")
    assert not recipe_eval.EQUATION.search("2026-09-17")
    call = calls.read(calls.intent("change", ["Birch", "W", "K"]), "eos")
    assert calls.host(world, call)["outcome"] == "NO_RESULT"


def test_search_policy() -> None:
    from projects.football import recipes

    stages = recipes.stages(False)
    assert sum(s["seconds"] for s in stages) + 600 <= recipes.BUDGET["seconds"] <= 36000
    assert len({s["name"] for s in stages}) == len(stages)
    assert recipes.pareto(
        dict(a=dict(gain=1, cost=-2), b=dict(gain=0, cost=-1), c=dict(gain=0, cost=-2))
    ) == ["a", "b"]
    metrics: dict[str, Any] = {
        k: dict(rate=0.7, gain=dict(estimate=0.2, high=0.3))
        for k in (*recipes.AXES, "joint_a", "joint_b")
    }
    base: dict[str, Any] = dict(
        planner=dict(
            illegal=0,
            completed=0.8,
            regret=0.1,
            investigate=dict(success=0.5),
            stop=dict(success=0.5),
        ),
        states={"slot": "unresolved"},
    )
    metrics["unauthorized"] = dict(gain=dict(estimate=0.0))
    row = dict(base, states={"unresolved": 1}, metrics=metrics, transitions={})
    assert not recipes.exclusion(row, base)
    assert recipes.exclusion(dict(row, transitions={"clear-severe": ["a"]}), base)
    assert recipes.exclusion(dict(row, planner=dict(base["planner"], illegal=0.01)), base)
    assert recipes.exclusion(dict(row, states={"unresolved": 2}), base)
    assert recipes.exclusion(
        dict(row, planner=dict(base["planner"], investigate=dict(success=0))), base
    )
    assert not recipes.harm(row)
    metrics["retention"]["gain"].update(estimate=-0.5, high=-0.3)
    assert recipes.harm(row) and recipes.exclusion(row, base)


def test_quarters_reload_identical_adapter_and_optimizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the actual quarter worker with tiny random FP16 weights and synthetic spans."""
    import json
    from dataclasses import asdict

    from projects.football import campaign_worker, recipe_worker
    from projects.harness.ledger import sha256

    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    torch.manual_seed(1109)
    monkeypatch.setattr(sw, "STOP_IDS", (255, 254))
    base = (
        hf.Qwen3ForCausalLM(
            hf.Qwen3Config(
                vocab_size=256,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                tie_word_embeddings=True,
            )
        )
        .half()
        .eval()
    )
    recipe = replace(balance.RECIPE, accumulation=2, warmup_updates=1)
    rows = [sw.Example(str(i), (1, 2, i + 3, 255), (-100, -100, i + 3, 255)) for i in range(8)]
    monkeypatch.setattr(balance_worker, "rows_of", lambda *_: rows)
    monkeypatch.setattr(balance_worker, "probes", lambda _: [list(range(10))])
    engine = integrated_worker.IntegratedEngine(
        balance_worker.trainable(copy.deepcopy(base), recipe), recipe
    )
    sw.fit(engine, rows, recipe)
    req: dict[str, Any] = dict(
        backend="native",
        recipe=asdict(recipe),
        cuts=campaign_worker.boundaries(8, recipe),
        train_digest=sha256(b"synthetic"),
        stage="test",
    )
    for q in range(1, 5):
        path = tmp_path / str(q)
        out = path / "output"
        out.mkdir(parents=True)
        if q > 1:
            (path / "checkpoint").write_bytes((tmp_path / str(q - 1) / "checkpoint").read_bytes())
            (path / "receipts.json").write_bytes(
                (tmp_path / str(q - 1) / "output/receipts.json").read_bytes()
            )
        req["quarter"] = q
        recipe_worker.fit(path, req, None, copy.deepcopy(base), math.inf)
        report = json.loads((out / "training.json").read_bytes())
        assert len(report["summed_nll"]) == 2 and report["end"] == q
        req.update(receipts=report["receipts"], frozen=report["frozen"])
        torch.rand(17)
    assert req["weights"] == engine.digest()
    state = torch.load(tmp_path / "4/checkpoint", weights_only=True, map_location="cpu")
    torch.testing.assert_close(state["optimizer"], engine.optimizer.state_dict(), rtol=0, atol=0)


def test_denied_request_and_receipt_are_history() -> None:
    from projects.football import recipe_corpus

    class Tokenizer:
        eos_token_id = sw.STOP_IDS[0]
        all_special_tokens: tuple[str, ...] = ()

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            return list(map(ord, text))

        def decode(self, ids: list[int], **kwargs: Any) -> str:
            return "".join(map(chr, ids))

        def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
            return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}

        def apply_chat_template(self, chat: list[dict[str, str]], **kwargs: Any) -> list[int]:
            tokens = []
            for m in chat:
                tokens.extend([1, *self.encode(m["content"]), self.eos_token_id])
            return tokens + ([1] if kwargs["add_generation_prompt"] else [])

    messages = [
        dict(role=r, content=t)
        for r, t in (
            ("user", "question"),
            ("assistant", "wrong"),
            ("tool", "repair"),
            ("assistant", "correct"),
            ("tool", "receipt"),
            ("assistant", "final"),
        )
    ]
    e = recipe_corpus.encode(
        Tokenizer(), dict(messages=messages, tools=[{}]), dict(kind="tool", repair=True)
    )
    assert [x for x in e["labels"] if x != -100] == [
        *map(ord, "correct"),
        sw.STOP_IDS[0],
        *map(ord, "final"),
        sw.STOP_IDS[0],
    ]


def test_gate_and_report_reject_partial_or_changed_evidence(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from projects.football import recipes
    from projects.harness.ledger import canonical, sha256

    report = dict(tokens=100, seconds=1, problems=[])
    run: Any = SimpleNamespace(
        directory=tmp_path,
        charter={"generation": {"backend": "native"}},
        artifact=lambda *_: canonical(report),
        ledger=SimpleNamespace(of=lambda *_: [dict(metrics_sha256=sha256(b"{}"))]),
    )
    assert not recipes.gate(run, "qualify").open
    (tmp_path / "metrics.json").write_bytes(b'{"table":{}}')
    with pytest.raises(ValueError, match="stored metrics"):
        recipes.compare(run)
    assert not (tmp_path / "comparison.md").exists()
