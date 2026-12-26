"""RES-1048 F-06: exact update accounting, native targets and generation parity.

The accounting tests use a pure-Python softmax and run everywhere. The last tests need the worker
environment (torch, transformers, peft) and use a tiny random Qwen3; no real weight is loaded.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from projects.science import student_worker as student
from projects.science.b3_fixture import ToyEngine, ToyTokenizer

RECIPE = student.Recipe(
    rank=4,
    alpha=8,
    dropout=0.0,
    epochs=2,
    accumulation=4,
    learning_rate=0.5,
    warmup_updates=2,
    weight_decay=0.0,
    max_grad_norm=1.0,
    seed=1048,
    max_tokens=400,
)


def row(number: int, reply: str) -> dict[str, Any]:
    return {
        "id": f"r{number}",
        "messages": [
            {"role": "user", "content": f"Question {number}?"},
            {"role": "assistant", "content": reply},
        ],
    }


ROWS = [row(n, f"The answer is {n}. " * (1 + n % 3)) for n in range(10)]
# A reply that ends in a space is kept exactly.
EXAMPLES = [student.encode(ToyTokenizer(), r, 400) for r in ROWS]


def test_only_the_reply_and_its_end_token_are_supervised() -> None:
    tokenizer, example = ToyTokenizer(), EXAMPLES[0]
    target = [label for label in example.labels if label != student.IGNORE]
    assert target[-1] == student.STOP_IDS[0]
    assert tokenizer.decode(target) == ROWS[0]["messages"][1]["content"]
    prompt = [t for t, label in zip(example.tokens, example.labels, strict=True) if label == -100]
    assert prompt == tokenizer.apply_chat_template(
        ROWS[0]["messages"][:1], add_generation_prompt=True
    )
    # The template's newline after the end token is never generated, so it is not a target.
    assert example.tokens[-1] == student.STOP_IDS[0]

    for bad, message in (
        (row(1, "text <|im_end|> more"), "control token"),
        (row(1, "  "), "empty text"),
        (row(1, "long " * 200), "never truncate"),
        ({"id": "x", "messages": ROWS[0]["messages"][:1]}, "one prompt and one reply"),
    ):
        with pytest.raises(student.TrainingError, match=message):
            student.encode(tokenizer, bad, 400)


def test_every_row_is_used_once_per_epoch_and_every_update_is_applied() -> None:
    receipts: list[dict[str, Any]] = []
    metrics = student.fit(ToyEngine(RECIPE), EXAMPLES, RECIPE, on_update=receipts.append)
    # Ten rows in groups of four: three updates per epoch, the last with two rows.
    assert metrics["planned_updates"] == metrics["applied_updates"] == 6 == len(receipts)
    assert [len(r["rows"]) for r in receipts] == [4, 4, 2, 4, 4, 2]
    assert metrics["skipped_updates"] == 0 and metrics["overflow_retries"] == 0
    for epoch in range(2):
        used = [i for r in receipts if r["epoch"] == epoch for i in r["rows"]]
        assert sorted(used) == sorted(e.id for e in EXAMPLES)
    assert receipts[-1]["loss"] < receipts[0]["loss"]
    rates = [r["learning_rate"] for r in receipts]
    assert rates[0] == 0.25 and rates[1] == 0.5 and rates[2:] == sorted(rates[2:], reverse=True)


def test_accumulated_gradient_equals_the_gradient_of_the_whole_group() -> None:
    whole, split = ToyEngine(RECIPE), ToyEngine(RECIPE)
    group = EXAMPLES[:3]
    tokens = sum(e.supervised for e in group)
    joined = student.Example(
        "joined", sum((e.tokens for e in group), ()), sum((e.labels for e in group), ())
    )
    whole.begin(0)
    whole.backward(joined, tokens, 1.0)
    split.begin(0)
    for example in group:
        split.backward(example, tokens, 64.0)
    split.gradient_norm(64.0)
    assert split.gradient == pytest.approx(whole.gradient)


def test_an_overflow_is_retried_on_the_same_rows_and_changes_nothing_else() -> None:
    clean = student.fit(ToyEngine(RECIPE), EXAMPLES, RECIPE)
    scaled = replace(RECIPE, initial_scale=2.0**12)
    receipts: list[dict[str, Any]] = []
    recovered = student.fit(
        ToyEngine(scaled, overflow_above=2.0**9), EXAMPLES, scaled, on_update=receipts.append
    )
    assert receipts[0]["overflow_retries"] == 3 and recovered["overflow_retries"] == 3
    assert recovered["applied_updates"] == recovered["planned_updates"]
    # Powers of two scale exactly, so the recovered run is the clean run.
    assert recovered["adapter_sha256"] == clean["adapter_sha256"]


def test_an_overflow_that_never_clears_stops_the_run() -> None:
    hopeless = replace(RECIPE, initial_scale=8.0)
    with pytest.raises(student.TrainingError, match="at scale 1.0"):
        student.fit(ToyEngine(hopeless, overflow_above=0.5), EXAMPLES, hopeless)


def test_a_resumed_run_equals_an_uninterrupted_one() -> None:
    whole: list[dict[str, Any]] = []
    expected = student.fit(ToyEngine(RECIPE), EXAMPLES, RECIPE, on_update=whole.append)

    class StopError(Exception):
        pass

    engine, kept = ToyEngine(RECIPE), []

    def interrupt(receipt: dict[str, Any]) -> None:
        kept.append(receipt)
        if len(kept) == 3:
            raise StopError

    with pytest.raises(StopError):
        student.fit(engine, EXAMPLES, RECIPE, on_update=interrupt)
    restored = ToyEngine(RECIPE)
    restored.weights = list(engine.weights)
    assert student.fit(restored, EXAMPLES, RECIPE, receipts=kept) == expected
    # A wrong checkpoint or another schedule is refused.
    with pytest.raises(student.TrainingError, match="not the one the last receipt names"):
        student.fit(ToyEngine(RECIPE), EXAMPLES, RECIPE, receipts=kept)
    with pytest.raises(student.TrainingError, match="another schedule"):
        student.fit(restored, EXAMPLES, replace(RECIPE, seed=7), receipts=kept)


def test_the_audit_rejects_receipts_that_hide_a_skipped_update() -> None:
    receipts: list[dict[str, Any]] = []
    student.fit(ToyEngine(RECIPE), EXAMPLES, RECIPE, on_update=receipts.append)
    unchanged = [dict(r) for r in receipts]
    unchanged[2]["weights"] = unchanged[1]["weights"]
    for changed, frozen, message in (
        (receipts[:-1], "a", "differ from the plan"),
        (unchanged, "a", "left the adapter unchanged"),
        ([{**r, "rows": receipts[0]["rows"]} for r in receipts], "a", "exactly once per epoch"),
        (receipts, "b", "changed the frozen foundation"),
    ):
        with pytest.raises(student.TrainingError, match=message):
            student.audit(changed, EXAMPLES, RECIPE, "a", frozen)


def test_native_stops_seeds_and_reply_records(tmp_path: Path) -> None:
    assert student.finish([5, 6, student.STOP_IDS[1]], 9) == ([5, 6], "eos")
    assert student.finish([5, 6], 2) == ([5, 6], "length")
    with pytest.raises(ValueError, match="without a stop"):
        student.finish([5, 6], 9)
    good = {"eos_token_id": [151645, 151643], "pad_token_id": 151643}
    student.check_generation_config(json.dumps(good).encode())
    with pytest.raises(ValueError, match="native stop"):
        # The historical trainer stopped on the first token only.
        student.check_generation_config(json.dumps({**good, "eos_token_id": [151645]}).encode())

    from projects.science import b3_fixture

    slots = [student.Slot(f"closed_book/{n}", n, f"Q{n}") for n in range(3)]
    script = {s.key: {"base": "Reply."} for s in slots}
    path = tmp_path / "replies.jsonl"
    b3_fixture.generate(script, slots, path, seed=9, budget=50, arm="base")
    raw = path.read_bytes()
    assert [r["seed"] for r in student.read_replies(raw, slots, seed=9).values()] == [
        9000,
        9001,
        9002,
    ]
    lines = raw.splitlines(keepends=True)
    for broken, message in (
        (b"".join(lines[:2]), "missing replies"),
        (raw + lines[0], "differs from its registered slot"),
        (raw[:-1], "torn line"),
        (raw.replace(b"9001", b"9002"), "differs from its registered slot"),
    ):
        with pytest.raises(ValueError, match=message):
            student.read_replies(broken, slots, seed=9)


# ------------------------------------------------------------------ worker environment


def tiny(tmp_path: Path) -> str:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=151_936,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attn_implementation="sdpa",
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    model.save_pretrained(tmp_path / "tiny")
    return str(tmp_path / "tiny")


def trainable(source: str, recipe: student.Recipe) -> Any:
    from projects.science import b3_worker

    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    model = transformers.AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32)
    return b3_worker.add_adapter(model, recipe)


def test_adapter_parts_round_trip_and_detect_loss(tmp_path: Path) -> None:
    raw = bytes(range(256)) * 10
    names = student.write_parts(tmp_path, raw, size=1000)
    assert names == ["adapter.json", *(f"adapter.part{n:03d}" for n in range(3))]

    def read(name: str) -> bytes:
        return (tmp_path / name).read_bytes()

    assert student.join_parts(read("adapter.json"), read) == raw
    (tmp_path / "adapter.part001").write_bytes(b"short")
    with pytest.raises(student.TrainingError, match="do not form"):
        student.join_parts(read("adapter.json"), read)


def test_both_arms_answer_at_the_same_precision(tmp_path: Path) -> None:
    """A zero adapter must reproduce the foundation exactly, in its own FP16."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from projects.science import b3_worker

    source, ids = tiny(tmp_path), torch.arange(5, 25)[None]

    def load() -> Any:
        return transformers.AutoModelForCausalLM.from_pretrained(source, dtype=torch.float16).eval()

    fresh = student.TorchEngine(trainable(source, RECIPE), RECIPE)
    zero = fresh.adapter_bytes()
    adapted = b3_worker.adapted_for_generation(load(), RECIPE, zero)
    with torch.inference_mode():
        base, same = load()(input_ids=ids).logits, adapted(input_ids=ids).logits
    assert base.dtype == same.dtype == torch.float16 and torch.equal(base, same)

    student.fit(fresh, EXAMPLES, RECIPE)
    trained = b3_worker.adapted_for_generation(load(), RECIPE, fresh.adapter_bytes())
    with torch.inference_mode():
        assert not torch.equal(base, trained(input_ids=ids).logits)
    with pytest.raises(student.TrainingError, match="another adapter"):
        b3_worker.adapted_for_generation(load(), replace(RECIPE, rank=2), zero)


def test_torch_training_applies_resumes_and_leaves_the_foundation(tmp_path: Path) -> None:
    pytest.importorskip("peft")
    source = tiny(tmp_path)
    recipe = replace(RECIPE, dropout=0.1, learning_rate=0.01, initial_scale=2.0**8)

    def engine() -> student.TorchEngine:
        return student.TorchEngine(trainable(source, recipe), recipe)

    first, kept = engine(), []

    def save(receipt: dict[str, Any]) -> None:
        kept.append(receipt)
        if len(kept) == 4:
            first.save(tmp_path / "checkpoint.pt")

    metrics = student.fit(first, EXAMPLES, recipe, on_update=save)
    assert metrics["applied_updates"] == 6 and metrics["foundation_unchanged"]
    assert all(math.isfinite(r["gradient_norm"]) and r["gradient_norm"] > 0 for r in kept)

    resumed = engine()
    resumed.restore(tmp_path / "checkpoint.pt")
    again = student.fit(resumed, EXAMPLES, recipe, receipts=kept[:4])
    assert again["adapter_sha256"] == metrics["adapter_sha256"]

    # Half-precision adapter weights are refused.
    model = trainable(source, recipe)
    with pytest.raises(student.TrainingError, match="float32"):
        student.TorchEngine(model.half(), recipe)


def test_torch_loss_matches_the_library_and_masks_the_prompt(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    engine = student.TorchEngine(trainable(tiny(tmp_path), RECIPE), RECIPE)
    example = EXAMPLES[1]
    engine.begin(0)
    ours = engine.backward(example, example.supervised, 1.0) / example.supervised
    theirs = engine.model(
        input_ids=torch.tensor([example.tokens]), labels=torch.tensor([example.labels])
    ).loss
    assert ours == pytest.approx(float(theirs), rel=1e-5)


def test_replies_do_not_depend_on_batch_size_or_order(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch = __import__("torch")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        tiny(tmp_path), dtype=torch.float32
    ).eval()
    slots = [student.Slot(f"closed_book/{n}", n, "Question " * (1 + n % 4)) for n in range(9)]
    sampling = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20}

    class Printable(ToyTokenizer):
        def decode(self, tokens: Any, skip_special_tokens: bool = False) -> str:
            return " ".join(map(str, tokens))

    results = []
    for number, (order, concurrency) in enumerate(((slots, 1), (slots[::-1], 4), (slots, 9))):
        path = tmp_path / f"{number}.jsonl"
        student.generate(
            Printable(),
            model,
            order,
            path,
            seed=5,
            budget=12,
            sampling=sampling,
            concurrency=concurrency,
        )
        replies = student.read_replies(path.read_bytes(), slots, seed=5)
        results.append({k: replies[k]["text"] for k in sorted(replies)})
    assert results[0] == results[1] == results[2]
    assert len(set(results[0].values())) > 1
