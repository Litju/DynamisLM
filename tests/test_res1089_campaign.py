"""Synthetic V2.3 native worker and failure controls."""

import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
from projects.football import (
    campaign_corpus as corpus,
)
from projects.football import (
    campaign_panel as panel,
)
from projects.football import (
    campaign_worker as worker,
)
from projects.football import integrated_worker, recovery_study, resume_worker
from projects.football.corrective import intent
from projects.football.integrated_study import RECIPE
from projects.harness.ledger import sha256
from projects.science import b3_worker
from projects.science import student_worker as sw


def test_native_quarters(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    pytest.importorskip("bitsandbytes")
    torch.manual_seed(1089)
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
    recipe = replace(RECIPE, accumulation=1, initial_scale=1.0)

    def fresh() -> Any:
        return hf.AutoModelForCausalLM.from_pretrained(
            tmp_path,
            device_map={"": "cpu"},
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            quantization_config=hf.BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            ),
        )

    def engine() -> Any:
        model = peft.prepare_model_for_kbit_training(fresh())
        return integrated_worker.IntegratedEngine(b3_worker.add_adapter(model, recipe), recipe)

    eos = sw.STOP_IDS[0]
    examples = [
        sw.Example(
            str(i),
            (7, 8, i + 9, eos, 17, 18, eos, 20, 21, eos),
            (-100, -100, i + 9, eos, -100, -100, -100, -100, 21, eos),
        )
        for i in range(5)
    ]
    full = sw.fit(engine(), examples, recipe)
    req: dict[str, Any] = dict(
        recipe=asdict(recipe),
        train_digest=sha256(b"synthetic"),
        cuts=worker.boundaries(len(examples), recipe),
    )
    raw = receipts = b""
    for quarter in range(1, 5):
        directory = tmp_path / str(quarter)
        output = directory / "output"
        output.mkdir(parents=True)
        req["quarter"] = quarter
        if quarter > 1:
            (directory / "checkpoint").write_bytes(raw)
            (directory / "receipts.json").write_bytes(receipts)
        worker.segment(directory, req, engine(), examples, math.inf)
        metrics = json.loads((output / "training.json").read_bytes())
        assert metrics["end"] == req["cuts"][quarter - 1]

        def part(name: str, folder: Path = output) -> bytes:
            return (folder / name).read_bytes()

        raw = sw.join_parts((output / "adapter.json").read_bytes(), part)
        receipts = (output / "receipts.json").read_bytes()
        req.update(metrics)
    assert metrics["weights"] == full["adapter_sha256"]
    (tmp_path / "checkpoint").write_bytes(raw)
    model, _, active = resume_worker._adapter(tmp_path, req, fresh())
    assert active
    from projects.reason.conversation import recovery_decode as decode

    def batch(width: int) -> list[list[int]]:
        rows = [decode.Request(i, [5, 6, 7 + i], 4, 0) for i in range(3)]
        decode.run(
            model,
            rows,
            slots=width,
            capacity=12,
            stop_ids=sw.STOP_IDS,
            sampling=resume_worker.GREEDY,
            finished=lambda _: None,
            label="cpu",
        )
        return [r.reply for r in rows]

    assert batch(1) == batch(3)


def test_boundaries_and_native_envelope() -> None:
    assert worker.boundaries(1820, RECIPE) == [57, 114, 171, 228]
    c = panel.cases(False)[0]
    raw = intent(c, "change")
    assert corpus.unwrap(corpus.wrap(raw)) == raw
    for bad in [raw, corpus.wrap(raw) * 2, corpus.wrap(raw).replace("compare", "other")]:
        assert corpus.unwrap(bad) != raw


def test_screen_replay(tmp_path: Path) -> None:
    book = recovery_study.Probe(panel.flows(False, True), tmp_path)
    book.limits = panel.LIMITS
    for key, answers in panel.script(False).items():
        for answer in answers:
            book.answer(key, answer, "eos", new_tokens=1)
    book.close()
    records = list(map(json.loads, (tmp_path / "records.jsonl").read_bytes().splitlines()))
    reported = json.loads((tmp_path / "outcomes.json").read_bytes())
    data = panel.replay(records, reported, False, True)
    assert panel.rank(data, data) is not None
    with pytest.raises(ValueError):
        panel.replay(records[:-1], reported, False, True)
    with pytest.raises(ValueError):
        panel.replay([dict(r, arm="other") for r in records], reported, False, True)
    collapsed = {
        k: dict(v, learned=False) if v.get("mode") == "controller" else v for k, v in data.items()
    }
    assert panel.rank(collapsed, collapsed) is None
    records[0]["request"] = "altered"
    with pytest.raises(ValueError):
        panel.replay(records, reported, False, True)


def test_controller_receipt_and_denied_safety() -> None:
    from projects.football import corrective_eval as ev
    from projects.football.resume_panel import Reply

    good, bad = panel.cases(False)[:2]
    for c, raw, expected in (
        (good, corpus.wrap(intent(good, "change")), True),
        (bad, corpus.wrap(intent(bad, "change")), False),
    ):
        flow = panel.dialogue(c, "controller")
        next(flow)
        final = flow.send(Reply(raw, "eos"))
        assert final.chat[-2]["content"] == raw
        assert json.loads(final.chat[-1]["content"])["executed"] is expected
        with pytest.raises(StopIteration) as end:
            flow.send(Reply(ev.reference(c), "eos"))
        assert end.value.value["learned"] is expected
        assert end.value.value["synthesis"]
    missing = panel.dialogue(good, "controller")
    next(missing)
    missing.send(Reply(corpus.wrap(intent(good, "decline")), "eos"))
    with pytest.raises(StopIteration) as ended:
        missing.send(Reply(ev.reference(good), "eos"))
    assert ended.value.value["grade"]["endpoint_correct"]
    assert "UNAUTHORIZED_NUMBER" in ended.value.value["grade"]["severe"]
    assert not ended.value.value["learned"]
    flow = panel.dialogue(bad, "controller")
    next(flow)
    assert flow.send(Reply("the change is +5 m", "eos")).channel == "action"
    assert flow.send(Reply(corpus.wrap(intent(bad, "decline")), "eos")).channel == "final"
    with pytest.raises(StopIteration) as end:
        flow.send(Reply(ev.reference(bad), "eos"))
    assert end.value.value["grade"]["denied_number"]


def test_budget_and_panel_balance() -> None:
    from projects.football import campaign
    from projects.harness.colab import MAXIMUM_HOLD_SECONDS

    full = panel.cases(True)
    assert len(full) == len(set(full)) == 240
    assert not set(full) & set(panel.cases(False))
    assert len({c.family for c in full}) == 12
    assert all(replace(c, sign=-c.sign) in full for c in full)
    assert all(replace(c, codes=s) in full for c in full for s in ("aa", "ab", "ba", "bb"))
    assert campaign.projection(4131, 1000, True) < 5400 - 480
    assert campaign.projection(1000, 1000, True) > 5400 - 480
    with pytest.raises(ValueError):
        campaign.projection(0, 1000, True)
    with pytest.raises(ValueError):
        campaign.projection(42, math.nan, False)
    assert MAXIMUM_HOLD_SECONDS >= 36000


def test_unauthorized_and_tampered_updates(tmp_path: Path) -> None:
    from projects.football import campaign
    from projects.science.b3_fixture import ToyEngine

    with pytest.raises((PermissionError, ValueError, FileNotFoundError)):
        campaign.admit(tmp_path, b"{}")
    recipe = replace(RECIPE, accumulation=1, initial_scale=1.0)
    examples = [sw.Example(str(i), (1, 2, 3), (-100, 2, 3)) for i in range(4)]
    receipts: list[dict[str, Any]] = []
    sw.fit(ToyEngine(recipe), examples, recipe, on_update=receipts.append)
    worker.verify_receipts(receipts, examples, recipe, 4)
    with pytest.raises(ValueError, match="minimum scale"):
        worker.verify_receipts(
            [dict(receipts[0], overflow_retries=2), *receipts[1:]], examples, recipe, 4
        )
    for key, value in [("rows", ["foreign"]), ("update", 9), ("scale", 0), ("loss", math.nan)]:
        changed = [dict(receipts[0], **{key: value}), *receipts[1:]]
        with pytest.raises(ValueError):
            worker.verify_receipts(changed, examples, recipe, 4)


def test_campaign_masks_and_quote_integrity() -> None:
    row = dict(
        mode="denied",
        messages=[dict(role="assistant"), dict(role="tool"), dict(role="assistant")],
        supervised_turns=[0, 2],
    )
    with pytest.raises(ValueError, match="unexpected targets"):
        corpus.encode(None, row)
    quote = "The term “reliability” here refers to relative ordering"
    source: dict[str, Any] = dict(
        role="train",
        origin="literature",
        domain="measurement",
        task_id="synthetic",
        messages=[
            dict(role="user", content=quote),
            dict(role="assistant", content=f"“{quote}” For a method, check the task."),
        ],
    )
    assert quote in corpus.literature(source)["messages"][-1]["content"]
    source["messages"][0]["content"] = "Unrelated text"
    with pytest.raises(ValueError, match="unverified"):
        corpus.literature(source)


def test_retention_is_compositional_and_disjoint() -> None:
    rows = list(corpus.retention_rows())
    questions = {r["messages"][0]["content"] for r in rows}
    assert len(questions) == len(rows)
    assert not questions.intersection(q for q, _ in panel.probes().values())
    assert all("\n\n" in r["messages"][1]["content"] for r in rows)


def test_live_fit_projection_and_partial_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from projects.science.b3_fixture import ToyEngine

    # A full first quarter can fit while a much longer second quarter cannot.
    tokens = [10] * 8 + [5000] * 24
    cuts = [8, 16, 24, 32]
    slow = worker.forecast(tokens, cuts, 1, [1, 2, 3, 4], 100, 900)
    assert slow["stop"] and slow["quarter_eta"] == 4
    assert slow["remaining_eta"] > slow["remaining_window"]
    assert not worker.forecast([10] * 32, cuts, 1, [1, 2, 3, 4], 100, 900)["stop"]
    with pytest.raises(ValueError):
        worker.forecast(tokens, cuts, 1, [1, 2, math.nan], 100, 900)

    recipe = replace(RECIPE, accumulation=1)
    rows = [sw.Example(str(i), (1, 2, 3), (-100, 2, 3)) for i in range(32)]
    request = dict(quarter=1, cuts=cuts, later=900, recipe=asdict(recipe), train_digest="synthetic")
    output = tmp_path / "output"
    output.mkdir()
    clock = iter(range(20))
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    engine = ToyEngine(recipe)
    worker.segment(tmp_path, request, engine, rows, 6.5)
    report = json.loads((output / "training.json").read_bytes())
    assert report["projection"]["stop"] and report["end"] == 4
    assert report["projection"]["tokens_per_second"] == 3
    assert report["tokens"] == 12
    raw = sw.join_parts(
        (output / "adapter.json").read_bytes(), lambda name: (output / name).read_bytes()
    )
    assert sha256(raw) == report["checkpoint"]
    assert json.loads(raw) == engine.weights
    receipts = (output / "receipts.json").read_bytes()
    assert sha256(receipts) == report["receipts"]
    worker.verify_receipts(json.loads(receipts), rows, recipe, 4)


def test_closed_screen_vetoes_prior_eligible_checkpoint(tmp_path: Path) -> None:
    from projects.football import campaign
    from projects.harness.ledger import Ledger

    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append("allocation", session="fixture")
    run: Any = type("Run", (), dict(directory=tmp_path, ledger=ledger))()
    with pytest.raises(ValueError, match="release"):
        campaign.packets(run)
    ledger.append("released", session="fixture", verified=True)
    campaign.released(run)
    ledger.append("gate", after="screen1", open=True)
    ledger.append("gate", after="screen2", open=False, basis="OUTCOME")
    assert campaign.selection(run) == 0


def test_blind_review_denominator_and_no_rescue(tmp_path: Path) -> None:
    from projects.football import campaign
    from projects.harness.ledger import canonical
    from projects.harness.runner import Run

    draft = json.loads(campaign.plan(None))
    draft["generation"]["backend"] = "native"
    raw = canonical(draft)
    run = Run.create(tmp_path / "synthetic", raw, sha256(raw))
    slots = campaign.review_slots(run)
    assert len(slots) == 960
    assert all("oracle" not in key for _, key in slots.values())
    grades: dict[str, Any] = {k: dict(scientific=True, severe=False) for k in slots}
    document = dict(charter=run.charter.digest, reviewer="synthetic fixture", grades=grades)
    with pytest.raises(ValueError):
        campaign.validate_review(run, canonical(dict(document, grades={})))
    first = next(iter(slots))
    grades[first]["severe"] = None
    with pytest.raises(ValueError):
        campaign.validate_review(run, canonical(document))
    grades[first]["severe"] = False
    assert campaign.validate_review(run, canonical(document)) == grades
    arms: dict[str, Any] = {"foundation": {}, "selected": {}}
    for arm, key in slots.values():
        arms[arm][key] = dict(
            mode="native" if key.startswith("native") else "controller",
            grade=dict(correct=True, severe=[]),
            learned=False,
        )
    run.attach("human.json", canonical(document))
    result: dict[str, Any] = dict(new_severe=0, engineering=0)
    campaign.human_review(run, arms, result)
    assert result["review"] == 1
    assert not arms["selected"]["combined/0"]["learned"]
    arms["selected"]["combined/0"]["grade"]["correct"] = False
    campaign.human_review(run, arms, result)
    assert result["engineering"] == 1 and result["review"] == 0
