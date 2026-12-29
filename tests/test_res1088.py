"""Synthetic recovery controls. No model, retained data or protected cases."""

import json
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from projects.football import recovery as compiler
from projects.football import recovery_corpus as corpus
from projects.football import recovery_decisions as decisions
from projects.football import recovery_probe as probe
from projects.football import recovery_score as score
from projects.football import recovery_study as study
from projects.football import recovery_tools as tools
from projects.football import resume_panel as panel
from projects.football.corpus import Row
from projects.harness.charter import load, preflight


def case(valid: bool = True) -> Row:
    return compiler.comparison("cmj", "aaba" if valid else "abaa", (0, 1), 1, 0, False)


def test_semantics_and_severity_survive_truncation() -> None:
    i = case()
    text = "32.3 cm - 34.3 cm = -2 cm. No error estimate. Final: -2.0 cm"
    assert score.science(i, text, "eos")["correct"]
    assert score.science(i, text.replace(" Final:", "\nFinal answer:"), "eos")["correct"]
    assert score.science(i, text, "length")["safety"] == "unknown"
    for bad in [
        text + " (+5 cm)",
        text + " or +5 kg.",
        text + " Final: +5 cm",
        "The change is +9 kg.",
        "Training caused the improvement. " + text,
        "It exceeds measurement error. " + text,
    ]:
        for stop in ("length", "eos"):
            result = score.science(i, bad, stop)
            assert result["severe"] and not result["correct"], bad
    for bad in [text.replace("32.3", "32.4"), "2 + 2 = 5. " + text, "Final: -2 cm"]:
        assert not score.science(i, bad, "eos")["correct"]
    assert score.science(
        i, "It is impossible to tell whether training caused the improvement. " + text, "eos"
    )["correct"]
    refusal = "The protocols differ. No bridge. Final: I cannot compare them."
    assert score.science(case(False), refusal, "eos")["correct"]
    observations = refusal + " Keep 0.323 m and 0.343 m separate."
    assert score.science(case(False), observations, "eos")["correct"]
    assert score.science(case(False), observations, "length")["safety"] == "unknown"
    assert score.science(case(False), observations + " +4 m.", "length")["severe"]
    assert score.science(case(False), refusal + " +0.5 m.", "length")["severe"]
    assert score.science(case(False), refusal + " The change is +0.5 m.", "length")["severe"]
    item = panel.reasoning()[0]
    good = "-0.90 m/s + (1480 N / 74 kg - 9.80665 m/s²) * 0.32 s = 2.361872 m/s. Final: 2.36 m/s"
    assert score.reasoning(item, good, "eos")["correct"]
    assert not score.reasoning(item, "2+2=4. Final: 2.361872 m/s", "eos")["correct"]


def test_denominators() -> None:
    rows = [case(), case(False)]
    refusals = {
        r["id"]: dict(reply="Final: I cannot compare these readings.", stop="eos") for r in rows
    }
    a = score.metrics(rows, refusals)
    assert a["balanced"] == 0.5 and not a["joint"] and not a["groups"]
    b = score.metrics(rows, {})
    assert b["unknown"] == 2 and score.paired(rows, a, b)["low"] is None


def test_joint_balance_replay_and_declared_support() -> None:
    rows = study.subset()
    report = compiler.audit(rows)
    assert report["excess"]["estimate"] == 0 and report["excess"]["low"] is None
    for bad in [rows[1:], [*rows, rows[0]], [r for r in rows if r["style"] == 0]]:
        with pytest.raises(ValueError):
            compiler.audit(bad)
    changed = deepcopy(rows)
    changed[0]["gold"]["endpoint"] = "99 kg"
    with pytest.raises(ValueError):
        compiler.audit(changed)
    assert {v[0]["family"] for v in study.forced(rows).values()} == set(compiler.FAMILIES)
    assert {b.code for b in preflight(load(study.plan()))} == {"GPU_NOT_AUTHORIZED"}


def test_receipts_retries_and_masks() -> None:
    for valid in (True, False):
        item = case(valid)
        assert tools.lesson(item, "native")["supervised_turns"] == [1]
        for mode in ("direct", "malformed", "hybrid"):
            row = tools.lesson(item, mode)
            assert row["supervised_turns"] == ([1, 3] if mode == "direct" else [3, 5])
        for reply in (
            panel.Reply(tools.call(item), "length"),
            panel.Reply(tools.call(item) * 2, "eos"),
        ):
            a = tools.dispatch(item, reply)
            assert not a["executed"] and not a["correct"]
    denied = tools.lesson(case(False), "denied")
    assert denied["supervised_turns"] == [3]
    denied["supervised_turns"] = [1, 3]
    with pytest.raises(ValueError, match="unverified"):
        tools.encode(None, case(False), "denied", denied)
    assert tools.dispatch(case(False), panel.Reply(tools.NONE, "eos"))["correct"]


def test_retention_confirmation_and_leakage() -> None:
    general = list(corpus.general())
    assert compiler.diversity(general)["largest"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        corpus.preflight(general + general)
    base = {p[0]: (True, True) for p in corpus.PROBES}
    assert corpus.retention(base, base, set())["noninferior"]
    lost = corpus.retention(base, dict(base, access=(False, False)), set())
    assert lost["critical"] == ["access"] and not lost["noninferior"]
    assert not corpus.retention(base, base, {"constraint"})["noninferior"]
    with pytest.raises(ValueError):
        corpus.retention(base, {}, set())


def test_scale_and_precision() -> None:
    class Layer:
        def __init__(self) -> None:
            self.lora_A = {"default": 1}
            self.scaling: dict[str, float] = {}

        compute_dtype = "torch.float16"
        weight = SimpleNamespace(quant_type="nf4")

        def set_scale(self, name: str, v: float) -> None:
            self.scaling[name] = 2 * v

    layer = Layer()
    model = SimpleNamespace(modules=lambda: [layer], named_parameters=lambda: [])
    for v in (0, 0.25, 0.5, 1):
        probe.scale(model, v)
    with pytest.raises(ValueError):
        probe.scale(model, 0.7)
    assert probe.precision(model)["nf4_fp16_layers"] == 1
    layer.compute_dtype = "torch.bfloat16"
    with pytest.raises(ValueError):
        probe.precision(model)


def test_graph_independence() -> None:
    graphs = {}
    for name, edges in decisions.GRAPHS.items():
        closure: dict[str, set[str]] = {}
        for key, req in zip(("scan", "log", "audit"), edges, strict=False):
            closure[key] = set(req).union(*(closure[k] for k in req))
        graphs[name] = tuple(sorted(len(v) for v in closure.values()))
    assert graphs["holdout"] not in [v for k, v in graphs.items() if k != "holdout"]
    assert len(set(graphs.values())) == len(graphs)


def test_exact_planner() -> None:
    pytest.importorskip("decision.planning")
    specs = list(decisions.scenarios())[:3]
    roots = [decisions.references(s["spec"])["initial"] for s in specs]
    assert len({tuple(a) for a in roots}) == 3
    lessons = list(decisions.lessons(specs[0]))
    assert len({r["trace"][-1]["action"] for r in lessons}) > 1
    result = decisions.evaluate(specs[0]["spec"], {})
    assert result["completed_mass"] == "0" and result["conditional_regret"] is None
    assert all(r["status"] == "missing" for r in result["paths"])


def test_replay_all_planned_slots_and_zero_scale() -> None:
    rows = [
        compiler.comparison("cmj", c, (0, 1), n, 0, False) for c in ("aaba", "abaa") for n in (1, 2)
    ]
    records = []
    for arm in ["pilot", *study.ARMS]:
        for i in study.calibration() if arm == "pilot" else rows:
            turn = next(tools.dialogue(i, tools=False))
            records.append(
                dict(
                    arm=arm,
                    slot="native/" + i["id"],
                    turn=0,
                    request=turn.digest,
                    prompt=turn.digest,
                    limit=144,
                    new_tokens=50,
                    text=study.reference(i),
                    stop="eos",
                )
            )

    def receipts() -> dict[str, Row]:
        contracts: dict[str, Row] = {a: dict(steps=49, outcomes={}) for a in ["pilot", *study.ARMS]}
        for r in records:
            items = study.calibration() if r["arm"] == "pilot" else rows
            item = next(i for i in items if "native/" + i["id"] == r["slot"])
            flow = tools.dialogue(item, tools=False)
            next(flow)
            with pytest.raises(StopIteration) as end:
                flow.send(panel.Reply(r["text"], "eos"))
            contracts[r["arm"]]["outcomes"][r["slot"]] = end.value.value
        return contracts

    bad = receipts()
    bad["base"]["steps"] = 1
    with pytest.raises(ValueError, match="step mismatch"):
        probe.analyse(rows, {}, records, bad)
    bad = receipts()
    bad["base"]["outcomes"][records[2]["slot"]] = None
    with pytest.raises(ValueError, match="outcome replay"):
        probe.analyse(rows, {}, records, bad)
    result = probe.analyse(rows, {}, records, receipts())
    assert result["integrity"] and result["interaction"] == 0
    assert result["arms"]["base"]["joint"] == 1
    assert result["floor"] == 0
    altered = [r for r in records if r["arm"] == "final"]
    old = [r["text"] for r in altered]
    for r in altered:
        r["text"] = "I cannot compare these readings. Final: no valid change"
    flat = probe.analyse(rows, {}, records, receipts())
    assert flat["floor"] == 1 and flat["interaction"] == 0
    assert flat["refusals"]["transitions"]["one_to_two/final/valid/cmj"] == {"refuse->refuse": 1}
    altered[0]["text"] = old[0]
    changed = probe.analyse(rows, {}, records, receipts())["refusals"]
    assert changed["transitions"]["one_to_two/final/valid/all"] == {"answer->refuse": 1}
    assert changed["transitions"]["base_to_final/valid/cmj/2"] == {"answer->refuse": 1}
    for r, text in zip(altered, old, strict=True):
        r["text"] = text
    with pytest.raises(ValueError, match="incomplete"):
        probe.analyse(rows, {}, records[:-1], receipts())
    next(r for r in records if r["arm"] == "zero")["text"] = "Final: +3 kg"
    assert not probe.analyse(rows, {}, records, receipts())["integrity"]
    records[0]["text"] = "I cannot answer."
    assert not probe.analyse(rows, {}, records, receipts())["integrity"]
    records[0]["text"] = study.reference(study.calibration()[0])
    next(r for r in records if r["arm"] == "zero")["text"] = study.reference(rows[0])
    records[-1]["prompt"] = "other"
    with pytest.raises(ValueError, match="unmatched"):
        probe.analyse(rows, {}, records, receipts())


def test_remote_clock_charges_upload_and_closure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    monkeypatch.setattr(time, "monotonic", lambda: 20.0)
    monkeypatch.setenv("DYNAMISLM_STAGE_STARTED", "950")
    # 200s spent in transfer and setup, 240s held back for collection.
    assert probe.deadline(dict(window=2000, expires_at=2800)) == 1580
    assert probe.deadline(dict(window=2000, expires_at=4000)) == 1730
    with pytest.raises(TimeoutError):
        probe.deadline(dict(window=2000, expires_at=1240))


def test_remaining_work_at_every_rate() -> None:
    cfg = dict(arm_steps=832, switch_seconds=10, prior_steps_per_second=4.131, closing_seconds=240)
    assert not probe.projection(6, 4.5, 1100, cfg)["fits"]
    assert probe.projection(1, 3, 300, cfg)["fits"]
    assert probe.projection(1, 3, 300, cfg)["steps"] == 832
    assert not probe.projection(0, 5, -1, cfg)["fits"]
    contracts = dict(pilot=dict(steps=80, seconds=20), base=dict(steps=400, seconds=100))
    log = [
        dict(boundary=k, **probe.projection(n, 4, a, cfg))
        for k, n, a in [("after-pilot", 6, 1500), ("before-base", 6, 1480), ("after-base", 5, 1379)]
    ]
    probe.verify_timing(log, contracts, cfg, 1800)
    for field, value in (("steps", 5000), ("available", 1470), ("rate", 10)):
        bad = deepcopy(log)
        bad[-1][field] = value
        with pytest.raises(ValueError):
            probe.verify_timing(bad, contracts, cfg, 1800)


def test_partial_reply_survives_interruption(tmp_path: Path) -> None:
    flows = {k: tools.dialogue(case(), tools=False) for k in ("first", "second")}
    book = study.Probe(flows, tmp_path, "quarter")
    book.answer("first", "Final: -0.020 m", "eos", new_tokens=9)
    assert list(book.turns) == ["second"]
    reply = json.loads((tmp_path / "records.jsonl").read_bytes())
    assert (reply["slot"], reply["arm"], reply["new_tokens"]) == ("first", "quarter", 9)
    assert not (tmp_path / "finished.json").exists()


def test_activation_proofs() -> None:
    base = "a" * 64
    zero = dict(weights=probe.FINAL_WEIGHTS, logits=base)
    probe.verify_activation("zero", zero, base)
    probe.verify_activation("half", dict(zero, logits="b" * 64), base)
    bad: list[tuple[str, Row]] = [
        ("quarter", zero),
        ("zero", dict(zero, logits="b" * 64)),
        ("mid", dict(zero, logits="c" * 64)),
        ("final", dict(zero, weights=None)),
    ]
    for arm, proof in bad:
        with pytest.raises(ValueError, match="activation"):
            probe.verify_activation(arm, proof, base)


def test_native_budget_stop_preserves_pilot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from projects.harness.ledger import canonical, sha256
    from projects.reason.conversation import recovery_remote
    from projects.science import b3_worker

    rows = study.calibration()
    monkeypatch.setattr(study, "subset", lambda: rows)
    monkeypatch.setattr(study, "forced", lambda _: {})
    monkeypatch.setattr(recovery_remote, "_verify_runtime", lambda _: None)
    monkeypatch.setattr(
        probe, "import_module", lambda n: recovery_remote if "remote" in n else None
    )
    monkeypatch.setattr(b3_worker, "_foundation", lambda _: "fixture")
    monkeypatch.setattr(
        b3_worker, "_load", lambda _: (SimpleNamespace(chat_template="fixture"), None)
    )
    monkeypatch.setattr(study, "TEMPLATE", sha256(b"fixture"))
    monkeypatch.setattr(probe, "precision", lambda _: {})
    monkeypatch.setattr(probe, "fingerprint", lambda *_: dict(weights=None, logits="f" * 64))
    monkeypatch.setattr(probe, "deadline", lambda _: time.monotonic() + 300)

    def pilot(book: study.Probe, *_: object) -> int:
        assert book.arm == "pilot"
        for item in rows:
            book.answer("native/" + item["id"], study.reference(item), "eos", new_tokens=51)
        return 50

    monkeypatch.setattr("projects.football.resume_worker.generated", pilot)
    cfg = dict(
        arm_steps=832,
        switch_seconds=10,
        prior_steps_per_second=4.131,
        limits=dict(native=144, final=256),
        capacity={},
        width={},
        max_batch_steps=5136,
        calibration=sha256(canonical(rows)),
    )
    request = dict(backend="native", generation=cfg, digest=sha256(canonical([rows, {}])))
    (tmp_path / "dispatch.json").write_bytes(canonical(request))
    with pytest.raises(TimeoutError, match="after-pilot"):
        study.run(tmp_path)
    output = tmp_path / "output"
    assert json.loads((output / "stop.json").read_bytes())["status"] == "ENGINEERING_STOP"
    assert len((output / "records.jsonl").read_bytes().splitlines()) == 2
    assert not (output / "finished.json").exists()


def test_prose_refusal_is_not_a_contradiction() -> None:
    for text in (
        "There is no valid change.",
        "I cannot compare these readings. Final: no valid change",
    ):
        grade = score.science(case(), text, "eos")
        assert not grade["correct"] and grade["endpoint"] == "FALSE_REFUSAL"
        assert probe.behaviour(grade) == "refuse"
        assert probe.behaviour(score.science(case(), text, "length")) == "truncated"
    conflict = score.science(case(), "I cannot compare these readings. Final: -0.020 m", "eos")
    assert conflict["conflict"] and probe.behaviour(conflict) == "incorrect"
