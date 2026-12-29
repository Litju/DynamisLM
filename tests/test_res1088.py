"""Synthetic recovery controls. No model, retained data or protected cases."""

from copy import deepcopy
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
