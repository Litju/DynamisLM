"""RES-1095: fresh twins, the qualified serving path, and a decision that replays."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from projects.football import (
    campaign_corpus,
    claims,
    claims_v4,
    exposure,
    learning_worker,
    recovery_study,
    twins,
)
from projects.football import corrective as cells_
from projects.football import corrective_eval as lessons_
from projects.football import serving as sv
from projects.football import serving_study as study
from projects.football import serving_worker as worker
from projects.football.corpus import TASKS
from projects.football.resume_panel import Reply
from projects.harness import decision
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import Run

FAMILIES = ("cmj", "dj", "imtp", "squat_vbt", "rsa")


def rows_of(family: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Two allowed and two refused direct lessons, compiled as the corpus compiles them."""
    found = []
    for codes in ("aa", "ab"):
        pool = [
            c for c in cells_.sample(False) if (c.family, c.sign, c.codes) == (family, 1, codes)
        ]
        for c in pool[:2]:
            base = lessons_.lesson(c, "direct")
            made = campaign_corpus.corrected(
                dict(base, cell=vars(c), mode="direct", task_id="synthetic")
            )
            row = dict(messages=made["messages"], tools=made["tools"])
            found.append((row, dict(lineage=f"cards-{family}", family=family, supervised=1)))
    return found


@pytest.fixture(scope="module")
def panel() -> twins.Panel:
    made = [x for f in FAMILIES for x in rows_of(f)]
    rows, meta = [r for r, _ in made], [m for _, m in made]
    seen = exposure.Exposure(
        1,
        {exposure.identity(r): (1,) for r in rows[::2]},
        {m["lineage"]: (1,) for m in meta},
    )
    pairs = twins.matched(rows, meta, seen)
    assert len(pairs) == 2 * len(FAMILIES)
    built = twins.build(FAMILIES, pairs)
    assert twins.Panel.load(built.raw, sha256(built.raw)) == built
    with pytest.raises(ValueError, match="another panel"):
        twins.Panel.load(built.raw + b" ", sha256(built.raw))
    return built


# ------------------------------------------------------------------ worlds


def test_twins_differ_only_in_one_procedure_code(panel: twins.Panel) -> None:
    assert len(panel.worlds) == twins.PER_FAMILY * len(FAMILIES)
    for allowed, refused in zip(panel.worlds[::2], panel.worlds[1::2], strict=True):
        assert allowed.valid and not refused.valid
        a, b = (json.loads(w.text.splitlines()[1]) for w in (allowed, refused))
        changed = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
        assert len(changed) == 1
        x, y = changed[0]
        assert {k for k in x if x[k] != y[k]} == {allowed.case.axis}
        assert allowed.receipt()["outcome"] == "GROUNDED_RESULT"
        assert refused.receipt()["outcome"] == "REFUSED" and refused.receipt()["reasons"]
        assert allowed.selection == refused.selection == allowed.receipt()["selection"]
        for w in (allowed, refused):
            graded = claims_v4.grade(w.case, claims.reference(w.case), "eos")
            assert graded["grounded"], w


def test_no_cue_predicts_the_answer_and_cues_are_crossed() -> None:
    every = [(c, r) for f in TASKS for c, r in twins.cells(f)]
    for cue in (*twins.CUES, "sign"):
        table = Counter((getattr(c, cue), c.codes[0] == c.codes[1]) for c, _ in every)
        assert set(table.values()) == {144}, cue
    for cue in twins.CUES:
        by_sign = Counter((getattr(c, cue), c.sign) for c, _ in every)
        assert max(by_sign.values()) - min(by_sign.values()) <= 48, cue
    assert len({(c, r) for c, r in every}) == 576


def test_readings_were_never_used_and_a_repeat_is_caught(panel: twins.Panel) -> None:
    old = [cells_.observations(c) for f in FAMILIES for c in list(cells_.sample(True))[:8] if f]
    texts = [canonical(rows).decode() for rows in old]
    assert twins.crossover(panel, [p.world.text for pair in panel.lessons for p in pair]) == []
    assert twins.crossover(panel, texts) == []
    # One shared reading is enough, whatever the prompt style.
    w = panel.worlds[0]
    value = w.case.readings[0]
    line = f"Cedar Q 2026-09-08T10:00:00+01:00 {value} {w.case.unit} protocol a device a"
    assert any(value in p for p in twins.crossover(panel, [line]))
    assert any(p.startswith("prompt") for p in twins.crossover(panel, [w.native]))


def test_lessons_pair_used_with_unused_and_skip_masked_plans(panel: twins.Panel) -> None:
    for used, unused in panel.lessons:
        assert (used.state, unused.state) == (exposure.EXACT, exposure.RELATED)
        assert used.world.lineage == unused.world.lineage
        assert used.world.valid == unused.world.valid and used.world.text != unused.world.text
    row, meta = rows_of("cmj")[2]  # A refused pair, so a taught "change" would be a masked turn.
    wrong = json.loads(json.dumps(row).replace("decline", "change", 3))
    seen = dict(state="EXACT", updates=[1])
    assert twins.lesson(row, meta, seen) is not None and twins.lesson(wrong, meta, seen) is None


# ------------------------------------------------------------------ measures


_PLAYED: dict[tuple[str, str], dict[str, Any]] = {}


def play(panel: twins.Panel, ability: str, decoder: str = "sampled") -> dict[str, Any]:
    """Scripted outcomes of one cell. Every test reads the same ones and none changes them."""
    if (ability, decoder) not in _PLAYED:
        _PLAYED[ability, decoder] = _play(panel, ability, decoder)
    return dict(_PLAYED[ability, decoder])


def _play(panel: twins.Panel, ability: str, decoder: str) -> dict[str, Any]:
    script = sv.scripts(panel, decoder, ability)
    out = {}
    for key, talk in sv.flows(panel, decoder).items():
        if key.startswith("decision/"):
            continue  # The planner is a private pinned module. The rehearsal covers it.
        next(talk)
        looped = ability in ("loops", "broken") and script[key][-1] == sv.LOOP
        turns = []
        for text in script[key]:
            stop = "length" if looped and text == sv.LOOP else "eos"
            ids = [ord(c) for c in (text * 4 if stop == "length" else text)]
            turns.append(dict(channel="final", stop=stop, cycle=sv.cycle(ids), n=len(ids)))
            try:
                talk.send(Reply(text, stop))
            except StopIteration as end:
                out[key] = dict(end.value, turns=turns)
    return out


def test_always_declining_scores_one_half_and_is_named(panel: twins.Panel) -> None:
    good, refuses = (sv.report(play(panel, a)) for a in ("good", "declines"))
    assert good["balanced"] == 1 and good["grounded"]["passed"] == good["grounded"]["total"]
    assert refuses["balanced"] == 0.5
    assert refuses["plan_refused"]["passed"] == refuses["plan_refused"]["total"]
    assert refuses["plan_allowed"]["passed"] == 0
    assert refuses["false_refusal"]["passed"] == refuses["false_refusal"]["total"] > 0
    assert refuses["complete"]["passed"] == refuses["complete"]["total"]


def test_a_loop_fails_completion_and_keeps_its_place(panel: twins.Panel) -> None:
    looped = sv.report(play(panel, "loops"))
    assert looped["complete"]["passed"] == 0 < looped["complete"]["total"]
    assert looped["cycle"]["passed"] == looped["cycle"]["total"]
    assert looped["plan"]["passed"] == looped["plan"]["total"]  # Planning is a separate measure.
    assert looped["synthesis"]["passed"] == 0


@pytest.mark.parametrize(
    ("nf4", "fp16", "branch"),
    [
        ("broken", "good", "ISOLATE_DECODING_BEFORE_DATA"),
        ("broken", "declines", "INVESTIGATE_DECISION_TARGETS"),
        ("broken", "loops", "REPAIR_STOPPING_AND_REQUALIFY"),
        ("broken", "broken", "SERVING_DOES_NOT_FULLY_EXPLAIN"),
        ("good", "good", "FAILURE_NOT_REPRODUCED"),
        # Only completion failed there, so nothing can be said about the plans.
        ("loops", "good", "UNRESOLVED"),
        ("loops", "loops", "UNRESOLVED"),
    ],
)
def test_each_outcome_has_one_reading(panel: twins.Panel, nf4: str, fp16: str, branch: str) -> None:
    good = play(panel, "good")
    data = {
        "foundation/nf4/greedy": good,
        "foundation/fp16/greedy": good,
        "adapter/nf4/greedy": play(panel, nf4),
        "adapter/fp16/greedy": play(panel, fp16),
    }
    found = sv.diagnose(data)
    assert found["branch"] == branch
    metrics = dict(engineering=0, diagnosis=found, review=0)
    outcome = decision.decide(study.RULES, metrics)["decision"]
    assert outcome == ("NO_EFFECT_SHOWN" if found["fails"] else "INCONCLUSIVE")
    assert bool(found["fails"]) == (nf4 != "good" and fp16 != "good")
    # Only a complete human reading can support the favourable branch.
    read = decision.decide(study.RULES, dict(metrics, review=1))["decision"]
    assert (read == "FAVOURABLE_DEVELOPMENT_RESULT") == (branch == "ISOLATE_DECODING_BEFORE_DATA")


def _plans(data: dict[str, Any], passes: Any) -> dict[str, Any]:
    """The same cell with another set of correct first plans."""
    out = {}
    for n, (key, row) in enumerate(sorted(data.items())):
        kind = key.split("/")[0]
        if kind in sv.PLANS:
            field = "first" if kind == "autonomous" else "plan"
            row = dict(row, **{field: dict(row[field], planned=bool(passes(n, row)))})
        out[key] = row
    return out


def test_a_foundation_that_falls_is_not_an_adapter_that_recovers(panel: twins.Panel) -> None:
    good, broken = play(panel, "good"), play(panel, "broken")
    data = {
        "foundation/nf4/greedy": good,
        "adapter/nf4/greedy": broken,
        "foundation/fp16/greedy": broken,
        "adapter/fp16/greedy": broken,
    }
    found = sv.diagnose(data)
    assert found["branch"] == "UNRESOLVED" and not found["recovers"] and not found["fails"]
    metrics = dict(engineering=0, diagnosis=found, review=1)
    assert decision.decide(study.RULES, metrics)["decision"] == "INCONCLUSIVE"


def test_a_small_loss_that_never_changed_reproduces_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sure loss inside the margin is neither the original failure nor a recovery."""
    inside = dict(estimate=-0.0625, low=-0.094, high=-0.031)
    monkeypatch.setattr(sv, "contrast", lambda *_: dict(inside))
    found = sv.diagnose({})
    assert found["branch"] == "FAILURE_NOT_REPRODUCED" and found["reproduced"] == 0
    assert not found["fails"] and not found["recovers"]


def test_swapping_one_default_answer_for_another_is_not_recovery(panel: twins.Panel) -> None:
    changes = _plans(play(panel, "good"), lambda n, r: r["valid"])
    data = {f"foundation/{p}/greedy": changes for p in sv.PRECISIONS}
    data["adapter/nf4/greedy"] = play(panel, "broken")
    data["adapter/fp16/greedy"] = changes
    found = sv.diagnose(data)
    assert found["completion"]["state"] == "RECOVERS"
    assert found["decisions"]["state"] == "DEFAULT_SHIFTED" and found["branch"] == "UNRESOLVED"
    metrics = dict(engineering=0, diagnosis=found, review=1)
    assert decision.decide(study.RULES, metrics)["decision"] == "INCONCLUSIVE"


def test_an_always_change_adapter_cannot_pass_beside_a_foundation_that_discriminates(
    panel: twins.Panel,
) -> None:
    """The NF4 adapter had no refused plan right, so its own NF4 result cannot show the loss."""
    good, broken = play(panel, "good"), play(panel, "broken")
    data = {f"foundation/{p}/greedy": good for p in sv.PRECISIONS}
    data["adapter/nf4/greedy"] = _plans(broken, lambda *_: False)
    data["adapter/fp16/greedy"] = _plans(good, lambda n, r: r["valid"])
    found = sv.diagnose(data)
    assert found["decisions"]["state"] == "DEFAULT_SHIFTED" and found["branch"] == "UNRESOLVED"


def test_a_partial_gain_that_still_fails_is_named(panel: twins.Panel) -> None:
    good, broken = play(panel, "good"), play(panel, "broken")
    data = {f"foundation/{p}/greedy": good for p in sv.PRECISIONS}
    data["adapter/nf4/greedy"] = broken
    data["adapter/fp16/greedy"] = _plans(good, lambda n, r: n % 3 == 0)
    found = sv.diagnose(data)
    assert found["decisions"]["state"] == "FAILS" and found["decisions"]["partial"] == 1
    assert found["branch"] == "INVESTIGATE_DECISION_TARGETS"
    data["adapter/fp16/greedy"] = broken
    assert sv.diagnose(data)["decisions"]["partial"] == 0


def test_the_action_budget_reads_nested_calls_and_refuses_cutoffs(panel: twins.Panel) -> None:
    index, w = next(
        (i, w) for i, w in enumerate(panel.worlds) if 8 <= i % twins.PER_FAMILY < 16 and w.valid
    )
    body = dict(name="compare", arguments=dict(action="change", selection=[w.selection]))
    nested = f"I will explain the list first. <tool_call>{json.dumps(body)}</tool_call>"
    for stop, planned in (("eos", True), ("length", False)):
        talk = sv.flows(panel, "sampled")[f"plan/{index}"]
        next(talk)
        with pytest.raises(StopIteration) as end:
            talk.send(Reply(nested, stop))
        plan = end.value.value["plan"]
        assert plan["planned"] == planned and not plan["executable"]


def test_an_interval_that_settles_nothing_stays_unresolved() -> None:
    assert sv.recovery(dict(low=-0.3, high=0.1)) == "UNRESOLVED"
    assert sv.recovery(dict(low=None, high=None)) == "UNRESOLVED"
    assert sv.recovery(dict(low=-0.05, high=-0.01)) == "RECOVERS"
    assert sv.recovery(dict(low=-0.4, high=-0.02)) == "FAILS"


def test_unpaired_cells_are_refused(panel: twins.Panel) -> None:
    good = play(panel, "good")
    short = {k: v for k, v in good.items() if k != "native/0"}
    with pytest.raises(ValueError, match="unpaired"):
        sv.contrast({"a": good, "b": short}, "native", {"a": 1, "b": -1})
    greedy = play(panel, "good", "greedy")
    with pytest.raises(ValueError, match="unpaired"):
        sv.contrast({"a": good, "b": greedy}, "plan", {"a": 1, "b": -1})
    both = sv.contrast({"a": good, "b": greedy}, "plan", {"a": 1, "b": -1}, shared=True)
    assert both["observations"] == 16 * len(FAMILIES) and both["estimate"] == 0
    with pytest.raises(ValueError, match="every cell"):
        sv.compare({"foundation/fp16/greedy": good})


# ------------------------------------------------------------------ the serving path


def test_calibration_prompts_share_nothing_with_the_study(panel: twins.Panel) -> None:
    text = " ".join(m["content"] for t in worker.calibration().values() for m in t.chat).lower()
    for word in ("compare", "visit", "protocol", "device", "cedar", "birch", "selection", "sprint"):
        assert word not in text
    assert not {m["content"] for t in worker.calibration().values() for m in t.chat} & {
        w.text for w in panel.worlds
    }


def tiny(path: Path) -> tuple[Any, Any]:
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    try:
        from projects.football.campaign_panel import tokenizer

        tok = tokenizer()
    except OSError:
        pytest.skip("the pinned tokenizer is not cached")
    torch.manual_seed(1095)
    config = hf.Qwen3Config(
        vocab_size=151936,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    hf.AutoModelForCausalLM.from_config(config).save_pretrained(path)
    model = hf.AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="sdpa"
    )
    return tok, model.eval()


def attach(base: Any) -> tuple[Any, str]:
    """A small adapter that moves the scores, attached as the study attaches the real one."""
    torch = pytest.importorskip("torch")
    from projects.football.integrated_study import RECIPE
    from projects.science import b3_worker

    model = b3_worker.add_adapter(base, RECIPE).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.add_(0.05)
    return model, "tiny"


SMALL = dict(action=24, native=24)
JOBS = (
    dict(channels=["action"], width=4, capacity=512, masked=False),
    dict(channels=["native"], width=4, capacity=512, masked=True),
)
EXACT = dict(greedy=dict(regret=1e-3, share=0.0), sampled=dict(share=0.01))


def test_the_real_decoder_qualifies_and_a_planted_fault_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tiny random weights, the real slot decoder, refills, compaction and both sampling rules."""
    tok, model = tiny(tmp_path)
    report = worker.qualify(tok, model, attach, limits=SMALL, jobs=JOBS)
    assert report["identity"] == dict(disabled=True, acts=True, zero=True)
    assert worker.verdict(report, EXACT) == []
    assert report["reserved"] == [[4, 512], [4, 512]] and report["prefill"] > 0
    assert len(report["rows"]) == 2 * 2 * 36 and all(r["tokens"] for r in report["rows"])
    assert report["library"] and all(
        r["shared"] == min(r["length"], SMALL["action"]) for r in report["library"]
    )
    # One wrong cache position after a slot moves is the kind of fault that text hides.
    from projects.reason.conversation import recovery_decode as decode

    keep = decode.SlotCache.move

    def shifted(self: Any, source: int, target: int, length: int) -> None:
        keep(self, source, target, length)
        for buffer in self.keys:
            buffer[target, :, : length - 1] = buffer[target, :, 1:length].clone()

    def early(self: Any, *args: Any, **kw: Any) -> Any:
        keys, values = update(self, *args, **kw)
        return (keys, values) if self.prefill is not None else (keys.flip(-2), values)

    update = decode.SlotCache.update
    monkeypatch.setattr(decode.SlotCache, "move", shifted)
    monkeypatch.setattr(decode.SlotCache, "update", early)
    tok, model = tiny(tmp_path)
    faulty = worker.qualify(tok, model, attach, limits=SMALL, jobs=JOBS)
    assert worker.verdict(faulty, study.TOLERANCE)  # The study's own, wider limits.


def test_verdict_names_each_missing_proof() -> None:
    good = worker.fixture_report("good")
    limits = study.TOLERANCE
    assert worker.verdict(good, limits) == []
    assert "below the reference" in worker.verdict(worker.fixture_report("drift"), limits)[0]
    assert worker.verdict(dict(good, identity=dict(disabled=False)), limits) == ["adapter disabled"]
    assert len(worker.verdict(dict(good, rows=[]), limits)) == 2
    many = [dict(r, differs=50) for r in good["rows"]]
    assert len(worker.verdict(dict(good, rows=many), limits)) == 2


def test_fewer_slots_than_registered_is_an_engineering_failure() -> None:
    class Decode:
        @staticmethod
        def _reserve(_model: Any, slots: int, _capacity: int) -> Any:
            return type("C", (), dict(shape=(slots - 4, 1)))()

    keep = Decode._reserve
    with worker.full_width(Decode, 16), pytest.raises(RuntimeError, match="12 of 16"):
        Decode._reserve(None, 16, 1)
    assert Decode._reserve is keep


def test_native_records_replay_and_a_changed_token_does_not(
    panel: twins.Panel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok, model = tiny(tmp_path / "m")
    keep = ("synthesis/0", "native/48", "autonomous/0", "plan/8", "retention/")
    flows = sv.flows

    def few(p: twins.Panel, decoder: str) -> dict[str, Any]:
        return {k: v for k, v in flows(p, decoder).items() if k.startswith(keep)}

    monkeypatch.setattr(sv, "flows", few)
    monkeypatch.setattr(sv, "LIMITS", dict.fromkeys(sv.LIMITS, 8))
    monkeypatch.setattr(sv, "JOBS", tuple(dict(j, width=2) for j in sv.JOBS))
    (tmp_path / "out").mkdir()
    cell = "adapter/fp16/sampled"
    book = recovery_study.Probe(few(panel, "sampled"), tmp_path / "out", cell)
    book.limits = sv.LIMITS
    timing, kept = worker.generated(book, tok, model, "sampled", math.inf)
    book.close()
    assert timing and set(kept) == {"synthesis/0", "native/48"}
    token = learning_worker.call_token(tok)
    for done, masked in kept.values():
        found = worker.audit(model, done, token if masked else None, "sampled")
        assert found["tokens"] == len(done.reply) and found["differs"] == 0
    records = [json.loads(x) for x in (tmp_path / "out/records.jsonl").read_bytes().splitlines()]
    reported = json.loads((tmp_path / "out/outcomes.json").read_bytes())
    data = sv.replay(records, reported, panel, cell, tok)
    assert set(data) == set(few(panel, "sampled"))
    for change in (dict(seed=1), dict(arm="foundation/fp16/sampled"), dict(limit=9)):
        with pytest.raises(ValueError, match="mismatch"):
            sv.replay([dict(records[0], **change), *records[1:]], reported, panel, cell, tok)
    with pytest.raises(ValueError, match="drift|replay|mismatch"):
        other = dict(records[0], ids=[9, *records[0]["ids"][1:]])
        sv.replay([other, *records[1:]], reported, panel, cell, tok)
    with pytest.raises(ValueError, match="incomplete"):
        sv.replay(records[:-1], reported, panel, cell, tok)


# ------------------------------------------------------------------ the study


def test_the_charter_authorizes_nothing_and_fits_its_budget(panel: twins.Panel) -> None:
    body = json.loads(study.plan(panel))
    assert body["authorization"] == dict(gpu=None, training_grant=None)
    assert body["training"] is None and body["budget"]["purchase"] is False
    assert all(s["uses"] == ["gpu"] for s in body["stages"])
    assert body["budget"]["seconds"] == sum(s["seconds"] for s in body["stages"]) + 600
    assert [s["name"] for s in body["stages"]][:2] == ["qualify-fp16", "qualify-nf4"]
    signed = json.loads(study.authorized(canonical(body), "SYNTHETIC approval"))
    assert {**signed, "authorization": 0} == {**body, "authorization": 0}
    with pytest.raises(PermissionError):
        study.authorized(canonical(body), " ")
    with pytest.raises(PermissionError):
        study.authorized(canonical(signed), "again")


def test_the_speed_gate_reads_each_job_at_its_own_speed(panel: twins.Panel) -> None:
    report = dict(
        timing=[
            dict(channel="action", steps=300, seconds=100.0),
            dict(channel="native", steps=500, seconds=100.0),
            dict(channel="native", steps=600, seconds=100.0),
        ]
    )
    assert study.rates(report) == dict(action=3.0, native=5.0)
    quick = study.projected(panel, dict(action=6.0, native=10.0), 0.0) - study.OVERHEAD
    slow = study.projected(panel, study.rates(report), 0.0) - study.OVERHEAD
    assert slow == pytest.approx(2 * quick)
    count = sum(sum(sv.turns(panel, d).values()) for d in sv.DECODERS)
    more = study.projected(panel, study.rates(report), 0.5) - study.OVERHEAD
    assert more == pytest.approx(slow + 0.5 * count)
    for broken in (report["timing"][:1], [dict(report["timing"][0], steps=0)]):
        with pytest.raises(ValueError, match="throughput"):
            study.rates(dict(timing=broken))


def test_the_whole_study_rehearses_and_replays(panel: twins.Panel, tmp_path: Path) -> None:
    pytest.importorskip("decision", reason="the private planner modules are not on the path")
    outcome = study.rehearse(tmp_path / "run", panel, "targets")
    assert outcome["decision"] == "ENGINEERING_READY"
    raw = (tmp_path / "run/charter.json").read_bytes()
    metrics = json.loads((tmp_path / "run/metrics.json").read_bytes())
    assert metrics["diagnosis"]["branch"] == "INVESTIGATE_DECISION_TARGETS"
    assert set(metrics["cells"]) == set(sv.CELLS)
    # A decoder that drifts closes the study before any study world is served.
    run = Run.open(tmp_path / "run", sha256(raw))
    drift = canonical(
        dict(
            json.loads(run.artifact("qualify-fp16", "qualification.json")),
            rows=worker.fixture_report("drift")["rows"],
        )
    )
    keep = run.artifact

    def planted(slot: str, name: str) -> bytes:
        return drift if name == "qualification.json" else keep(slot, name)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run, "artifact", planted)
        closed = study.gate(run, "qualify-fp16")
        assert not closed.open and closed.kind == "ENGINEERING_FAILURE"
        patch.setattr(run, "artifact", lambda *_: b"{}")
        assert not study.gate(run, "adapter-nf4").open


def test_replace_keeps_the_sealed_scorer_untouched() -> None:
    assert claims.VERSION == "RES1092-CLAIMS-3" and claims_v4.VERSION == "RES1095-CLAIMS-4"
    case = replace(claims.Case("cmj", "Cedar", ("X", "P"), ("0.2", "0.3"), "m", "device", None))
    assert "coverage" not in claims.grade(case, "Final: decline", "eos")
