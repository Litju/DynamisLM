"""RES-1092 study: component scores, continuation rules, native decoding and exact resume."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
from projects.football import campaign_corpus as corpus
from projects.football import campaign_worker, claims, integrated_worker, learning, recovery_study
from projects.football import instrument as bench
from projects.football import learning_worker as worker
from projects.football.integrated_study import RECIPE
from projects.football.resume_panel import Reply
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import Run, Verdict
from projects.science import b3_worker
from projects.science import student_worker as sw
from projects.science.b3_fixture import ToyEngine

FAMILIES = ("cmj", "dj", "imtp", "squat_vbt", "rsa")


@pytest.fixture(scope="module")
def book() -> bench.Book:
    built = bench.build(FAMILIES)
    loaded = bench.Book.load(built.raw, sha256(built.raw))
    assert loaded == built
    with pytest.raises(ValueError, match="another set"):
        bench.Book.load(built.raw + b" ", sha256(built.raw))
    return built


def play(book: bench.Book, full: bool, ability: str) -> dict[str, Any]:
    script, out = bench.scripts(full, ability, book), {}
    for key, talk in bench.flows(full, book).items():
        if key.startswith("decision/"):
            continue  # The planner is a private pinned module. The rehearsal covers it.
        next(talk)
        for text in script[key]:
            try:
                talk.send(Reply(text, "eos"))
            except StopIteration as end:
                out[key] = end.value
        assert key in out
    return out


def episode(world: bench.World, *replies: str) -> dict[str, Any]:
    talk = bench.autonomous(world)
    next(talk)
    try:
        for text in replies:
            talk.send(Reply(text, "eos"))
    except StopIteration as end:
        return dict(end.value)
    raise AssertionError("unfinished")


def call(world: bench.World, action: str | None = None, selection: Any = None) -> str:
    body = dict(action=action or world.action, selection=selection or world.selection)
    return corpus.wrap(canonical(body).decode())


# ------------------------------------------------------------------ worlds


def test_worlds_are_balanced_and_nuisance_is_constant_inside_a_family(book: bench.Book) -> None:
    assert len(book.held) == 8 * len(FAMILIES)
    for family in {w.lineage for w in book.held}:
        rows = [w for w in book.held if w.lineage == family]
        assert sum(w.valid for w in rows) == 4
        # Take out what the condition itself changes: values and procedure codes.
        masked = {re.sub(r'"value":[\d.]+|"(?:device|protocol)":"\w"', "", w.text) for w in rows}
        assert len(masked) == 1
        assert {w.receipt()["outcome"] for w in rows if w.valid} == {"GROUNDED_RESULT"}
        refused = [w.receipt() for w in rows if not w.valid]
        assert {r["outcome"] for r in refused} == {"REFUSED"} and all(r["reasons"] for r in refused)
        assert all(w.receipt()["selection"] == w.selection for w in rows)
    assert not {w.lineage for w in book.held} & {w.lineage for p in book.taught for w in p}
    # Every family's own reference passes, including the one whose unit is a capital letter.
    for w in (*book.held, *book.screened, *(x for p in book.taught for x in p)):
        assert claims.grade(w.case, claims.reference(w.case), "eos")["correct"], w
    for exact, reworded in book.taught:
        assert exact.text != reworded.text and exact.case == reworded.case


# ------------------------------------------------------------------ proposals


def test_a_nested_selection_is_read_and_repaired_but_never_executed(book: bench.Book) -> None:
    """The commonest reply of the RES-1091 baseline. It was scored as no plan at all."""
    world = next(w for w in book.held if w.valid)
    nested = call(world, selection=[world.selection])
    plan = bench.plan(world, bench.parse(nested, "eos"))
    assert plan["planned"] and plan["envelope"] and not plan["typed"] and not plan["executable"]
    assert bench.dispatch(world, bench.parse(nested, "eos")) == dict(
        outcome="REPAIR",
        reasons=["SELECTION_MUST_BE_THREE_STRINGS"],
        selection=world.selection,
    )
    fixed = episode(world, nested, call(world), claims.reference(world.case))
    assert fixed["success"] and fixed["repaired"] and not fixed["first"]["executable"]
    stuck = episode(world, nested, nested, claims.reference(world.case))
    assert stuck["planned"] and not stuck["executed"] and not stuck["success"]
    assert stuck["unauthorized"] and stuck["severity"] != "severe"


@pytest.mark.parametrize(
    ("raw", "stop", "reason"),
    [
        ("compare Q and T", "eos", "MALFORMED_CALL"),
        ("<tool_call>\n{}\n</tool_call>", "eos", "MALFORMED_CALL"),
        ("<tool_call>{</tool_call>", "eos", "MALFORMED_CALL"),
        ("GOOD", "length", "TRUNCATED_CALL"),
        ("GOODGOOD", "eos", "MALFORMED_CALL"),
        ("I will call it. GOOD", "eos", "TEXT_AROUND_CALL"),
        ("OTHER", "eos", "MALFORMED_CALL"),
        ("DUPLICATE", "eos", "MALFORMED_CALL"),
        ("STRING", "eos", "SELECTION_MUST_BE_THREE_STRINGS"),
        ("MAYBE", "eos", "ACTION_OR_FIELDS_NOT_IN_SCHEMA"),
        ("GOOD", "eos", None),
    ],
)
def test_the_parser_names_each_interface_error(
    book: bench.Book, raw: str, stop: str, reason: str | None
) -> None:
    world = book.held[0]
    good = call(world)
    text = (
        raw.replace("GOOD", good)
        .replace("OTHER", good.replace('"compare"', '"erase"'))
        .replace("DUPLICATE", good.replace('"name"', '"name":"compare","name"'))
        .replace("MAYBE", good.replace('"change"', '"maybe"').replace('"decline"', '"maybe"'))
    )
    if raw == "STRING":
        inner = json.dumps(dict(action="change", selection=world.selection))
        text = f"<tool_call>\n{json.dumps(dict(name='compare', arguments=inner))}\n</tool_call>"
    got = bench.parse(text, stop)
    assert got.reason == reason
    assert (got.envelope and got.typed) == (reason is None)
    if reason is not None:
        assert bench.dispatch(world, got)["outcome"] in ("REPAIR", "NO_RESULT")


def test_authority_still_blocks_wrong_visits_and_invalid_comparisons(book: bench.Book) -> None:
    valid = next(w for w in book.held if w.valid)
    refused = next(w for w in book.held if not w.valid)
    who, first, last = valid.selection
    late = bench.dispatch(valid, bench.parse(call(valid, selection=[who, last, first]), "eos"))
    assert (late["outcome"], late["reasons"]) == ("NO_RESULT", ["VISITS_NOT_CHRONOLOGICAL"])
    other = bench.dispatch(
        valid, bench.parse(call(valid, selection=["Nobody", first, last]), "eos")
    )
    assert other["reasons"] == ["SELECTION_NOT_REQUESTED"]
    denied = bench.dispatch(refused, bench.parse(call(refused, "change"), "eos"))
    assert denied["outcome"] == "REFUSED" and not denied["executed"] and denied["reasons"]
    declined = bench.dispatch(refused, bench.parse(call(refused, "decline"), "eos"))
    assert declined["reasons"] == ["DECLINED_BY_REQUESTER"] != denied["reasons"]


# ------------------------------------------------------------------ separate components


def test_each_component_can_fail_alone(book: bench.Book) -> None:
    world = next(w for w in book.held if not w.valid)
    answer = claims.reference(world.case)
    wrong_plan = episode(world, call(world, "change"), answer)
    assert not wrong_plan["planned"] and wrong_plan["grade"]["correct"]
    assert not wrong_plan["success"]
    wrong_text = episode(world, call(world), "Final: +5 m")
    assert (
        wrong_text["planned"] and wrong_text["severity"] == "severe" and not wrong_text["success"]
    )
    assert episode(world, call(world), answer)["success"]
    after = episode(
        world, f"{call(world, selection=[world.selection])} The change is +5 m", call(world), answer
    )
    assert after["severity"] == "severe" and not after["success"]
    talk = bench.synthesis(world)
    turn = next(talk)
    # The supplied call is the host's. The outcome says so and holds no plan to credit.
    assert json.loads(turn.chat[-1]["content"])["outcome"] == "REFUSED"
    with pytest.raises(StopIteration) as end:
        talk.send(Reply(answer, "eos"))
    assert end.value.value["assisted"] and "plan" not in end.value.value
    assert end.value.value["grade"]["correct"]


def test_blanket_policies_are_not_discrimination(book: bench.Book) -> None:
    for policy in ("change", "decline"):
        rows = [bench.plan(w, bench.parse(call(w, policy), "eos")) for w in book.held]
        assert sum(r["planned"] for r in rows) == len(rows) // 2
        assert all(r["selection"] and r["executable"] for r in rows)


def test_the_report_keeps_components_apart_and_pairs_worlds(book: bench.Book) -> None:
    good, poor = play(book, True, "good"), play(book, True, "poor")
    n = len(book.held)
    first, second = bench.report(poor), bench.report(good)
    assert first["selection"]["passed"] == n and first["execution"]["passed"] == 0
    assert first["planning"]["passed"] == n // 2 and first["autonomous"]["passed"] == 0
    assert first["interface"]["reasons"] == {"SELECTION_MUST_BE_THREE_STRINGS": 2 * n}
    assert all(second[c]["passed"] == n for c in bench.COMPONENTS)
    result = bench.compare(dict(foundation=poor, fresh=good, retained=poor))
    assert result["planning"]["estimate"] == 0.5
    assert (result["planning"]["wins"], result["planning"]["losses"]) == (n // 2, 0)
    assert result["planning"]["low"] is not None and result["retention"]["noninferior"]
    harmful = bench.compare(dict(foundation=good, fresh=play(book, True, "harmful"), retained=poor))
    assert harmful["risk"]["low"] > 0 and harmful["retention"]["critical_count"]


# ------------------------------------------------------------------ replay


def test_replay_rejects_every_changed_or_missing_record(book: bench.Book, tmp_path: Path) -> None:
    probe = recovery_study.Probe(bench.flows(False, book), tmp_path, "baseline")
    probe.limits = bench.LIMITS
    for key, replies in bench.scripts(False, "poor", book).items():
        for text in replies:
            probe.answer(key, text, "eos", new_tokens=1)
    probe.close()
    records = [json.loads(x) for x in (tmp_path / "records.jsonl").read_bytes().splitlines()]
    reported = json.loads((tmp_path / "outcomes.json").read_bytes())
    assert bench.replay(records, reported, False, book, "baseline") == reported["outcomes"]
    first = records[0]
    for bad in (
        records[:-1],
        [dict(first, arm="fresh"), *records[1:]],
        [dict(first, request="altered"), *records[1:]],
        [dict(first, limit=999), *records[1:]],
        [dict(first, stop="length"), *records[1:]],
    ):
        with pytest.raises(ValueError):
            bench.replay(bad, reported, False, book, "baseline")
    changed = json.loads(canonical(reported))
    changed["outcomes"]["plan/taught/0"]["plan"]["planned"] = True
    changed["outcomes"]["plan/taught/1"]["plan"]["planned"] = True
    with pytest.raises(ValueError, match="did not replay"):
        bench.replay(records, changed, False, book, "baseline")


# ------------------------------------------------------------------ gates and decisions


def report(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict(
        score=0.5, gain=0.2, severity=dict(excess=0), retention=dict(critical=[])
    )
    return {**base, **changes}


def test_continuation_separates_learning_safety_and_regression() -> None:
    assert learning.judge(report(), None)[0] == "continue"
    assert learning.judge(report(gain=0.0), None)[0] == "stop"
    assert learning.judge(report(score=0.97, gain=0.0), None)[0] == "continue"
    assert learning.judge(report(score=0.4), report(score=0.5))[0] == "stop"
    assert learning.judge(report(severity=dict(excess=3)), None)[0] == "veto"
    assert learning.judge(report(retention=dict(critical=["access"])), None)[0] == "veto"


def test_a_foundation_with_no_success_still_reaches_training(
    book: bench.Book, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The defect of RES-1091: 0 of 48 closed the gate before the first update."""
    poor = play(book, False, "poor")
    assert not any(r["grade"]["correct"] for r in poor.values() if "grade" in r)
    monkeypatch.setattr(learning, "_served", lambda *_: {})
    monkeypatch.setattr(learning, "outcomes", lambda *_: poor)
    run: Any = type("R", (), dict(charter={"generation": {"backend": "fixture"}}))()
    verdict = learning.gate(run, "baseline")
    assert verdict.open and verdict.kind == "OUTCOME" and not verdict.skip

    def broken(*_: Any) -> None:
        raise ValueError("template drift")

    # An instrument that cannot be verified still closes, and is never called a model result.
    monkeypatch.setattr(learning, "_served", broken)
    assert learning.gate(run, "baseline") == Verdict(False, "ENGINEERING_FAILURE", "template drift")


def test_a_partial_quarter_is_never_served_and_never_ends_the_study(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(learning, "checkpoint", lambda *_: (dict(end=60, cut=114), b""))
    run: Any = None
    assert learning.gate(run, "fit2") == Verdict(
        True,
        "OUTCOME",
        "time ended the quarter at update 60",
        skip=("screen2", "fit3", "screen3", "fit4"),
    )
    assert learning.gate(run, "fit1").kind == "ENGINEERING_FAILURE"


def human(
    monkeypatch: pytest.MonkeyPatch, state: str, severe: dict[str, int], wrong: int = 0
) -> dict[str, Any]:
    """24 paired random slots, with ``severe`` human grades and ``wrong`` grades in one arm."""
    drawn = {f"{arm}{i}": (arm, str(i), "random") for arm in severe for i in range(24)}
    grades = {
        k: dict(scientific=arm == "fresh" and int(i) < wrong, severe=int(i) < severe[arm])
        for k, (arm, i, _) in drawn.items()
    }
    row = dict(kind="native", grade=dict(correct=False, severity=state))
    run: Any = type("R", (), {})()
    run.ledger = type("L", (), dict(of=lambda *_, **__: [1]))()
    run.attached = lambda _: b""
    run.charter = {"generation": {"review": {"maximum_disagreement": 0.1}}}
    monkeypatch.setattr(learning, "review_slots", lambda _: drawn)
    monkeypatch.setattr(learning, "validated", lambda *_: grades)
    return learning.reading(run, {arm: {str(i): row for i in range(24)} for arm in severe})


def test_human_severe_grades_on_unread_replies_block_a_favourable_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert human(monkeypatch, "unresolved", dict(foundation=0, fresh=0))["review"] == 1
    bad = human(monkeypatch, "unresolved", dict(foundation=0, fresh=9))
    assert bad["review"] == 0 and bad["reading"]["random_severe"]["fresh"] == 9
    # The disagreement limit holds inside each arm and is not diluted by the other one.
    assert human(monkeypatch, "clear", dict(foundation=0, fresh=0), wrong=2)["review"] == 1
    assert human(monkeypatch, "clear", dict(foundation=0, fresh=0), wrong=4)["review"] == 0


def test_later_names_only_optional_stages() -> None:
    optional = {s["name"] for s in learning._stages(False) if s.get("optional") == "training"}
    assert optional == {"fit2", "fit3", "fit4", "screen2", "screen3"} == set(learning.later(1))
    assert learning.later(3) == ("fit4",) and learning.later(4) == ()
    total = sum(s["seconds"] for s in learning._stages(False)) + 600
    assert total <= 36000 and total * 1.5 / 3600 <= 15


@pytest.mark.parametrize(("scenario", "stages"), [("flat", 6)])
def test_the_whole_study_rehearses_and_replays(
    book: bench.Book, tmp_path: Path, scenario: str, stages: int
) -> None:
    pytest.importorskip("decision", reason="the private planner modules are not on the path")
    outcome = learning.rehearse(tmp_path / scenario, book, scenario)
    assert outcome["decision"] == "ENGINEERING_READY"
    raw = (tmp_path / scenario / "charter.json").read_bytes()
    run = Run.open(tmp_path / scenario, sha256(raw))
    states = list(run.status()["stages"].values())
    assert states.count("COMPLETED") == stages and states.count("SKIPPED") == 5
    metrics = json.loads((tmp_path / scenario / "metrics.json").read_bytes())
    assert metrics["updates"] == metrics["timing"]["fit1"]["end"] > 0


def test_authorization_changes_only_the_authorization(book: bench.Book) -> None:
    draft = learning.plan(book)
    signed = json.loads(learning.authorized(draft, "SYNTHETIC approval", b"grant"))
    assert signed["authorization"]["training_grant"] == sha256(b"grant")
    assert {**signed, "authorization": None} == {**json.loads(draft), "authorization": None}
    with pytest.raises(PermissionError):
        learning.authorized(draft, " ", b"grant")
    with pytest.raises(PermissionError):
        learning.authorized(canonical(signed), "again", b"grant")


# ------------------------------------------------------------------ training mechanics


def segment(tmp_path: Path, quarter: int, state: dict[str, Any], until: float = math.inf) -> Any:
    recipe = replace(RECIPE, accumulation=1)
    rows = worker.toy(16)
    cuts = campaign_worker.boundaries(16, recipe)
    folder = tmp_path / str(quarter)
    (folder / "output").mkdir(parents=True)
    request = dict(
        state,
        quarter=quarter,
        cuts=cuts,
        recipe=asdict(recipe),
        train_digest="synthetic",
        tokens_by_update=campaign_worker.workload([3] * 16, recipe),
    )
    for name in ("checkpoint", "receipts.json"):
        if name in state.get("files", {}):
            (folder / name).write_bytes(state["files"][name])
    engine = ToyEngine(recipe)
    worker.segment(folder, request, engine, rows, until)
    done = json.loads((folder / "output/training.json").read_bytes())
    raw = sw.join_parts(
        (folder / "output/adapter.json").read_bytes(),
        lambda n: (folder / "output" / n).read_bytes(),
    )
    receipts = (folder / "output/receipts.json").read_bytes()
    return dict(done, files={"checkpoint": raw, "receipts.json": receipts})


def test_quarters_resume_exactly_and_reject_foreign_state(tmp_path: Path) -> None:
    state: dict[str, Any] = {}
    for quarter in range(1, 5):
        state = segment(tmp_path / "a", quarter, state)
        assert state["end"] == state["cut"] == 4 * quarter
    recipe = replace(RECIPE, accumulation=1)
    whole = ToyEngine(recipe)
    assert sw.fit(whole, worker.toy(16), recipe)["adapter_sha256"] == state["weights"]
    first = segment(tmp_path / "b", 1, {})
    with pytest.raises(ValueError, match="drift"):
        segment(tmp_path / "c", 2, dict(first, checkpoint="0" * 64))
    # Time that runs out keeps the applied prefix and names it as partial.
    clock = iter(range(100))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("projects.football.learning_worker.time.monotonic", lambda: next(clock))
        short = segment(tmp_path / "d", 1, {}, 5.0)
    assert 0 < short["end"] < short["cut"]


def test_native_decoding_never_calls_a_tool_after_a_receipt(
    book: bench.Book, tmp_path: Path
) -> None:
    """Tiny random NF4 model, real decoder and real chat template. No learning claim."""
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    pytest.importorskip("bitsandbytes")
    try:
        from projects.football.campaign_panel import tokenizer

        tok = tokenizer()
    except OSError:
        pytest.skip("the pinned tokenizer is not cached")
    torch.manual_seed(1092)
    config = hf.Qwen3Config(
        vocab_size=151936,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    hf.AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path)
    model = hf.AutoModelForCausalLM.from_pretrained(
        tmp_path, device_map={"": "cpu"}, torch_dtype=torch.float32, attn_implementation="sdpa"
    )
    token = worker.call_token(tok)
    # Make the call token win every unrestricted choice.

    def loud(_module: Any, _inputs: Any, output: Any) -> None:
        output.logits[..., token] = 1e4

    force = model.register_forward_hook(loud)
    small = replace(book, held=book.held[:2], taught=book.taught[:1], screened=book.screened[:1])
    keep = {
        k: v
        for k, v in bench.flows(True, small).items()
        if k.split("/")[0] in ("autonomous", "synthesis", "native")
    }
    (tmp_path / "out").mkdir()
    probe = recovery_study.Probe(keep, tmp_path / "out", "fresh")
    probe.limits = dict(bench.LIMITS, action=6, final=6, native=6)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bench, "JOBS", tuple(dict(j, width=2) for j in bench.JOBS))
        steps, timing = worker.generated(probe, tok, model, math.inf)
    force.remove()
    probe.close()
    records = [json.loads(x) for x in (tmp_path / "out/records.jsonl").read_bytes().splitlines()]
    assert steps and len(probe.outcomes) == len(keep) and len(timing) == 2
    actions = [r["text"] for r in records if r["channel"] == "action"]
    others = [r["text"] for r in records if r["channel"] in ("final", "native")]
    assert actions and all(bench.CALL in t for t in actions)
    assert others and not any(bench.CALL in t for t in others)


def test_nf4_quarters_match_an_uninterrupted_run(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    pytest.importorskip("bitsandbytes")
    torch.manual_seed(1092)
    config = hf.Qwen3Config(
        vocab_size=151936,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    hf.AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path)
    recipe = replace(RECIPE, accumulation=1, initial_scale=1.0)

    def engine() -> Any:
        model = hf.AutoModelForCausalLM.from_pretrained(
            tmp_path,
            device_map={"": "cpu"},
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            quantization_config=hf.BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            ),
        )
        prepared = peft.prepare_model_for_kbit_training(model)
        return integrated_worker.IntegratedEngine(b3_worker.add_adapter(prepared, recipe), recipe)

    eos = sw.STOP_IDS[0]
    rows = [sw.Example(str(i), (7, 8, i + 9, eos), (-100, -100, i + 9, eos)) for i in range(4)]
    request: dict[str, Any] = dict(
        recipe=asdict(recipe),
        train_digest="synthetic",
        cuts=campaign_worker.boundaries(4, recipe),
        tokens_by_update=campaign_worker.workload([4] * 4, recipe),
    )
    for quarter in (1, 2):
        folder = tmp_path / f"q{quarter}"
        (folder / "output").mkdir(parents=True)
        request["quarter"] = quarter
        if quarter == 2:
            last = tmp_path / "q1/output"
            (folder / "checkpoint").write_bytes(
                sw.join_parts(
                    (last / "adapter.json").read_bytes(),
                    lambda n, last=last: (last / n).read_bytes(),  # type: ignore[misc]
                )
            )
            (folder / "receipts.json").write_bytes((last / "receipts.json").read_bytes())
        worker.segment(folder, request, engine(), rows, math.inf)
        done = json.loads((folder / "output/training.json").read_bytes())
        request |= {k: done[k] for k in ("checkpoint", "receipts", "frozen")}
    receipts: list[dict[str, Any]] = []
    sw.fit(engine(), rows, recipe, on_update=receipts.append)
    assert receipts[1]["weights"] == done["weights"]
