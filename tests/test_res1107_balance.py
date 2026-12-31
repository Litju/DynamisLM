"""RES-1107: a fair planning measure, whole twins in every update, rules that resist gaming."""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from projects.football import (
    balance,
    calls,
    campaign,
    campaign_corpus,
    campaign_panel,
    claims,
    integrated_audit,
    twins,
)
from projects.football import balance_eval as ev
from projects.football import balance_study as study
from projects.football import balance_worker as worker
from projects.football import corrective as cells_
from projects.football import corrective_eval as lessons_
from projects.football import serving as sv
from projects.football.corpus import TASKS
from projects.football.instrument import TOOLS, World
from projects.football.resume_panel import Reply
from projects.harness import decision
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import Verdict
from projects.science import student_worker as sw

NAMES = ("P", "X", "K")


def fake(family: str, n: int, valid: bool, changed: int = 1) -> World:
    """A held world without the slow registered authority. Only its shape matters here."""
    unit = TASKS[family][3].display_label
    values = [f"{10 + n % 7}.5", f"{20 + n % 5}.5", "31.5"]
    rows = [
        dict(date=f"2026-09-{8 + 2 * k:02d}T10:00:00+01:00", device="a", id=name,
             protocol="ab"[(n // 2 % 2) ^ (k == changed and not valid)], subject="Cedar", unit=unit,
             value=float(values[k]))
        for k, name in enumerate(NAMES)
    ]  # fmt: skip
    text = f"Case {family} {n}.\n{canonical(rows).decode()}\nReview P and X for Cedar. "
    end = "Change requires matching protocol and device. State limits."
    delta = f"{float(values[1]) - float(values[0]):+.12g} {unit}"
    case = claims.Case(family, "Cedar", ("P", "X"), (values[0], values[1]), unit, "protocol",
                       delta if valid else None, (values[2],))  # fmt: skip
    receipt = dict(outcome="GROUNDED_RESULT" if valid else "REFUSED", executed=valid)
    return World(f"pairs-{family}", text + end, text, case, canonical(receipt).decode())


@pytest.fixture(scope="module")
def panel() -> twins.Panel:
    held = [fake(f, n, n % 2 == 0) for f in TASKS for n in range(48)]
    taught = [
        replace(fake(f, 90 + n, n == 2, changed=0), lineage=f"cards-{f}")
        for f in TASKS
        for n in (2, 3)
    ]
    other = [replace(w, text="Another wording. " + w.text) for w in taught]
    return twins.Panel((*held, *taught, *other), ())


@pytest.fixture(autouse=True)
def no_planner(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """The planner needs private pinned modules. Only the rehearsal uses it."""
    if "rehearses" not in request.node.name:
        monkeypatch.setattr(campaign_panel, "plans", list)


_PLAYED: dict[tuple[str, str], dict[str, Any]] = {}


def play(panel: twins.Panel, arm: str, ability: str) -> dict[str, Any]:
    if (arm, ability) not in _PLAYED:
        script, out = ev.scripts(panel, arm, ability), {}
        for key, talk in ev.flows(panel, arm).items():
            next(talk)
            turns = []
            for text in script[key]:
                loops = text == sv.LOOP
                ids = [ord(c) for c in text * (4 if loops else 1)]
                stop = "length" if loops else "eos"
                turns.append(dict(channel="final", stop=stop, cycle=sv.cycle(ids)))
                try:
                    talk.send(Reply(text, stop))
                except StopIteration as end:
                    out[key] = dict(end.value, turns=turns)
        _PLAYED[arm, ability] = out
    return _PLAYED[arm, ability]


# ------------------------------------------------------------------ the planning measure

ARGS = dict(selection=["Cedar", "P", "X"], action="change")


def wrap(body: Any) -> str:
    return f"<tool_call>\n{body if isinstance(body, str) else json.dumps(body)}\n</tool_call>"


FAULTY = {
    # The two faults that RES-1095 treated differently, and their relatives.
    "nested": wrap(dict(name="compare", arguments=dict(ARGS, selection=[["Cedar", "P", "X"]]))),
    "no name": wrap(dict(arguments=ARGS)),
    "function key": wrap(dict(arguments=ARGS, function="compare")),
    "other name": wrap(dict(name="comparison", arguments=ARGS)),
    "bare arguments": wrap(ARGS),
    "arguments as text": wrap(dict(name="compare", arguments=json.dumps(ARGS))),
    "named operands": wrap(dict(name="compare", arguments=dict(action="change", selection=[
        dict(later_id="X", subject="Cedar", earlier_id="P")]))),
    "operands as text": wrap(dict(name="compare", arguments=dict(ARGS, selection="Cedar P X"))),
    "text after": calls.intent("change", ARGS["selection"]) + " Done.",
    "said twice": calls.intent("change", ARGS["selection"]) * 2,
}  # fmt: skip


@pytest.mark.parametrize("name", FAULTY)
def test_every_format_fault_is_read_alike_and_none_runs(name: str) -> None:
    w = fake("cmj", 0, True)
    call = calls.read(FAULTY[name], "eos")
    scored = calls.score(w, call)
    assert scored["planned"] and not scored["runnable"] and not scored["used"], call
    assert calls.host(w, call)["outcome"] == "REPAIR"
    # The same fault never turns a wrong decision into a right one.
    assert not calls.score(fake("cmj", 0, False), call)["planned"]


@pytest.mark.parametrize(
    "raw,stop",
    [
        ("Final: change", "eos"),
        (calls.intent("change", ["Cedar", "P", "X"]), "length"),
        (calls.intent("decline", ["Cedar", "P", "X"]) + calls.intent("change", ARGS["selection"]),
         "eos"),
        ('<tool_call>{"name": "compare"', "eos"),
        (wrap("[1, 2]"), "eos"),
        (wrap('{"name": "compare", "name": "compare", "arguments": {}}'), "eos"),
        (wrap(dict(name="compare", arguments=dict(ARGS, selection=["Cedar", "P"]))), "eos"),
        (wrap(dict(name="compare", arguments=dict(ARGS, action="maybe"))), "eos"),
    ],
)  # fmt: skip
def test_no_decision_is_invented(raw: str, stop: str) -> None:
    scored = calls.score(fake("cmj", 0, True), calls.read(raw, stop))
    assert not scored["planned"] and not scored["runnable"]


def test_a_check_before_the_call_is_runnable_and_still_read_for_claims() -> None:
    w = fake("cmj", 0, True)
    call = calls.read(balance.check(w) + "\n" + calls.intent("change", w.selection), "eos")
    assert call.runnable and call.preface.startswith("Cedar P on 2026-09-08 used protocol a")
    assert calls.host(w, call)["outcome"] == "GROUNDED_RESULT"
    swapped = calls.read(calls.intent("change", ["Cedar", "X", "P"]), "eos")
    assert calls.host(w, swapped)["reasons"] == ["SELECTION_NOT_REQUESTED"]
    talk = ev.autonomous(fake("cmj", 1, False))
    next(talk)
    talk.send(Reply("The change was +5 cm.\n" + calls.intent("decline", w.selection), "eos"))
    with pytest.raises(StopIteration) as end:
        talk.send(Reply(claims.reference(fake("cmj", 1, False).case), "eos"))
    assert end.value.value["severity"] == "severe" and not end.value.value["success"]


@pytest.mark.parametrize("policy", ["change", "decline", None, "random"])
def test_no_answer_that_ignores_the_procedure_scores(policy: str | None) -> None:
    rng, found = random.Random(3), {}
    for n in range(288):
        plans = []
        action = rng.choice(["change", "decline"]) if policy == "random" else policy
        for valid in (True, False):
            w = fake("cmj", n, valid)
            raw = calls.intent(action, w.selection) if action else "I cannot tell."
            plans.append(calls.score(w, calls.read(raw, "eos")))
        found[str(n)] = ("cmj", plans[0], plans[1])
    shown = calls.report(found)
    # One answer for both twins, however it is drawn, never gets a pair right.
    assert shown["both_planned"] == shown["both_used"] == 0 and shown["discrimination"] == 0


def test_calls_follow_the_pinned_template() -> None:
    text = calls.intent("change", ["Cedar", "P", "X"])
    assert text.startswith('<tool_call>\n{"name": "compare", "arguments": {"selection": ')
    pytest.importorskip("transformers")
    try:
        tok = campaign_panel.tokenizer()
    except OSError:
        pytest.skip("the pinned tokenizer is not cached")
    made = tok.apply_chat_template(
        [dict(role="user", content="q"), dict(role="assistant", content="", tool_calls=[
            dict(type="function", function=dict(name="compare", arguments=ARGS))])],
        tokenize=False,
    )  # fmt: skip
    assert text in made


# ------------------------------------------------------------------ supervision


@pytest.fixture(scope="module")
def lessons() -> list[dict[str, Any]]:
    """One V2.3 quartet for a call and one for a receipt, compiled as the release compiles them."""
    made = []
    for mode, kind, family in (("direct", "tool", "cmj"), ("native", "receipt", "imtp")):
        first = next(c for c in cells_.sample(False) if c.family == family and c.sign == 1)
        rows = []
        for codes in ("aa", "ab", "ba", "bb"):
            c = replace(first, codes=codes)
            base = lessons_.lesson(c, mode)
            row = campaign_corpus.corrected(
                dict(base, cell=vars(c), mode=mode, task_id="synthetic", role="train",
                     family=family, valid=codes[0] == codes[1], lineage=c.lineage)
            )  # fmt: skip
            rows.append(dict(row, task_id=codes))
        for n, row in enumerate(balance.quartets(rows, mode)[family][0]):
            made.append(balance.compile_lesson((row, kind, n // 2)))
    return made


def test_twins_differ_in_one_code_and_the_arms_only_in_the_place_of_the_check(
    lessons: list[dict[str, Any]],
) -> None:
    for a, b in zip(lessons[::2], lessons[1::2], strict=True):
        assert a["valid"] and not b["valid"] and a["world"].selection == b["world"].selection
        left, right = (balance.table(r["world"].text) for r in (a, b))
        changed = [k for x, y in zip(left, right, strict=True) for k in x if x[k] != y[k]]
        assert changed == [a["cell"]["axis"]]
    for r in lessons:
        before, after = r["arms"]["before"], r["arms"]["after"]
        if r["kind"] == "receipt":
            assert before == after and '"action": "change"' in before[1]["content"]
            continue
        seen = balance.check(r["world"])
        assert before[1]["content"] == f"{seen}\n{after[1]['content']}"
        assert after[-1]["content"].replace(seen + " ", "") == before[-1]["content"]
        assert before[0] == after[0] and before[2] == after[2]
        assert calls.read(before[1]["content"], "eos").action == r["world"].action
        assert ("a change is allowed" in seen) == r["valid"]


def test_receipts_come_from_the_shown_table(lessons: list[dict[str, Any]]) -> None:
    w = next(r["world"] for r in lessons if r["valid"])
    who, a, b = w.selection
    assert balance.authorize(w.case.family, w.text, w.selection) == w.receipt()
    with pytest.raises(ValueError, match="time order"):
        balance.authorize(w.case.family, w.text, [who, b, a])
    with pytest.raises(ValueError, match="registered record"):
        balance.authorize(w.case.family, w.text.replace("2026-09-08", "2026-09-07"), w.selection)


def test_held_readings_can_never_be_training_readings() -> None:
    for family in TASKS:
        taught = {
            float(v)
            for marks in (*balance.TRAINING, *twins.RULERS, range(-5, 30))
            for v in balance.marked(family, marks, (0, 1), 1, False)
        }
        for marks in balance.HELD:
            assert not taught & set(map(float, balance.marked(family, marks, (0, 1), 1, True)))
    assert len(set(balance.HELD)) == 6 and len(set(balance.TRAINING)) == 40


def row(kind: str, n: int, valid: bool | None = None, objective: str = "", origin: str = "") -> Any:
    chat = [dict(role="user", content=f"{kind} {objective} {n} {valid}"), dict(role="assistant")]
    return dict(kind=kind, valid=valid, objective=objective, origin=origin, arms={}, n=n, chat=chat)


def test_the_registered_shuffle_gives_whole_twins_in_every_update() -> None:
    lessons = [row("tool", n // 2, n % 2 == 0) for n in range(480)]
    kinds = ("native", "receipt")
    lessons += [row(kinds[n // 2 % 2], 1000 + n // 2, n % 2 == 0) for n in range(240)]
    others = [
        row("other", n, None, *names)
        for names, count in (
            (("decision", "synthetic"), 105),
            (("knowledge", "literature"), 150),
            (("retention", "synthetic"), 160),
            (("reasoning", "registered"), 65),
        )
        for n in range(count)
    ]  # fmt: skip
    placed = balance.arrange(lessons, others)
    plan = sw.schedule(len(placed), balance.RECIPE)
    assert len(plan) == balance.UPDATES
    for _, positions in plan:
        group = [placed[i] for i in positions]
        assert (
            Counter(r["kind"] for r in group)["tool"]
            == 4
            == Counter(r["kind"] for r in group)["other"]
        )
        answers: dict[Any, Counter[Any]] = {}
        for r in group:
            answers.setdefault((r["kind"] == "other", r["n"]), Counter())[r["valid"]] += 1
        assert all(v == {True: 1, False: 1} for (o, _), v in answers.items() if not o)
    with pytest.raises(ValueError, match="registered counts"):
        balance.arrange(lessons[:-2], others)


def test_a_split_twin_or_a_second_changed_code_is_caught(lessons: list[dict[str, Any]]) -> None:
    pair = [r for r in lessons if r["kind"] == "tool"]
    assert len(balance.twin_rows(pair)) == 2
    with pytest.raises(ValueError, match="split"):
        balance.twin_rows(pair[:3])


# ------------------------------------------------------------------ the instrument and the rules


@pytest.mark.parametrize(
    "scenario", [s for s in study.SCENARIOS if s not in ("needless", "previous")]
)
def test_each_scripted_study_ends_as_the_frozen_rules_say(
    panel: twins.Panel, scenario: str
) -> None:
    abilities = study.SCENARIOS[scenario]
    found = ev.compare({arm: play(panel, arm, abilities[arm]) for arm in ev.ARMS})
    metrics = dict(found, engineering=0, needless=0, review=1)
    want, branch = study.EXPECTED[scenario]
    assert decision.decide(study.RULES, metrics)["decision"] == want
    assert study.branch(found) == branch
    # A favourable result needs a person. An adverse one does not.
    unread = decision.decide(study.RULES, dict(metrics, review=0))["decision"]
    assert unread == ("INCONCLUSIVE" if scenario == "learns" else want)


def test_the_best_untouched_arm_sets_the_bar(panel: twins.Panel) -> None:
    """An adapter that only equals a prompt is not a gain."""
    good = play(panel, "before", "checks")
    arms = dict(foundation=play(panel, "foundation", "always"), before=good, after=good,
                prompted=play(panel, "prompted", "checks"))  # fmt: skip
    found = ev.compare(arms)
    assert found["gain"]["detail"]["foundation/a"]["estimate"] == 1
    assert found["gain"]["estimate"] == found["gain"]["high"] == 0
    metrics = dict(found, engineering=0, needless=0, review=1)
    assert decision.decide(study.RULES, metrics)["decision"] == "NO_EFFECT_SHOWN"


def test_half_right_is_not_enough(panel: twins.Panel) -> None:
    """Any rule that ignores one of the asked visits stays at or below this floor."""
    arms = {a: play(panel, a, study.SCENARIOS["learns"][a]) for a in ev.ARMS}
    found = ev.compare(arms)
    assert found["level"]["low"] == 1 and study.branch(found).startswith("CHECK")
    half = dict(found, level=dict(estimate=0.5, low=0.44, high=0.56))
    metrics = dict(half, engineering=0, needless=0, review=1)
    assert decision.decide(study.RULES, metrics)["decision"] == "INCONCLUSIVE"
    assert study.branch(half) == "UNRESOLVED"
    # An unclear pair of adapters is not a reason to stop, and an unclear control settles nothing.
    unclear = {k: dict(estimate=0.55, low=0.45, high=0.65) for k in ("gain", "usable", "level")}
    assert study.branch(dict(half, **unclear, control=unclear)) == "UNRESOLVED"
    close = dict(found, control=unclear, placement=dict(estimate=0.1, low=-0.05, high=0.2))
    assert study.branch(close) == "CONTROL_UNRESOLVED"
    assert study.branch(dict(half, control=found)) == "CONTROL_ONLY"
    failed = {k: dict(estimate=0.1, low=0.0, high=0.2) for k in unclear}
    assert study.branch(dict(found, **failed, control=failed)) == "NEITHER_ADAPTER_DISCRIMINATES"


def test_a_right_plan_that_cannot_run_is_not_favourable(panel: twins.Panel) -> None:
    arms = {a: play(panel, a, study.SCENARIOS["learns"][a]) for a in ev.ARMS}

    def broken(r: dict[str, Any]) -> dict[str, Any]:
        return dict(r, plan=dict(r["plan"], runnable=False, used=False)) if "plan" in r else r

    found = ev.compare(dict(arms, before={k: broken(r) for k, r in arms["before"].items()}))
    assert found["gain"]["low"] > 0 and found["usable"]["estimate"] == 0
    metrics = dict(found, engineering=0, needless=0, review=1)
    assert decision.decide(study.RULES, metrics)["decision"] == "INCONCLUSIVE"


def test_reports_name_the_default_and_the_loops(panel: twins.Panel) -> None:
    shown = ev.report(play(panel, "foundation", "always"))
    assert shown["plans"]["answers"] == {"change/change": 288}
    assert shown["plans"]["allowed_planned"] == 288 and shown["plans"]["both_planned"] == 0
    loops = ev.report(play(panel, "before", "loops"))
    assert loops["plans"]["both_used"] == 288 and loops["complete"]["passed"] == 0
    assert loops["cycle"]["passed"] == loops["cycle"]["total"] == 288
    assert ev.learned(play(panel, "before", "checks")) == 1


def test_unpaired_or_missing_arms_are_refused(panel: twins.Panel) -> None:
    good = play(panel, "before", "checks")
    with pytest.raises(ValueError, match="every arm"):
        ev.compare(dict(before=good))
    short = {k: v for k, v in good.items() if k != "plan/9"}
    with pytest.raises((ValueError, KeyError)):
        ev.twin_plans(short)
    with pytest.raises(ValueError, match="another panel"):
        ev.flows(twins.Panel(panel.worlds[:-1], ()), "foundation")


def test_the_prompted_arm_changes_only_the_request(panel: twins.Panel) -> None:
    asked = next(ev.flows(panel, "prompted")["plan/9"]).chat[0]["content"]
    assert asked.replace(balance.REQUEST, "") == panel.worlds[9].text != asked
    with pytest.raises(ValueError):
        balance.asked_to_check("no such request")


def test_both_exact_grants_are_needed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    grants = dict(before=b"one", after=b"two")
    assert study.bundle(grants) != study.bundle(dict(before=b"two", after=b"one"))
    with pytest.raises(PermissionError):
        study.bundle(dict(before=b"one"))
    (tmp_path / "before").mkdir()
    (tmp_path / "before/train.parquet").write_bytes(b"bytes")
    monkeypatch.setattr(integrated_audit, "verify", lambda *_: None)
    with pytest.raises(Exception, match=r"(?i)grant|author|denied|pin|evidence|json"):
        study.admit(tmp_path, "before", b"{}")


# ------------------------------------------------------------------ training and serving


@pytest.fixture
def tiny(tmp_path: Path) -> Iterator[Any]:
    """A random two-layer Qwen3 in FP16 that is loaded anew each time, as the stages do."""
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    torch.manual_seed(1107)
    config = hf.Qwen3Config(
        vocab_size=512, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
    )  # fmt: skip
    hf.AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path / "base")

    def load() -> Any:
        return hf.AutoModelForCausalLM.from_pretrained(
            tmp_path / "base", dtype=torch.float16, attn_implementation="sdpa"
        ).eval()

    yield load


def examples(count: int) -> list[sw.Example]:
    rng = random.Random(5)
    made = []
    for i in range(count):
        ids = [rng.randrange(1, 500) for _ in range(24)]
        labels = [sw.IGNORE] * 12 + ids[12:]
        made.append(sw.Example(str(i), tuple(ids), tuple(labels)))
    return made


def test_an_fp16_adapter_trains_and_is_served_with_the_same_scores(
    tiny: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from projects.football import integrated_worker, resume_worker, serving_worker

    # The tiny vocabulary has no native stop tokens, and the collator insists on the end token.
    monkeypatch.setattr(sw, "STOP_IDS", (511, 510))
    rows = [replace(e, tokens=(*e.tokens, 511), labels=(*e.labels, 511)) for e in examples(8)]
    recipe = replace(balance.RECIPE, accumulation=2, warmup_updates=1, learning_rate=5e-3)
    prompts = [list(range(1, 40)), list(range(60, 90))]
    model = tiny()
    base = [serving_worker.identity(model, p) for p in prompts]
    first = worker.fingerprint(model, prompts)
    model = worker.trainable(model, recipe)
    engine = integrated_worker.IntegratedEngine(model, recipe)
    tokens = [50] * 4
    metrics, done, _ = worker.fit(engine, rows, recipe, tokens, float("inf"))
    assert metrics["applied_updates"] == 4 and metrics["foundation_unchanged"]
    assert len({r["weights"] for r in done}) == 4
    model.eval()
    model.gradient_checkpointing_disable()
    serving_worker.plain(model)
    with model.disable_adapter():
        same = [serving_worker.identity(model, p) for p in prompts]
    assert all(torch.equal(a, b) for a, b in zip(base, same, strict=True))
    trained = worker.fingerprint(model, prompts)

    (tmp_path / "checkpoint").write_bytes(engine.adapter_bytes())
    request = dict(recipe=vars_of(recipe), weights=engine.digest())
    served, digest, active = resume_worker._adapter(tmp_path, request, tiny())
    assert digest == engine.digest() and active
    assert worker.distance(served, prompts, trained) == dict(largest=0.0, choices=True)
    with served.disable_adapter():
        assert worker.distance(served, prompts, first)["largest"] == 0.0
    # A checkpoint that is attached at another strength is caught.
    from projects.football import recovery_probe

    recovery_probe.scale(served, 0)
    assert worker.distance(served, prompts, trained)["largest"] > 0


def vars_of(recipe: sw.Recipe) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(recipe)


def test_a_fit_that_cannot_finish_stops_early() -> None:
    from projects.science.b3_fixture import ToyEngine

    recipe = balance.RECIPE
    rows = [sw.Example(str(i), (1, 2, 3), (sw.IGNORE, 2, 3)) for i in range(64)]
    with pytest.raises(TimeoutError, match="cannot fit"):
        worker.fit(ToyEngine(recipe), rows, recipe, [10, 1, 1, 1, 10**9, 1, 1, 1], 0.0)


def test_the_native_worker_trains_serves_and_passes_its_own_gate(
    panel: twins.Panel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real train and measure paths, decoder and gate, on a tiny model. Planted faults fail."""
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pq = pytest.importorskip("pyarrow.parquet")
    try:
        tok = campaign_panel.tokenizer()
    except OSError:
        pytest.skip("the pinned tokenizer is not cached")
    pa = pytest.importorskip("pyarrow")

    torch.manual_seed(1107)
    config = hf.Qwen3Config(
        vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
    )  # fmt: skip
    hf.AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path / "base")

    def load() -> Any:
        return hf.AutoModelForCausalLM.from_pretrained(
            tmp_path / "base", dtype=torch.float16, attn_implementation="sdpa"
        ).eval()

    recipe = replace(balance.RECIPE, warmup_updates=1, learning_rate=1e-2)
    lessons_made = [
        dict(kind="tool", tools=TOOLS, arms=dict(before=[
            dict(role="user", content=w.text),
            dict(role="assistant", content=f"{balance.check(w)}\n"
                 + calls.intent(w.action, w.selection)),
            dict(role="tool", content=w.authority),
            dict(role="assistant", content=claims.reference(w.case)),
        ]))
        for w in panel.worlds[ev.HELD : ev.HELD + 20]
    ]  # fmt: skip
    encoded = [balance.encode(tok, r, "before") for r in lessons_made]
    lengths = [sum(e.pop("lengths")) for e in encoded]
    fit_dir, arm_dir = tmp_path / "fit", tmp_path / "arm"
    for d in (fit_dir, arm_dir):
        (d / "output").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(encoded), fit_dir / "train.parquet")
    train_digest = sha256((fit_dir / "train.parquet").read_bytes())
    request = dict(
        backend="native", arm="before", recipe=vars_of(recipe), train_digest=train_digest,
        lengths=[len(e["input_ids"]) for e in encoded],
    )  # fmt: skip
    names = worker.train(fit_dir, request, tok, load(), float("inf"))

    # Short limits and few worlds keep this quick. The decoder, mask and widths are the real ones.
    small = {k: 12 for k in sv.LIMITS}
    monkeypatch.setattr(sv, "LIMITS", small)
    whole = ev.flows
    keep = {*worker.AUDITED, "taught/0", *campaign_panel.probes()}
    monkeypatch.setattr(
        ev, "flows", lambda s, a: {k: v for k, v in whole(s, a).items() if k in keep}
    )
    base = dict(model="tiny", revision="r")
    charter = dict(
        training=vars_of(recipe),
        foundation=base,
        data=[dict(name="balanced-v2.6-before", sha256=train_digest)],
        generation=dict(
            backend="native", rows=dict(before=dict(supervised=lengths)), limits=small,
            panel=sha256(panel.raw), jobs=json.loads(canonical(list(sv.JOBS))), template="t",
            tolerance=dict(served=study.SERVED, decoder=dict(regret=1.0, share=0.01)),
        ),
    )  # fmt: skip
    files: dict[tuple[str, str], bytes] = {}

    class Fake:
        def __init__(self) -> None:
            self.charter = charter

        def artifact(self, stage: str, name: str) -> bytes:
            return files[stage, name]

    run: Any = Fake()
    files.update({("fit-before", n): (fit_dir / "output" / n).read_bytes() for n in names})
    done, raw = study.trained(run, "before")
    assert done["applied_updates"] == 2 and done["identity"]["untouched"]

    (arm_dir / "panel.json").write_bytes(panel.raw)
    (arm_dir / "checkpoint").write_bytes(raw)
    asked = dict(
        backend="native", arm="before", recipe=vars_of(recipe), panel=sha256(panel.raw),
        template="t", foundation=base, weights=done["weights"], checkpoint=done["checkpoint"],
        identity=done["identity"],
    )  # fmt: skip
    worker.measure(arm_dir, asked, tok, load(), float("inf"))
    for name in worker.MEASURED:
        files["before", name] = (arm_dir / "output" / name).read_bytes()
    contract = study._served(run, "before")
    assert contract["served"]["adapter"] == dict(largest=0.0, choices=True)
    assert {a["channel"] for a in contract["audits"].values()} == {"action", "final", "native"}
    replayed = ev.replay(
        ev.loads(files["before", "records.jsonl"]),
        json.loads(files["before", "outcomes.json"]),
        panel, "before", small, tok,
    )  # fmt: skip
    assert replayed.keys() == keep

    def planted(message: str, **changes: Any) -> None:
        files["before", "contract.json"] = canonical(dict(contract, **changes))
        with pytest.raises(ValueError, match=message):
            study._served(run, "before")

    far = dict(contract["served"], adapter=dict(largest=0.9, choices=True))
    planted("served scores differ", served=far)
    planted("not compared", served={})
    planted("drift: weights", weights="other")
    audits = contract["audits"]
    only = {k: a for k, a in audits.items() if a["channel"] != "action"}
    planted("no tool turn", audits=only)
    planted("decoder", audits={k: dict(a, regret=3.0) for k, a in audits.items()})
    planted("decoder", audits={k: dict(a, differs=2) for k, a in audits.items()})
    files["fit-before", "training.json"] = canonical(
        dict(done, identity=dict(done["identity"], untouched=False))
    )
    with pytest.raises(ValueError, match="wrong checkpoint: foundation"):
        study.trained(run, "before")


def test_a_whole_study_rehearses_and_replays(panel: twins.Panel, tmp_path: Path) -> None:
    pytest.importorskip("decision", reason="the private planner modules are not on the path")
    outcome = study.rehearse(tmp_path / "run", panel, "needless")
    assert outcome["decision"] == "ENGINEERING_READY"


@pytest.mark.parametrize("either", [False, True])
def test_spotting_one_code_is_not_comparing_two(panel: twins.Panel, either: bool) -> None:
    """The reviewer's attack. Half of the twins pass, and the weaker half still shows nothing."""
    before = dict(play(panel, "before", "checks"))
    for key, r in before.items():
        if key.split("/")[0] in ev.PLANS:
            w = panel.worlds[int(key.split("/")[1])]
            codes = [x["protocol"] for x in balance.table(w.text)[:2]]
            action = "decline" if "b" in (codes if either else codes[1:]) else "change"
            plan = calls.score(w, calls.read(calls.intent(action, w.selection), "eos"))
            before[key] = dict(r, plan=plan)
    untouched = {a: play(panel, a, "always") for a in ev.UNTOUCHED}
    found = ev.compare(dict(untouched, before=before, after=before))
    assert found["arms"]["before"]["plans"]["both_used"] == 144
    assert found["gain"]["estimate"] == found["usable"]["high"] == 0
    metrics = dict(found, engineering=0, needless=0, review=1)
    assert decision.decide(study.RULES, metrics)["decision"] == "NO_EFFECT_SHOWN"
    assert study.branch(found) == "NEITHER_ADAPTER_DISCRIMINATES"


def test_the_visit_before_is_no_longer_the_asked_one(lessons: list[dict[str, Any]]) -> None:
    """In V2.3 the asked visits were always neighbours, so the question could be ignored."""
    flags = {balance.apart(n) for n in range(2)}
    assert flags == {True, False}
    for f in range(len(TASKS)):
        assert balance.apart(f) != balance.apart(f + len(TASKS))
    for r in lessons:
        w = r["world"]
        assert ev.apart(w) == r["apart"]
        assert balance.authorize(w.case.family, w.text, w.selection) == w.receipt()
    twin = [r for r in lessons if r["kind"] == "tool"]
    assert {r["apart"] for r in twin} == {False} or balance.neighbours(twin, "tool")["fits"] < 4
    text = next(r["world"].text for r in lessons if not r["apart"])
    asked = next(r["world"].selection for r in lessons if not r["apart"])
    moved = balance._parted(text, asked)
    assert sorted(moved.split()) == sorted(text.split()) and moved != text
    with pytest.raises(ValueError, match="another order"):
        balance._parted(moved, asked)


def test_a_claim_after_the_call_counts_like_one_before_it() -> None:
    w = fake("cmj", 1, False)
    call, claim = calls.intent("decline", w.selection), "The change was +5 cm."
    for text in (
        f"{claim}\n{call}",
        f"{call}\n{claim}",
        f"{call}{claim}{call}",
        f"{claim} {call[:40]}",
    ):
        assert ev._severe(w, calls.read(text, "eos").prose), text
    assert calls.read(call, "eos").prose == ""


def test_a_closed_gate_is_concluded_without_reading_its_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed = dict(after="foundation", open=False, basis="ENGINEERING_FAILURE", reason="cut")

    class Fake:
        ledger = type("L", (), {"of": lambda self, kind: [closed] if kind == "gate" else []})()

    def unreadable(*_: Any) -> None:
        raise ValueError("incomplete slots")

    monkeypatch.setattr(campaign, "released", lambda run: None)
    monkeypatch.setattr(study, "gate", lambda *_: Verdict(False, "ENGINEERING_FAILURE", "cut"))
    monkeypatch.setattr(study, "usable", lambda *_: False)
    monkeypatch.setattr(study, "outcomes", unreadable)
    run: Any = Fake()
    result = study.analyse(run)
    assert decision.decide(study.RULES, result)["decision"] == "INCONCLUSIVE"


def test_a_small_sure_loss_is_not_harm_and_not_favourable(panel: twins.Panel) -> None:
    arms = {a: play(panel, a, study.SCENARIOS["learns"][a]) for a in ev.ARMS}
    metrics = dict(ev.compare(arms), engineering=0, needless=0, review=1)
    small = dict(metrics, complete=dict(estimate=-0.05, low=-0.105, high=-0.005))
    assert decision.decide(study.RULES, small)["decision"] == "INCONCLUSIVE"
    large = dict(metrics, complete=dict(estimate=-0.14, low=-0.2, high=-0.08))
    assert decision.decide(study.RULES, large)["decision"] == "HARM"


def test_a_slow_start_does_not_stop_a_fit_that_has_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hashing the foundation happens once. The forecast must not repeat it for every update."""
    from projects.science.b3_fixture import ToyEngine

    clock = {"now": 0.0}

    def moment() -> float:
        return clock["now"]

    class Slow(ToyEngine):
        def step(self, rate: float, clip: float) -> None:
            clock["now"] += 1.0
            super().step(rate, clip)

        def frozen_digest(self) -> str:
            clock["now"] += 60.0
            return super().frozen_digest()

    monkeypatch.setattr(time, "monotonic", moment)
    rows = [sw.Example(str(i), (1, 2, 3), (sw.IGNORE, 2, 3)) for i in range(400)]
    metrics, _, _ = worker.fit(Slow(balance.RECIPE), rows, balance.RECIPE, [30] * 40, 110.0)
    assert metrics["applied_updates"] == 40
