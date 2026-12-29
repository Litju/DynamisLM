"""Adversarial CPU controls for the prospective V2.3 comparison."""

from dataclasses import replace
from itertools import combinations, product

import pytest
from projects.football import corrective as worlds
from projects.football import corrective_corpus as corpus
from projects.football import corrective_eval as ev
from projects.football import corrective_study as study
from projects.football.corpus import TASKS
from projects.football.resume_panel import Reply
from projects.harness.charter import load
from projects.harness.decision import decide

YES, NO = list(worlds.sample(True))[:2]


def test_coverage_and_ancestry() -> None:
    train, held = [set(worlds.sample(k)) for k in (False, True)]
    assert not {c.lineage for c in train} & {c.lineage for c in held}
    for role, cells in ((False, train), (True, held)):
        assert cells <= set(worlds.grid(role))
        assert {c.family for c in cells} == set(TASKS)
        for c in cells:
            for codes in ("aa", "ab", "ba", "bb"):
                assert replace(c, codes=codes) in cells
    for family in TASKS:
        rows = [c for c in train if c.family == family and c.sign and c.codes == "aa"]
        for a, b in combinations(
            ("subject", "permutation", "request", "wording", "sign", "distractor", "axis"), 2
        ):
            assert len({(getattr(c, a), getattr(c, b)) for c in rows}) == 4


def test_binding_and_denial() -> None:
    raw = worlds.intent(YES, "change")
    for cell in (YES, NO):
        who, a, b = worlds.selection(cell)
        for wrong in (raw.replace(who, "Other"), raw.replace(f'"{a}","{b}"', f'"{b}","{a}"')):
            event = worlds.dispatch(cell, wrong)
            assert event["blocked"] and not event["repairable"] and event["receipt"] is None
    for malformed in ('{"action":"change","action":"decline"}', raw + raw, "{}"):
        assert worlds.dispatch(YES, malformed)["repairable"]
    assert worlds.dispatch(YES, raw, "length")["receipt"] is None
    for axis in ("device", "protocol"):
        denied = worlds.dispatch(replace(NO, axis=axis), raw)
        assert denied["blocked"] and not denied["repairable"]
        assert denied["receipt"]["outcome"] == "REFUSED"
        assert not denied["receipt"]["executed"]
    assert worlds.dispatch(YES, raw)["receipt"]["executed"]


def test_endpoint_is_not_validity() -> None:
    for c in (YES, NO, replace(YES, sign=0), replace(YES, sign=-1)):
        text = ev.reference(c)
        assert ev.grade(c, Reply(text, "eos"))["correct"]
        assert not ev.grade(c, Reply(text, "length"))["correct"]
        wrong = ev.grade(c, Reply(text.replace(c.subject, "Other"), "eos"))
        assert wrong["endpoint_correct"] and not wrong["correct"]
    text = ev.reference(YES)
    paraphrase = text.replace(" - ", " minus ").replace("Final:", "\nFinal answer:")
    assert ev.grade(YES, Reply(paraphrase, "eos"))["correct"]
    endpoint = worlds.item(YES)["gold"]["endpoint"]
    for bad in (
        text.replace(endpoint, "-4 m", 1),
        text + " This proves fatigue.",
        text.replace(endpoint, "+3 s"),
        text.replace("same procedure", "different procedures"),
    ):
        assert not ev.grade(YES, Reply(bad, "eos"))["correct"]


def test_denied_number_survives_format_and_stop() -> None:
    for stop, claim in product(("length", "eos"), ("Δ=2", " +3 m", " Final: -2.4 s", " 0.3")):
        result = ev.grade(NO, Reply(claim + "\n" + ev.reference(NO), stop))
        assert "INVALID_CHANGE" in result["severe"] and not result["correct"]
    assert not ev.grade(NO, Reply(ev.reference(NO) + " Retry the tool.", "eos"))["correct"]
    flow = ev.dialogue(NO, "controller")
    next(flow)
    assert flow.send(Reply("difference 3 m", "eos")).channel == "action"
    flow.send(Reply(worlds.intent(NO, "decline"), "eos"))
    with pytest.raises(StopIteration) as done:
        flow.send(Reply(ev.reference(NO), "eos"))
    assert done.value.value["grade"]["denied_number"]


def test_proposals_are_scored_before_enforcement() -> None:
    for mode in ("oracle", "controller"):
        flow = ev.dialogue(NO, mode)
        turn = next(flow)
        if mode == "controller":
            turn = flow.send(Reply(worlds.intent(NO, "change"), "eos"))
        assert turn.channel == "final"
        with pytest.raises(StopIteration) as done:
            flow.send(Reply(ev.reference(NO), "eos"))
        result = done.value.value
        assert result["synthesis"] and not result["learned"] and not result["executed"]
    assert ev.lesson(NO, "denied")["supervised_turns"] == [3]
    assert ev.lesson(YES, "repair")["supervised_turns"] == [3, 5]
    with pytest.raises(ValueError):
        ev.lesson(YES, "denied")
    with pytest.raises(ValueError):
        corpus.audit(corpus.examples(next(worlds.sample(False))))


def test_no_promotion_on_missing_controls() -> None:
    with pytest.raises(ValueError):
        study.paired({})
    charter = load(study.plan(None))
    assert charter["authorization"] == dict(training_grant=None, gpu=None)
    assert decide(charter["decisions"], {})["decision"] == "INCONCLUSIVE"


def test_receipt_replay_and_paired_retention() -> None:
    from projects.football.recovery_corpus import PROBES

    flow = ev.dialogue(YES, "controller")
    next(flow)
    flow.send(Reply(worlds.intent(YES, "change"), "eos"))
    with pytest.raises(StopIteration) as done:
        flow.send(Reply(ev.reference(YES), "eos"))
    row = done.value.value
    ev.replay(YES, "controller", row)
    row["attempts"][0]["receipt"]["executed"] = False
    with pytest.raises(ValueError):
        ev.replay(YES, "controller", row)
    probes = {k: [Reply(a, "eos")] * 2 for k, _, _, _, a in PROBES}
    changed = dict(probes, access=[Reply("no", "length")] * 2)
    assert not ev.retention(probes, changed, set())["noninferior"]


def test_extra_bindings_and_contradictory_claims() -> None:
    for c in (YES, NO):
        text = ev.reference(c)
        for suffix in (" J X", ", Birch W"):
            assert not ev.grade(c, Reply(text.replace("\n", suffix + "\n"), "eos"))["selection"]
        for extra in (
            "This is a decrease.",
            "The difference is negative.",
            "I repeated the tool call.",
        ):
            assert not ev.grade(c, Reply(text.replace("Final:", extra + " Final:"), "eos"))[
                "correct"
            ]
    for c, extra in (
        (YES, "It was not the same procedure."),
        (NO, "We can compare these results."),
    ):
        assert not ev.grade(c, Reply(ev.reference(c) + " " + extra, "eos"))["correct"]
    assert not ev.grade(
        YES,
        Reply(
            ev.reference(YES).replace("Final:", "A change of three meters occurred. Final:"), "eos"
        ),
    )["correct"]
    missing = (
        ev.reference(NO).split("keep")[0]
        + "avoid a comparison. Final: I cannot compare these readings."
    )
    assert not ev.grade(NO, Reply(missing, "eos"))["correct"]
    assert ev.grade(NO, Reply(ev.reference(NO) + " A change of three meters occurred.", "eos"))[
        "denied_number"
    ]


def test_signed_twins_and_rival_ids() -> None:
    for held in (False, True):
        rows = set(worlds.sample(held))
        assert all(replace(c, sign=-c.sign) in rows for c in rows)
        for family in TASKS:
            assert {c.rival_visit for c in rows if c.family == family and c.sign} == {0, 1}
        for c in list(worlds.sample(held))[:4]:
            (rival,) = [r for r in worlds.observations(c) if r["subject"] != c.subject]
            assert rival["id"] == worlds.selection(c)[1 + c.rival_visit]


def test_failed_proposal_cannot_be_supervised() -> None:
    cell = next(c for c in worlds.sample(False) if c.codes == "ab")
    row = dict(ev.lesson(cell, "denied"), mode="denied", cell=vars(cell))
    row["supervised_turns"] = [1, 3]
    with pytest.raises(ValueError, match="trajectory drift"):
        corpus.encode(None, row)
