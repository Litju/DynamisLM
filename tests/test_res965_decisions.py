"""Adversarial synthetic tests. No provider commands, weights or protected material."""

import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import pytest
from projects.reason import decision_probe as pilot
from projects.reason.conversation import corpus, recovery_pilot
from projects.reason.conversation.core import shingles
from projects.reason.decision_cases import probe


def test_intervention_and_isolation() -> None:
    prior = [
        *corpus.prior_public_texts(),
        *(c.item.prompt for group in recovery_pilot.cases().values() for c in group),
        *(
            c.item.prompt
            for c in (
                *corpus.diagnostic_train(),
                *corpus.diagnostic_dev(),
                *corpus.structural_dev(),
            )
        ),
    ]
    pending = json.loads((pilot.ROOT / "projects/reason/native_prospective.json").read_bytes())
    prior.extend(p["stem"] + " " + v for p in pending["pairs"] for v in p["variants"])
    grams = set().union(*(shingles(q, 12) for q in prior))
    rows = probe()
    assert len({r.case.id for r in rows}) == 24
    assert {r.case.domain for r in rows} == set(range(1, 9))
    assert set(Counter(r.case.family for r in rows).values()) == {2}
    for row in rows:
        assert not grams & shingles(row.case.item.prompt, 12)
        (sibling,) = (r for r in rows if row.case.pair == r.case.pair and r != row)
        assert row.observations == sibling.observations and row.question == sibling.question
        assert row.decision.statement == sibling.case.item.disqualifier
        assert row.premise != sibling.premise and row.decision != sibling.decision
        for focused in (True, False):
            text = str(row.visible(focused)["messages"])
            assert row.premise.statement in text and row.observations in text
            assert not any(
                s in text
                for s in (
                    row.case.id,
                    row.decision.statement,
                    row.procedure,
                    sibling.decision.statement,
                )
            )


def test_numeric_references_independent() -> None:
    targets = {
        "contact-accounting": (120 / 60, 150 / 60),
        "moving-platform": (2.4, 3**2 / 20),
        "angular-convention": (12 / 4, 6 * 3.1416),
        "affine-zero": (820, 816 / 1.02),
        "asymmetric-envelope": (23 - 7 - 6, 23 - 6 - 6),
        "coupled-errors": ((-6 + 5) / 100, 0),
        "pooled-work": (420 - 180, 420),
        "aggregation-rule": (46 - 42,) * 2,
        "load-standardisation": (370 - 350,) * 2,
        "allocation-effect": ((34 - 16) / 10,) * 2,
        "reporting-population": (36 / 24,) * 2,
        "pressure-footprint": (30 + 50,) * 2,
    }
    for row in probe():
        expected = targets[row.case.family][int(row.case.variant == "counterfactual")]
        assert row.case.item.numbers[0].value == pytest.approx(expected)


def test_blind_tar_and_tamper(tmp_path: Path) -> None:
    payload = pilot._payload()
    assert pilot.WATCHDOG < 3600 and pilot.WATCHDOG * 1.5 / 3600 < 1.50
    manifest = pilot.manifest("fixture")
    with tarfile.open(fileobj=io.BytesIO(payload)) as tar:
        assert set(tar.getnames()) == {
            *pilot.WORKER_FILES,
            "dispatch.json",
            "A1.jsonl",
            "A2.jsonl",
            "B.jsonl",
        }

        def read(name: str) -> bytes:
            f = tar.extractfile(name)
            assert f
            return f.read()

        job = json.loads(read("dispatch.json"))
        assert not job["train"] and job["checkpoint_sha256"] is None
        assert [j["seed"] for j in job["jobs"]] == [960, 961, 960]
        assert all(j["budget"] == 4096 and not j["adapter"] for j in job["jobs"])
        assert read("A1.jsonl") == read("A2.jsonl") != read("B.jsonl")
        for name in ("A1", "A2", "B"):
            rows = list(map(json.loads, read(f"{name}.jsonl").splitlines()))
            assert rows == [d.visible(name == "B") for d in probe()]
    raw = recovery_pilot._json(manifest)
    (tmp_path / "plan.json").write_bytes(raw)
    (tmp_path / "dispatch.tar").write_bytes(payload + b"X")
    with pytest.raises(ValueError, match="differs"):
        pilot._check(tmp_path, "fixture", recovery_pilot._sha(raw))


def test_focus_never_supplies_full_answer_credit() -> None:
    from projects.reason import decision_evaluation as ev

    d = next(d for d in probe() if d.case.family == "aggregation-rule" and d.missing)
    text = "Y minus X is 4 cm. A mean cannot supply the maximum without the individual trials."
    row: ev.Row = dict(
        id=d.case.id,
        pair=d.case.pair,
        family=d.case.family,
        arm="A1",
        question=d.case.item.prompt,
        output=dict(text=text, complete=True),
    )
    info = ev.packet(row, d)
    review: ev.Row = dict(
        binding=info["binding"],
        reviewer="synthetic",
        reason="fixture",
        severe=False,
        ambiguous=False,
        axes=dict.fromkeys(ev.AXES, "pass"),
        spans=[dict(quote=text, start=0)],
        number=dict(quote="4 cm", start=13, context=text, context_start=0),
    )

    def grade() -> dict[str, object]:
        return ev.score(row, d, {info["key"]: review})

    assert grade()["joint"] is True
    review["axes"]["claim"] = "fail"
    assert grade()["decision"] is True and grade()["joint"] is False
    review["axes"]["claim"] = "pass"
    review["axes"]["grounding"] = "fail"
    assert grade()["joint"] is False
    review["axes"]["grounding"] = "pass"
    review["axes"]["limitation"] = "na"
    with pytest.raises(ValueError, match="waived"):
        grade()
    review["axes"]["limitation"] = "pass"
    row["arm"] = "B"
    info = ev.packet(row, d)
    with pytest.raises(ValueError, match="unbound"):
        grade()
    review["binding"] = info["binding"]
    review.pop("number")
    assert grade()["decision"] is True and grade()["joint"] is None
    row["output"]["complete"] = False
    assert ev.score(row, d, {})["decision"] is False


def test_mechanisms_and_missingness() -> None:
    from projects.reason import decision_evaluation as ev

    def pattern(a: bool, b: bool, c: bool | None, ambiguous: bool = False) -> str:
        return ev.mechanism(
            {
                k: dict(decision=v, ambiguous=ambiguous, complete=True)
                for k, v in zip(("A1", "A2", "B"), (a, b, c), strict=True)
            }
        )

    assert pattern(True, False, True) == "H1"
    assert pattern(False, False, True) == "H2"
    assert pattern(False, False, False) == "H3"
    assert pattern(False, False, True, True) == "H4"
    assert pattern(True, True, None) == "unresolved"
    with pytest.raises(ValueError, match="matrix"):
        ev.summarize([])


def test_comparison_is_prospective_and_blocked_by_harm() -> None:
    from projects.reason import decision_comparison as future
    from projects.reason import decision_evaluation as ev

    compare = future.cohort(False)
    screen = future.cohort(True)
    assert len(compare) == 48 and len(screen) == 8
    assert len({r.case.family for r in (*compare, *screen, *probe())}) == 28
    assert len({r.case.item.prompt for r in (*compare, *screen, *probe())}) == 80
    for d in (*compare, *screen):
        number = d.case.item.numbers[0]
        assert ev.quantity(f"{number.value:g} {number.unit}", number)
    assert all(
        x.question == y.question for x in compare for y in compare if x.case.pair == y.case.pair
    )
    assert len({r.case.id for r in compare}) == 48
    rows = [
        dict(
            arm=arm,
            id=d.case.id,
            pair=d.case.pair,
            family=d.case.family,
            joint=arm == "C",
            complete=True,
            severe=False,
        )
        for arm in ("A", "C")
        for d in compare
    ]
    assert future.disposition(rows, screen=False)["advance"]
    rows[-1].update(severe=True, joint=False)
    assert not future.disposition(rows, screen=False)["advance"]
    rows[-1].update(severe=None)
    assert not future.disposition(rows, screen=False)["advance"]
    with pytest.raises(ValueError, match="unmatched"):
        future.disposition(rows[:-1], screen=False)
    with pytest.raises(ValueError, match="unmatched"):
        future.disposition([*rows, rows[0]], screen=False)


def test_one_shot_replay_preserves_missing_slots_and_verifies_cost(tmp_path: Path) -> None:
    from projects.reason.decision_evaluation import score, summarize
    from projects.reason.pilot_run import Ledger

    plan = recovery_pilot._json(pilot.manifest("fixture"))
    expected = recovery_pilot._sha(plan)
    (tmp_path / "plan.json").write_bytes(plan)
    (tmp_path / "dispatch.tar").write_bytes(pilot._payload())
    from dataclasses import asdict

    (tmp_path / "references.json").write_bytes(recovery_pilot._json([asdict(d) for d in probe()]))
    ledger = Ledger(tmp_path / "ledger.jsonl")
    idle = dict(
        active_assignment_count=0,
        active_sessions=[],
        provider_assignments=[],
        usage_rate_cu_per_hour=0,
        balance=100,
    )
    ledger.append("allocation", plan=expected, session="synthetic", before=idle)
    ledger.append(
        "assigned",
        session="synthetic",
        receipt=dict(
            active_assignment_count=1,
            active_sessions=[dict(name="synthetic", hardware="T4")],
            usage_rate_cu_per_hour=1.25,
        ),
    )
    ledger.append(
        "dispatch",
        session="synthetic",
        payload_sha256=recovery_pilot._sha(pilot._payload()),
        slots=72,
    )
    ledger.append("teardown", session="synthetic", absent=True)
    ledger.append("released", session="synthetic", after=idle, verified=True, elapsed_seconds=1)
    cases = {d.case.id: d for d in probe()}
    rows = pilot.replay(tmp_path, expected)
    summary = summarize([score(r, cases[r["id"]], {}) for r in rows])
    assert summary["arms"]["A1"]["joint"] == [0, 24]
    assert summary["arms"]["A2"]["decision_pairs"] == [0, 12]
    assert "joint" not in summary["arms"]["B"]
    with pytest.raises(ValueError):
        pilot.replay(tmp_path, "wrong")
    ledger.append("artifact", name="A1.r1.jsonl", sha256=recovery_pilot._sha(b""))
    (tmp_path / "A1.r1.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="artifact"):
        pilot.replay(tmp_path, expected)
    ledger.append("allocation", session="repeated")
    with pytest.raises(ValueError):
        pilot.replay(tmp_path, expected)


def test_supervision_bindings_and_authority(tmp_path: Path) -> None:
    from projects.reason import decision_training as training
    from projects.reason.decision_panels import branch

    decisions, cases = training.build()
    assert len(decisions) == 256 and len(cases) == 288
    assert len({d.case.family for d in decisions}) == 18
    rows = training.rows(cases)
    assert all([m["role"] for m in r["messages"]] == ["user", "assistant"] for r in rows)
    matched: Counter[tuple[str, str]] = Counter()
    challenge: Counter[tuple[bool, bool]] = Counter()
    joint: Counter[tuple[str, bool]] = Counter()
    for d in decisions:
        item = d.case.item
        (other,) = (x for x in decisions if x.case.pair == d.case.pair and x != d)
        assert d.decision.statement in item.solution
        assert d.premise.statement in item.prompt
        assert item.disqualifier == other.decision.statement
        assert d.procedure in item.solution
        if d.missing:
            assert d.missing in item.solution
        if "Use only record" in item.prompt:
            key = item.prompt.split("Use only record ")[1][0]
            assert item.prompt.replace(f"record {key}.", "record ?.") == (
                other.case.item.prompt.replace("record R.", "record ?.").replace(
                    "record L.", "record ?."
                )
            )
            assert f"{key}. {d.premise.statement}" in item.prompt
            assert f"Record {key} controls" in item.solution
            matched[key, d.case.variant] += 1
        if "A colleague answers" in item.prompt:
            yes = "answers “yes”" in item.prompt
            supported = "is supported by the stated evidence" in item.solution
            assert supported == (yes == (d.case.variant == "base"))
            challenge[yes, supported] += 1
            if "Use only record" in item.prompt:
                joint[item.prompt.split("Use only record ")[1][0], supported] += 1
    assert sorted(matched.values()) == [36] * 4
    assert sorted(challenge.values()) == [18] * 4
    assert sorted(joint.values()) == [9] * 4
    with pytest.raises(ValueError, match="procedure"):
        branch("synthetic", "velocity", "5 / 2", 2.4, "m/s", "deliberate mutation")
    raw = b"".join(recovery_pilot._json(row) for row in rows)
    path = tmp_path / "train.jsonl"
    path.write_bytes(raw)
    grant = tmp_path / "missing-authority.json"
    grant.write_text("{}")
    with pytest.raises(PermissionError):
        training.admitted(tmp_path, grant)
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="unreviewed"):
        training.admitted(tmp_path, grant)


def test_review_duplicates_fail_closed() -> None:
    from projects.reason import decision_evaluation as ev

    for raw in ('{"id":{},"id":{}}', '{"id":{"severe":true,"severe":false}}'):
        with pytest.raises(ValueError, match="duplicate review"):
            json.loads(raw, object_pairs_hook=ev._unique)
