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
