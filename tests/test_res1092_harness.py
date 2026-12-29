"""RES-1092: a gate can end an optional phase, on the record, without ending the study."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from projects.harness.charter import CharterError, load
from projects.harness.ledger import LedgerError, canonical, sha256
from projects.harness.runner import Run, RunError, Verdict
from projects.harness.runtime import Exit, LocalRuntime

from test_res1048_harness import analyse, body, new_run, payload, reopen, repo

__all__ = ["repo"]


def staged(repo: Path, **optional: bool) -> list[dict[str, Any]]:
    stage = body(repo)["stages"][0]
    return [
        {**stage, "name": name, "gated": name != "two"}
        | ({"optional": "training"} if optional.get(name) else {})
        for name in ("one", "extra", "two")
    ]


def test_a_skipped_stage_is_recorded_and_the_study_still_decides(
    repo: Path, tmp_path: Path
) -> None:
    run = new_run(repo, stages=staged(repo, extra=True))

    def gate(_: Run, stage: str) -> Verdict:
        return Verdict(True, "OUTCOME", "no learnability", skip=("extra",))

    status = run.execute(LocalRuntime(tmp_path / "work"), payload(repo), gate=gate)
    assert status["stages"] == {"one": "COMPLETED", "extra": "SKIPPED", "two": "COMPLETED"}
    assert not run.ledger.of("attempt", slot="extra")
    outcome = run.conclude(analyse)
    assert "| extra |  | SKIPPED | gate after one: no learnability |" in run.record()
    assert reopen(run).replay(analyse) == outcome


@pytest.mark.parametrize("name", ["two", "one", "unknown"])
def test_a_gate_cannot_skip_required_earlier_or_unknown_stages(
    repo: Path, tmp_path: Path, name: str
) -> None:
    run = new_run(repo, stages=staged(repo, extra=True))
    with pytest.raises(RunError, match="cannot skip"):
        run.execute(
            LocalRuntime(tmp_path / "work"),
            payload(repo),
            gate=lambda *_: Verdict(True, "OUTCOME", "tries", skip=(name,)),
        )
    assert not run.ledger.of("gate")


def test_optional_is_explicit_and_older_charters_still_load(repo: Path) -> None:
    load(canonical(body(repo)))
    with pytest.raises(CharterError, match="optional must name"):
        load(
            canonical(
                body(repo, stages=[{**staged(repo)[0]}, {**staged(repo)[1], "optional": True}])
            )
        )
    with pytest.raises(CharterError, match="first stage"):
        load(canonical(body(repo, stages=staged(repo, one=True))))
    with pytest.raises(ValueError, match="already ends"):
        Verdict(False, "OUTCOME", "closed", skip=("extra",))


def test_a_failed_optional_stage_releases_its_group_and_the_study_decides(
    repo: Path, tmp_path: Path
) -> None:
    run = new_run(repo, stages=staged(repo, extra=True))
    status = run.execute(
        LocalRuntime(tmp_path / "work"),
        payload(repo, extra="crash"),
        gate=lambda *_: Verdict(True, "OUTCOME", "sound"),
    )
    assert status["stages"]["extra"] == "FAILED" and status["stages"]["two"] == "COMPLETED"
    assert run.ledger.of("lapsed")[0]["slots"] == ["extra"]
    outcome = run.conclude(analyse)
    assert "RELEASED" in run.record() and reopen(run).replay(analyse) == outcome


def test_a_dead_required_stage_is_inconclusive_and_only_when_nothing_is_left(
    repo: Path, tmp_path: Path
) -> None:
    run = new_run(repo)
    run.execute(LocalRuntime(tmp_path / "w1"), payload(repo, two="crash"))
    with pytest.raises(LedgerError, match="no completed attempt"):
        run.conclude(analyse)
    again = reopen(run)
    again.execute(LocalRuntime(tmp_path / "w2"), payload(repo, two="crash"))
    outcome = again.conclude(analyse)
    assert outcome["decision"] == "INCONCLUSIVE" and "two ended FAILED" in outcome["reason"]
    assert reopen(again).replay(analyse) == outcome


def test_unusable_optional_evidence_is_set_aside_and_required_evidence_closes(
    repo: Path, tmp_path: Path
) -> None:
    def gate(_: Run, stage: str) -> Verdict:
        if stage == "extra":
            return Verdict(False, "ENGINEERING_FAILURE", "drift")
        return Verdict(True, "OUTCOME", "sound")

    run = new_run(repo, stages=staged(repo, extra=True))
    status = run.execute(LocalRuntime(tmp_path / "work"), payload(repo), gate=gate)
    assert status["stages"]["two"] == "COMPLETED" and run.skipped() == {"extra"}
    assert not run.ledger.of("gate", after="extra")
    outcome = run.conclude(analyse)
    assert reopen(run).replay(analyse) == outcome
    strict = Run.create(
        tmp_path / "strict",
        raw := canonical(body(repo, stages=staged(repo))),
        sha256(raw),
        root=repo,
    )
    strict.execute(LocalRuntime(tmp_path / "w2"), payload(repo), gate=gate)
    assert not strict.ledger.of("gate", after="extra")[0]["open"]


def test_an_interrupted_optional_stage_never_shares_the_machine_with_a_required_one(
    repo: Path, tmp_path: Path
) -> None:
    stages = staged(repo, extra=True)
    stages[1]["seconds"] = 2
    budget = {**body(repo)["budget"], "allocations": 1}
    run = new_run(repo, stages=stages, budget=budget)
    status = run.execute(
        LocalRuntime(tmp_path / "work"),
        payload(repo, extra="hang"),
        gate=lambda *_: Verdict(True, "OUTCOME", "sound"),
    )
    assert status["stages"]["extra"] == "INTERRUPTED" and status["stages"]["two"] == "PENDING"
    outcome = run.conclude(analyse)
    assert outcome["reason"] == "required stage two ended without starting"


def test_a_lost_transfer_from_a_stopped_worker_does_not_end_the_study(
    repo: Path, tmp_path: Path
) -> None:
    class Drops(LocalRuntime):
        def run(self, session: str, slot: str, *rest: Any) -> Exit:
            if slot.startswith("extra"):
                return Exit(None, "transfer incomplete")
            return super().run(session, slot, *rest)

    run = new_run(repo, stages=staged(repo, extra=True))
    status = run.execute(
        Drops(tmp_path / "work"),
        payload(repo),
        gate=lambda *_: Verdict(True, "OUTCOME", "sound"),
    )
    assert status["stages"]["two"] == "COMPLETED" and run.skipped() == {"extra"}
