"""RES-1048 Research Harness V2: charter, ledger, runner, runtimes, decisions and replay.

The workers here are tiny synthetic modules in a temporary repository, so each failure is real:
a process that exits early, a transport that lies, a controller that dies.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from projects.harness import charter as charters
from projects.harness import colab, decision, stats
from projects.harness import payload as archive
from projects.harness.__main__ import TEMPLATE, main
from projects.harness.ledger import Ledger, LedgerError, canonical, exclusive, sha256
from projects.harness.runner import Run, RunError
from projects.harness.runtime import Allocation, Exit, LocalRuntime
from projects.reason.pilot_run import Ledger as HistoricalLedger

ROOT = Path(__file__).resolve().parents[1]

WORKER = """
import json, sys
from pathlib import Path
from projects.harness.runner import write_receipt
from lab.helper import VALUE

directory = Path(sys.argv[2])
request = json.loads((directory / "dispatch.json").read_bytes())
output = directory / "output"
mode = request.get("mode", "good")
if mode == "crash":
    (output / "partial.txt").write_text("half")
    sys.exit(3)
if mode == "hang":
    import time
    (output / "partial.txt").write_text("half")
    time.sleep(60)
(output / "value.json").write_text("" if mode == "empty" else json.dumps(request["n"] * VALUE))
if mode != "no-receipt":
    write_receipt(directory, ["value.json"])
if mode == "tamper":
    (output / "value.json").write_text("999")
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "lab").mkdir(parents=True)
    (root / "lab/__init__.py").write_text("")
    (root / "lab/helper.py").write_text("VALUE = 2\n")
    (root / "lab/unrelated.py").write_text("NOTE = 1\n")
    (root / "lab/worker.py").write_text(WORKER)
    for path in [ROOT / "projects/__init__.py", *(ROOT / "projects/harness").glob("*.py")]:
        target = root / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return root


def body(repo: Path, **changes: Any) -> dict[str, Any]:
    stage = {
        "module": "lab.worker",
        "outputs": ["value.json"],
        "seconds": 20,
        "attempts": 2,
        "uses": [],
        "gated": False,
    }
    return {
        **TEMPLATE,
        "id": "EXP-SYNTHETIC-1",
        "purpose": "ENGINEERING_QUALIFICATION",
        "stages": [{"name": "one", **stage}, {"name": "two", **stage}],
        "budget": {**TEMPLATE["budget"], "allocations": 2},
        "controllers": ["projects.harness.runner"],
        "bindings": charters.bind(["lab.worker", "projects.harness.runner"], root=repo),
        **changes,
    }


def new_run(repo: Path, **changes: Any) -> Run:
    raw = canonical(body(repo, **changes))
    return Run.create(repo.parent / "run", raw, sha256(raw), root=repo)


def payload(repo: Path, **modes: str) -> Callable[[Run, str], bytes]:
    return lambda run, stage: archive.build(
        "lab.worker", {"n": 21, "mode": modes.get(stage, "good")}, {}, repo
    )


def analyse(run: Run) -> dict[str, Any]:
    value = json.loads(run.artifact("two", "value.json"))
    return {"gain": {"low": value, "high": value + 1}, "new_severe_errors": 0}


def reopen(run: Run) -> Run:
    return Run.open(run.directory, run.charter.digest, root=run.root)


# ------------------------------------------------------------------ the normal path


def test_a_study_runs_decides_and_replays_from_retained_bytes(repo: Path, tmp_path: Path) -> None:
    run = new_run(repo)
    status = run.execute(LocalRuntime(tmp_path / "work"), payload(repo))
    assert status["stages"] == {"one": "COMPLETED", "two": "COMPLETED"}
    assert status["possibly_running"] == [] and status["spent"]["allocations"] == 1

    outcome = run.conclude(analyse)
    assert outcome["decision"] == "FAVOURABLE_DEVELOPMENT_RESULT"
    record = (run.directory / "DECISION.md").read_text()
    assert "No model learned anything here" in record and run.charter.digest in record
    assert reopen(run).replay(analyse) == outcome
    with pytest.raises(RunError, match="already has its decision"):
        run.conclude(analyse)
    with pytest.raises(RunError, match="does not reproduce"):
        reopen(run).replay(lambda r: {**analyse(r), "gain": {"low": -1, "high": 0}})

    # A changed retained byte is found on replay, and so is a changed ledger line.
    target = run.directory / "two.0/value.json"
    target.write_text("43")
    with pytest.raises(LedgerError, match="differs from the ledger"):
        reopen(run).replay(analyse)
    ledger = run.directory / "ledger.jsonl"
    ledger.write_bytes(ledger.read_bytes().replace(b"COMPLETED", b"FAILED   ", 1))
    with pytest.raises(LedgerError, match="chain is broken"):
        reopen(run)


def test_evidence_must_stay_outside_every_worktree(repo: Path) -> None:
    raw = canonical(body(repo))
    with pytest.raises(RunError, match="outside every repository"):
        Run.create(repo / "run", raw, sha256(raw), root=repo)


# ------------------------------------------------------------------ false success


@pytest.mark.parametrize(
    ("mode", "outcome", "reason"),
    [
        ("crash", "FAILED", "exit code 3"),
        ("empty", "INVALID", "missing or empty outputs"),
        ("no-receipt", "INVALID", "finished.json"),
        ("tamper", "INVALID", "differ from the worker receipt"),
    ],
)
def test_exit_status_alone_never_completes_a_stage(
    repo: Path, tmp_path: Path, mode: str, outcome: str, reason: str
) -> None:
    run = new_run(repo)
    status = run.execute(LocalRuntime(tmp_path / "work"), payload(repo, one=mode))
    assert status["stages"] == {"one": outcome, "two": "PENDING"}
    (ended,) = run.ledger.of("attempt_ended")
    assert reason in ended["reason"]
    if mode == "crash":  # Partial output of a failed attempt is retained as evidence.
        assert (run.directory / "one.0/partial.txt").read_text() == "half"
        assert run.ledger.of("artifact", name="partial.txt")
    with pytest.raises(LedgerError, match="no completed attempt"):
        run.artifact("one", "value.json")
    # The second attempt is a new, recorded one. After it, the limit holds.
    again = reopen(run).execute(LocalRuntime(tmp_path / "work2"), payload(repo))
    assert again["stages"]["one"] == "COMPLETED"


class LyingRuntime:
    """A transport that reports success although the remote bootstrap failed."""

    bills = True

    def __init__(self, *, absent: bool = True, rate: float = 1.2) -> None:
        self.absent, self.rate, self.opened = absent, rate, 0

    def open(self, session: str, hold_seconds: float) -> Allocation:
        self.opened += 1
        return Allocation("T4", self.rate, 100.0)

    def run(self, *args: Any) -> Exit:
        return Exit(0, "exited")

    def close(self, session: str) -> bool:
        return self.absent

    def settled(self) -> float | None:
        return 99.5


def paid(repo: Path, units: float = 5.0, **changes: Any) -> dict[str, Any]:
    limits = {"units": units, "seconds": 3600, "allocations": 2}
    stages = body(repo)["stages"]
    for stage in stages:
        stage["uses"] = ["gpu"]
    return {
        "budget": {**limits, "max_rate": 1.5, "purchase": False},
        "authorization": {"gpu": {"quote": "SYNTHETIC approval", **limits}, "training_grant": None},
        "stages": stages,
        **changes,
    }


def test_a_failed_bootstrap_that_reports_success_is_invalid_and_charged(repo: Path) -> None:
    run = new_run(repo, **paid(repo))
    status = run.execute(LyingRuntime(), payload(repo))
    assert status["stages"]["one"] == "INVALID"
    # The settled balance dropped by more than the elapsed time explains, so it is what counts.
    assert status["spent"]["units"] == pytest.approx(0.5)


def test_paid_time_that_a_stage_leaves_over_goes_to_the_next_one(
    repo: Path, tmp_path: Path
) -> None:
    class Paid(LocalRuntime):
        bills = True

        def open(self, session: str, hold_seconds: float) -> Allocation:
            super().open(session, hold_seconds)
            return Allocation("T4", 1.2, 100.0)

    run = new_run(repo, **paid(repo))
    assert run.execute(Paid(tmp_path / "work"), payload(repo))["stages"]["two"] == "COMPLETED"
    first, second = [w["seconds"] for w in run.ledger.of("window")]
    # Start-up was reserved and not needed. The second stage also gets what the first left.
    assert first > 20 and second > 20 + (first - 20) - 5
    # The next stage keeps its own time and a minute for the hand-over.
    hold = run.ledger.of("allocation")[0]["hold_seconds"] - 180
    assert first <= hold - 20 - 60 + 1


# ------------------------------------------------------------------ interruption


def test_a_timeout_is_interrupted_and_keeps_partial_output(repo: Path, tmp_path: Path) -> None:
    changed = body(repo)
    changed["stages"][0]["seconds"] = 2
    run = new_run(repo, stages=changed["stages"])
    status = run.execute(LocalRuntime(tmp_path / "work"), payload(repo, one="hang"))
    assert status["stages"]["one"] == "INTERRUPTED"
    assert (run.directory / "one.0/partial.txt").is_file()


def test_a_dead_controller_is_reconciled_once_and_never_hidden(repo: Path, tmp_path: Path) -> None:
    run = new_run(repo)

    class Dies(LocalRuntime):
        def run(self, *args: Any) -> Exit:
            (args[4] / "partial.txt").write_text("half")
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run.execute(Dies(tmp_path / "w1"), payload(repo))
    assert run.ledger.outcome("one") == "INTERRUPTED"

    # A controller killed outright leaves an open attempt and an open allocation.
    ledger = Ledger(run.directory / "ledger.jsonl")
    ledger.append("allocation", session="lost-1", hold_seconds=30.0, max_rate=0.0)
    ledger.begin("one", "0" * 64, "lost-1", 2)
    with pytest.raises(LedgerError, match="no recorded end"):
        ledger.begin("one", "0" * 64, "lost-1", 9)
    resumed = reopen(run)
    with pytest.raises(RunError, match="is released before a new allocation"):
        resumed.execute(LocalRuntime(tmp_path / "w2"), payload(repo))
    assert resumed.ledger.outcome("one") == "INTERRUPTED"
    resumed.confirm_released("lost-1", "provider inventory read empty at 21:40")
    assert resumed.ledger.spent()["seconds"] >= 30.0
    with pytest.raises(RunError, match="allocation"):
        # Both the budgeted allocation and both attempts are gone: nothing is repeated silently.
        resumed.execute(LocalRuntime(tmp_path / "w3"), payload(repo))


def gated(repo: Path) -> dict[str, Any]:
    stages = body(repo)["stages"]
    stages[0]["gated"] = True
    return {"stages": stages}


def test_a_crashed_or_missing_gate_is_not_skipped_on_resume(repo: Path, tmp_path: Path) -> None:
    run = new_run(repo, **gated(repo))

    def crash(run: Run, stage: str) -> bool:
        raise OSError("disk")

    with pytest.raises(OSError, match="disk"):
        run.execute(LocalRuntime(tmp_path / "w1"), payload(repo), gate=crash)
    assert run.ledger.outcome("one") == "COMPLETED"
    with pytest.raises(RunError, match="needs its gate"):
        reopen(run).execute(LocalRuntime(tmp_path / "w2"), payload(repo))
    with pytest.raises(RunError, match="never recorded"):
        reopen(run).conclude(analyse)
    seen: list[str] = []

    def closes(run: Run, stage: str) -> bool:
        seen.append(stage)
        return False

    with pytest.raises(RunError, match="closed this charter"):
        reopen(run).execute(LocalRuntime(tmp_path / "w3"), payload(repo), gate=closes)
    # The recorded verdict stands. A later, kinder gate is not asked.
    with pytest.raises(RunError, match="closed this charter"):
        reopen(run).execute(LocalRuntime(tmp_path / "w4"), payload(repo), gate=lambda *_: True)
    assert seen == ["one"] and reopen(run).ledger.outcome("two") is None


def test_any_validator_error_makes_the_output_invalid(repo: Path, tmp_path: Path) -> None:
    run = new_run(repo)

    def broken(files: Mapping[str, bytes]) -> None:
        raise IndexError("empty")

    status = run.execute(LocalRuntime(tmp_path / "work"), payload(repo), validators={"one": broken})
    assert status["stages"]["one"] == "INVALID" and not run.ledger.open_attempts()


def test_one_controller_at_a_time(tmp_path: Path) -> None:
    with exclusive(tmp_path), pytest.raises(LedgerError, match="another controller"):
        with exclusive(tmp_path):
            pass


# ------------------------------------------------------------------ budget and teardown


def test_unverified_teardown_blocks_and_charges_the_whole_hold(repo: Path) -> None:
    run = new_run(repo, **paid(repo))
    with pytest.raises(RunError, match="teardown .* is unverified"):
        run.execute(LyingRuntime(absent=False), payload(repo))
    hold = run.ledger.of("allocation")[0]["hold_seconds"]
    assert run.ledger.spent()["seconds"] == pytest.approx(hold)
    assert run.ledger.spent()["units"] == pytest.approx(hold * 1.5 / 3600)
    with pytest.raises(RunError, match="is released before"):
        reopen(run).execute(LyingRuntime(), payload(repo))


def test_later_proof_of_release_never_lowers_a_charge(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append("allocation", session="s", hold_seconds=100.0, max_rate=1.5)
    base: dict[str, Any] = {"session": "s", "rate": 1.5}
    ledger.append("released", verified=False, elapsed_seconds=5000.0, settled_units=3.0, **base)
    before = ledger.spent()
    ledger.append("released", verified=True, elapsed_seconds=100.0, settled_units=None, **base)
    assert ledger.spent() == before == {"allocations": 1, "seconds": 5000.0, "units": 3.0}
    assert ledger.unreleased() == []


def test_a_billed_runtime_needs_a_gpu_stage_and_the_owners_limits(repo: Path) -> None:
    runtime = LyingRuntime()
    free = new_run(repo)
    with pytest.raises(RunError, match="does not provide for a billed runtime"):
        free.execute(runtime, payload(repo))
    for authorization in (None, "approved", {"quote": "ok", "units": 1, "seconds": 1}):
        changes = paid(repo)
        changes["authorization"]["gpu"] = authorization
        loaded = charters.load(canonical(body(repo, **changes)))
        assert "GPU_NOT_AUTHORIZED" in {b.code for b in charters.preflight(loaded, repo)}
    larger = paid(repo)
    larger["authorization"]["gpu"]["units"] = 1.0
    raw = canonical(body(repo, **larger))
    run = Run.create(repo.parent / "larger", raw, sha256(raw), root=repo)
    with pytest.raises(RunError, match="GPU_NOT_AUTHORIZED"):
        run.execute(runtime, payload(repo))
    assert runtime.opened == 0


def test_the_budget_covers_startup_and_teardown(repo: Path) -> None:
    changes = paid(repo)
    changes["budget"]["seconds"] = changes["authorization"]["gpu"]["seconds"] = 40
    run = new_run(repo, **changes)
    assert "TIME_BUDGET" in {b.code for b in charters.preflight(run.charter, repo)}
    with pytest.raises(RunError, match="too small"):
        run.execute(LyingRuntime(), payload(repo))


def test_an_exact_budget_is_enough_and_a_free_run_keeps_its_time_limit(
    repo: Path, tmp_path: Path
) -> None:
    changes = paid(repo)
    changes["stages"] = [{**changes["stages"][0], "seconds": 2000}]
    units = (2000 + charters.STARTUP_SECONDS + charters.RELEASE_SECONDS) * 1.5 / 3600
    changes["budget"]["units"] = changes["authorization"]["gpu"]["units"] = units
    run = new_run(repo, **changes)
    assert charters.preflight(run.charter, repo) == []
    runtime = LyingRuntime()
    run.execute(runtime, payload(repo))
    assert runtime.opened == 1

    raw = canonical(body(repo, budget={**TEMPLATE["budget"], "allocations": 2, "seconds": 40}))
    free = Run.create(repo.parent / "free", raw, sha256(raw), root=repo)
    free.ledger.append("allocation", session="s", hold_seconds=30.0, max_rate=0.0)
    free.ledger.append(
        "released", session="s", verified=True, elapsed_seconds=30.0, rate=0.0, settled_units=None
    )
    with pytest.raises(RunError, match="too small"):
        free.execute(LocalRuntime(tmp_path / "work"), payload(repo))


def test_a_source_that_was_not_packed_fails_locally(repo: Path, tmp_path: Path) -> None:
    """This repository is installed in the test environment, so ``src`` must be hidden too."""
    (repo / "lab/worker.py").write_text(
        "from importlib import import_module as i\ni('dynam' + 'islm')\n"
    )
    run = new_run(repo)
    status = run.execute(LocalRuntime(tmp_path / "work"), payload(repo))
    assert status["stages"]["one"] == "FAILED"
    assert "No module named 'dynamislm'" in (run.directory / "one.0/worker.log").read_text()


def test_resource_limits_stop_before_and_after_allocation(repo: Path) -> None:
    run = new_run(repo, **paid(repo, units=0.005))
    runtime = LyingRuntime()
    with pytest.raises(RunError, match="too small"):
        run.execute(runtime, payload(repo))
    assert runtime.opened == 0
    blockers = {b.code for b in charters.preflight(run.charter, repo)}
    assert "UNIT_BUDGET" in blockers

    dear = LyingRuntime(rate=9.0)
    raw = canonical(body(repo, **paid(repo)))
    other = Run.create(repo.parent / "run2", raw, sha256(raw), root=repo)
    with pytest.raises(RunError, match="provider charges"):
        other.execute(dear, payload(repo))
    assert other.ledger.of("released")[0]["verified"] is True
    with pytest.raises(charters.CharterError, match="purchase"):
        charters.load(canonical(body(repo, budget={**paid(repo)["budget"], "purchase": True})))


# ------------------------------------------------------------------ the charter


def test_a_charter_binds_executed_code_and_nothing_else(repo: Path, tmp_path: Path) -> None:
    run = new_run(repo)
    assert "lab/helper.py" in run.charter["bindings"]
    assert "lab/unrelated.py" not in run.charter["bindings"]
    (repo / "lab/unrelated.py").write_text("NOTE = 2\n")
    assert charters.preflight(run.charter, repo) == []
    (repo / "lab/helper.py").write_text("VALUE = 3\n")
    (blocker,) = charters.preflight(run.charter, repo)
    assert (blocker.code, blocker.problem) == ("BOUND_FILE_CHANGED", "lab/helper.py")
    with pytest.raises(RunError, match="BOUND_FILE_CHANGED"):
        run.execute(LocalRuntime(tmp_path / "work"), payload(repo))


def test_a_result_is_computed_only_by_the_reviewed_code(repo: Path, tmp_path: Path) -> None:
    run = new_run(repo)
    run.execute(LocalRuntime(tmp_path / "work"), payload(repo))
    helper = repo / "lab/helper.py"
    helper.write_text("VALUE = 3\n")
    with pytest.raises(RunError, match="not the reviewed version"):
        run.conclude(analyse)
    helper.write_text("VALUE = 2\n")
    outcome = run.conclude(analyse)
    helper.write_text("VALUE = 3\n")
    with pytest.raises(RunError, match="not the reviewed version"):
        run.replay(analyse)
    helper.write_text("VALUE = 2\n")
    assert run.replay(analyse) == outcome


def test_an_unbound_scorer_is_a_blocker(repo: Path) -> None:
    (repo / "lab/scorer.py").write_text("from lab.unrelated import NOTE\n")
    loaded = charters.load(canonical(body(repo, controllers=["lab.scorer"])))
    problems = {b.problem for b in charters.preflight(loaded, repo) if b.code == "UNBOUND_CODE"}
    assert problems == {
        "lab.scorer imports lab/scorer.py",
        "lab.scorer imports lab/unrelated.py",
    }


def test_import_closure_follows_relative_package_and_literal_dynamic_imports(repo: Path) -> None:
    (repo / "lab/deep").mkdir()
    (repo / "lab/deep/__init__.py").write_text("from .inner import X\n")
    (repo / "lab/deep/inner.py").write_text("from ..helper import VALUE as X\n")
    (repo / "lab/entry.py").write_text(
        "from importlib import import_module\nM = import_module('lab.deep')\n"
    )
    assert charters.imports("lab.entry", repo) == [
        "lab/__init__.py",
        "lab/deep/__init__.py",
        "lab/deep/inner.py",
        "lab/entry.py",
        "lab/helper.py",
    ]


def data(role: str, *lineages: str) -> dict[str, Any]:
    return {
        "name": role,
        "sha256": "a" * 64,
        "role": role,
        "rights": "synthetic",
        "lineages": list(lineages),
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"data": [data("train", "g1", "g2"), data("screen", "g2")]}, "contaminated split"),
        ({"data": [data("validation", "g"), data("test", "g")]}, "contaminated split"),
        ({"data": [data("screen", "g"), data("exposed_benchmark", "g")]}, "contaminated split"),
        ({"data": [{**data("train", "g1"), "rights": " "}]}, "rights basis"),
        ({"controllers": []}, "name the modules"),
        ({"decisions": [{"decision": "HARM", "when": [["gain", ">", "0"]]}]}, "finite number"),
        ({"decisions": [{"decision": "HARM", "when": [["gain", ">", None]]}]}, "finite number"),
        ({"decisions": TEMPLATE["decisions"][::-1]}, "must come before"),
        ({"foundation": {"model": "m", "revision": "main"}}, "full 40-character commit"),
        ({"controls": []}, "at least one control"),
        ({"arms": ["only"]}, "at least two"),
        ({"bindings": {}}, "bind the code"),
        ({"hypothesis": " "}, "must say something"),
        ({"extra": 1}, "fields differ"),
        ({"analysis": {**TEMPLATE["analysis"], "minimum_clusters": 2}}, "independent clusters"),
        ({"decisions": [{"decision": "QUALIFIED", "when": [["gain", ">", 0]]}]}, "must be one of"),
        (
            {"decisions": [{"decision": "HARM", "when": [["surprise", ">", 0]]}]},
            "not a registered metric",
        ),
    ],
)
def test_an_invalid_charter_is_refused(repo: Path, change: dict[str, Any], message: str) -> None:
    with pytest.raises(charters.CharterError, match=message):
        charters.load(canonical({**body(repo), **change}))


def test_preflight_names_each_missing_authority_with_its_action(repo: Path) -> None:
    stages = body(repo)["stages"]
    stages[0]["uses"] = ["gpu", "training"]
    loaded = charters.load(canonical(body(repo, stages=stages)))
    found = {b.code: b.action for b in charters.preflight(loaded, repo)}
    assert {"GPU_NOT_AUTHORIZED", "NO_RECIPE", "NO_TRAINING_GRANT"} <= set(found)
    assert "RES-416" in found["NO_TRAINING_GRANT"]


# ------------------------------------------------------------------ decisions and statistics


def test_a_falling_loss_cannot_support_a_favourable_decision() -> None:
    rule = {"decision": "FAVOURABLE_DEVELOPMENT_RESULT", "when": [["validation_loss", "<", 1]]}
    with pytest.raises(ValueError, match="loss cannot support"):
        decision.check_rules([rule], {"validation_loss"})


def test_a_missing_metric_stops_before_later_rules() -> None:
    rules = TEMPLATE["decisions"]
    good = {"gain": {"low": 0.1, "high": 0.3}, "new_severe_errors": 0}
    assert decision.decide(rules, good)["decision"] == "FAVOURABLE_DEVELOPMENT_RESULT"
    assert decision.decide(rules, {**good, "new_severe_errors": 2})["decision"] == "VETOED"
    # An unmeasured veto may not be skipped over.
    unmeasured = decision.decide(rules, {"gain": good["gain"]})
    assert unmeasured["decision"] == "INCONCLUSIVE" and "new_severe_errors" in unmeasured["reason"]
    empty = {"gain": {"low": None, "high": None}, "new_severe_errors": 0}
    assert decision.decide(rules, empty)["decision"] == "INCONCLUSIVE"


def cells(pattern: Mapping[str, Callable[[int], int]], n: int = 40) -> dict[str, dict[str, float]]:
    return {c: {f"i{k}": float(pattern[c](k)) for k in range(n)} for c in stats.CELLS}


def test_the_factorial_separates_adaptation_evidence_and_their_interaction() -> None:
    outcomes = cells(
        {
            "base": lambda k: 0,
            "adapted": lambda k: k % 2,
            "base_evidence": lambda k: 1,
            "adapted_evidence": lambda k: 1,
        }
    )
    clusters = {f"i{k}": f"g{k // 4}" for k in range(40)}
    result = stats.factorial(outcomes, clusters, draws=1000, seed=3)
    assert result["adaptation"]["estimate"] == 0.5
    assert result["evidence"]["estimate"] == 1.0
    assert result["adaptation_with_evidence"]["estimate"] == 0.0
    assert result["interaction"]["estimate"] == -0.5
    assert result == stats.factorial(outcomes, clusters, draws=1000, seed=3)

    with pytest.raises(ValueError, match="same items"):
        stats.factorial({**outcomes, "adapted": {"i0": 1.0}}, clusters, draws=1000, seed=3)
    # Forty correlated items from four groups are four observations, not forty.
    few = {f"i{k}": f"g{k % 4}" for k in range(40)}
    assert stats.factorial(outcomes, few, draws=1000, seed=3)["evidence"]["low"] is None


def test_cluster_intervals_are_wider_than_item_intervals() -> None:
    values = {f"g{g}": [float(g % 2)] * 8 for g in range(10)}

    def mean(rows: list[Any]) -> float:
        return float(sum(rows) / len(rows))

    clustered = stats.cluster_bootstrap(values, mean, draws=2000, seed=1)
    single = {f"{g}-{i}": [v] for g, rows in values.items() for i, v in enumerate(rows)}
    naive = stats.cluster_bootstrap(single, mean, draws=2000, seed=1)
    assert clustered["high"] - clustered["low"] > 2 * (naive["high"] - naive["low"])


def test_rate_correction_recovers_the_truth_and_refuses_a_weak_judge() -> None:
    observed = 0.4 * 0.9 + 0.6 * 0.2
    assert stats.corrected_rate(observed, 0.9, 0.8, 0.5) == pytest.approx(0.4)
    with pytest.raises(ValueError, match="too weakly"):
        stats.corrected_rate(0.5, 0.6, 0.5, 0.5)
    low, high = stats.wilson(10, 10)
    assert high == pytest.approx(1.0) and low < 0.75


# ------------------------------------------------------------------ compatibility and Colab


def test_the_ledger_reads_and_extends_historical_ledgers(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    old = HistoricalLedger(path, atomic=True)
    old.append("allocation", session="res1029-é", hold_seconds=1.0, max_rate=1.5)
    raw = path.read_bytes()
    new = Ledger(path)
    assert new.head == old.head and path.read_bytes() == raw
    new.append("released", session="res1029-é", verified=True, elapsed_seconds=1.0, rate=1.5)
    assert HistoricalLedger(path).head == new.head


class FakeTransport:
    """The provider surface of the reviewed transport, with one failure at a time."""

    MAX_RATE, CONTENT, REMOTE, _MARKER = 1.5, "/content", "/content/x", "MARK "

    class remote:  # noqa: N801
        CHUNK = 1 << 20

    ColabCommandError = OSError

    def __init__(self, failure: str = "") -> None:
        self.failure = failure
        self.log: list[str] = []

    def _snapshot(self) -> dict[str, Any]:
        busy = int(self.failure == "busy")
        return {
            "active_assignment_count": busy,
            "usage_rate_cu_per_hour": 0,
            "provider_assignments": [],
            "balance": 0.01 if self.failure == "poor" else 50.0,
        }

    def _verify_allocation(self, cli: Any, name: str, watch: Path, ledger: Any) -> None:
        self.log.append("allocated")
        ledger.append("assigned", session=name, receipt={"usage_rate_cu_per_hour": 1.19})
        if self.failure == "hardware":
            raise RuntimeError("exact T4 allocation did not verify")

    def _call(self, cli: Any, name: str, code: str) -> dict[str, Any] | None:
        # The CLI exits 0 after a remote exception. Only the printed marker proves the start.
        return None if self.failure == "bootstrap" else {"pid": 7}

    def _follow(self, *args: Any) -> dict[str, Any]:
        reason = "transfer incomplete" if self.failure == "transfer" else "exited"
        return {"returncode": 0, "reason": reason}

    def _teardown(self, *args: Any) -> bool:
        self.log.append("teardown")
        return self.failure != "teardown"

    def _settled_snapshot(self) -> dict[str, Any]:
        return {"balance": 49.9}


class FakeCli:
    target_endpoint: str | None = "stale"

    def __init__(self) -> None:
        self.disarmed: list[bool] = []

    def start_watchdog(self, name: str, receipt: Path) -> str:
        return "watchdog"

    def watchdog_alive(self, watchdog: Any) -> bool:
        return True

    def upload(self, *args: Any) -> bool:
        return True

    def finish_watchdog(self, watchdog: Any, verified: bool) -> None:
        self.disarmed.append(verified)


@pytest.mark.parametrize(
    ("failure", "error", "log", "disarmed"),
    [
        ("busy", "must be idle", [], []),
        ("poor", "purchases are prohibited", [], []),
        ("hardware", "did not verify", ["allocated", "teardown"], [True]),
        ("bootstrap", "did not start", ["allocated", "teardown"], [True]),
        ("teardown", "is unverified", ["allocated", "teardown"], [False]),
    ],
)
def test_colab_failures_release_the_gpu_or_leave_the_watchdog_armed(
    repo: Path, failure: str, error: str, log: list[str], disarmed: list[bool]
) -> None:
    run = new_run(repo, **paid(repo))
    transport, cli = FakeTransport(failure), FakeCli()
    runtime = colab.ColabRuntime(run.directory, transport=transport, cli=cli)
    with pytest.raises(RuntimeError, match=error):
        run.execute(runtime, payload(repo))
    assert transport.log == log and cli.disarmed == disarmed
    assert run.ledger.outcome("one") != "COMPLETED"


def test_a_reused_colab_runtime_forgets_the_earlier_allocation(tmp_path: Path) -> None:
    transport, cli = FakeTransport(), FakeCli()
    runtime = colab.ColabRuntime(tmp_path, transport=transport, cli=cli)
    runtime.open("first", 1000)
    assert cli.target_endpoint is None and runtime.close("first")
    transport.failure = "busy"
    with pytest.raises(RuntimeError, match="must be idle"):
        runtime.open("second", 1000)
    # Nothing was allocated, so nothing is torn down through the old watchdog.
    assert runtime.close("second") and transport.log == ["allocated", "teardown"]


def test_an_incomplete_colab_transfer_is_not_a_result(repo: Path) -> None:
    run = new_run(repo, **paid(repo))
    runtime = colab.ColabRuntime(run.directory, transport=FakeTransport("transfer"), cli=FakeCli())
    assert run.execute(runtime, payload(repo))["stages"]["one"] == "INTERRUPTED"
    assert run.ledger.of("released")[0]["rate"] == 1.19


def test_the_command_line_only_inspects(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["template"]) == 0
    template = json.loads(capsys.readouterr().out)
    draft = tmp_path / "charter.json"
    draft.write_text(json.dumps(template))
    assert main(["check", str(draft)]) == 2
    assert "at least one stage" in capsys.readouterr().out
    run = new_run(repo)
    assert main(["status", str(run.directory)]) == 0
    assert json.loads(capsys.readouterr().out)["stages"] == {"one": "PENDING", "two": "PENDING"}
