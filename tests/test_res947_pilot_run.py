"""RES-947 pilot execution driver on synthetic fakes: no weights, no training, no inference."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from projects.action.inference.a03_model_core import digest
from projects.reason import pilot_run as run
from projects.reason.environments import Environment
from projects.reason.pilot_analysis import ScoredArm, analyze, render_markdown, report_bytes
from projects.reason.pilot_curriculum import pilot_registry
from projects.reason.pilot_experiment import (
    ARMS,
    GENERATION_CAP_TOKENS,
    PilotArm,
    _c04_worked,
    development_cases,
)
from projects.reason.pilot_run import (
    PLAN_SHA256,
    PRODUCTION_LIMITS,
    TRAINED_ARMS,
    Driver,
    InProcessLauncher,
    Ledger,
    Limits,
    MonitoredLauncher,
    RunRefusedError,
    SessionOutcome,
    TreeSample,
    checkpoint_metadata,
    session_tree,
)
from projects.reason.pilot_run_backend import (
    ISOLATION_CHECKS,
    ISOLATION_SCHEMA,
    RealBackend,
    check_isolation_evidence,
    gate_sequence_text,
)

ALL_CASES = development_cases()
# Two complete development families keep most driver tests fast; the cap and determinism
# tests use the full 80-case inventory.
SMALL = tuple(
    case
    for case in ALL_CASES
    if case.scenario.family in sorted({c.scenario.family for c in ALL_CASES})[:2]
)
SMALL_LIMITS = Limits(max_generations=6 * len(SMALL))


class SimulatedKillError(BaseException):
    """The driver process dies here (not an ordinary stage failure)."""


def _tar(path: Path, files: Mapping[str, bytes]) -> None:
    with tarfile.open(path, "w:") as handle:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            handle.addfile(info, io.BytesIO(data))


class FakeServer:
    def __init__(self, backend: FakeBackend) -> None:
        self.backend = backend

    def generate(
        self, arm: PilotArm, case: Environment, *, cap: int, deadline_seconds: float
    ) -> dict[str, Any]:
        backend = self.backend
        key = (arm, case.task.id)
        if backend.kill.get(f"generate:{arm.name}") == sum(
            count for (a, _), count in backend.generated.items() if a is arm
        ):
            # Killed mid-generation: this case never completed and must be generated again.
            backend.kill.pop(f"generate:{arm.name}")
            raise SimulatedKillError
        backend.generated[key] += 1
        assert cap == GENERATION_CAP_TOKENS or cap == backend.expected_cap
        if key in backend.deadline_cases:
            return {
                "finish_reason": "deadline",
                "new_tokens": 0,
                "prompt_tokens": 10,
                "text": "",
                "token_ids": [],
                "wall_seconds": deadline_seconds + 1,
            }
        if key in backend.truncated_cases:
            return {
                "finish_reason": "length",
                "new_tokens": cap,
                "prompt_tokens": 10,
                "text": "{",
                "token_ids": [1] * cap,
                "wall_seconds": 1.0,
            }
        encode = ARMS[arm].encode or _c04_worked
        correct = int(hashlib.sha256(f"{arm}/{case.task.id}".encode()).hexdigest(), 16) % 3
        text = encode(case.worked_solutions[0]) if correct else "{}"
        return {
            "finish_reason": "eos",
            "new_tokens": len(text) // 4 + 1,
            "prompt_tokens": 10,
            "text": text,
            "token_ids": [7] * (len(text) // 4 + 1),
            "wall_seconds": 0.5,
        }


class FakeBackend:
    def __init__(self, cases: tuple[Environment, ...] = SMALL) -> None:
        self.cases = cases
        self.binding: dict[str, Any] = {"plan_sha256": PLAN_SHA256, "code_commit": "f" * 40}
        self.calls: Counter[str] = Counter()
        self.steps: Counter[PilotArm] = Counter()
        self.generated: Counter[tuple[PilotArm, str]] = Counter()
        self.kill: dict[str, int] = {}
        self.gate_fail: set[PilotArm] = set()
        self.train_failure: set[PilotArm] = set()
        self.slow: set[PilotArm] = set()
        self.deadline_cases: set[tuple[PilotArm, str]] = set()
        self.truncated_cases: set[tuple[PilotArm, str]] = set()
        self.servers_opened = 0
        self.expected_cap = GENERATION_CAP_TOKENS

    def preflight(self, run_dir: Path, limits: Limits) -> dict[str, Any]:
        self.calls["preflight"] += 1
        return dict(self.binding)

    def development_cases(self) -> tuple[Environment, ...]:
        return self.cases

    def calibrate(self, limits: Limits) -> dict[str, Any]:
        self.calls["calibrate"] += 1
        return {"deadline_gate": {"passed": True}, "wall_seconds": 1.0}

    def _checkpoint(self, output: Path, arm: PilotArm, step: int) -> None:
        metadata = {
            "next_step": step,
            "completed": step == 128,
            "identity": {"arm": arm.value},
            "loss_sum": 1.0,
            "target_tokens": 10 * step,
            "adapter_fingerprint": "changed",
            "step_bound_seconds": 1.0,
        }
        pending = output / "checkpoint.writing.tar"
        _tar(
            pending,
            {
                "adapter_config.json": b"{}",
                "adapter_model.safetensors": f"{arm.value}:{step}".encode(),
                "metadata.json": json.dumps(metadata).encode(),
            },
        )
        os.replace(pending, output / "checkpoint.tar")

    def train(
        self,
        arm: PilotArm,
        bundle: Path,
        output: Path,
        *,
        resume: tuple[Path, str] | None,
        deadline: float,
        emit: Callable[[dict[str, Any]], None],
        stop_at: int | None = None,
    ) -> dict[str, Any]:
        self.calls[f"train:{arm.name}"] += 1
        output.mkdir(mode=0o700)
        step = 0
        if resume is not None:
            assert digest(resume[0]) == resume[1]
            step = checkpoint_metadata(resume[0])["next_step"]
        if arm in self.train_failure:
            raise FloatingPointError("nonfinite training loss; no retry")
        first_step = step
        while step < (128 if stop_at is None else stop_at):
            if arm in self.slow:
                time.sleep(0.02)
            if time.monotonic() >= deadline:
                break
            if self.kill.get(f"train:{arm.name}") == self.steps[arm]:
                self.kill.pop(f"train:{arm.name}")
                raise SimulatedKillError
            step += 1
            self.steps[arm] += 1
            emit(
                {
                    "step": step,
                    "loss_per_target_token": 2.0 / step,
                    "seconds": 0.001,
                    "supervised_tokens": 10,
                    "input_tokens": 30,
                }
            )
            if step % 16 == 0:
                self._checkpoint(output, arm, step)
        self._checkpoint(output, arm, step)
        return {
            "completed": step == 128,
            "steps_this_session": step - first_step,
            "peak_gpu_allocated_bytes": 128,
            "checkpoint_seconds": 0.1,
            "restore_seconds": 0.1,
            "next_step": step,
            "total_steps": 128,
            "example_exposures": step,
            "optimizer_updates": step,
            "supervised_tokens": 10 * step * (2 if ARMS[arm].target.value == "worked" else 1),
            "input_tokens": 30 * step,
            "loss_sum": 1.0,
            "target_tokens": 10 * step,
            "identity": {"arm": arm.value},
            "adapter_fingerprint": "changed",
            "initial_adapter_fingerprint": "initial",
            "checkpoint_sha256": digest(output / "checkpoint.tar"),
        }

    def convert(
        self, arm: PilotArm, checkpoint: Path, checkpoint_sha256: str, workdir: Path
    ) -> dict[str, Any]:
        self.calls[f"convert:{arm.name}"] += 1
        if self.kill.pop(f"convert:{arm.name}", None) is not None:
            raise SimulatedKillError
        assert digest(checkpoint) == checkpoint_sha256
        gguf = workdir / f"{run.arm_slug(arm)}.gguf"
        gguf.write_bytes(checkpoint_sha256.encode())
        run_dir = workdir.parents[2]
        return {
            "arm": arm.value,
            "checkpoint_sha256": checkpoint_sha256,
            "gguf": str(gguf.relative_to(run_dir)),
            "gguf_sha256": digest(gguf),
        }

    def gate(
        self, adapters: Mapping[PilotArm, Mapping[str, Any]], workdir: Path, limits: Limits
    ) -> dict[str, Any]:
        self.calls["gate"] += 1
        if self.kill.pop("gate", None) is not None:
            raise SimulatedKillError
        arms = (PilotArm.A, *sorted(adapters))
        return {
            "profile_identity": "fake-profile",
            "arms": {
                arm.value: {"passed": arm not in self.gate_fail, "checks": {"fake": True}}
                for arm in arms
            },
        }

    @contextmanager
    def serving(
        self,
        run_dir: Path,
        gate: Mapping[str, Any],
        adapters: Mapping[PilotArm, Mapping[str, Any]],
    ) -> Iterator[FakeServer]:
        assert gate["profile_identity"] == "fake-profile"
        self.servers_opened += 1
        yield FakeServer(self)


def _driver(tmp_path: Path, backend: FakeBackend, limits: Limits = SMALL_LIMITS) -> Driver:
    directory = tmp_path / "run"
    return Driver(directory, backend, InProcessLauncher(directory, backend, limits), limits=limits)


def _ledger(tmp_path: Path) -> Ledger:
    return Ledger(tmp_path / "run" / "ledger.jsonl")


def _report(tmp_path: Path) -> dict[str, Any]:
    value = json.loads((tmp_path / "run" / "analysis" / "report.json").read_bytes())
    assert isinstance(value, dict)
    return value


# --- end to end ------------------------------------------------------------------------------


def test_full_run_is_complete_resumable_and_deterministic(tmp_path: Path) -> None:
    backend = FakeBackend(ALL_CASES)
    first = _driver(tmp_path, backend, PRODUCTION_LIMITS).run()
    assert first["status"] == "complete"
    ledger = _ledger(tmp_path)
    assert ledger.of("bind")[0]["binding"]["production_limits"] is True
    assert all(backend.steps[arm] == 128 for arm in TRAINED_ARMS)
    assert len(ledger.of("generation")) == 480 == len(backend.generated)
    assert set(backend.generated.values()) == {1}
    assert (tmp_path / "run").stat().st_mode & 0o777 == 0o700
    report = _report(tmp_path)
    assert report["primary_contrast"]["status"] == "evaluated"
    assert report["accounting"]["generations"] == 480
    for arm in TRAINED_ARMS:
        assert report["training"][arm.value]["metrics"]["optimizer_updates"] == 128
        assert report["training"][arm.value]["metrics"]["example_exposures"] == 128
    raw = (tmp_path / "run" / "analysis" / "report.json").read_bytes()

    # A second invocation verifies every digest, repeats no work and reproduces the report.
    calls = Counter(backend.calls)
    second = _driver(tmp_path, backend, PRODUCTION_LIMITS).run()
    assert second == first
    assert {k: v for k, v in backend.calls.items() if k != "preflight"} == {
        k: v for k, v in calls.items() if k != "preflight"
    }
    assert set(backend.generated.values()) == {1}
    assert (tmp_path / "run" / "analysis" / "report.json").read_bytes() == raw


def test_report_is_deterministic_from_identical_inputs(tmp_path: Path) -> None:
    backend = FakeBackend()
    assert _driver(tmp_path, backend).run()["status"] == "complete"
    driver = _driver(tmp_path, backend)
    driver._open()
    driver.run_id = "fixed"
    generations = {
        arm: {
            r["case_id"]: json.loads((tmp_path / "run" / r["path"]).read_bytes())
            for r in driver.ledger.of("generation", arm=arm.value)
        }
        for arm in PilotArm
    }
    kwargs: dict[str, Any] = {
        "gate": {"x": {"passed": True}},
        "training": driver.training_summary(),
        "accounting": driver.accounting(),
        "run": {"run_id": "fixed"},
    }
    one = analyze(SMALL, generations, {}, **kwargs)
    two = analyze(tuple(reversed(SMALL)), generations, {}, **kwargs)
    assert report_bytes(one) != b"" and render_markdown(one) == render_markdown(one)
    # Inventory order does not change any scored outcome.
    assert one["arms"] == two["arms"] and one["contrasts"] == two["contrasts"]
    assert report_bytes(one) == report_bytes(analyze(SMALL, generations, {}, **kwargs))


# --- interruption and resume -----------------------------------------------------------------


@pytest.mark.parametrize(
    "kill",
    ["train:C", "convert:E", "gate", "generate:D"],
)
@pytest.mark.parametrize("recorded", [True, False])
def test_resume_after_interruption_at_every_stage(
    tmp_path: Path, kill: str, recorded: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend()
    backend.kill[kill] = 40 if kill.startswith("train") else 3 if kill.startswith("gen") else 1
    if not recorded:
        # The driver process dies before it can record the interruption.
        monkeypatch.setattr(Driver, "_close_interrupted", lambda *args: None)
    with pytest.raises(SimulatedKillError):
        _driver(tmp_path, backend).run()
    monkeypatch.undo()
    assert not _ledger(tmp_path).of("analysis")
    assert _driver(tmp_path, backend).run()["status"] == "complete"
    ledger = _ledger(tmp_path)
    interrupted = [r for r in ledger.of("session_end") if r["status"] == "interrupted"]
    assert len(interrupted) == 1
    assert interrupted[0]["accounting_source"] == "none"
    # Completed work is never repeated; training repeats only steps after the last checkpoint.
    for arm in TRAINED_ARMS:
        expected = 128 + (40 - 32 if kill == "train:C" and arm is PilotArm.C else 0)
        assert backend.steps[arm] == expected
        if kill != "train:C" or arm is not PilotArm.C:
            assert backend.calls[f"train:{arm.name}"] == 1
    assert backend.calls["train:C"] == (2 if kill == "train:C" else 1)
    assert set(backend.generated.values()) == {1}
    assert len(ledger.of("generation")) == 6 * len(SMALL)
    for arm in TRAINED_ARMS:
        assert backend.calls[f"convert:{arm.name}"] == (2 if kill == f"convert:{arm.name}" else 1)
    assert backend.calls["gate"] == (2 if kill == "gate" else 1)
    if kill == "train:C":
        resumed = [r for r in ledger.of("checkpoint", arm=PilotArm.C.value)]
        assert [r["next_step"] for r in resumed][:2] == [32, 128]
        sessions = _report(tmp_path)["accounting"]["stages"][f"train/{PilotArm.C.value}"]
        assert sessions["sessions"] == 2 and sessions["outcomes"]["interrupted"] == 1


def test_interrupted_heartbeat_accounting_is_cumulative(tmp_path: Path) -> None:
    backend = FakeBackend()
    backend.kill["train:B"] = 20

    class Beating(InProcessLauncher):
        def run(
            self, task: Mapping[str, Any], *, hard_deadline: float | None, heartbeat: Path
        ) -> SessionOutcome:
            heartbeat.write_text(
                json.dumps(
                    {
                        "session_id": 2**22 + 12345,
                        "boot_id": "another-boot",
                        "wall_seconds": 1000.0,
                        "cpu_seconds": 3000.0,
                        "peak_tree_rss_bytes": 5 * run.GIB,
                        "min_available_bytes": 8 * run.GIB,
                    }
                )
            )
            return super().run(task, hard_deadline=hard_deadline, heartbeat=heartbeat)

    directory = tmp_path / "run"
    with pytest.raises(SimulatedKillError):
        Driver(
            directory, backend, Beating(directory, backend, SMALL_LIMITS), limits=SMALL_LIMITS
        ).run()
    assert _driver(tmp_path, backend).run()["status"] == "complete"
    stage = _report(tmp_path)["accounting"]["stages"][f"train/{PilotArm.B.value}"]
    assert stage["wall_seconds"] >= 1000.0 and stage["cpu_seconds"] >= 3000.0
    assert stage["peak_tree_rss_bytes"] == 5 * run.GIB
    # The six-hour ceiling counts the interrupted session's wall time.
    driver = _driver(tmp_path, backend)
    driver._open()
    assert driver._train_wall(PilotArm.B) >= 1000.0


def test_stage_failure_halts_and_resumes(tmp_path: Path) -> None:
    backend = FakeBackend()

    class FailOnce(InProcessLauncher):
        failed = False

        def run(
            self, task: Mapping[str, Any], *, hard_deadline: float | None, heartbeat: Path
        ) -> SessionOutcome:
            if task["stage"] == "train" and not FailOnce.failed:
                FailOnce.failed = True
                return SessionOutcome(
                    "memory-budget-exceeded", -9, 2.0, 1.0, 14 * run.GIB, run.GIB, "rss"
                )
            return super().run(task, hard_deadline=hard_deadline, heartbeat=heartbeat)

    directory = tmp_path / "run"
    driver = Driver(
        directory, backend, FailOnce(directory, backend, SMALL_LIMITS), limits=SMALL_LIMITS
    )
    halted = driver.run()
    assert halted["status"] == "halted" and "memory-budget-exceeded" in halted["reason"]
    assert _driver(tmp_path, backend).run()["status"] == "complete"
    accounting = _report(tmp_path)["accounting"]
    assert accounting["memory_stops"] == 1
    assert accounting["peak_tree_rss_bytes"] == 14 * run.GIB


# --- refusals ----------------------------------------------------------------------------------


def test_plan_digest_mismatch_is_refused(tmp_path: Path) -> None:
    backend = FakeBackend()
    backend.binding["plan_sha256"] = "sha256:" + "0" * 64
    with pytest.raises(RunRefusedError, match="plan digest"):
        _driver(tmp_path, backend).run()


@pytest.mark.parametrize("field", ["code_commit", "shards", "reserve_isolation"])
def test_binding_mismatch_refuses_resume(tmp_path: Path, field: str) -> None:
    backend = FakeBackend()
    backend.kill["train:D"] = 5
    with pytest.raises(SimulatedKillError):
        _driver(tmp_path, backend).run()
    backend.binding[field] = "changed"
    with pytest.raises(RunRefusedError, match=field):
        _driver(tmp_path, backend).run()
    assert backend.calls["train:D"] == 1


def test_limits_mismatch_refuses_resume(tmp_path: Path) -> None:
    backend = FakeBackend()
    backend.kill["train:B"] = 3
    with pytest.raises(SimulatedKillError):
        _driver(tmp_path, backend).run()
    with pytest.raises(RunRefusedError, match="configuration"):
        _driver(tmp_path, backend, Limits(max_generations=60, training_seconds_per_arm=7.0)).run()


@pytest.mark.parametrize("target", ["checkpoint", "gguf", "generation", "gate"])
def test_artifact_drift_is_refused(tmp_path: Path, target: str) -> None:
    backend = FakeBackend()
    assert _driver(tmp_path, backend).run()["status"] == "complete"
    ledger = _ledger(tmp_path)
    if target == "checkpoint":
        path = tmp_path / "run" / ledger.of("checkpoint")[0]["path"]
    elif target == "gguf":
        path = tmp_path / "run" / ledger.of("converted")[0]["receipt"]["gguf"]
    elif target == "generation":
        path = tmp_path / "run" / ledger.of("generation")[0]["path"]
    else:
        path = tmp_path / "run" / ledger.of("gate")[0]["result"]
    path.chmod(0o600)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(RunRefusedError, match="drifted"):
        _driver(tmp_path, backend).run()


def test_tampered_or_torn_ledger_is_refused(tmp_path: Path) -> None:
    backend = FakeBackend()
    backend.kill["train:B"] = 1
    with pytest.raises(SimulatedKillError):
        _driver(tmp_path, backend).run()
    path = tmp_path / "run" / "ledger.jsonl"
    original = path.read_bytes()
    path.write_bytes(original.replace(b'"seq":1,', b'"seq":1, ', 1))
    with pytest.raises(RunRefusedError, match="chain"):
        _driver(tmp_path, backend).run()
    path.write_bytes(original + b'{"seq":')
    with pytest.raises(RunRefusedError, match="torn"):
        _driver(tmp_path, backend).run()


def test_foreign_generation_record_is_refused(tmp_path: Path) -> None:
    backend = FakeBackend()
    backend.kill["generate:B"] = 2
    with pytest.raises(SimulatedKillError):
        _driver(tmp_path, backend).run()
    directory = tmp_path / "run" / "generations" / run.arm_slug(PilotArm.B)
    done = sorted(directory.glob("*.json"))
    record = json.loads(done[-1].read_bytes())
    pending = next(
        case.task.id for case in SMALL if not (directory / f"{case.task.id}.json").exists()
    )
    # A record from another run, planted for a case this run has not generated yet.
    (directory / f"{pending}.json").write_text(
        json.dumps({**record, "case_id": pending, "run_id": "another-run"})
    )
    with pytest.raises(RunRefusedError, match="does not bind"):
        _driver(tmp_path, backend).run()


def test_concurrent_driver_is_refused(tmp_path: Path) -> None:
    import fcntl

    backend = FakeBackend()
    directory = tmp_path / "run"
    directory.mkdir(mode=0o700)
    lock = os.open(directory / "lock", os.O_WRONLY | os.O_CREAT, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        with pytest.raises(RunRefusedError, match="another driver"):
            _driver(tmp_path, backend).run()
    finally:
        os.close(lock)


def test_public_run_directory_is_refused(tmp_path: Path) -> None:
    (tmp_path / "run").mkdir(mode=0o755)
    (tmp_path / "run").chmod(0o755)
    with pytest.raises(RunRefusedError, match="private"):
        _driver(tmp_path, FakeBackend()).run()


# --- dispositions ------------------------------------------------------------------------------


def test_gate_failure_gets_no_free_generation_and_no_substitute(tmp_path: Path) -> None:
    backend = FakeBackend()
    backend.gate_fail = {PilotArm.C}
    assert _driver(tmp_path, backend).run()["status"] == "complete"
    ledger = _ledger(tmp_path)
    assert not ledger.of("generation", arm=PilotArm.C.value)
    assert all(arm is not PilotArm.C for arm, _ in backend.generated)
    gate = ledger.of("gate")[0]
    assert gate["verdicts"][PilotArm.C.value] is False
    assert "no substitute runtime" in gate["dispositions"][PilotArm.C.value]
    report = _report(tmp_path)
    assert report["arms"][PilotArm.C.value]["status"] == "unavailable"
    assert (
        PilotArm.C.value in report["stopping_rules"]["equivalence_gate_failed_no_free_generation"]
    )
    assert report["contrasts"]["single_factor_C_vs_D"]["status"] == "unevaluable"
    assert report["primary_contrast"]["status"] == "evaluated"


@pytest.mark.parametrize("cause", ["gate-D", "gate-B", "training-failure-B", "deadline-B"])
def test_primary_comparison_is_unevaluable_without_a_comparator(tmp_path: Path, cause: str) -> None:
    backend = FakeBackend()
    limits = SMALL_LIMITS
    if cause == "gate-D":
        backend.gate_fail = {PilotArm.D}
    elif cause == "gate-B":
        backend.gate_fail = {PilotArm.B}
    elif cause == "training-failure-B":
        backend.train_failure = {PilotArm.B}
    else:
        backend.slow = {PilotArm.B}
        limits = Limits(max_generations=SMALL_LIMITS.max_generations, training_seconds_per_arm=0.3)
    assert _driver(tmp_path, backend, limits).run()["status"] == "complete"
    report = _report(tmp_path)
    primary = report["primary_contrast"]
    assert primary["status"] == "unevaluable"
    assert "B" in primary["reason"] or "D" in primary["reason"]
    assert report["stopping_rules"]["scaling"]["contrasts"]["primary_D_vs_B"] == {
        "point_estimate": None,
        "sign_test_0_05": None,
    }
    if cause.startswith("training") or cause.startswith("deadline"):
        ledger = _ledger(tmp_path)
        assert ledger.of("train_unavailable", arm=PilotArm.B.value)
        assert not ledger.of("converted", arm=PilotArm.B.value)
        assert PilotArm.B.value not in ledger.of("gate")[0]["verdicts"]
    if cause.startswith("deadline"):
        # Cumulative per-arm wall time is bounded; the deadline is never extended.
        assert backend.steps[PilotArm.B] < 128
        assert _driver(tmp_path, backend, limits).run()["status"] == "complete"
        assert backend.calls["train:B"] == 1


def test_generation_deadline_and_truncation_are_recorded(tmp_path: Path) -> None:
    backend = FakeBackend()
    deadline_case, truncated_case = SMALL[0].task.id, SMALL[1].task.id
    backend.deadline_cases = {(PilotArm.D, deadline_case)}
    backend.truncated_cases = {(PilotArm.B, truncated_case)}
    assert _driver(tmp_path, backend).run()["status"] == "complete"
    ledger = _ledger(tmp_path)
    reasons = {(r["arm"], r["case_id"]): r["finish_reason"] for r in ledger.of("generation")}
    assert reasons[(PilotArm.D.value, deadline_case)] == "deadline"
    assert reasons[(PilotArm.B.value, truncated_case)] == "length"
    # One server per eligible arm, plus one restart after the deadline.
    assert backend.servers_opened == 6 + 1
    report = _report(tmp_path)
    assert report["arms"][PilotArm.D.value]["protocol"]["deadline_exceeded"] == 1
    assert report["arms"][PilotArm.B.value]["protocol"]["truncated_at_cap"] == 1
    record = json.loads(
        (
            tmp_path / "run" / "generations" / run.arm_slug(PilotArm.D) / f"{deadline_case}.json"
        ).read_bytes()
    )
    assert record["text"] == "" and record["deadline_seconds"] == 600.0


def test_overlong_generation_is_a_deadline_outcome(tmp_path: Path) -> None:
    backend = FakeBackend()
    original = FakeServer.generate

    def slow(self: FakeServer, arm: PilotArm, case: Environment, **kwargs: Any) -> dict[str, Any]:
        out = original(self, arm, case, **kwargs)
        return {**out, "wall_seconds": 600.5} if arm is PilotArm.E else out

    FakeServer.generate = slow  # type: ignore[method-assign]
    try:
        assert _driver(tmp_path, backend).run()["status"] == "complete"
    finally:
        FakeServer.generate = original  # type: ignore[method-assign]
    reasons = {
        r["finish_reason"] for r in _ledger(tmp_path).of("generation", arm="E-compact-worked")
    }
    assert reasons == {"deadline"}


def test_generation_cap_is_enforced(tmp_path: Path) -> None:
    backend = FakeBackend()
    limits = Limits(max_generations=6 * len(SMALL) - 1)
    with pytest.raises(RunRefusedError, match="exceed the authorized cap"):
        _driver(tmp_path, backend, limits).run()
    assert not backend.generated
    # The worker also refuses once the on-disk cap is reached, whatever the driver planned.
    directory = tmp_path / "cap"
    (directory / "generations" / "a").mkdir(parents=True)
    for index in range(3):
        (directory / "generations" / "a" / f"{index}.json").write_text("{}")
    task = {
        "stage": "generate",
        "arm": PilotArm.B.value,
        "cases": [SMALL[0].task.id],
        "gate": {"profile_identity": "fake-profile"},
        "gate_sha256": "x",
        "adapters": {},
        "run_id": "r",
    }
    with pytest.raises(RuntimeError, match="cap is reached"):
        run.execute_task(task, directory, backend, Limits(max_generations=3))


def test_production_limits_match_the_owner_authorization() -> None:
    limits = PRODUCTION_LIMITS
    assert limits.training_seconds_per_arm == 6 * 3600
    assert limits.updates_per_arm == 128
    assert limits.memory_budget_bytes == 14 * 2**30
    assert limits.rss_stop_bytes < limits.memory_budget_bytes
    assert limits.max_generations == 480
    assert limits.generation_cap_tokens == 1792
    assert limits.generation_deadline_seconds == 600
    assert limits.cpu_threads == 4
    assert TRAINED_ARMS == (PilotArm.B, PilotArm.C, PilotArm.D, PilotArm.E, PilotArm.F)
    with pytest.raises(ValueError):
        Limits(rss_stop_bytes=15 * 2**30)


# --- process-tree memory monitor ---------------------------------------------------------------

_TREE = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(sys.argv[1], "w").write(str(child.pid))
time.sleep(60)
"""


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state != "Z"


def _launcher(tmp_path: Path, sampler: Callable[[int], TreeSample], script: Path) -> Any:
    (tmp_path / "sessions").mkdir(exist_ok=True)
    marker = tmp_path / "child.pid"
    return MonitoredLauncher(
        tmp_path,
        PRODUCTION_LIMITS,
        command=lambda task: [sys.executable, str(script), str(marker)],
        sampler=sampler,
        available=lambda: 64 * run.GIB,
        poll_seconds=0.05,
    ), marker


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="procfs required")
def test_memory_budget_kills_the_whole_process_tree(tmp_path: Path) -> None:
    script = tmp_path / "tree.py"
    script.write_text(_TREE)
    seen: list[tuple[int, ...]] = []

    def inflated(session: int) -> TreeSample:
        real = session_tree(session)
        seen.append(real.pids)
        rss = 15 * run.GIB if len(real.pids) >= 2 else real.rss_bytes
        return TreeSample(real.pids, rss, 0, real.cpu_seconds)

    launcher, marker = _launcher(tmp_path, inflated, script)
    heartbeat = tmp_path / "sessions" / "00000.heartbeat.json"
    started = time.monotonic()
    outcome = launcher.run({"session": 0}, hard_deadline=None, heartbeat=heartbeat)
    assert time.monotonic() - started < 30
    assert outcome.status == "memory-budget-exceeded"
    assert outcome.peak_tree_rss_bytes == 15 * run.GIB
    assert "process-tree RSS" in (outcome.detail or "")
    child = int(marker.read_text())
    assert any(child in pids for pids in seen)
    deadline = time.monotonic() + 5
    while _alive(child) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(child)
    beat = json.loads(heartbeat.read_text())
    assert beat["peak_tree_rss_bytes"] == 15 * run.GIB


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="procfs required")
@pytest.mark.parametrize("trigger", ["swap", "headroom", "deadline"])
def test_other_stop_conditions_kill_the_tree(tmp_path: Path, trigger: str) -> None:
    script = tmp_path / "tree.py"
    script.write_text(_TREE)

    def sampler(session: int) -> TreeSample:
        real = session_tree(session)
        swap = 4096 if trigger == "swap" and len(real.pids) >= 2 else 0
        return TreeSample(real.pids, real.rss_bytes, swap, real.cpu_seconds)

    launcher, marker = _launcher(tmp_path, sampler, script)
    if trigger == "headroom":
        launcher.available = lambda: run.GIB
    hard = time.monotonic() + 1.5 if trigger == "deadline" else None
    outcome = launcher.run(
        {"session": 1}, hard_deadline=hard, heartbeat=tmp_path / "sessions" / "1.json"
    )
    assert outcome.status == (
        "deadline-exceeded" if trigger == "deadline" else "memory-budget-exceeded"
    )
    if marker.exists():
        child = int(marker.read_text())
        deadline = time.monotonic() + 5
        while _alive(child) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _alive(child)


def test_clean_exit_records_cpu_and_status(tmp_path: Path) -> None:
    (tmp_path / "sessions").mkdir()
    launcher = MonitoredLauncher(
        tmp_path,
        PRODUCTION_LIMITS,
        command=lambda task: [sys.executable, "-c", "sum(range(10**6))"],
        available=lambda: 64 * run.GIB,
        poll_seconds=0.02,
    )
    outcome = launcher.run({"session": 2}, hard_deadline=None, heartbeat=tmp_path / "hb.json")
    assert outcome.status == "exited" and outcome.returncode == 0
    failed = MonitoredLauncher(
        tmp_path,
        PRODUCTION_LIMITS,
        command=lambda task: [sys.executable, "-c", "raise SystemExit(4)"],
        available=lambda: 64 * run.GIB,
        poll_seconds=0.02,
    ).run({"session": 3}, hard_deadline=None, heartbeat=tmp_path / "hb3.json")
    assert failed.status == "failed" and failed.returncode == 4


# --- custody evidence and gate sequences -------------------------------------------------------


def _evidence(**changes: Any) -> bytes:
    value: dict[str, Any] = {
        "schema": ISOLATION_SCHEMA,
        "result": "PASS",
        "failure_code": None,
        "checks": dict.fromkeys(sorted(ISOLATION_CHECKS), True),
        "independent_custody": False,
        "identifiers": {
            "repository_commit": "a" * 40,
            "pilot_curriculum_version": "reason-c12-pilot/1.0.0",
            "pilot_registry_digest": pilot_registry().digest,
            "pilot_development_registry_digest": pilot_registry("development").digest,
        },
        "reserve_commitment": "hmac-sha256:" + "0" * 64,
    }
    value.update(changes)
    return json.dumps(value).encode()


def test_public_cuda_records_missing_reserve_evidence(tmp_path: Path) -> None:
    config = {
        key: str(tmp_path)
        for key in ("snapshot", "gguf", "llama_source", "llama_binary", "interpreter")
    }
    backend = RealBackend.from_config({**config, "device": "cuda"})
    assert backend.isolation("a" * 40) == {"result": "UNVERIFIED", "independent_custody": False}

    with pytest.raises(RunRefusedError, match="CPU requires"):
        RealBackend.from_config(config).isolation("a" * 40)

    evidence = tmp_path / "receipt.json"
    evidence.write_bytes(_evidence())
    with pytest.raises(RunRefusedError, match="differs from the reviewed checkout"):
        RealBackend.from_config(
            {
                **config,
                "device": "cuda",
                "isolation_evidence": str(evidence),
            }
        ).isolation("a" * 40)


def test_isolation_evidence_requires_a_complete_custodian_pass() -> None:
    accepted = check_isolation_evidence(_evidence())
    assert accepted["independent_custody"] is False
    assert accepted["evidence_sha256"].startswith("sha256:")
    checks = dict.fromkeys(sorted(ISOLATION_CHECKS), True)
    for bad in (
        {"result": "FAIL"},
        {"independent_custody": True},
        {"failure_code": "check-error"},
        {"checks": {**checks, "nn3_least_impulse_unexposed": None}},
        {"checks": {k: v for k, v in checks.items() if not k.startswith("nn2")}},
        {"schema": "other"},
        {"reserve_commitment": "sha256:" + "0" * 64},
    ):
        with pytest.raises(RunRefusedError):
            check_isolation_evidence(_evidence(**bad))
    with pytest.raises(RunRefusedError):
        check_isolation_evidence(
            _evidence(identifiers={"pilot_curriculum_version": "reason-c12-pilot/1.0.0"})
        )
    with pytest.raises(RunRefusedError):
        check_isolation_evidence(b"not json")


def test_gate_sequences_are_public_c04_derivations_in_each_representation() -> None:
    texts = gate_sequence_text()
    assert set(texts) == set(PilotArm)
    for items in texts.values():
        assert items and len(set(items)) == len(items)
    # Worked arms keep all 12 authored derivations; answer-only targets collapse duplicates.
    assert len(texts[PilotArm.D]) == 12 and len(texts[PilotArm.C]) == 12
    assert len(texts[PilotArm.B]) <= 12 and len(texts[PilotArm.F]) <= 12
    # Never development (or qualification) material: prompts differ from every pilot case.
    pilot_prompts = {json.dumps(json.loads(_prompt(case)), sort_keys=True) for case in ALL_CASES}
    for items in texts.values():
        for prompt, _ in items:
            assert json.dumps(json.loads(prompt), sort_keys=True) not in pilot_prompts


def _prompt(case: Environment) -> str:
    from projects.reason.inference_protocol import InferenceArm, build_prompt

    return build_prompt(case.task, InferenceArm.DIRECT)


def test_worker_refuses_non_production_limits(tmp_path: Path) -> None:
    directory = tmp_path / "run"
    (directory / "sessions").mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps({"limits": {"max_generations": 5}}))
    (directory / "sessions" / "00001.task.json").write_text(json.dumps({"stage": "gate"}))
    with pytest.raises(RunRefusedError, match="production limits"):
        run.worker_main(directory, 1)


def test_cli_worker_reports_failure_without_traceback_on_stdout(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "projects.reason.pilot_run", "worker", str(tmp_path), "7"],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode == 1 and result.stdout == ""


def test_cuda_calibration_uses_registered_prefix_and_restores_without_extra_updates(
    tmp_path: Path,
) -> None:
    backend = FakeBackend()
    run_dir = tmp_path / "run"
    config = {"device": "cuda"}

    def driver() -> Driver:
        return Driver(
            run_dir,
            backend,
            InProcessLauncher(run_dir, backend, SMALL_LIMITS),
            config=config,
            limits=SMALL_LIMITS,
        )

    assert driver().run()["status"] == "complete"
    observed = Ledger(run_dir / "ledger.jsonl")
    plan = observed.of("cuda_plan")[0]
    assert len(plan["training"]) == 5
    for arm in TRAINED_ARMS:
        assert backend.steps[arm] == 128
        assert backend.calls[f"train:{arm.name}"] == 3
        assert len(observed.of("cuda_restore", arm=arm.value)) == 1
    assert driver().run()["status"] == "complete"
    assert backend.calls["calibrate"] == 1
    assert sum(backend.steps.values()) == 640


def test_untouched_arm_credits_only_accepted_response_syntax() -> None:
    case = SMALL[0]
    prediction = {case.task.id: {"finish_reason": "eos", "text": "untyped calculation"}}
    scored = ScoredArm(PilotArm.A, (case,), prediction)
    assert scored.parsed == {case.task.id: False}
