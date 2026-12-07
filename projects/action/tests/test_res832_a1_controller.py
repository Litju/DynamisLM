"""Regression test for the RES-832 campaign entrypoint defect.

The first A1 campaign attempt consumed all four authorized T4 sessions because the controller
passed the worker's phase in ``A1_PHASE`` while the worker required a positional argument. Every
session exited at argument parsing and produced no generation. These tests pin the fix:

* the worker accepts the phase from the environment, which is how ``colab exec --file`` invokes it;
* the worker refuses an ambiguous or missing phase with a nonzero exit, never silently succeeding;
* the controller refuses to allocate when the entrypoint self-test fails;
* a failed phase aborts the campaign instead of consuming the remaining sessions.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from projects.action.inference import a1_colab
from projects.action.training import a02_v3_supervision as supervision


def _client() -> Any:
    """A placeholder client; the patched status reader never touches it."""
    return object()


ROOT = Path(__file__).resolve().parents[3]
WORKER = ROOT / "projects/action/inference/a1_colab_worker.py"


def _run(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(WORKER), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        env={
            **os.environ,
            "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
            **env,
        },
    )


def _kernel_run(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run the worker the way `colab exec --file` does: exec the source in an IPython kernel.

    The kernel's ``sys.argv`` is ``['...ipykernel_launcher.py', '-f', '.../kernel-<id>.json']``.
    Two authorized sessions were lost because the worker consumed that path as a positional
    phase, so every entrypoint test must use this argv rather than an empty one.
    """
    kernel = (
        "import sys, runpy\n"
        f"sys.argv = ['/x/ipykernel_launcher.py', '-f', '/root/.local/share/jupyter/"
        f"runtime/kernel-unit.json']\n"
        f"runpy.run_path({str(WORKER)!r}, run_name='__main__')\n"
    )
    return subprocess.run(
        [sys.executable, "-c", kernel],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        env={
            **{k: v for k, v in os.environ.items() if k != "A1_PHASE"},
            "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
            **env,
        },
    )


def test_worker_runs_under_the_real_kernel_argv() -> None:
    """The phase must come from the environment even when argv holds a kernel path."""
    result = _kernel_run({"A1_PHASE": "status"})
    assert result.returncode == 0, result.stderr[-1200:]
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["committed"] == 0


def test_worker_refuses_under_the_kernel_argv_without_a_phase() -> None:
    result = _kernel_run({})
    assert result.returncode != 0
    assert "phase must be given" in result.stderr


def test_worker_accepts_the_phase_from_the_environment() -> None:
    # This is exactly how `colab exec --file` invokes the worker: no positional arguments.
    result = _run([], {"A1_PHASE": "status"})
    assert result.returncode == 0, result.stderr[-800:]
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert set(payload) == {"arms", "committed", "smoke", "phase", "error", "work_tree"}


def test_worker_accepts_the_phase_as_an_argument() -> None:
    result = _run(["status"], {})
    assert result.returncode == 0, result.stderr[-800:]
    assert "arms" in json.loads(result.stdout.strip().splitlines()[-1])


def test_worker_refuses_a_missing_phase() -> None:
    result = _run([], {})
    assert result.returncode != 0
    assert "phase must be given" in result.stderr


def test_worker_refuses_an_unknown_phase() -> None:
    result = _run([], {"A1_PHASE": "not-a-phase"})
    assert result.returncode != 0
    assert "phase must be given" in result.stderr


def test_controller_self_test_requires_a_nonzero_refusal() -> None:
    # The self-test must actually exercise the failure mode: a worker that silently succeeded
    # without a phase would hide the defect that cost the sessions.
    result = _kernel_run({})
    assert result.returncode != 0


def test_controller_self_test_returns_a_status_payload() -> None:
    observed = a1_colab.check_worker()
    assert observed["kernel_argv_refused"] is True
    assert observed["kernel_status_ok"] is True
    assert observed["positional_status_ok"] is True
    assert "committed" in observed["status"]


def test_require_phase_aborts_on_a_failed_phase(monkeypatch: pytest.MonkeyPatch) -> None:
    session: dict[str, Any] = {"phases": [{"returncode": 2, "stderr": "argparse error"}]}
    with pytest.raises(a1_colab.DefectError):
        a1_colab._require_phase(session, "bootstrap", "SETUP_COMPLETE", _client())
    assert session["defect"] == "BOOTSTRAP_PHASE_FAILED"


def test_require_phase_aborts_on_a_worker_error(monkeypatch: pytest.MonkeyPatch) -> None:
    session: dict[str, Any] = {"phases": [{"returncode": 0}]}
    monkeypatch.setattr(
        a1_colab, "_remote_status", lambda client: {"error": {"error_type": "ValueError"}}
    )
    with pytest.raises(a1_colab.DefectError):
        a1_colab._require_phase(session, "bootstrap", "SETUP_COMPLETE", _client())
    assert session["defect"] == "BOOTSTRAP_WORKER_ERROR"


def test_require_phase_aborts_when_the_expected_phase_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session: dict[str, Any] = {"phases": [{"returncode": 0}]}
    monkeypatch.setattr(a1_colab, "_remote_status", lambda client: {"phase": {"phase": "OTHER"}})
    with pytest.raises(a1_colab.DefectError):
        a1_colab._require_phase(session, "bootstrap", "SETUP_COMPLETE", _client())
    assert session["defect"] == "BOOTSTRAP_NOT_COMPLETE"


def test_require_phase_aborts_when_the_worker_never_ran(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`colab exec` returns 0 even when the remote file exits 2, so the output is the evidence."""
    session: dict[str, Any] = {
        "phases": [
            {
                "returncode": 0,
                "stdout": "usage: a1_colab_worker.py [phase]\n",
                "stderr": "a1_colab_worker.py: error: phase must be given as an argument",
            }
        ]
    }
    with pytest.raises(a1_colab.StatusUnavailableError):
        a1_colab._require_phase(session, "bootstrap", "SETUP_COMPLETE", _client())
    assert session["defect"] == "BOOTSTRAP_WORKER_DID_NOT_RUN"


def test_unparsable_status_is_a_deterministic_defect() -> None:
    assert issubclass(a1_colab.StatusUnavailableError, a1_colab.DefectError)


def test_require_phase_records_the_status_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    session: dict[str, Any] = {"phases": [{"returncode": 0, "stdout": "", "stderr": ""}]}
    monkeypatch.setattr(
        a1_colab,
        "_remote_status",
        lambda client: {"phase": {"phase": "SETUP_COMPLETE"}, "arms": {}, "committed": 0},
    )
    a1_colab._require_phase(session, "bootstrap", "SETUP_COMPLETE", _client())
    assert session["bootstrap_status"]["phase"]["phase"] == "SETUP_COMPLETE"
    assert "defect" not in session


def test_session_allowance_subtracts_sessions_already_consumed() -> None:
    """A relaunch must not restart the session count at one.

    The first continuation launch spent four sessions on an entrypoint defect because the loop
    bound was the original maximum rather than the remaining allowance. Attempts already recorded
    must reduce the bound, and an exhausted envelope must allocate nothing at all.
    """
    already = sum(row.sessions for row in a1_colab.CONTINUATION_ATTEMPTS)
    assert already >= a1_colab.MAX_SESSIONS
    assert a1_colab.MAX_SESSIONS - already <= 0


def test_controller_records_every_allocation_it_spent() -> None:
    for attempt in a1_colab.CONTINUATION_ATTEMPTS:
        assert attempt.sessions >= 1
        assert attempt.generations == 0
        assert attempt.modeled_cu >= 0
        assert attempt.wall_clock_seconds > 0
        assert attempt.outcome
        assert attempt.note
        assert set(attempt.record()) == {
            "name",
            "modeled_cu",
            "wall_clock_seconds",
            "sessions",
            "generations",
            "outcome",
            "note",
        }


def test_historical_attempt_1_is_untouched() -> None:
    assert a1_colab.ATTEMPT_1 == {
        "modeled_cu": 0.925,
        "wall_clock_seconds": 272.3,
        "sessions": 4,
        "generations": 0,
    }


# --- Durable allocation accounting (RES-832 audit) -------------------------------------------
#
# These tests drive the real ``campaign()`` and ``_run_session()`` with a fake provider. They
# falsify the properties the continuation breach violated: an allocation counts before the
# request, a failed session never triggers another allocation, the allowance survives relaunch
# and crash, concurrent launches are refused, and only a completed order exits 0.


class _FakeProvider:
    def __init__(self, ledger: Path, *, allocate: bool = False) -> None:
        self.ledger = ledger
        self.allocate = allocate
        self.requests = 0
        self.ledger_lines_at_request: list[int] = []
        self.target_endpoint = ""
        self.teardown_receipt: dict[str, Any] = {}

    def snapshot(self) -> dict[str, Any]:
        return {"active_assignment_count": 0, "usage_rate_cu_per_hour": 0, "balance": 100.0}

    def verify_absent(self, name: str, *, allocation_attempted: bool = True) -> bool:
        return True

    def start_watchdog(self, name: str, receipt: Path) -> object:
        return object()

    def watchdog_alive(self, watchdog: Any) -> bool:
        return True

    def finish_watchdog(self, watchdog: Any, verified: bool) -> None:
        return None

    def new(self, name: str) -> bool:
        self.requests += 1
        self.ledger_lines_at_request.append(a1_colab.ledger_attempts(self.ledger))
        return self.allocate

    def stop(self, name: str) -> bool:
        return True


@pytest.fixture
def fake_controller(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    ledger = tmp_path / "ledger.jsonl"
    provider = _FakeProvider(ledger)
    monkeypatch.setattr(a1_colab, "A1Colab", lambda: provider)
    monkeypatch.setattr(a1_colab, "check_worker", lambda: {"status": "fake"})
    monkeypatch.setattr(a1_colab, "committed_lines", lambda: 0)
    monkeypatch.setattr(
        a1_colab,
        "build_payload",
        lambda directory: (tmp_path / "payload.tar", {"planned_generations": 1332}),
    )

    class _Termination:
        absent = True
        attempts: tuple[Any, ...] = ()

    monkeypatch.setattr(
        supervision, "terminate_until_absent", lambda *args, **kwargs: _Termination()
    )
    # A fresh, explicit four-session envelope with no history, so the loop is reachable.
    monkeypatch.setattr(a1_colab, "CONTINUATION_ATTEMPTS", ())
    monkeypatch.setattr(a1_colab, "MAX_SESSIONS", 4)
    return provider, ledger, tmp_path


def test_unconfirmed_allocation_is_ledgered_before_the_request_and_never_retried(
    fake_controller: Any,
) -> None:
    provider, ledger, tmp_path = fake_controller
    control = a1_colab.campaign(tmp_path / "campaign", "control.json", ledger)
    assert provider.requests == 1, "a failed allocation must not trigger another allocation"
    assert provider.ledger_lines_at_request == [1], "the intent must be durable before the request"
    assert control["stop_reason"] == "SESSION_FAILED"
    assert control["sessions"][0]["modeled_cu"] > 0
    assert a1_colab.ledger_attempts(ledger) == 1


def test_relaunch_counts_ledgered_allocations_against_the_envelope(fake_controller: Any) -> None:
    provider, ledger, tmp_path = fake_controller
    for _ in range(6):
        a1_colab.campaign(tmp_path / "campaign", "control.json", ledger)
    # A different directory and record name cannot reset the envelope either.
    control = a1_colab.campaign(tmp_path / "elsewhere", "other.json", ledger)
    assert provider.requests == 4
    assert a1_colab.ledger_attempts(ledger) == 4
    assert control["stop_reason"] == "SESSION_ENVELOPE_EXHAUSTED"
    assert control["session_allowance"]["remaining_at_launch"] == 0


def test_an_interrupted_session_still_counts(
    fake_controller: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, ledger, tmp_path = fake_controller

    def interrupted(name: str) -> bool:
        provider.requests += 1
        raise KeyboardInterrupt

    monkeypatch.setattr(provider, "new", interrupted)
    with pytest.raises(KeyboardInterrupt):
        a1_colab.campaign(tmp_path / "campaign", "control.json", ledger)
    assert a1_colab.ledger_attempts(ledger) == 1
    monkeypatch.setattr(provider, "new", _FakeProvider.new.__get__(provider))
    control = a1_colab.campaign(tmp_path / "campaign", "control.json", ledger)
    assert control["session_allowance"]["consumed_before_launch"] == 1


def test_a_live_envelope_breach_stops_the_loop(
    fake_controller: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, ledger, tmp_path = fake_controller
    calls: list[int] = []

    def breached(*args: Any, reserve: Any, **kwargs: Any) -> dict[str, Any]:
        reserve(args[2])
        calls.append(args[2])
        return {"monitor_breach": ["live envelope breach"], "elapsed_seconds": 1.0}

    monkeypatch.setattr(a1_colab, "_run_session", breached)
    control = a1_colab.campaign(tmp_path / "campaign", "control.json", ledger)
    assert calls == [1]
    assert control["stop_reason"] == "LIVE_ENVELOPE_BREACH"


def test_verified_progress_resumes_within_the_remaining_allowance(
    fake_controller: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, ledger, tmp_path = fake_controller
    calls: list[int] = []

    def partial(*args: Any, reserve: Any, **kwargs: Any) -> dict[str, Any]:
        reserve(args[2])
        calls.append(args[2])
        return {"elapsed_seconds": 1.0, "modeled_cu": 0.25}

    monkeypatch.setattr(a1_colab, "_run_session", partial)
    control = a1_colab.campaign(tmp_path / "campaign", "control.json", ledger)
    assert calls == [1, 2, 3, 4]
    assert control["stop_reason"] == "SESSION_LIMIT"
    assert a1_colab.ledger_attempts(ledger) == 4


def test_a_concurrent_launch_is_refused(fake_controller: Any) -> None:
    import fcntl

    provider, ledger, tmp_path = fake_controller
    with ledger.open("a") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        with pytest.raises(a1_colab.ControllerError, match="allocation ledger"):
            a1_colab.campaign(tmp_path / "campaign", "control.json", ledger)
    assert provider.requests == 0


def test_recorded_history_including_the_diagnostic_exhausts_the_envelope() -> None:
    consumed = sum(row.sessions for row in a1_colab.CONTINUATION_ATTEMPTS)
    assert consumed == 6, "attempt 2, the interactive diagnostic and attempt 3's four sessions"
    assert a1_colab.ATTEMPT_DIAGNOSTIC in a1_colab.CONTINUATION_ATTEMPTS


def test_only_a_completed_order_exits_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["a1_colab.py", "launch"])
    for stop_reason, expected in (
        ("SESSION_ENVELOPE_EXHAUSTED", 1),
        ("SESSION_FAILED", 1),
        ("COMPLETE", 0),
    ):
        monkeypatch.setattr(
            a1_colab,
            "campaign",
            lambda directory, record, stop_reason=stop_reason: {
                "stop_reason": stop_reason,
                "target_absent": True,
            },
        )
        assert a1_colab.main() == expected
