"""No provider calls: falsify live safety with fake processes and quota snapshots."""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from projects.action.operations import a02_execution
from projects.action.operations import a02_v3_execution as execution


@pytest.mark.parametrize("diagnostic", [False, True, "successor", "training"])
@pytest.mark.parametrize("exit_kind", ["death", "disconnect"])
def test_independent_watchdog_survives_parent_death(
    tmp_path: Path, exit_kind: str, diagnostic: bool | str
) -> None:
    cli = tmp_path / "colab"
    log = tmp_path / "calls"
    cli.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$TEST_CALLS"\n')
    cli.chmod(0o755)
    receipt = tmp_path / "watchdog.json"
    script = """
import os, signal, sys
from pathlib import Path
from typing import Any
from projects.action.operations.a02_v3_execution import ColabCLI
client = ColabCLI()
watchdog = client.start_watchdog("exact-test-target", Path(sys.argv[1]))
if sys.argv[2] == "death":
    os.kill(os.getpid(), signal.SIGKILL)
client.finish_watchdog(watchdog, False)
"""
    if diagnostic is True:
        script = script.replace(
            "from projects.action.operations.a02_v3_execution import ColabCLI",
            (
                "from projects.action.evaluation.a02_v3_diagnostic_session "
                "import DiagnosticCLI as ColabCLI"
            ),
        )
    elif diagnostic in {"successor", "training"}:
        seconds = 7020 if diagnostic == "training" else 3420
        script = script.replace(
            "watchdog = client.start_watchdog(",
            f"client.watchdog_seconds = {seconds}\nwatchdog = client.start_watchdog(",
        )
    env = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "TEST_CALLS": str(log),
    }
    parent = subprocess.Popen(
        [sys.executable, "-c", script, str(receipt), exit_kind], env=env, cwd=execution.ROOT
    )
    parent.wait(timeout=15)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if receipt.exists() and json.loads(receipt.read_text()).get("phase") == "VERIFY_RETURNED":
            break
        time.sleep(0.05)
    state = json.loads(receipt.read_text())
    assert state["phase"] == "VERIFY_RETURNED"
    assert "--auth=oauth2 stop --session exact-test-target" in log.read_text()
    assert all(
        "stop" not in line or line.endswith("exact-test-target")
        for line in log.read_text().splitlines()
    )


def test_stalled_successor_watchdog_reserves_time_for_slow_teardown(
    tmp_path: Path, monkeypatch: Any
) -> None:
    elapsed = [0]
    monkeypatch.setattr(a02_execution, "MAX_SESSION_SECONDS", 3420)
    monkeypatch.setattr(
        select,
        "select",
        lambda r, w, x, timeout: (elapsed.__setitem__(0, elapsed[0] + timeout) or ([], [], [])),
    )
    monkeypatch.setattr(a02_execution, "_assignment_command", lambda: ["assignments"])

    def run(command: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        elapsed[0] += timeout
        if command[-1] == "sessions":
            output = "[target] gpu-t4-test | Hardware: T4 | Shape: Standard | Variant: GPU\n"
            if elapsed[0] > 3480:
                output = "[colab] No active sessions found on server.\n"
        elif command == ["assignments"]:
            output = (
                '{"endpoint":"https://colab.research.google.com/tun/m/assignments",'
                '"assignments":[]}'
            )
        else:
            output = ""
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(a02_execution, "_run", run)
    receipt = tmp_path / "watchdog.json"
    a02_execution._watchdog("target", receipt)
    assert elapsed[0] == 3540 < 3600
    assert json.loads(receipt.read_text())["target_absent"] is True


@pytest.mark.parametrize("change", ["rate", "balance", "usage", "exception"])
def test_monitor_stops_during_execution_on_anomaly(monkeypatch: Any, change: str) -> None:
    monkeypatch.setattr(execution, "COST_POLL_SECONDS", 0.001)

    class Client:
        stopped = False

        def snapshot(self) -> dict[str, Any]:
            if change == "exception":
                raise RuntimeError("quota unavailable")
            return {
                "balance": 99 if change == "balance" else 100,
                "usage_rate_cu_per_hour": 2 if change == "rate" else 1.15,
                "active_sessions": [{"name": "target"}]
                + ([{"name": "stranger"}] if change == "usage" else []),
            }

        def stop(self, name: str) -> bool:
            assert name == "target"
            self.stopped = True
            return True

        def exec_stage(self, name: str, stage: str, timeout: int) -> dict[str, Any]:
            deadline = time.monotonic() + 2
            while not self.stopped and time.monotonic() < deadline:
                time.sleep(0.001)
            assert self.stopped
            return {"returncode": 0}

    client = Client()
    state = execution.monitored_stage(
        client,  # type: ignore[arg-type]
        "target",
        "work",
        10,
        {"balance": 100, "active_sessions": []},
        {"per_session_cap": 0.3625, "cumulative_cap": 3.625, "spent_before": 0},
        {"bounds": {"cost_buffer_cu": 0.05}},
        1.15,
    )
    assert state["returncode"] is None and state["monitor_failure"]


def test_source_identity_detects_a_clean_different_commit(tmp_path: Path, monkeypatch: Any) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("config", "user.email", "synthetic@example.invalid")
    git("config", "user.name", "Synthetic fixture")
    (tmp_path / "source").write_text("first")
    git("add", "source")
    git("commit", "-m", "synthetic first source")
    monkeypatch.setattr(execution, "ROOT", tmp_path)
    first = execution.source_identity()
    (tmp_path / "source").write_text("second")
    git("add", "source")
    git("commit", "-m", "synthetic changed source")
    second = execution.source_identity()
    assert first["commit"] != second["commit"] and first["tree"] != second["tree"]


def test_verification_exception_keeps_available_inventory(monkeypatch: Any) -> None:
    client = execution.ColabCLI()
    monkeypatch.setattr(
        client,
        "_run",
        lambda *a, **k: subprocess.CompletedProcess([], 0, "saved CLI inventory", ""),
    )

    def broken() -> Any:
        raise RuntimeError("assignment inventory unavailable")

    monkeypatch.setattr(client._timeouts, "_assignment_command", broken)
    assert client.verify_absent("target") is False
    assert client.teardown_receipt["sessions"]["stdout"] == "saved CLI inventory"
    assert client.teardown_receipt["assignments"]["error_type"] == "RuntimeError"


@pytest.mark.parametrize("seconds", [600, 1800, 3600, 7200])
def test_diagnostic_watchdog_uses_600_second_deadline(tmp_path: Path, seconds: int) -> None:
    cli = tmp_path / "colab"
    log = tmp_path / "deadline-calls"
    cli.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$TEST_CALLS"\n')
    cli.chmod(0o755)
    receipt = tmp_path / "deadline-watchdog.json"
    script = """
import runpy, sys
from projects.action.operations import a02_execution

duration = sys.argv[2]

def expired(read, write, error, timeout):
    assert timeout == int(duration)
    return [], [], []

a02_execution.select.select = expired
sys.argv = ["diagnostic", "watchdog", "exact-diagnostic-target", sys.argv[1], duration]
runpy.run_module("projects.action.evaluation.a02_v3_diagnostic_session", run_name="__main__")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(receipt), str(seconds)],
        cwd=execution.ROOT,
        env={
            **os.environ,
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "TEST_CALLS": str(log),
        },
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "READY"
    assert "--auth=oauth2 stop --session exact-diagnostic-target" in log.read_text()
    assert json.loads(receipt.read_bytes())["phase"] == "VERIFY_RETURNED"


def test_diagnostic_watchdog_disarms_after_verified_teardown(tmp_path: Path) -> None:
    from projects.action.evaluation.a02_v3_diagnostic_session import DiagnosticCLI

    client = DiagnosticCLI()
    receipt = tmp_path / "disarm.json"
    watchdog = client.start_watchdog("synthetic-no-provider-target", receipt)
    assert json.loads(receipt.read_bytes())["phase"] == "READY"
    client.finish_watchdog(watchdog, True)
    assert json.loads(receipt.read_bytes())["phase"] == "DISARMED"


@pytest.mark.parametrize("seconds", [3420, 7020, 14220])
def test_real_campaign_watchdog_starts_and_disarms_without_provider_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: int
) -> None:
    cli = tmp_path / "colab"
    calls = tmp_path / "calls"
    cli.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$TEST_CALLS"\nexit 99\n')
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("TEST_CALLS", str(calls))
    client = execution.ColabCLI()
    monkeypatch.setattr(client, "watchdog_seconds", seconds, raising=False)
    receipt = tmp_path / "watchdog.json"
    watchdog = client.start_watchdog("synthetic-campaign-target", receipt)
    assert client.watchdog_alive(watchdog)
    assert json.loads(receipt.read_bytes())["phase"] == "READY"
    client.finish_watchdog(watchdog, True)
    assert json.loads(receipt.read_bytes())["phase"] == "DISARMED"
    assert not calls.exists()


@pytest.mark.parametrize("seconds", ["0", "-1", "7021", "7200", "70200", "nan"])
def test_real_campaign_watchdog_rejects_unapproved_durations(tmp_path: Path, seconds: str) -> None:
    receipt = tmp_path / "watchdog.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "projects.action.operations.a02_v3_execution",
            "watchdog",
            "synthetic",
            str(receipt),
            seconds,
        ],
        input="D",
        capture_output=True,
        text=True,
        cwd=execution.ROOT,
        timeout=20,
    )
    assert result.returncode != 0
    assert "watchdog duration is outside the successor policy" in result.stderr
    assert not receipt.exists()
