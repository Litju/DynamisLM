"""Dispatch one owner-authorized RES-960 stage through the existing Colab CLI."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from threading import Event
from typing import Any

from projects.action.operations import a02_execution as colab
from projects.action.operations.a02_dev_execution import ColabCommandError, _run_colab
from projects.action.operations.a02_v3_execution import ColabCLI, watchdog_extra_rounds
from projects.reason.conversation import recovery_curriculum as data
from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.experiment_ledger import publish, read_bytes
from projects.reason.pilot_run import Ledger
from projects.reason.supervision import _outside_repository

MAX_RATE = 1.5
_BOOT = """
import hashlib, os, pathlib, subprocess, sys, tarfile
bundle = pathlib.Path('/content/res960-dispatch.tar')
if hashlib.sha256(bundle.read_bytes()).hexdigest() != os.environ['RES960_PAYLOAD_SHA256']:
    raise RuntimeError('dispatch bytes differ')
work = pathlib.Path('/content/res960')
work.mkdir()
with tarfile.open(bundle) as payload:
    payload.extractall(work, filter='data')
subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(work / '.venv')], check=True)
python = str(work / '.venv/bin/python')
# Colab's system Python can lack ensurepip. Seed only the isolated environment.
subprocess.run(
    [sys.executable, '-m', 'pip', '--python', python, 'install',
     '--disable-pip-version-check', '--no-deps', 'pip==25.3'],
    check=True,
)
subprocess.run(
    [python, '-m', 'pip', 'install', '--index-url',
     'https://download.pytorch.org/whl/cu126', 'torch==2.7.1'],
    check=True,
)
subprocess.run(
    [python, '-m', 'projects.reason.conversation.recovery_remote', str(work)],
    cwd=work, check=True,
)
"""


def _artifact(root: Path, name: str, ledger: Ledger) -> bytes:
    raw = read_bytes(root / name)
    if not ledger.of("artifact", name=name, sha256=pilot._sha(raw)):
        raise ValueError(f"unregistered artifact: {name}")
    return raw


def _bundle(
    root: Path,
    stage: str,
    ledger: Ledger,
    grant: Path | None,
) -> tuple[bytes, tuple[str, ...]]:
    split = pilot.cases()[stage]
    if stage != "budget":
        prior = pilot.read_review(root, "budget", read_bytes(root / "budget-verdicts.json"))
        pilot.choose_budget(root, prior)
    jobs = pilot.jobs(stage, pilot._budget(root, stage))
    files = {
        f"{job.name}.jsonl": b"".join(
            pilot._json(data.prompt(case, job.targeted)) for case in split
        )
        for job in jobs
    }
    files["dispatch.json"] = pilot._json({"stage": stage, "jobs": [asdict(job) for job in jobs]})
    results = ["runtime.json", "snapshot.json", "finished.json", *(f"{j.name}.jsonl" for j in jobs)]
    if stage == "selection":
        if grant is None:
            raise ValueError("a live RES-416 grant for the exact TRAIN export is required")
        files["train.jsonl"] = pilot.admit_train(root, grant)
        results.append("checkpoint.tar")
    if stage == "comparison":
        prior = pilot.read_review(root, "selection", read_bytes(root / "selection-verdicts.json"))
        outcome = pilot.selection_gate(root, prior)
        if outcome != {"ready": True}:
            raise ValueError("checkpoint screening did not clear comparison")
        files["checkpoint.tar"] = _artifact(root, "checkpoint.tar", ledger)
    for name in ("worker", "recovery_worker", "recovery_remote"):
        path = f"projects/reason/conversation/{name}.py"
        files[path] = read_bytes(pilot.ROOT / path)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, raw in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    return buffer.getvalue(), tuple(results)


def _colab_read(
    command: list[str], *, timeout: int, cancel_exec: Event | None = None
) -> subprocess.CompletedProcess[str]:
    result = _run_colab(command, timeout=timeout, cancel_exec=cancel_exec)
    reads = (["colab", "--auth=oauth2", "sessions"], ["colab", "--auth=oauth2", "usage"])
    if (command in reads or command == colab._assignment_command()) and result.returncode == 0:
        # CLI 0.8 can emit these keyring diagnostics before a successful provider response.
        # The provider JSON, CLI identity of the allocation, and complete inventory still verify.
        prefixes = (
            "Failed to load token from keyring: No recommended backend was available.",
            "Warning: Could not read the OAuth token from the OS keyring (No recommended backend",
            "Failed to save token to keyring: No recommended backend was available.",
            "Warning: Could not save the OAuth token to the OS keyring (No recommended backend",
        )
        result.stderr = "\n".join(
            line for line in result.stderr.splitlines() if not line.startswith(prefixes)
        )
    return result


def _snapshot() -> dict[str, Any]:
    usage = _colab_read(["colab", "--auth=oauth2", "usage"], timeout=30)
    sessions = _colab_read(["colab", "--auth=oauth2", "sessions"], timeout=30)
    provider = _colab_read(colab._assignment_command(), timeout=30)
    if any(proc.returncode or proc.stderr for proc in (usage, sessions, provider)):
        raise RuntimeError("authenticated Colab accounting or inventory could not be verified")
    balance, rate, count = colab._parse_current_usage(usage.stdout)
    rows = colab._session_rows(sessions.stdout)
    assignments = colab._parse_assignments(provider.stdout)
    if count != len(assignments) or {item[1] for item in rows} != {
        item["endpoint"] for item in assignments
    }:
        raise RuntimeError("Colab CLI and provider assignment inventory disagree")
    return {
        "balance": balance,
        "usage_rate_cu_per_hour": rate,
        "active_assignment_count": count,
        "active_sessions": [
            {"name": name, "endpoint": endpoint, "hardware": hardware}
            for name, endpoint, hardware in rows
        ],
        "provider_assignments": assignments,
    }


def _watchdog(name: str, receipt: Path, seconds: int) -> None:
    if seconds not in {minutes * 60 for minutes in pilot.MINUTES.values()}:
        raise ValueError("watchdog duration is outside RES-960")
    colab.MAX_SESSION_SECONDS = seconds
    colab._run = _colab_read  # type: ignore[assignment]
    receipt.write_bytes(pilot._json({"session": name, "phase": "READY"}))
    colab._watchdog(name, receipt)
    if json.loads(receipt.read_bytes()).get("phase") == "VERIFY_RETURNED":
        watchdog_extra_rounds(name, receipt)
    if json.loads(receipt.read_bytes()).get("phase") == "READY":
        receipt.write_bytes(pilot._json({"session": name, "phase": "DISARMED"}))


def _verify_preflight(snapshot: dict[str, Any], prior: list[dict[str, Any]], stage: str) -> None:
    if snapshot["active_assignment_count"] or snapshot["usage_rate_cu_per_hour"]:
        raise ValueError("the exact one-T4 workload requires an idle account")
    baseline = prior[0]["before"]["balance"] if prior else snapshot["balance"]
    elapsed_reservation = sum(item["minutes"] for item in prior)
    settled = max(0, baseline - snapshot["balance"])
    upper = max(settled, elapsed_reservation * MAX_RATE / 60)
    if upper + pilot.MINUTES[stage] * MAX_RATE / 60 > pilot.CU_CEILING:
        raise ValueError("the stage exceeds the remaining bounded compute envelope")
    if snapshot["balance"] < pilot.MINUTES[stage] * MAX_RATE / 60:
        raise ValueError("insufficient existing compute units")


def _retrieve(
    cli: ColabCLI,
    name: str,
    root: Path,
    paths: tuple[str, ...],
    ledger: Ledger,
    stage: str,
) -> set[str]:
    downloaded = set()
    with tempfile.TemporaryDirectory() as temporary:
        for filename in paths:
            path = Path(temporary, filename)
            try:
                recovered = cli.download(name, f"/content/res960/output/{filename}", path)
            except ColabCommandError:
                recovered = False
            if recovered:
                raw = read_bytes(path)
                retained = (
                    f"{stage}-{filename}"
                    if filename
                    in (
                        "runtime.json",
                        "snapshot.json",
                        "finished.json",
                    )
                    else filename
                )
                publish(root / retained, raw)
                ledger.append("artifact", name=retained, sha256=pilot._sha(raw))
                downloaded.add(filename)
    return downloaded


def dispatch(
    root: Path, stage: str, approved_plan: str, authorization: str, grant: Path | None
) -> None:
    """No automatic restarts. Teardown and interrupted dispatches stay in the ledger."""
    if approved_plan != pilot._sha(read_bytes(root / "plan.json")) or not authorization.strip():
        raise ValueError("dispatch requires the owner's authorization for these exact plan bytes")
    manifest = json.loads(read_bytes(root / "plan.json"))
    live = subprocess.check_output(["git", "status", "--porcelain"], cwd=pilot.ROOT, text=True)
    if (
        live
        or manifest["source_sha256"] != pilot.source_binding()
        or manifest["source_head"] != pilot.source_head()
        or manifest["run_binding"] != pilot._sha(str(root.resolve()).encode())
    ):
        raise ValueError("dispatch requires the frozen clean reviewed source")
    lock = os.open(root / ".lock", os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _dispatch(root, stage, approved_plan, authorization, grant)
    finally:
        os.close(lock)


def _dispatch(
    root: Path,
    stage: str,
    approved_plan: str,
    authorization: str,
    grant: Path | None,
) -> None:
    ledger = Ledger(root / "ledger.jsonl", atomic=True)
    sequence = list(pilot.MINUTES)
    number = sequence.index(stage)
    prior = ledger.of("dispatch")
    if (
        [item["stage"] for item in prior] != sequence[:number]
        or any(
            item["plan"] != approved_plan or item["authorization"] != authorization
            for item in prior
        )
        or [item["stage"] for item in ledger.of("finished") if item["success"]] != sequence[:number]
    ):
        raise ValueError("earlier work is missing, interrupted or already dispatched")
    bundle, outputs = _bundle(root, stage, ledger, grant)
    before = _snapshot()
    _verify_preflight(before, prior, stage)
    cli = ColabCLI()
    cli._run = _colab_read
    cli.watchdog_module = "projects.reason.conversation.recovery_colab"  # type: ignore[attr-defined]
    cli.watchdog_seconds = pilot.MINUTES[stage] * 60  # type: ignore[attr-defined]
    name = f"res960-{stage}-{approved_plan[:8]}"
    watch_dir = root / f"{stage}-watchdog"
    watch_dir.mkdir(mode=0o700)
    receipt = watch_dir / "receipt.json"
    ledger.append(
        "dispatch",
        stage=stage,
        plan=approved_plan,
        authorization=authorization,
        session=name,
        minutes=pilot.MINUTES[stage],
        before=before,
        payload_sha256=pilot._sha(bundle),
    )
    started = time.monotonic()
    watchdog = cli.start_watchdog(name, receipt)
    allocated = success = False
    try:
        allocated = True
        created = cli.new(name)
        hardware = cli.hardware(name)
        if cli.target_endpoint:
            publish(
                watch_dir / "control.json", pilot._json({"target_endpoint": cli.target_endpoint})
            )
        if not created or hardware != "T4" or not cli.target_endpoint:
            raise RuntimeError("exact T4 allocation did not verify")
        current = _snapshot()
        if (
            current["active_assignment_count"] != 1
            or not 0 < current["usage_rate_cu_per_hour"] <= MAX_RATE
            or {session["name"] for session in current["active_sessions"]} != {name}
        ):
            raise RuntimeError("unexpected T4 inventory or rate")
        ledger.append("assigned", stage=stage, receipt=current)
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory, "dispatch.tar")
            payload.write_bytes(bundle)
            boot = Path(directory, "boot.py")
            boot.write_text(_BOOT)
            if not cli.upload(name, payload, "/content/res960-dispatch.tar"):
                raise RuntimeError("payload transfer failed")
            remaining = int(pilot.MINUTES[stage] * 60 - (time.monotonic() - started)) - 90
            if remaining <= 0 or not cli.watchdog_alive(watchdog):
                raise RuntimeError("no time left to dispatch and retrieve")
            try:
                process = cli._run(
                    [
                        "colab",
                        "--auth=oauth2",
                        "exec",
                        "--session",
                        name,
                        "--file",
                        str(boot),
                        "--env",
                        "RES960_PAYLOAD_SHA256=" + hashlib.sha256(bundle).hexdigest(),
                        "--timeout",
                        str(remaining),
                    ],
                    timeout=remaining,
                )
                transport = {
                    "returncode": process.returncode,
                    "stdout": process.stdout,
                    "stderr": process.stderr,
                }
            except ColabCommandError as error:
                transport = {
                    "returncode": None,
                    "timed_out": error.timed_out,
                    "stdout": error.stdout_tail,
                    "stderr": error.stderr_tail,
                }
            publish(root / f"{stage}-transport.json", pilot._json(transport))
            downloaded = _retrieve(cli, name, root, outputs, ledger, stage)
            success = transport["returncode"] == 0 and downloaded == set(outputs)

    finally:
        absent = False
        try:
            if allocated:
                try:
                    if not cli.target_endpoint:
                        cli.hardware(name)
                        if cli.target_endpoint:
                            publish(
                                watch_dir / "control.json",
                                pilot._json(
                                    {
                                        "target_endpoint": cli.target_endpoint,
                                    }
                                ),
                            )
                finally:
                    try:
                        cli.stop(name)
                    finally:
                        if cli.target_endpoint:
                            absent = cli.verify_absent(name)
        finally:
            ledger.append(
                "teardown",
                stage=stage,
                absent=absent,
                receipt=getattr(cli, "teardown_receipt", {}),
            )
            cli.finish_watchdog(watchdog, absent)
    after = _snapshot() if absent else None
    initial_balance = prior[0]["before"]["balance"] if prior else before["balance"]
    success = bool(
        success
        and absent
        and after
        and not after["active_assignment_count"]
        and initial_balance - after["balance"] <= pilot.CU_CEILING
    )
    ledger.append(
        "finished",
        stage=stage,
        success=success,
        after=after,
        elapsed_seconds=round(time.monotonic() - started, 3),
    )
    if not success:
        raise RuntimeError("stage failed or teardown is unverified; do not redispatch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=pilot.MINUTES)
    parser.add_argument("--approved-plan-sha256", required=True)
    parser.add_argument("--owner-authorization", required=True)
    parser.add_argument("--training-grant", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    _outside_repository(root, pilot.ROOT)
    dispatch(
        root, args.stage, args.approved_plan_sha256, args.owner_authorization, args.training_grant
    )


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "watchdog":
        _watchdog(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
    else:
        main()
