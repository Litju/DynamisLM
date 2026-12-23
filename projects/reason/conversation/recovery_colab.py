"""Run owner-authorized RES-960 stages on one Colab T4 through the existing CLI.

One allocation can carry consecutive stages. The worker runs detached on the VM. This controller
polls it with short commands, mirrors each finished file at once and always tears the GPU down.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import os
import re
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
from projects.reason.conversation import recovery_remote as remote
from projects.reason.conversation import recovery_worker as native
from projects.reason.experiment_ledger import publish, read_bytes
from projects.reason.pilot_run import Ledger
from projects.reason.supervision import _outside_repository

MAX_RATE = 1.5
CONTENT = "/content"
REMOTE = "/content/res960"
TOTAL_SECONDS = sum(pilot.MINUTES.values()) * 60
# Time kept back for the last transfer and teardown.
RESERVE_SECONDS = 180
# A short gate review may keep the GPU. Longer review happens after release.
HOLD_SECONDS = 20 * 60
POLL_SECONDS = 20
LOST_PROBES = 12
_SAFE_NAME = re.compile(r"[A-Za-z0-9][\w.-]*")
_START = """
import hashlib, io, json, pathlib, sys, tarfile
root = pathlib.Path({remote!r})
directory = root / {name!r}
if not (directory / 'dispatch.json').is_file():
    raw = b''.join(
        pathlib.Path({content!r}, part).read_bytes() for part in {parts!r}
    )
    if hashlib.sha256(raw).hexdigest() != {sha256!r}:
        raise RuntimeError('dispatch bytes differ')
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw)) as payload:
        payload.extractall(directory, filter='data')
if str(directory) not in sys.path:
    sys.path.insert(0, str(directory))
from projects.reason.conversation import recovery_remote
print({marker!r} + json.dumps({{'pid': recovery_remote.start(directory)}}), flush=True)
"""
_PROBE = """
import json, pathlib, sys
if {directory!r} not in sys.path:
    sys.path.insert(0, {directory!r})
from projects.reason.conversation import recovery_remote
print({marker!r} + json.dumps(recovery_remote.probe(pathlib.Path({directory!r}))), flush=True)
"""
_MARKER = "RES960_RESULT "


def _artifact(root: Path, name: str, ledger: Ledger) -> bytes:
    raw = read_bytes(root / name)
    if not ledger.of("artifact", name=name, sha256=pilot._sha(raw)):
        raise ValueError(f"unregistered artifact: {name}")
    return raw


def _has_checkpoint(root: Path) -> bool:
    return (root / "checkpoint.tar").is_file()


def _complete(root: Path, stage: str) -> bool:
    if stage != "budget" and not (root / "budget.json").is_file():
        return False
    return not any(pilot.missing(root, stage).values()) and (
        stage != "selection" or _has_checkpoint(root)
    )


def _bundle(
    root: Path,
    stage: str,
    ledger: Ledger,
    grant: Path | None,
    checkpoint_on_vm: bool = False,
) -> bytes:
    """Build the inputs of the slots that have no retained reply yet."""
    split = {case.id: case for case in pilot.cases()[stage]}
    if stage != "budget":
        prior = pilot.read_review(root, "budget", read_bytes(root / "budget-verdicts.json"))
        pilot.choose_budget(root, prior)
    needed = pilot.missing(root, stage)
    train = stage == "selection" and not _has_checkpoint(root)
    selected = [job for job in pilot.jobs(stage, pilot._budget(root, stage)) if needed[job.name]]
    if not selected and not train:
        raise ValueError("every registered slot of this stage is already retained")
    files = {
        f"{job.name}.jsonl": b"".join(
            pilot._json(data.prompt(split[key], job.targeted)) for key in needed[job.name]
        )
        for job in selected
    }
    if stage == "selection":
        if grant is None:
            raise ValueError("a live RES-416 grant for the exact TRAIN export is required")
        raw = pilot.admit_train(root, grant)
        if train:
            files["train.jsonl"] = raw
    if stage == "comparison":
        prior = pilot.read_review(root, "selection", read_bytes(root / "selection-verdicts.json"))
        outcome = pilot.selection_gate(root, prior)
        if outcome != {"ready": True}:
            raise ValueError("checkpoint screening did not clear comparison")
    checkpoint = None
    if stage in ("selection", "comparison") and not train:
        raw = _artifact(root, "checkpoint.tar", ledger)
        checkpoint = pilot._sha(raw)
        if not checkpoint_on_vm:
            files["checkpoint.tar"] = raw
    files["dispatch.json"] = pilot._json(
        {
            "stage": stage,
            "jobs": [asdict(job) for job in selected],
            "order": list(split),
            "train": train,
            "checkpoint_sha256": checkpoint,
        }
    )
    for name in ("worker", "recovery_decode", "recovery_worker", "recovery_remote"):
        path = f"projects/reason/conversation/{name}.py"
        files[path] = read_bytes(pilot.ROOT / path)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, raw in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    return buffer.getvalue()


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
    if not 0 < seconds <= TOTAL_SECONDS:
        raise ValueError("watchdog duration is outside RES-960")
    colab.MAX_SESSION_SECONDS = seconds
    colab._run = _colab_read  # type: ignore[assignment]
    receipt.write_bytes(pilot._json({"session": name, "phase": "READY"}))
    colab._watchdog(name, receipt)
    state = json.loads(receipt.read_bytes())
    if state.get("phase") == "VERIFY_RETURNED":
        if state.get("target_absent") is not True and state.get("target_endpoint"):
            try:
                _colab_read(_unassign_command(state["target_endpoint"]), timeout=60)
            except (RuntimeError, ColabCommandError):
                pass  # The rounds below keep verifying and recording.
        watchdog_extra_rounds(name, receipt)
    if json.loads(receipt.read_bytes()).get("phase") == "READY":
        receipt.write_bytes(pilot._json({"session": name, "phase": "DISARMED"}))


def _allowed_seconds(
    snapshot: dict[str, Any], carried: dict[str, Any], ledger: Ledger, requested: int
) -> int:
    """Charge every earlier allocation, then bound this one by time, count and CU."""
    if snapshot["active_assignment_count"] or snapshot["usage_rate_cu_per_hour"]:
        raise ValueError("the exact one-T4 workload requires an idle account")
    allocations = ledger.of("allocation")
    if carried["allocations"] + len(allocations) >= pilot.ALLOCATIONS:
        raise ValueError("the authorized number of allocations is exhausted")
    used = carried["elapsed_seconds"] + sum(r["elapsed_seconds"] for r in ledger.of("released"))
    initial = carried["initial_balance"]
    if initial is None:
        initial = allocations[0]["before"]["balance"] if allocations else snapshot["balance"]
    settled = max(0.0, initial - snapshot["balance"])
    # Settlement can lag, so charge at least the elapsed time at the maximum accepted rate.
    charged = max(settled, used * MAX_RATE / 3600)
    by_units = min(pilot.CU_CEILING - charged, snapshot["balance"]) * 3600 / MAX_RATE
    seconds = int(min(requested, TOTAL_SECONDS - used, by_units))
    if seconds < 15 * 60:
        raise ValueError("the remaining envelope is too small for a useful allocation")
    return seconds


def _call(cli: ColabCLI, name: str, code: str, timeout: int = 90) -> dict[str, Any] | None:
    """Run one short cell. The CLI can exit 0 after a remote exception, so require the marker."""
    with tempfile.TemporaryDirectory() as temporary:
        cell = Path(temporary, "cell.py")
        cell.write_text(code)
        command = ["colab", "--auth=oauth2", "exec", "--session", name, "--file", str(cell)]
        try:
            result = cli._run([*command, "--timeout", str(timeout)], timeout=timeout + 30)
        except ColabCommandError as error:
            print(f"cell transport failed: {error.stderr_tail[-300:]}", flush=True)
            return None
    for line in result.stdout.splitlines():
        if line.startswith(_MARKER):
            try:
                document = json.loads(line.removeprefix(_MARKER))
            except json.JSONDecodeError:
                return None
            return document if isinstance(document, dict) else None
    print(f"cell failed: {(result.stdout + result.stderr)[-800:]}", flush=True)
    return None


def _start(cli: ColabCLI, name: str, directory: str, bundle: bytes) -> None:
    parts = []
    with tempfile.TemporaryDirectory() as temporary:
        for number, begin in enumerate(range(0, len(bundle), remote.CHUNK)):
            part = f"{directory}.part{number:03d}"
            local = Path(temporary, part)
            local.write_bytes(bundle[begin : begin + remote.CHUNK])
            for _ in range(3):
                try:
                    if cli.upload(name, local, f"{CONTENT}/{part}"):
                        break
                except ColabCommandError:
                    continue
            else:
                raise RuntimeError("payload transfer failed")
            parts.append(part)
    code = _START.format(
        content=CONTENT,
        remote=REMOTE,
        name=directory,
        parts=parts,
        sha256=hashlib.sha256(bundle).hexdigest(),
        marker=_MARKER,
    )
    # The remote start is idempotent, so a lost reply cannot launch a second worker.
    if not any(_call(cli, name, code) for _ in range(3)):
        raise RuntimeError("remote worker did not start")


def _mirror(cli: ColabCLI, name: str, directory: str, files: dict[str, str], live: Path) -> bool:
    """Copy each remote file whose digest is new. Return whether every file is now local."""
    current = True
    for filename, expected in sorted(files.items()):
        if not _SAFE_NAME.fullmatch(filename):
            raise RuntimeError("unexpected remote filename")
        local = live / filename
        if local.is_file() and pilot._sha(local.read_bytes()) == expected:
            continue
        folder = "" if filename == "worker.log" else "output/"
        pending = live / f".{filename}.pending"
        try:
            received = cli.download(name, f"{REMOTE}/{directory}/{folder}{filename}", pending)
        except ColabCommandError:
            received = False
        # A file that grew after the probe is fetched again on the next poll.
        if received and pilot._sha(pending.read_bytes()) == expected:
            pending.replace(local)
        else:
            pending.unlink(missing_ok=True)
            current = False
    return current


def _follow(
    cli: ColabCLI, name: str, directory: str, live: Path, deadline: float, watchdog: Any
) -> dict[str, Any]:
    code = _PROBE.format(directory=f"{REMOTE}/{directory}", marker=_MARKER)
    outcome: dict[str, Any] = {"returncode": None, "reason": "deadline"}
    lost = settling = 0
    shown = ""
    while time.monotonic() < deadline:
        if not cli.watchdog_alive(watchdog):
            return {**outcome, "reason": "watchdog ended"}
        report = _call(cli, name, code)
        if report is None:
            lost += 1
            if lost >= LOST_PROBES:
                return {**outcome, "reason": "runtime unreachable"}
        else:
            lost = 0
            current = _mirror(cli, name, directory, report["files"], live)
            tail = report["log_tail"].rstrip().rsplit("\n", 1)[-1][-200:]
            if tail != shown:
                shown = tail
                print(f"[{directory}] {tail}", flush=True)
            if not report["running"]:
                settling += 1
                if current or settling >= 5:
                    return {
                        "returncode": report["returncode"],
                        "reason": "exited" if current else "transfer incomplete",
                    }
        time.sleep(POLL_SECONDS)
    return outcome


def _collect(root: Path, ledger: Ledger, stage: str, attempt: int) -> None:
    """Register mirrored bytes. Safe to repeat after an interrupted controller."""
    live = root / "live" / f"{stage}.{attempt}"
    names = {job.name for job in pilot.jobs(stage, max(native.BUDGETS))}
    label = stage if not attempt else f"{stage}.r{attempt}"
    retained: list[tuple[str, bytes]] = []
    for path in sorted(live.glob("[!.]*")) if live.is_dir() else []:
        raw = read_bytes(path)
        if path.suffix == ".jsonl" and path.stem in names:
            retained.append((pilot.output_name(path.stem, attempt), raw))
        elif ".part" not in path.name:
            retained.append((f"{label}-{path.name}", raw))
    manifest = live / "checkpoint.json"
    if manifest.is_file() and not _has_checkpoint(root):
        expected = json.loads(manifest.read_bytes())
        parts = [live / name for name in expected["parts"]]
        if all(part.is_file() for part in parts):
            raw = b"".join(part.read_bytes() for part in parts)
            if pilot._sha(raw) != expected["sha256"]:
                raise ValueError("checkpoint parts differ from the remote artifact")
            retained.append(("checkpoint.tar", raw))
    for name, raw in retained:
        publish(root / name, raw)
        if not ledger.of("artifact", name=name):
            ledger.append("artifact", name=name, sha256=pilot._sha(raw), stage=stage)


def _reconcile(root: Path, ledger: Ledger, snapshot: dict[str, Any]) -> None:
    """Close work a dead controller left open. The account must already be idle."""
    open_dispatches = ledger.of("dispatch")[len(ledger.of("collected")) :]
    open_allocations = ledger.of("allocation")[len(ledger.of("released")) :]
    if not open_dispatches and not open_allocations:
        return
    if snapshot["active_assignment_count"]:
        raise ValueError("an earlier allocation is still active")
    for item in open_dispatches:
        _collect(root, ledger, item["stage"], item["attempt"])
        ledger.append(
            "collected", stage=item["stage"], attempt=item["attempt"], reason="controller lost"
        )
    for item in open_allocations:
        # The real end is unknown, so charge the whole reservation.
        ledger.append(
            "released",
            session=item["session"],
            verified=True,
            after=snapshot,
            elapsed_seconds=float(item["seconds"]),
            reconciled=True,
        )


def _wait_for_gate(root: Path, stage: str, following: str, deadline: float) -> bool:
    """Keep the GPU only while the decision that opens the next stage is being reviewed."""
    limit = min(time.monotonic() + HOLD_SECONDS, deadline - 10 * 60)
    print(f"HOLD {stage} -> {following}: waiting for {root / f'{stage}-verdicts.json'}", flush=True)
    print(f"To release the GPU now: touch {root / f'{stage}-release'}", flush=True)
    while time.monotonic() < limit:
        if (root / f"{stage}-release").exists():
            return False
        if (root / f"{stage}-verdicts.json").is_file():
            return True
        time.sleep(5)
    return False


def _authorized(root: Path, approved_plan: str, authorization: str) -> dict[str, Any]:
    raw = read_bytes(root / "plan.json")
    if approved_plan != pilot._sha(raw) or not authorization.strip():
        raise ValueError("dispatch requires the owner's authorization for these exact plan bytes")
    manifest: dict[str, Any] = json.loads(raw)
    live = subprocess.check_output(["git", "status", "--porcelain"], cwd=pilot.ROOT, text=True)
    if (
        live
        or manifest["source_sha256"] != pilot.source_binding()
        or not pilot.only_admission_changed(manifest["source_head"])
        or manifest["run_binding"] != pilot._sha(str(root.resolve()).encode())
    ):
        raise ValueError("dispatch requires the frozen clean reviewed source")
    return manifest


def dispatch(
    root: Path,
    stages: tuple[str, ...],
    approved_plan: str,
    authorization: str,
    grant: Path | None,
    minutes: int | None = None,
) -> None:
    """Run consecutive stages in one allocation. A completed slot is never requested again."""
    manifest = _authorized(root, approved_plan, authorization)
    lock = os.open(root / ".lock", os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _allocate(root, stages, manifest, approved_plan, authorization, grant, minutes)
    finally:
        os.close(lock)


def _allocate(
    root: Path,
    stages: tuple[str, ...],
    manifest: dict[str, Any],
    approved_plan: str,
    authorization: str,
    grant: Path | None,
    minutes: int | None,
) -> None:
    ledger = Ledger(root / "ledger.jsonl", atomic=True)
    sequence = list(pilot.MINUTES)
    first = sequence.index(stages[0])
    if stages != tuple(sequence[first : first + len(stages)]):
        raise ValueError("stages must be consecutive and in registered order")
    before = _snapshot()
    _reconcile(root, ledger, before)
    if not all(_complete(root, stage) for stage in sequence[:first]) or _complete(root, stages[0]):
        raise ValueError("earlier work is missing or this stage is already complete")
    if any(
        item["plan"] != approved_plan or item["authorization"] != authorization
        for item in ledger.of("allocation")
    ):
        raise ValueError("this run belongs to another plan or authorization")
    bundle = _bundle(root, stages[0], ledger, grant)
    requested = minutes if minutes is not None else sum(pilot.MINUTES[s] for s in stages)
    seconds = _allowed_seconds(before, manifest["carried"], ledger, requested * 60)
    cli = ColabCLI()
    cli._run = _colab_read
    cli.watchdog_module = "projects.reason.conversation.recovery_colab"  # type: ignore[attr-defined]
    cli.watchdog_seconds = seconds  # type: ignore[attr-defined]
    number = manifest["carried"]["allocations"] + len(ledger.of("allocation")) + 1
    name = f"res960-{number}-{approved_plan[:8]}"
    watch_dir = root / f"allocation-{number}"
    watch_dir.mkdir(mode=0o700, exist_ok=True)
    receipt = watch_dir / "receipt.json"
    ledger.append(
        "allocation",
        number=number,
        stages=list(stages),
        plan=approved_plan,
        authorization=authorization,
        session=name,
        seconds=seconds,
        before=before,
    )
    started = time.monotonic()
    deadline = started + seconds - RESERVE_SECONDS
    watchdog = None
    absent = succeeded = False
    try:
        watchdog = cli.start_watchdog(name, receipt)
        _verify_allocation(cli, name, watch_dir, ledger)
        succeeded = _run_stages(cli, name, root, stages, ledger, grant, bundle, deadline, watchdog)
    finally:
        try:
            # Without a watchdog no allocation was requested.
            absent = watchdog is None or _teardown(cli, name, watch_dir, ledger)
        finally:
            if watchdog is not None:
                cli.finish_watchdog(watchdog, absent)
            after = _settled_snapshot() if absent else None
            elapsed = time.monotonic() - started
            ledger.append(
                "released",
                session=name,
                verified=absent,
                after=after,
                # An unverified end is charged at least the whole reservation.
                elapsed_seconds=round(elapsed if absent else max(elapsed, seconds), 3),
            )
    if not succeeded or after is None or after["active_assignment_count"]:
        raise RuntimeError("allocation ended before its registered stages; inspect the ledger")


def _settled_snapshot() -> dict[str, Any] | None:
    for attempt in range(3):
        if attempt:
            time.sleep(5)
        try:
            return _snapshot()
        except (RuntimeError, ValueError, ColabCommandError) as error:
            print(f"inventory read failed: {type(error).__name__}", flush=True)
    return None


def _snapshot_after_new() -> dict[str, Any]:
    """The usage page can lag a new assignment. A failed read must not cost an allocation."""
    current: dict[str, Any] | None = None
    for _ in range(3):
        current = _settled_snapshot()
        if current and current["active_assignment_count"] and current["usage_rate_cu_per_hour"]:
            return current
        time.sleep(5)
    if current is None:
        raise RuntimeError("inventory after allocation could not be read")
    return current


def _bind(cli: ColabCLI, watch_dir: Path) -> None:
    if cli.target_endpoint:
        publish(watch_dir / "control.json", pilot._json({"target_endpoint": cli.target_endpoint}))


def _verify_allocation(cli: ColabCLI, name: str, watch_dir: Path, ledger: Ledger) -> None:
    created = cli.new(name)
    hardware = cli.hardware(name)
    _bind(cli, watch_dir)
    if not created or hardware != "T4" or not cli.target_endpoint:
        raise RuntimeError("exact T4 allocation did not verify")
    current = _snapshot_after_new()
    if (
        current["active_assignment_count"] != 1
        or not 0 < current["usage_rate_cu_per_hour"] <= MAX_RATE
        or {session["name"] for session in current["active_sessions"]} != {name}
    ):
        raise RuntimeError("unexpected T4 inventory or rate")
    ledger.append("assigned", session=name, receipt=current)


def _unassign_command(endpoint: str) -> list[str]:
    source = "import sys; from colab_cli.common import State; State().client.unassign(sys.argv[1])"
    return [colab._colab_python(), "-c", source, endpoint]


def _absent(cli: ColabCLI, name: str) -> bool:
    try:
        return cli.verify_absent(name)
    except (RuntimeError, ValueError, ColabCommandError) as error:
        print(f"absence not verified: {type(error).__name__}", flush=True)
        return False


def _teardown(cli: ColabCLI, name: str, watch_dir: Path, ledger: Ledger) -> bool:
    """Stop by name, then by endpoint: the CLI can forget a name while its VM keeps running."""
    absent = False
    try:
        if not cli.target_endpoint:
            cli.hardware(name)
            _bind(cli, watch_dir)
    finally:
        try:
            try:
                cli.stop(name)
            except ColabCommandError:
                print("stop by name failed", flush=True)
            if cli.target_endpoint:
                absent = _absent(cli, name)
                for _ in range(3):
                    if absent:
                        break
                    try:
                        cli._run(_unassign_command(cli.target_endpoint), timeout=60)
                    except ColabCommandError:
                        print("stop by endpoint failed", flush=True)
                    absent = _absent(cli, name)
            else:
                # No endpoint was ever visible. The account was idle before this request, so any
                # assignment now could be an unnamed VM of ours. It could also be a notebook the
                # owner just opened, so report it instead of stopping it.
                settled = _settled_snapshot()
                absent = settled is not None and not settled["active_assignment_count"]
                if not absent:
                    print("ALERT: an unbound Colab assignment may be running", flush=True)
        finally:
            ledger.append(
                "teardown",
                session=name,
                absent=absent,
                receipt=getattr(cli, "teardown_receipt", {}),
            )
    return absent


def _run_stages(
    cli: ColabCLI,
    name: str,
    root: Path,
    stages: tuple[str, ...],
    ledger: Ledger,
    grant: Path | None,
    bundle: bytes,
    deadline: float,
    watchdog: Any,
) -> bool:
    trained_here = False
    for position, stage in enumerate(stages):
        if position:
            if not _wait_for_gate(root, stages[position - 1], stage, deadline):
                print(f"gate to {stage} not opened; releasing the GPU", flush=True)
                return False
            bundle = _bundle(root, stage, ledger, grant, checkpoint_on_vm=trained_here)
        attempt = len(ledger.of("dispatch", stage=stage))
        directory = f"{stage}-{attempt}"
        live = root / "live" / f"{stage}.{attempt}"
        live.mkdir(mode=0o700, parents=True)
        ledger.append(
            "dispatch",
            stage=stage,
            attempt=attempt,
            session=name,
            payload_sha256=pilot._sha(bundle),
        )
        outcome: dict[str, Any] = {"returncode": None, "reason": "not started"}
        try:
            _start(cli, name, directory, bundle)
            outcome = _follow(cli, name, directory, live, deadline, watchdog)
        finally:
            _collect(root, ledger, stage, attempt)
            ledger.append("collected", stage=stage, attempt=attempt, **outcome)
        print(f"{stage}: {outcome}", flush=True)
        if outcome["returncode"] != 0 or not _complete(root, stage):
            return False
        trained_here |= stage == "selection" and attempt == 0
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stages", nargs="+", choices=pilot.MINUTES)
    parser.add_argument("--approved-plan-sha256", required=True)
    parser.add_argument("--owner-authorization", required=True)
    parser.add_argument("--training-grant", type=Path)
    parser.add_argument("--minutes", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    _outside_repository(root, pilot.ROOT)
    dispatch(
        root,
        tuple(args.stages),
        args.approved_plan_sha256,
        args.owner_authorization,
        args.training_grant,
        args.minutes,
    )


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "watchdog":
        _watchdog(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
    else:
        main()
