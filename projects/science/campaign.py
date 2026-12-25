"""RES-1029/1030 campaign controller: at most three sequential T4 allocations on one ledger.

Every allocation is charged to the same durable ledger, whatever its outcome. The transport, the
watchdog and the teardown are the reviewed RES-960 ones. A stage directory is created exclusively,
so a completed or failed dispatch can never be repeated silently.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from projects.action.operations.a02_dev_execution import ColabCommandError
from projects.action.operations.a02_v3_execution import ColabCLI
from projects.reason.conversation import recovery_colab as transport
from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.conversation import recovery_remote as remote
from projects.reason.experiment_ledger import publish, read_bytes
from projects.reason.pilot_run import Ledger
from projects.reason.supervision import _outside_repository
from projects.science import b2_corpus

ROOT = pilot.ROOT
MAX_CU = 15.0
MAX_SECONDS = 600 * 60
MAX_ALLOCATIONS = 3
# Transfer and normal release happen before the independent watchdog fires.
RELEASE_SECONDS = 6 * 60
WATCHDOG_STOP = 5 * 60
MIN_USEFUL = 20 * 60
AUTHORIZATION = (
    "Owner mission DYNAMISLM_SCIENCE_SPLIT_CORRECTION_AND_EXECUTION, 2026-12-24: 15 cumulative "
    "existing CU, 600 aggregate GPU minutes, 3 sequential allocations, 1 concurrent, no purchase"
)
SHARED = tuple(
    f"projects/reason/conversation/{name}.py"
    for name in ("worker", "recovery_worker", "recovery_decode", "recovery_remote")
)
MODULES = {
    "projects.science.teacher_remote": (
        *SHARED,
        "projects/science/teacher_remote.py",
        "projects/science/teacher_prompts.py",
    ),
}
_START = """
import hashlib, io, json, pathlib, sys, tarfile
directory = pathlib.Path({remote!r}) / {name!r}
if not (directory / 'dispatch.json').is_file():
    raw = b''.join(pathlib.Path({content!r}, part).read_bytes() for part in {parts!r})
    if hashlib.sha256(raw).hexdigest() != {sha256!r}:
        raise RuntimeError('dispatch bytes differ')
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw)) as payload:
        payload.extractall(directory, filter='data')
if str(directory) not in sys.path:
    sys.path.insert(0, str(directory))
from importlib import import_module
worker = import_module({module!r})
print({marker!r} + json.dumps({{'pid': worker.start(directory)}}), flush=True)
"""


def bundle(module: str, files: Mapping[str, bytes]) -> bytes:
    """A deterministic archive of the exact worker sources and stage inputs."""
    members = {name: read_bytes(ROOT / name) for name in MODULES[module]}
    if set(members) & set(files) or "dispatch.json" not in files:
        raise ValueError("a dispatch needs its request and must not replace worker sources")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, raw in sorted((members | dict(files)).items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    return buffer.getvalue()


def spent(ledger: Ledger, balance: float | None = None) -> dict[str, float]:
    """Charge every allocation: the larger of settled drop and elapsed time at the top rate."""
    allocations, released = ledger.of("allocation"), ledger.of("released")
    if len(allocations) != len(released):
        raise ValueError("an earlier allocation has no release record")
    seconds = sum(r["elapsed_seconds"] for r in released)
    metered = sum(r["elapsed_seconds"] * r["rate"] / 3600 for r in released)
    settled = 0.0
    if allocations and balance is not None:
        settled = max(0.0, allocations[0]["before"]["balance"] - balance)
    return {"allocations": len(allocations), "seconds": seconds, "cu": max(metered, settled)}


def allowance(used: Mapping[str, float], minutes: int) -> int:
    """Seconds this allocation may be held, bounded by count, time and CU at the top rate."""
    if used["allocations"] >= MAX_ALLOCATIONS:
        raise ValueError("the authorized number of allocations is exhausted")
    by_units = (MAX_CU - used["cu"]) * 3600 / transport.MAX_RATE
    seconds = int(min(minutes * 60, MAX_SECONDS - used["seconds"], by_units))
    if seconds < MIN_USEFUL:
        raise ValueError("the remaining envelope is too small for a useful allocation")
    return seconds


def _start(cli: ColabCLI, name: str, directory: str, module: str, raw: bytes) -> None:
    parts = []
    with tempfile.TemporaryDirectory() as temporary:
        for number, begin in enumerate(range(0, len(raw), remote.CHUNK)):
            part = f"{directory}.part{number:03d}"
            local = Path(temporary, part)
            local.write_bytes(raw[begin : begin + remote.CHUNK])
            for _ in range(3):
                try:
                    if cli.upload(name, local, f"{transport.CONTENT}/{part}"):
                        break
                except ColabCommandError:
                    continue
            else:
                raise RuntimeError("payload transfer failed")
            parts.append(part)
    code = _START.format(
        content=transport.CONTENT,
        remote=transport.REMOTE,
        name=directory,
        parts=parts,
        sha256=b2_corpus.sha256(raw),
        module=module,
        marker=transport._MARKER,
    )
    # The remote start is idempotent, so a lost reply cannot launch a second worker.
    if not any(transport._call(cli, name, code) for _ in range(3)):
        raise RuntimeError("remote worker did not start")


def dispatch(root: Path, stage: str, module: str, raw: bytes, expected: str, minutes: int) -> Path:
    """Spend one allocation on one frozen bundle. Always collects, releases and records."""
    _outside_repository(root, ROOT)
    if b2_corpus.sha256(raw) != expected:
        raise ValueError("bundle differs from the reviewed digest")
    ledger = Ledger(root / "ledger.jsonl", atomic=True)
    before = transport._snapshot()
    if (
        before["active_assignment_count"]
        or before["usage_rate_cu_per_hour"]
        or before["provider_assignments"]
    ):
        raise ValueError("require an idle account")
    hold = allowance(spent(ledger, before["balance"]), minutes)
    if before["balance"] < hold / 3600 * transport.MAX_RATE:
        raise ValueError("existing units do not cover the allocation; purchases are prohibited")
    home = root / stage
    home.mkdir(mode=0o700)
    live = home / "live"
    live.mkdir(mode=0o700)
    publish(home / "dispatch.tar", raw)
    name = f"res1029-{stage}-{expected[:6]}"
    cli = ColabCLI()
    cli._run = transport._colab_read
    cli.watchdog_module = "projects.science.campaign"  # type: ignore[attr-defined]
    cli.watchdog_seconds = hold - WATCHDOG_STOP  # type: ignore[attr-defined]
    ledger.append(
        "allocation",
        stage=stage,
        session=name,
        before=before,
        payload_sha256=expected,
        hold_seconds=hold,
        authorization=AUTHORIZATION,
    )
    start, wall = time.monotonic(), time.time()
    absent, after, rate = False, None, transport.MAX_RATE
    outcome: dict[str, Any] = {"returncode": None, "reason": "not started"}
    watchdog = None
    try:
        watchdog = cli.start_watchdog(name, home / "receipt.json")
        transport._verify_allocation(cli, name, home, ledger)
        rate = ledger.of("assigned")[-1]["receipt"]["usage_rate_cu_per_hour"]
        deadline = start + hold - WATCHDOG_STOP - RELEASE_SECONDS
        if not cli.watchdog_alive(watchdog) or time.monotonic() >= deadline:
            raise RuntimeError("unsafe startup")
        _start(cli, name, stage, module, raw)
        outcome = transport._follow(cli, name, stage, live, deadline, watchdog)
    finally:
        try:
            absent = transport._teardown(cli, name, home, ledger)
        finally:
            try:
                if watchdog is not None:
                    cli.finish_watchdog(watchdog, absent)
            finally:
                for path in sorted(live.glob("[!.]*")):
                    data = read_bytes(path)
                    publish(home / path.name, data)
                    ledger.append(
                        "artifact", stage=stage, name=path.name, sha256=b2_corpus.sha256(data)
                    )
                after = transport._settled_snapshot() if absent else None
                ledger.append(
                    "released",
                    stage=stage,
                    session=name,
                    verified=absent,
                    after=after,
                    rate=rate,
                    outcome=outcome,
                    # Host sleep stops the monotonic clock but not the billing. An unverified
                    # release may still be running, so it is charged its whole hold.
                    elapsed_seconds=round(
                        max(
                            time.monotonic() - start,
                            time.time() - wall,
                            0 if absent else hold,
                        ),
                        3,
                    ),
                )
    total = spent(ledger, after["balance"] if after else None)
    print(json.dumps({"outcome": outcome, "absent": absent, "spent": total}), flush=True)
    if not absent or total["cu"] > MAX_CU or total["seconds"] > MAX_SECONDS:
        raise RuntimeError("release or cumulative cost outside the envelope")
    return home


def artifact(root: Path, stage: str, name: str) -> bytes:
    """Bytes of one collected file, only if they still match the ledger."""
    raw = read_bytes(root / stage / name)
    records = Ledger(root / "ledger.jsonl").of("artifact", stage=stage, name=name)
    if [r["sha256"] for r in records] != [b2_corpus.sha256(raw)]:
        raise ValueError(f"unregistered artifact: {stage}/{name}")
    return raw


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) != 5 or sys.argv[1] != "watchdog":
        raise SystemExit("only the watchdog runs as a module; use the teacher or B3 command")
    # The RES-960 watchdog is unchanged. Only its historical session bound is replaced.
    transport.TOTAL_SECONDS = MAX_SECONDS
    transport._watchdog(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
