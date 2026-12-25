"""RES-1029/1030 campaign controller: at most three sequential T4 allocations on one ledger.

Every allocation is charged to the same durable ledger, whatever its outcome. The transport, the
watchdog and the teardown are the reviewed RES-960 ones. One allocation carries consecutive frozen
stages, and a gate computed here from the retained bytes opens each next one. A stage directory is
created exclusively, so a completed or failed stage can never be repeated silently.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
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
# After an engineering failure the VM is kept this long for a reviewed worker replacement.
REPAIR_SECONDS = 15 * 60
AUTHORIZATION = (
    "Owner mission DYNAMISLM-SCIENCE-V1-CORRECTIVE-CAMPAIGN, 2026-12-25: the remaining 13.41 CU, "
    "527.5 GPU minutes and 2 allocations of the 2026-12-24 envelope of 15 CU, 600 minutes and 3 "
    "allocations, 1 concurrent, no purchase"
)
SHARED = tuple(
    f"projects/reason/conversation/{name}.py"
    for name in ("worker", "recovery_worker", "recovery_decode", "recovery_remote")
)
MODULES = {
    "projects.science.teacher_serve": (
        *SHARED,
        "projects/science/teacher_serve.py",
        "projects/science/teacher_prompts.py",
        "projects/science/quantities.py",
    ),
    "projects.science.retention_remote": (
        *SHARED,
        "projects/science/retention_remote.py",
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


@dataclass(frozen=True, slots=True)
class Stage:
    name: str
    module: str
    raw: bytes
    sha256: str
    # A stage that would start with less time than this is not started.
    minutes: int


def members(raw: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        return {m.name: archive.extractfile(m).read() for m in archive}  # type: ignore[union-attr]


def check_repair(original: bytes, repaired: bytes, module: str) -> None:
    """A repair may replace only the worker itself, never a prompt, a check or an input."""
    worker = module.replace(".", "/") + ".py"
    before, after = members(original), members(repaired)
    changed = {n for n in before.keys() | after.keys() if before.get(n) != after.get(n)}
    if changed != {worker}:
        raise ValueError(f"a repair may change only {worker}, not {sorted(changed)}")


def _await_repair(home: Path, stage: Stage, deadline: float) -> Stage | None:
    """Wait briefly for ``repair.json`` naming a bundle that differs only in the worker."""
    limit = min(time.monotonic() + REPAIR_SECONDS, deadline - stage.minutes * 60)
    print(
        f"HOLD {stage.name}: no reply was produced; waiting for {home / 'repair.json'}", flush=True
    )
    while time.monotonic() < limit:
        if (home / "release").exists():
            return None
        if (home / "repair.json").is_file():
            digest = json.loads(read_bytes(home / "repair.json"))["sha256"]
            raw = read_bytes(home / "repair.tar")
            if b2_corpus.sha256(raw) != digest:
                raise ValueError("repair bytes differ from their digest")
            check_repair(stage.raw, raw, stage.module)
            return Stage(f"{stage.name}-r1", stage.module, raw, digest, stage.minutes)
        time.sleep(5)
    return None


def _collect(home: Path, name: str, ledger: Ledger) -> bool:
    """Register every mirrored file. Return whether any model reply exists."""
    replied = False
    for path in sorted((home / "live").glob("[!.]*")):
        data = read_bytes(path)
        publish(home / path.name, data)
        ledger.append("artifact", stage=name, name=path.name, sha256=b2_corpus.sha256(data))
        replied = replied or (path.suffix == ".jsonl" and bool(data))
    return replied


def _needed(stage: Stage, ledger: Ledger) -> float:
    """The registered minimum, or 15% more than the longest finished stage of the same series.

    A batch that is cut off is lost whole, so a slow GPU must start fewer of them.
    """
    series = stage.name.split("-")[0]
    earlier = [
        r["seconds"]
        for r in ledger.of("stage_ended")
        if r["stage"].split("-")[0] == series and r["outcome"]["returncode"] == 0
    ]
    return max(stage.minutes * 60, 1.15 * max(earlier, default=0.0))


def _run_stages(
    cli: ColabCLI,
    name: str,
    root: Path,
    stages: Sequence[Stage],
    gate: Callable[[str, Ledger], bool],
    ledger: Ledger,
    deadline: float,
    watchdog: Any,
) -> dict[str, Any]:
    outcome: dict[str, Any] = {"returncode": None, "reason": "not started"}
    for planned in stages:
        stage, repaired = planned, False
        while True:
            if deadline - time.monotonic() < _needed(stage, ledger):
                return {**outcome, "stopped": f"too little time for {stage.name}"}
            home = root / stage.name
            home.mkdir(mode=0o700)
            (home / "live").mkdir(mode=0o700)
            publish(home / "dispatch.tar", stage.raw)
            ledger.append("stage", stage=stage.name, session=name, payload_sha256=stage.sha256)
            began = time.monotonic()
            try:
                _start(cli, name, stage.name, stage.module, stage.raw)
                outcome = transport._follow(
                    cli, name, stage.name, home / "live", deadline, watchdog
                )
            finally:
                replied = _collect(home, stage.name, ledger)
            ledger.append(
                "stage_ended",
                stage=stage.name,
                outcome=outcome,
                seconds=round(time.monotonic() - began, 1),
            )
            print(json.dumps({"stage": stage.name, "outcome": outcome}), flush=True)
            if outcome["returncode"] == 0 and outcome["reason"] == "exited":
                break
            if replied or repaired or outcome["reason"] != "exited":
                return outcome
            repair = _await_repair(home, stage, deadline)
            if repair is None:
                return outcome
            stage, repaired = repair, True
        if not gate(planned.name, ledger):
            return {**outcome, "stopped": f"the {stage.name} gate closed the campaign"}
    return outcome


def session(
    root: Path,
    label: str,
    stages: Sequence[Stage],
    gate: Callable[[str, Ledger], bool],
    minutes: int,
) -> dict[str, Any]:
    """Spend one allocation on frozen stages. Always collects, releases and records."""
    _outside_repository(root, ROOT)
    if any(b2_corpus.sha256(s.raw) != s.sha256 for s in stages) or not stages:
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
    watch = root / f"allocation-{len(ledger.of('allocation')) + 1}"
    watch.mkdir(mode=0o700)
    name = f"res1029-{label}-{stages[0].sha256[:6]}"
    cli = ColabCLI()
    cli._run = transport._colab_read
    cli.watchdog_module = "projects.science.campaign"  # type: ignore[attr-defined]
    cli.watchdog_seconds = hold - WATCHDOG_STOP  # type: ignore[attr-defined]
    ledger.append(
        "allocation",
        stages={s.name: s.sha256 for s in stages},
        session=name,
        before=before,
        hold_seconds=hold,
        authorization=AUTHORIZATION,
    )
    start, wall = time.monotonic(), time.time()
    absent, after, rate = False, None, transport.MAX_RATE
    outcome: dict[str, Any] = {"returncode": None, "reason": "not started"}
    watchdog = None
    try:
        watchdog = cli.start_watchdog(name, watch / "receipt.json")
        transport._verify_allocation(cli, name, watch, ledger)
        rate = ledger.of("assigned")[-1]["receipt"]["usage_rate_cu_per_hour"]
        deadline = start + hold - WATCHDOG_STOP - RELEASE_SECONDS
        if not cli.watchdog_alive(watchdog) or time.monotonic() >= deadline:
            raise RuntimeError("unsafe startup")
        outcome = _run_stages(cli, name, root, stages, gate, ledger, deadline, watchdog)
    finally:
        try:
            absent = transport._teardown(cli, name, watch, ledger)
        finally:
            try:
                if watchdog is not None:
                    cli.finish_watchdog(watchdog, absent)
            finally:
                after = transport._settled_snapshot() if absent else None
                ledger.append(
                    "released",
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
    return outcome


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
