"""RES-1028 B1: one inference-only dispatch of the frozen Science development bank.

``prepare`` renders the 158 native requests, audits them with the pinned tokenizer and writes a
plan outside the repository. ``dispatch`` spends the one authorized T4 allocation: the existing
RES-960 transport allocates, polls, mirrors and releases, and its watchdog enforces the time cap.
``replay`` re-verifies the plan, the ledger, the release and every artifact, then writes the
replies in the form ``projects.science.scoring`` reads. Missing slots stay missing.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

from projects.action.operations.a02_dev_execution import ColabCommandError
from projects.action.operations.a02_v3_execution import ColabCLI
from projects.reason.conversation import recovery_colab as transport
from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.conversation import recovery_remote as remote
from projects.reason.conversation import recovery_worker as native
from projects.reason.conversation import worker
from projects.reason.experiment_ledger import publish, read_bytes
from projects.reason.pilot_run import Ledger
from projects.reason.supervision import _outside_repository
from projects.science import b1_remote as b1
from projects.science import benchmark

ROOT = pilot.ROOT
RUN = Path("/var/tmp/dynamislm-res1028/b1")
DIRECTORY = "res1028-b1"
PROTOCOL = benchmark.DATA / "b1-protocol.json"
PAYLOAD_FILES = (
    *(
        f"projects/reason/conversation/{name}.py"
        for name in ("worker", "recovery_worker", "recovery_decode", "recovery_remote")
    ),
    "projects/science/b1_remote.py",
)
MAX_SECONDS = 90 * 60
CU_CAP = 2.0
# The independent watchdog alone must keep the cap, even at the highest accepted rate and with a
# stalled controller: 2.0 CU at 1.5 CU/h is 80 minutes, less five for the watchdog's own stop.
WATCHDOG = int(min(MAX_SECONDS, CU_CAP * 3600 / transport.MAX_RATE)) - 5 * 60
# Stop new work early enough that a slow final poll and a normal release still fit.
RELEASE_SECONDS = 4 * 60
STOP_WORK = WATCHDOG - RELEASE_SECONDS
# Spending is planned against this, so settlement noise cannot carry the run past the cap.
CU_PLAN = 1.9
OUTPUTS = tuple(f"{condition}.jsonl" for condition in b1.CONDITIONS)
EXTRAS = ("runtime.json", "snapshot.json", "finished.json", "worker.log")
AUTHORIZATION = (
    "Owner reply 'yes proceed' on 2026-12-24 to the RES-1028 B1 decision: one existing Colab "
    "T4, one allocation, at most 90 minutes and 2.0 CU, no purchase"
)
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
from projects.science import b1_remote
print({marker!r} + json.dumps({{'pid': b1_remote.start(directory)}}), flush=True)
"""
type Row = dict[str, Any]


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def requests() -> dict[str, list[Row]]:
    """The frozen B1 requests by condition, in protocol order."""
    bank = benchmark.load()
    benchmark.check_protocol(bank, json.loads(read_bytes(PROTOCOL)))
    closed = benchmark.render(bank, "closed_book")
    return {
        "closed_book": [r for r in closed if r["condition"] == "closed_book"],
        "retention": [r for r in closed if r["condition"] == "retention"],
        "evidence": benchmark.render(bank, "evidence"),
    }


def order() -> list[str]:
    return [b1.key(row) for condition in b1.CONDITIONS for row in requests()[condition]]


def _payload() -> bytes:
    files = {name: read_bytes(ROOT / name) for name in PAYLOAD_FILES}
    files["dispatch.json"] = benchmark.canonical(
        {
            "mission": "RES-1028",
            "conditions": list(b1.CONDITIONS),
            "order": order(),
            "budget": b1.BUDGET,
            "seed": b1.SEED,
        }
    )
    for condition, rows in requests().items():
        files[f"{condition}.jsonl"] = b"".join(benchmark.canonical(r) + b"\n" for r in rows)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def manifest(head: str) -> Row:
    rows = requests()
    return dict(
        mission="RES-1028",
        source=head,
        authorization=AUTHORIZATION,
        protocol_sha256=_sha(read_bytes(PROTOCOL)),
        bank_manifest_sha256=benchmark.manifest(benchmark.load())["manifest_sha256"],
        model=worker.MODEL,
        revision=worker.REVISION,
        sampling=worker.SAMPLING,
        budget=b1.BUDGET,
        seed=b1.SEED,
        prompt_limit=b1.PROMPT_LIMIT,
        slots=b1.SLOTS,
        stop_ids=list(native.STOP_IDS),
        counts={condition: len(rows[condition]) for condition in b1.CONDITIONS},
        allocations=1,
        max_seconds=MAX_SECONDS,
        watchdog=WATCHDOG,
        stop_work=STOP_WORK,
        cu_cap=CU_CAP,
        cu_plan=CU_PLAN,
        purchases=False,
        payload_sha256=_sha(_payload()),
        prompts={
            b1.key(row): _sha(row["messages"][0]["content"].encode())
            for condition in b1.CONDITIONS
            for row in rows[condition]
        },
    )


def _clean() -> str:
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("clean committed source required")
    return pilot.source_head()


def prepare(tokenizer_path: Path, root: Path = RUN) -> str:
    _outside_repository(root, ROOT)
    plan = manifest(_clean())
    if plan["counts"] != {"closed_book": 96, "retention": 24, "evidence": 38}:
        raise ValueError("unexpected B1 slot inventory")
    tokenizer = native.tokenizer_audit(tokenizer_path)
    for condition, rows in requests().items():
        b1.prompt_tokens(tokenizer, rows, condition)
    root.mkdir(mode=0o700, parents=True)
    publish(root / "dispatch.tar", _payload())
    publish(root / "plan.json", pilot._json(plan))
    return _sha(pilot._json(plan))


def _check(root: Path, head: str, expected: str) -> bytes:
    raw = read_bytes(root / "plan.json")
    payload = read_bytes(root / "dispatch.tar")
    if _sha(raw) != expected or raw != pilot._json(manifest(head)) or payload != _payload():
        raise ValueError("source, bank, dispatch or plan differs")
    return payload


def _start(cli: ColabCLI, name: str, bundle: bytes) -> None:
    parts = []
    with tempfile.TemporaryDirectory() as temporary:
        for number, begin in enumerate(range(0, len(bundle), remote.CHUNK)):
            part = f"{DIRECTORY}.part{number:03d}"
            local = Path(temporary, part)
            local.write_bytes(bundle[begin : begin + remote.CHUNK])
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
        name=DIRECTORY,
        parts=parts,
        sha256=_sha(bundle),
        marker=transport._MARKER,
    )
    # The remote start is idempotent, so a lost reply cannot launch a second worker.
    if not any(transport._call(cli, name, code) for _ in range(3)):
        raise RuntimeError("remote worker did not start")


def work_seconds(rate: float) -> int:
    """Seconds of work that keep the planned spend under the cap at the observed rate."""
    if not 0 < rate <= transport.MAX_RATE:
        raise ValueError("unexpected T4 rate")
    return int(min(STOP_WORK, CU_PLAN / rate * 3600 - RELEASE_SECONDS))


def dispatch(expected: str, root: Path = RUN) -> None:
    _outside_repository(root, ROOT)
    bundle = _check(root, _clean(), expected)
    before = transport._snapshot()
    if (
        before["active_assignment_count"]
        or before["usage_rate_cu_per_hour"]
        or before["provider_assignments"]
        or before["balance"] < CU_CAP
    ):
        raise ValueError("require an idle account with existing units")
    # An exclusive directory is a durable one-shot reservation, including failed startup.
    watch = root / "allocation"
    watch.mkdir(mode=0o700)
    live = root / "live"
    live.mkdir(mode=0o700)
    ledger = Ledger(root / "ledger.jsonl", atomic=True)
    if ledger.records:
        raise ValueError("allocation previously attempted")
    name = f"res1028-{expected[:8]}"
    cli = ColabCLI()
    cli._run = transport._colab_read
    cli.watchdog_module = transport.__name__  # type: ignore[attr-defined]
    cli.watchdog_seconds = WATCHDOG  # type: ignore[attr-defined]
    ledger.append(
        "allocation", plan=expected, session=name, before=before, authorization=AUTHORIZATION
    )
    start, wall = time.monotonic(), time.time()
    watchdog = cli.start_watchdog(name, watch / "receipt.json")
    absent = False
    after = None
    try:
        transport._verify_allocation(cli, name, watch, ledger)
        (assigned,) = ledger.of("assigned")
        deadline = start + work_seconds(assigned["receipt"]["usage_rate_cu_per_hour"])
        if not cli.watchdog_alive(watchdog) or time.monotonic() >= deadline:
            raise RuntimeError("unsafe startup")
        ledger.append("dispatch", session=name, payload_sha256=_sha(bundle), slots=len(order()))
        _start(cli, name, bundle)
        result = transport._follow(cli, name, DIRECTORY, live, deadline, watchdog)
        ledger.append("collected", **result)
        if result != {"returncode": 0, "reason": "exited"}:
            raise RuntimeError(f"B1 interrupted: {result}")
    finally:
        try:
            absent = transport._teardown(cli, name, watch, ledger)
        finally:
            try:
                cli.finish_watchdog(watchdog, absent)
            finally:
                for path in sorted(live.glob("[!.]*")):
                    raw = read_bytes(path)
                    publish(root / path.name, raw)
                    ledger.append("artifact", name=path.name, sha256=_sha(raw))
                after = transport._settled_snapshot() if absent else None
                ledger.append(
                    "released",
                    session=name,
                    verified=absent,
                    after=after,
                    # Host sleep stops the monotonic clock but not the billing.
                    elapsed_seconds=round(max(time.monotonic() - start, time.time() - wall), 3),
                )
    _check_release(ledger)


def _check_release(ledger: Ledger) -> None:
    (allocation,) = ledger.of("allocation")
    (release,) = ledger.of("released")
    before, after = allocation["before"], release["after"]
    assigned = ledger.of("assigned")
    rate = assigned[0]["receipt"]["usage_rate_cu_per_hour"] if assigned else transport.MAX_RATE
    # Settlement can lag, so charge at least the elapsed time at the observed rate.
    charged = max(before["balance"] - after["balance"] if after else 0.0, 0.0)
    charged = max(charged, release["elapsed_seconds"] * rate / 3600)
    if (
        not release["verified"]
        or not after
        or after["active_assignment_count"]
        or after["usage_rate_cu_per_hour"]
        or after["provider_assignments"]
        or not 0 < release["elapsed_seconds"] <= MAX_SECONDS
        or charged > CU_CAP
    ):
        raise RuntimeError("release or cost outside the approved envelope")


def _validate_session(root: Path, ledger: Ledger, expected: str, payload: bytes) -> None:
    _check_release(ledger)
    (allocation,) = ledger.of("allocation")
    (assigned,) = ledger.of("assigned")
    (dispatched,) = ledger.of("dispatch")
    (teardown,) = ledger.of("teardown")
    (release,) = ledger.of("released")
    active = assigned["receipt"]
    session = allocation["session"]
    if (
        allocation["plan"] != expected
        or allocation["authorization"] != AUTHORIZATION
        or dispatched["payload_sha256"] != _sha(payload)
        or dispatched["slots"] != len(order())
        or not teardown["absent"]
        or any(r["session"] != session for r in (assigned, dispatched, teardown, release))
        or allocation["before"]["active_assignment_count"]
        or allocation["before"]["usage_rate_cu_per_hour"]
        or active["active_assignment_count"] != 1
        or not 0 < active["usage_rate_cu_per_hour"] <= transport.MAX_RATE
        or [s["name"] for s in active["active_sessions"]] != [session]
        or active["active_sessions"][0]["hardware"].upper() != "T4"
    ):
        raise ValueError("unverified dispatch or release")
    seen: set[str] = set()
    for item in ledger.of("artifact"):
        name = item["name"]
        if (
            name not in {*OUTPUTS, *EXTRAS}
            or name in seen
            or _sha(read_bytes(root / name)) != item["sha256"]
        ):
            raise ValueError("artifact identity differs")
        seen.add(name)
    if seen & set(OUTPUTS) and (
        not {"runtime.json", "snapshot.json"} <= seen
        or json.loads(read_bytes(root / "snapshot.json"))["revision"] != worker.REVISION
        or "T4" not in json.loads(read_bytes(root / "runtime.json"))["device"]
    ):
        raise ValueError("missing or incorrect device or model identity")


def collect(root: Path, ledger: Ledger) -> dict[str, Any]:
    """Every finished reply, bound to its registered slot. Unfinished slots are missing."""
    positions = {k: i for i, k in enumerate(order())}
    prompts = {
        b1.key(row): _sha(row["messages"][0]["content"].encode())
        for rows in requests().values()
        for row in rows
    }
    replies: dict[str, Row] = {}
    for condition in b1.CONDITIONS:
        name = f"{condition}.jsonl"
        if not ledger.of("artifact", name=name):
            continue
        raw = read_bytes(root / name)
        # A capped session can leave one torn final line. Its bytes stay in the receipt.
        for line in raw.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                continue
            row = json.loads(line)
            slot = f"{row.get('condition')}/{row.get('id')}"
            position = positions.get(slot)
            if (
                row.get("condition") != condition
                or position is None
                or slot in replies
                or row.get("position") != position
                or row.get("seed") != b1.row_seed(position)
                or row.get("budget") != b1.BUDGET
                or row.get("prompt_sha256") != prompts[slot]
                or row.get("stop") not in b1.FINISH
                or row.get("finish") != b1.FINISH[row["stop"]]
                or not isinstance(row.get("text"), str)
                or not 0 < row.get("tokens", 0) <= b1.BUDGET
            ):
                raise ValueError(f"reply differs from the frozen dispatch: {slot}")
            replies[slot] = {
                "id": row["id"],
                "condition": condition,
                "text": row["text"],
                "finish": row["finish"],
                "tokens": row["tokens"],
                "prompt_tokens": row["prompt_tokens"],
            }
    ordered = [replies[k] for k in order() if k in replies]
    return {
        "replies": ordered,
        "missing": [k for k in order() if k not in replies],
        "counts": {c: sum(r["condition"] == c for r in ordered) for c in b1.CONDITIONS},
    }


def replay(root: Path, expected: str) -> dict[str, Any]:
    head = json.loads(read_bytes(root / "plan.json"))["source"]
    payload = _check(root, head, expected)
    ledger = Ledger(root / "ledger.jsonl")
    _validate_session(root, ledger, expected, payload)
    return collect(root, ledger)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("tokenizer", type=Path)
    commands.add_parser("dispatch").add_argument("plan_sha256")
    read = commands.add_parser("replay")
    read.add_argument("plan_sha256")
    read.add_argument("--root", type=Path, default=RUN)
    args = parser.parse_args()
    if args.action == "prepare":
        print(prepare(args.tokenizer))
        return
    if args.action == "dispatch":
        dispatch(args.plan_sha256)
    root = getattr(args, "root", RUN)
    _outside_repository(root, ROOT)
    result = replay(root, args.plan_sha256)
    publish(root / "replies.json", pilot._json(result))
    print("retained", len(result["replies"]), "of", len(order()), "missing", len(result["missing"]))


if __name__ == "__main__":
    os.umask(0o077)
    main()
