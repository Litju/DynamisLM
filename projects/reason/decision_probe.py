"""One inference-only RES-965 dispatch. The RES-960 worker and decoder are unchanged."""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import tarfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from projects.action.operations.a02_v3_execution import ColabCLI
from projects.reason.conversation import recovery_colab as transport
from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.conversation import recovery_worker as native
from projects.reason.conversation import worker
from projects.reason.conversation.core import Case
from projects.reason.decision_cases import VERSION, Decision, probe
from projects.reason.experiment_ledger import publish, read_bytes
from projects.reason.pilot_run import Ledger
from projects.reason.supervision import _outside_repository

ROOT = pilot.ROOT
RUN = Path("/var/tmp/dynamislm-res965/exploration")
JOBS = tuple(
    pilot.Job(arm, "probe", False, seed, 4096)
    for arm, seed in (("A1", 960), ("A2", 961), ("B", 960))
)
WORKER_FILES = tuple(
    f"projects/reason/conversation/{name}.py"
    for name in ("worker", "recovery_worker", "recovery_decode", "recovery_remote")
)
WATCHDOG = 41 * 60
# Leave four minutes for a slow final poll and normal release before watchdog takeover.
STOP_WORK = WATCHDOG - 4 * 60
type Row = dict[str, Any]


def _cohort(job: pilot.Job) -> tuple[Case, ...]:
    return tuple(
        replace(d.case, item=replace(d.case.item, prompt=_prompt(d, job))) for d in probe()
    )


def _prompt(d: Decision, job: pilot.Job) -> str:
    message: Any = d.visible(job.name == "B")["messages"]
    return str(message[0]["content"])


def _payload() -> bytes:
    files = {name: read_bytes(ROOT / name) for name in WORKER_FILES}
    files["dispatch.json"] = pilot._json(
        dict(
            stage="probe",
            jobs=[asdict(j) for j in JOBS],
            order=[x.case.id for x in probe()],
            train=False,
            checkpoint_sha256=None,
        )
    )
    for j in JOBS:
        files[j.name + ".jsonl"] = b"".join(pilot._json(c.visible()) for c in _cohort(j))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def manifest(head: str) -> Row:
    cases = probe()
    return dict(
        version=VERSION,
        mission="RES-965",
        source=head,
        model=worker.MODEL,
        revision=worker.REVISION,
        sampling=worker.SAMPLING,
        stop_ids=list(native.STOP_IDS),
        batch=native.BATCH,
        reserve=native.RESERVE,
        jobs=[asdict(j) for j in JOBS],
        slots=len(JOBS) * len(cases),
        max_seconds=3600,
        max_cu=1.50,
        allocations=1,
        watchdog=WATCHDOG,
        stop_work=STOP_WORK,
        payload_sha256=pilot._sha(_payload()),
        references_sha256=pilot._sha(pilot._json([asdict(d) for d in cases])),
        prompts={
            j.name: {c.id: pilot._sha(c.item.prompt.encode()) for c in _cohort(j)} for j in JOBS
        },
    )


def _clean() -> str:
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("clean committed source required")
    return pilot.source_head()


def prepare(tokenizer: Path) -> str:
    _outside_repository(RUN, ROOT)
    plan = manifest(_clean())
    tok = native.tokenizer_audit(tokenizer)
    if plan["slots"] != 72 or any(len(prompts) != 24 for prompts in plan["prompts"].values()):
        raise ValueError("unexpected slot inventory")
    for job in JOBS:
        for c in _cohort(job):
            native._content(tok, c.item.prompt)
            if (
                len(
                    tok.apply_chat_template(
                        c.visible()["messages"], tokenize=True, add_generation_prompt=True
                    )
                )
                > native.PROMPT_LIMIT
            ):
                raise ValueError("prompt exceeds cap")
    RUN.mkdir(mode=0o700, parents=True)
    publish(RUN / "references.json", pilot._json([asdict(d) for d in probe()]))
    publish(RUN / "dispatch.tar", _payload())
    publish(RUN / "plan.json", pilot._json(plan))
    return pilot._sha(pilot._json(plan))


def _check(root: Path, head: str, expected: str) -> bytes:
    plan = manifest(head)
    payload = read_bytes(root / "dispatch.tar")
    raw = read_bytes(root / "plan.json")
    if (
        pilot._sha(raw) != expected
        or raw != pilot._json(plan)
        or payload != _payload()
        or pilot._sha(read_bytes(root / "references.json")) != plan["references_sha256"]
    ):
        raise ValueError("source, evidence, dispatch or plan differs")
    return payload


def dispatch(expected: str) -> None:
    _outside_repository(RUN, ROOT)
    # The sole allocation is spent. A fresh checkout must not inherit dispatch permission.
    if _clean() != "05e50c9e05bd8969270439514d82808bcc9d7503":
        raise ValueError("RES-965 authorization was confined to the original probe commit")
    bundle = _check(RUN, _clean(), expected)
    before = transport._snapshot()
    if (
        before["active_assignment_count"]
        or before["usage_rate_cu_per_hour"]
        or before["balance"] < 1.5
    ):
        raise ValueError("require idle account with existing units")
    # An exclusive directory is a durable one-shot reservation, including failed startup.
    watch = RUN / "allocation"
    watch.mkdir(mode=0o700)
    live = RUN / "live"
    live.mkdir(mode=0o700)
    ledger = Ledger(RUN / "ledger.jsonl", atomic=True)
    if ledger.records:
        raise ValueError("allocation previously attempted")
    name = f"res965-{expected[:8]}"
    cli = ColabCLI()
    cli._run = transport._colab_read
    cli.watchdog_module = transport.__name__  # type: ignore[attr-defined]
    cli.watchdog_seconds = WATCHDOG  # type: ignore[attr-defined]
    ledger.append(
        "allocation",
        plan=expected,
        session=name,
        before=before,
        authorization="RES-965 owner directive, one T4, 60 min, 1.50 existing CU",
    )
    start = time.monotonic()
    watchdog = cli.start_watchdog(name, watch / "receipt.json")
    absent = False
    try:
        transport._verify_allocation(cli, name, watch, ledger)
        if not cli.watchdog_alive(watchdog) or time.monotonic() - start >= STOP_WORK:
            raise RuntimeError("unsafe startup")
        ledger.append("dispatch", session=name, payload_sha256=pilot._sha(bundle), slots=72)
        transport._start(cli, name, "probe", bundle)
        result = transport._follow(cli, name, "probe", live, start + STOP_WORK, watchdog)
        ledger.append("collected", **result)
        if result != {"returncode": 0, "reason": "exited"}:
            raise RuntimeError(f"probe interrupted: {result}")
    finally:
        try:
            absent = transport._teardown(cli, name, watch, ledger)
        finally:
            try:
                cli.finish_watchdog(watchdog, absent)
            finally:
                for path in sorted(live.glob("[!.]*")):
                    raw = read_bytes(path)
                    publish(RUN / path.name, raw)
                    ledger.append("artifact", name=path.name, sha256=pilot._sha(raw))
                after = transport._settled_snapshot() if absent else None
                seconds = time.monotonic() - start
                ledger.append(
                    "released",
                    session=name,
                    verified=absent,
                    after=after,
                    elapsed_seconds=round(seconds, 3),
                )
    if (
        not after
        or after["active_assignment_count"]
        or after["usage_rate_cu_per_hour"]
        or seconds > 3600
        or before["balance"] - after["balance"] > 1.50
    ):
        raise RuntimeError("release or cost outside approved envelope")


def _validate_session(root: Path, ledger: Ledger, expected: str, payload: bytes) -> None:
    (allocation,) = ledger.of("allocation")
    (assigned,) = ledger.of("assigned")
    (dispatch_row,) = ledger.of("dispatch")
    (teardown,) = ledger.of("teardown")
    (release,) = ledger.of("released")
    before, after, active = allocation["before"], release["after"], assigned["receipt"]
    session = allocation["session"]
    if (
        allocation["plan"] != expected
        or dispatch_row["payload_sha256"] != pilot._sha(payload)
        or dispatch_row["slots"] != 72
        or not teardown["absent"]
        or not release["verified"]
        or not after
        or not 0 < release["elapsed_seconds"] <= 3600
        or before["balance"] - after["balance"] > 1.50
        or any(r["session"] != session for r in (assigned, dispatch_row, teardown, release))
        or any(
            s["active_assignment_count"]
            or s["active_sessions"]
            or s["provider_assignments"]
            or s["usage_rate_cu_per_hour"]
            for s in (before, after)
        )
        or not 0 < active["usage_rate_cu_per_hour"] <= 1.5
        or active["active_assignment_count"] != 1
        or len(active["active_sessions"]) != 1
        or active["active_sessions"][0]["name"] != session
        or active["active_sessions"][0]["hardware"].upper() != "T4"
    ):
        raise ValueError("unverified dispatch or release")
    seen = set()
    outputs = {j.name + ".jsonl" for j in JOBS}
    for item in ledger.of("artifact"):
        name = item["name"]
        if (
            name not in outputs | {"runtime.json", "snapshot.json", "finished.json", "worker.log"}
            or name in seen
            or pilot._sha(read_bytes(root / name)) != item["sha256"]
        ):
            raise ValueError("artifact identity differs")
        seen.add(name)
    if seen & outputs:
        if (
            not {"runtime.json", "snapshot.json"} <= seen
            or json.loads(read_bytes(root / "snapshot.json"))["revision"] != worker.REVISION
            or "T4" not in json.loads(read_bytes(root / "runtime.json"))["device"]
        ):
            raise ValueError("missing or incorrect device or model identity")


def replay(root: Path, expected: str) -> list[Row]:
    head = json.loads(read_bytes(root / "plan.json"))["source"]
    payload = _check(root, head, expected)
    ledger = Ledger(root / "ledger.jsonl")
    _validate_session(root, ledger, expected, payload)
    slots = []
    for job in JOBS:
        cases = _cohort(job)
        outputs = pilot._output_rows(root, job, cases)
        for position, c in enumerate(cases):
            output = outputs.get(c.id)
            if output and (output["position"] != position or type(output["complete"]) is not bool):
                raise ValueError("wrong stream or delivery")
            slots.append(
                dict(
                    id=c.id,
                    arm=job.name,
                    family=c.family,
                    pair=c.pair,
                    variant=c.variant,
                    question=c.item.prompt,
                    output=output,
                )
            )
    return slots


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
    slots = replay(root, args.plan_sha256)
    publish(root / "slots.json", pilot._json(slots))
    print("retained", sum(bool(x["output"]) for x in slots), "of", len(slots))


if __name__ == "__main__":
    os.umask(0o077)
    main()
