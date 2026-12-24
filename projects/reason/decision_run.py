"""Owner-authorized RES-967 run of the frozen RES-965 proposal. Worker and gates are unchanged.

One T4 trains the single adapter and answers the eight screening questions. A second T4 answers the
48 comparison questions only when the reviewed screen passes. There is no retry and no resume.
"""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import math
import os
import signal
import tarfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from projects.action.operations.a02_v3_execution import ColabCLI
from projects.reason import decision_comparison as design
from projects.reason import decision_evaluation as evaluation
from projects.reason import decision_training as training
from projects.reason.conversation import recovery_colab as transport
from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.conversation import verified_evaluation as v2
from projects.reason.conversation import worker
from projects.reason.decision_panels import RETENTION
from projects.reason.decision_probe import WORKER_FILES, _clean
from projects.reason.experiment_ledger import publish, read_bytes
from projects.reason.pilot_run import Ledger
from projects.reason.supervision import _outside_repository

RUN = Path("/var/tmp/dynamislm-res967/run")
STAGES = ("selection", "comparison")
TRAIN_SHA256 = "6b43216d25d1dba5ccab32fc015c65d6da560e1358f430529be28c16bd588290"
TRAINING_PLAN_SHA256 = "52fe330ee51d4cf04f2f7f48158cc311e963f26ce9b89dae99dcc68d648c3b44"
DESIGN_SHA256 = "80f2d86d2a2fd6a1b9eec05350151cfca234ad399650abbdce74ab64a693a1ec"
MAX_SECONDS = 130 * 60
MAX_CU = 3.25
# The watchdog releases the GPU without the controller. TEARDOWN covers a normal release. Repeated
# provider failures could keep the watchdog retrying for longer.
WATCHDOG = 60 * 60
TEARDOWN = 5 * 60
LAST_POLL = 4 * 60
MIN_WATCHDOG = 40 * 60
RECEIPTS = {"runtime.json", "snapshot.json", "finished.json", "worker.log", "adapter.json"}
CHECKPOINT = {"checkpoint.tar", "checkpoint.json"}
SETTLE_ATTEMPTS = 12
SETTLE_SECONDS = 10
type Row = dict[str, Any]


def jobs(stage: str) -> tuple[pilot.Job, ...]:
    if stage not in STAGES:
        raise ValueError("unregistered stage")
    return (
        pilot.Job("A", stage, False, 960, 4096),
        pilot.Job("C", stage, False, 960, 4096, True),
    )


def cases(stage: str) -> tuple[Any, ...]:
    return design.cohort(stage == "selection")


def frozen(evidence: Path) -> Row:
    """Refuse any drift from the reviewed proposal before an allocation can be requested."""
    raw = read_bytes(evidence / "training-plan.json")
    plan: Row = json.loads(raw)
    live = {name: pilot._sha(read_bytes(pilot.ROOT / name)) for name in WORKER_FILES}
    if (
        pilot._sha(raw) != TRAINING_PLAN_SHA256
        or pilot._sha(read_bytes(evidence / "train.jsonl")) != TRAIN_SHA256
        or plan["artifacts"]["train.jsonl"] != TRAIN_SHA256
        or plan["runtime_source"] != live
        or pilot._sha(pilot._json(design.proposal())) != DESIGN_SHA256
        or (plan["initial_adapter"], plan["updates"], plan["rank"]) != (None, 288, 16)
    ):
        raise ValueError("the reviewed corpus, recipe, worker or comparison differs")
    return plan


def payload(stage: str, train: bytes | None, checkpoint: bytes | None) -> bytes:
    """Prompts, worker code and either admitted TRAIN or the retained adapter. No references."""
    if (train is None) == (checkpoint is None) or (train is None) == (stage == "selection"):
        raise ValueError("screening trains one adapter, comparison only reuses it")
    order = cases(stage)
    files = {name: read_bytes(pilot.ROOT / name) for name in WORKER_FILES}
    prompts = b"".join(pilot._json(d.case.visible()) for d in order)
    files.update({f"{job.name}.jsonl": prompts for job in jobs(stage)})
    if train is not None:
        files["train.jsonl"] = train
    if checkpoint is not None:
        files["checkpoint.tar"] = checkpoint
    files["dispatch.json"] = pilot._json(
        dict(
            stage=stage,
            jobs=[asdict(j) for j in jobs(stage)],
            order=[d.case.id for d in order],
            train=train is not None,
            checkpoint_sha256=pilot._sha(checkpoint) if checkpoint is not None else None,
        )
    )
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def manifest(head: str, evidence: Path, grant: Path) -> Row:
    plan = frozen(evidence)
    train = training.admitted(evidence, grant)
    return dict(
        mission="RES-967",
        source=head,
        training_plan=TRAINING_PLAN_SHA256,
        train_sha256=TRAIN_SHA256,
        design=DESIGN_SHA256,
        grant_sha256=pilot._sha(read_bytes(grant)),
        model=worker.MODEL,
        revision=worker.REVISION,
        runtime_source=plan["runtime_source"],
        stages={s: [asdict(j) for j in jobs(s)] for s in STAGES},
        slots={s: 2 * len(cases(s)) for s in STAGES},
        references={s: pilot._sha(pilot._json([asdict(d) for d in cases(s)])) for s in STAGES},
        selection_payload_sha256=pilot._sha(payload("selection", train, None)),
        max_seconds=MAX_SECONDS,
        max_cu=MAX_CU,
        allocations=len(STAGES),
        watchdog=WATCHDOG,
    )


def prepare(evidence: Path, grant: Path) -> str:
    _outside_repository(RUN, pilot.ROOT)
    raw = pilot._json(manifest(_clean(), evidence, grant))
    RUN.mkdir(mode=0o700, parents=True)
    publish(RUN / "plan.json", raw)
    return pilot._sha(raw)


def _plan(root: Path, expected: str) -> Row:
    raw = read_bytes(root / "plan.json")
    if pilot._sha(raw) != expected:
        raise ValueError("run plan differs from the reviewed plan")
    plan: Row = json.loads(raw)
    return plan


def _idle(snapshot: Row | None) -> bool:
    return bool(
        snapshot
        and not snapshot["active_assignment_count"]
        and not snapshot["provider_assignments"]
        and not snapshot["usage_rate_cu_per_hour"]
    )


def _settle() -> Row | None:
    """The usage page can lag a release, so wait for both a zero count and a zero rate."""
    current: Row | None = None
    for attempt in range(SETTLE_ATTEMPTS):
        if attempt:
            time.sleep(SETTLE_SECONDS)
        current = transport._settled_snapshot() or current
        if _idle(current):
            break
    return current


def _release(ledger: Ledger) -> Row:
    """The release record, completed by a later idle inventory when the first read failed."""
    (release,) = ledger.of("released")
    for later in ledger.of("settled"):
        keys = ("verified", "after", "elapsed_seconds", "reconciled")
        release = release | {k: later[k] for k in keys}
    if not release["verified"] or not _idle(release["after"]):
        raise ValueError("an allocation has no verified release; run reconcile")
    return release


def _charged(root: Path) -> tuple[float, float]:
    """Seconds and CU used by earlier allocations, billed at least at the accepted rate."""
    seconds = units = 0.0
    for stage in STAGES:
        ledger = Ledger(root / stage / "ledger.jsonl")
        if not ledger.records:
            continue
        if not ledger.of("released"):
            raise ValueError("an allocation has no release record; run reconcile")
        (allocation,), release = ledger.of("allocation"), _release(ledger)
        spent = release["elapsed_seconds"]
        seconds += spent
        drop = allocation["before"]["balance"] - release["after"]["balance"]
        units += max(drop, spent * transport.MAX_RATE / 3600)
    return seconds, units


def _window(root: Path, before: Row) -> int:
    """Watchdog seconds that keep even a slow release inside the time and CU envelope."""
    if before["active_assignment_count"] or before["usage_rate_cu_per_hour"]:
        raise ValueError("require an idle account")
    seconds, units = _charged(root)
    by_units = min(MAX_CU - units, before["balance"]) * 3600 / transport.MAX_RATE
    window = int(min(MAX_SECONDS - seconds, by_units)) - TEARDOWN
    if window < MIN_WATCHDOG:
        raise ValueError("the remaining envelope cannot cover this stage")
    return min(window, WATCHDOG)


def _stage_payload(root: Path, stage: str, plan: Row, expected: str, a: Path, g: Path) -> bytes:
    if stage == "selection":
        # Admission is live: the grant, registry, clock and exact bytes are checked again here.
        frozen(a)
        bundle = payload(stage, training.admitted(a, g), None)
        if pilot._sha(bundle) != plan["selection_payload_sha256"]:
            raise ValueError("payload differs from the frozen plan")
        return bundle
    outcome = evaluate(root, "selection", expected, root / "selection/reviews.json")
    if outcome["disposition"]["advance"] is not True:
        raise ValueError("the registered screen did not pass")
    checkpoint_receipt(root)
    return payload(stage, None, read_bytes(root / "selection/checkpoint.tar"))


def _files(live: Path) -> dict[str, bytes]:
    files = {p.name: read_bytes(p) for p in sorted(live.glob("[!.]*")) if ".part" not in p.name}
    if "checkpoint.json" in files:
        document = json.loads(files["checkpoint.json"])
        parts = [live / name for name in document["parts"]]
        if all(p.is_file() for p in parts):
            raw = b"".join(read_bytes(p) for p in parts)
            if pilot._sha(raw) != document["sha256"]:
                raise ValueError("checkpoint parts differ from the remote artifact")
            files["checkpoint.tar"] = raw
    return files


def _retain(root: Path, live: Path, ledger: Ledger) -> None:
    for name, raw in _files(live).items():
        publish(root / name, raw)
        if ledger.of("artifact", name=name):
            continue
        ledger.append("artifact", name=name, sha256=pilot._sha(raw))


def _interrupted(signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt(f"signal {signum}")


@contextmanager
def _exclusive() -> Iterator[None]:
    """One controller at a time. The kernel drops the lock when its process dies."""
    with (RUN / ".lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another controller is running") from None
        yield


def reconcile(stage: str, expected: str) -> None:
    """Close a stage whose controller died or whose final billing read failed. Never allocates."""
    _plan(RUN, expected)
    with _exclusive():
        root = RUN / stage
        ledger = Ledger(root / "ledger.jsonl", atomic=True)
        (allocation,) = ledger.of("allocation")
        try:
            _release(ledger)
        except ValueError:
            _close(allocation, ledger)
        _retain(root, root / "live", ledger)


def _close(allocation: Row, ledger: Ledger) -> None:
    after = _settle()
    if not _idle(after):
        raise ValueError("the account is not verifiably idle")
    session = allocation["session"]
    earlier = ledger.of("released")
    if earlier and earlier[0]["verified"]:
        elapsed = earlier[0]["elapsed_seconds"]
    else:
        # The real end is unknown, so charge the reservation or the time until this idle proof.
        elapsed = float(
            max(allocation["seconds"] + TEARDOWN, math.ceil(time.time() - allocation["started"]))
        )
    if not ledger.of("teardown"):
        ledger.append("teardown", session=session, absent=True, reconciled=True)
    ledger.append(
        "settled" if earlier else "released",
        session=session,
        verified=True,
        after=after,
        elapsed_seconds=elapsed,
        reconciled=True,
    )


def dispatch(stage: str, expected: str, evidence: Path, grant: Path) -> None:
    _outside_repository(RUN, pilot.ROOT)
    with _exclusive():
        _dispatch(stage, expected, evidence, grant)


def _dispatch(stage: str, expected: str, evidence: Path, grant: Path) -> None:
    plan = _plan(RUN, expected)
    if _clean() != plan["source"]:
        raise ValueError("dispatch requires the clean reviewed source commit")
    if stage not in STAGES or any(
        not (RUN / s / "ledger.jsonl").is_file() for s in STAGES[: STAGES.index(stage)]
    ):
        raise ValueError("stages run once each, in registered order")
    for number in (signal.SIGTERM, signal.SIGHUP):
        # Under nohup a closed terminal must not end the run.
        if signal.getsignal(number) != signal.SIG_IGN:
            signal.signal(number, _interrupted)
    bundle = _stage_payload(RUN, stage, plan, expected, evidence, grant)
    before = transport._snapshot()
    seconds = _window(RUN, before)
    # An exclusive directory is a durable one-shot reservation, including a failed startup.
    root = RUN / stage
    root.mkdir(mode=0o700)
    live, watch = root / "live", root / "allocation"
    live.mkdir(mode=0o700)
    watch.mkdir(mode=0o700)
    publish(root / "dispatch.tar", bundle)
    ledger = Ledger(root / "ledger.jsonl", atomic=True)
    name = f"res967-{stage[:3]}-{expected[:8]}"
    cli = ColabCLI()
    cli._run = transport._colab_read
    cli.watchdog_module = transport.__name__  # type: ignore[attr-defined]
    cli.watchdog_seconds = seconds  # type: ignore[attr-defined]
    started = time.time()
    ledger.append(
        "allocation",
        plan=expected,
        stage=stage,
        session=name,
        before=before,
        seconds=seconds,
        started=started,
    )
    start = time.monotonic()
    deadline = start + seconds - LAST_POLL
    watchdog = None
    absent = False
    try:
        watchdog = cli.start_watchdog(name, watch / "receipt.json")
        transport._verify_allocation(cli, name, watch, ledger)
        if not cli.watchdog_alive(watchdog):
            raise RuntimeError("the independent watchdog is not running")
        ledger.append("dispatch", session=name, payload_sha256=pilot._sha(bundle))
        transport._start(cli, name, stage, bundle)
        outcome = transport._follow(cli, name, stage, live, deadline, watchdog)
        ledger.append("collected", **outcome)
        if outcome != {"returncode": 0, "reason": "exited"}:
            raise RuntimeError(f"{stage} interrupted: {outcome}")
    finally:
        try:
            # Without a watchdog no allocation was requested.
            absent = watchdog is None or transport._teardown(cli, name, watch, ledger)
        finally:
            try:
                if watchdog is not None:
                    cli.finish_watchdog(watchdog, absent)
            finally:
                # The monotonic clock stops while the host sleeps, but the allocation is billed.
                elapsed = max(time.monotonic() - start, time.time() - started)
                after = _settle() if absent else None
                ledger.append(
                    "released",
                    session=name,
                    verified=absent,
                    after=after,
                    # An unverified end is charged at least the whole reservation.
                    elapsed_seconds=round(elapsed if absent else max(elapsed, seconds), 3),
                )
                _retain(root, live, ledger)
    used, units = _charged(RUN)
    if used > MAX_SECONDS or units > MAX_CU:
        raise RuntimeError("release or cost outside the approved envelope")


def _session(root: Path, stage: str, expected: str) -> Ledger:
    """Check allocation, one verified T4, release and the digest of every retained file."""
    ledger = Ledger(root / stage / "ledger.jsonl")
    (allocation,), (assigned,) = ledger.of("allocation"), ledger.of("assigned")
    (sent,), (torn,) = ledger.of("dispatch"), ledger.of("teardown")
    release = _release(ledger)
    active = assigned["receipt"]
    session = allocation["session"]
    if (
        (allocation["plan"], allocation["stage"]) != (expected, stage)
        or any(r["session"] != session for r in (assigned, sent, torn, release))
        or not (torn["absent"] or release.get("reconciled"))
        or not _idle(allocation["before"])
        or pilot._sha(read_bytes(root / stage / "dispatch.tar")) != sent["payload_sha256"]
        or not 0 < active["usage_rate_cu_per_hour"] <= transport.MAX_RATE
        or [(s["name"], s["hardware"].upper()) for s in active["active_sessions"]]
        != [(session, "T4")]
    ):
        raise ValueError("unverified allocation or release")
    if any(not ledger.of("artifact", name=n) for n in _files(root / stage / "live")):
        raise ValueError("received files are not all retained; run reconcile")
    allowed = RECEIPTS | {j.name + ".jsonl" for j in jobs(stage)}
    if stage == "selection":
        allowed |= CHECKPOINT
    seen = set()
    for item in ledger.of("artifact"):
        raw = read_bytes(root / stage / item["name"])
        if item["name"] not in allowed or item["name"] in seen or pilot._sha(raw) != item["sha256"]:
            raise ValueError("artifact identity differs")
        seen.add(item["name"])
    if "A.jsonl" in seen:
        snapshot = json.loads(read_bytes(root / stage / "snapshot.json"))
        runtime = json.loads(read_bytes(root / stage / "runtime.json"))
        if snapshot["revision"] != worker.REVISION or "T4" not in runtime["device"]:
            raise ValueError("incorrect device or model identity")
    return ledger


def checkpoint_receipt(root: Path) -> Row:
    """Read the training record from the retained checkpoint and match it to the frozen recipe."""
    raw = read_bytes(root / "selection/checkpoint.tar")
    ledger = Ledger(root / "selection/ledger.jsonl")
    if not ledger.of("artifact", name="checkpoint.tar", sha256=pilot._sha(raw)):
        raise ValueError("unbound checkpoint")
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:

        def member(name: str) -> Row:
            stream = archive.extractfile(f"adapter/{name}")
            assert stream is not None
            document: Row = json.loads(stream.read())
            return document

        metrics, config = member("metrics.json"), member("adapter_config.json")
    reloaded = json.loads(read_bytes(root / "selection/adapter.json"))
    history = metrics.pop("history")
    norms = [h["grad_norm"] for h in history if math.isfinite(h["grad_norm"])]
    losses = [h["loss"] for h in history]
    if (
        (metrics["rows"], metrics["updates"], metrics["supervised_tokens"]) != (288, 288, 26904)
        or (metrics["epochs"], metrics["batch_size"], len(history)) != (1, 1, 288)
        or (config["r"], config["lora_alpha"], config["lora_dropout"]) != (16, 32, 0.05)
        or metrics["adapter_sha256"] != reloaded["adapter_sha256"]
        or metrics["skipped_updates"] != len(history) - len(norms)
        or not all(map(math.isfinite, losses))
    ):
        raise ValueError("training receipt differs from the registered recipe")
    third = len(losses) // 3
    return dict(
        **metrics,
        checkpoint_sha256=pilot._sha(raw),
        applied_updates=len(norms),
        max_logit_shift=reloaded["max_logit_shift"],
        mean_loss=dict(
            first_third=round(sum(losses[:third]) / third, 4),
            last_third=round(sum(losses[-third:]) / third, 4),
            all=round(sum(losses) / len(losses), 4),
        ),
        gradient_norm=dict(min=min(norms), median=sorted(norms)[len(norms) // 2], max=max(norms)),
    )


def replay(root: Path, stage: str, expected: str) -> list[Row]:
    """Bind every registered slot to its retained reply. A missing reply stays a missing slot."""
    plan = _plan(root, expected)
    ledger = _session(root, stage, expected)
    order = cases(stage)
    if pilot._sha(pilot._json([asdict(d) for d in order])) != plan["references"][stage]:
        raise ValueError("references differ from the frozen plan")
    (sent,) = ledger.of("dispatch")
    if stage == "selection" and sent["payload_sha256"] != plan["selection_payload_sha256"]:
        raise ValueError("payload differs from the frozen plan")
    if stage == "comparison":
        with tarfile.open(root / stage / "dispatch.tar") as archive:
            stream = archive.extractfile("checkpoint.tar")
            assert stream is not None
            same = stream.read() == read_bytes(root / "selection/checkpoint.tar")
        # The worker writes this receipt when the adapter arm starts.
        if ledger.of("artifact", name="C.jsonl"):
            adapters = [json.loads(read_bytes(root / s / "adapter.json")) for s in STAGES]
            same &= adapters[0]["adapter_sha256"] == adapters[1]["adapter_sha256"]
        if not same:
            raise ValueError("the compared adapter differs from the screened checkpoint")
    slots = []
    for job in jobs(stage):
        outputs = pilot._output_rows(root / stage, job, tuple(d.case for d in order))
        for position, d in enumerate(order):
            output = outputs.get(d.case.id)
            if output and (output["position"] != position or type(output["complete"]) is not bool):
                raise ValueError("wrong stream or delivery")
            slots.append(
                dict(
                    id=d.case.id,
                    arm=job.name,
                    family=d.case.family,
                    pair=d.case.pair,
                    question=d.case.item.prompt,
                    output=output,
                )
            )
    return slots


def _arm(rows: list[Row]) -> Row:
    pairs: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        pairs[r["pair"]].append(r)

    def both(key: str) -> list[bool | None]:
        return [
            False if False in v else None if None in v else True
            for v in ([r[key] for r in g] for g in pairs.values())
        ]

    bounds = evaluation._bounds
    kept = [r for r in rows if r["family"] in RETENTION]
    return dict(
        slots=len(rows),
        complete=sum(r["complete"] for r in rows),
        decision=bounds([r["decision"] for r in rows]),
        joint=bounds([r["joint"] for r in rows]),
        decision_pairs=bounds(both("decision")),
        joint_pairs=bounds(both("joint")),
        numeric=bounds([r.get("numeric") for r in rows]),
        severe=bounds([r["severe"] for r in rows]),
        retention=bounds([r["joint"] for r in kept]),
        axes={a: Counter(r["axes"].get(a, "missing") for r in rows) for a in evaluation.AXES},
        limitation_when_required=Counter(
            r["axes"].get("limitation", "missing") for r in rows if r["needs_partial"]
        ),
        limitation_when_answerable=Counter(
            r["axes"].get("limitation", "missing") for r in rows if not r["needs_partial"]
        ),
    )


def evaluate(root: Path, stage: str, expected: str, review: Path | None) -> Row:
    """Score with the registered evaluator, then apply the registered gate without changes."""
    _outside_repository(root, pilot.ROOT)
    slots = replay(root, stage, expected)
    known = {d.case.id: d for d in cases(stage)}
    packets = sorted(
        (evaluation.packet(s, known[s["id"]]) for s in slots if s["output"]),
        key=lambda p: p["key"],
    )
    publish(root / stage / "packets.json", pilot._json(packets))
    reviews = json.loads(read_bytes(review), object_pairs_hook=evaluation._unique) if review else {}
    if set(reviews) - {p["key"] for p in packets}:
        raise ValueError("unknown review key")
    rows = [evaluation.score(s, known[s["id"]], reviews) for s in slots]
    ledger = Ledger(root / stage / "ledger.jsonl")
    (allocation,), release = ledger.of("allocation"), _release(ledger)
    result = dict(
        stage=stage,
        plan=expected,
        evaluator=evaluation.VERSION,
        arms={j.name: _arm([r for r in rows if r["arm"] == j.name]) for j in jobs(stage)},
        disposition=design.disposition(rows, screen=stage == "selection"),
        generation=pilot._generation_usage([dict(job=s["arm"], output=s["output"]) for s in slots]),
        packets_sha256=v2.digest(packets),
        reviews_sha256=v2.digest(reviews),
        ledger_head=ledger.head,
        allocated_seconds=release["elapsed_seconds"],
        charged_cu_at_maximum_rate=round(release["elapsed_seconds"] * transport.MAX_RATE / 3600, 4),
        balance_delta_cu=round(allocation["before"]["balance"] - release["after"]["balance"], 4),
    )
    if review:
        name = f"grades-{result['reviews_sha256']}.json"
        publish(root / stage / name, pilot._json(dict(summary=result, rows=rows)))
        if stage == "selection" and result["disposition"]["all_known"]:
            # The first fully graded screen is final. Changed grades cannot reopen a failed one.
            keys = ("disposition", "reviews_sha256", "packets_sha256")
            publish(root / stage / "decision.json", pilot._json({k: result[k] for k in keys}))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    freeze = commands.add_parser("prepare")
    send = commands.add_parser("dispatch")
    send.add_argument("stage", choices=STAGES)
    send.add_argument("plan_sha256")
    for command in (freeze, send):
        command.add_argument("evidence", type=Path)
        command.add_argument("grant", type=Path)
    close = commands.add_parser("reconcile")
    close.add_argument("stage", choices=STAGES)
    close.add_argument("plan_sha256")
    score = commands.add_parser("evaluate")
    score.add_argument("stage", choices=STAGES)
    score.add_argument("plan_sha256")
    score.add_argument("--review", type=Path)
    receipt = commands.add_parser("training")
    for command in (score, receipt):
        command.add_argument("--root", type=Path, default=RUN)
    args = parser.parse_args()
    if args.action == "prepare":
        print(prepare(args.evidence, args.grant))
    elif args.action == "dispatch":
        dispatch(args.stage, args.plan_sha256, args.evidence, args.grant)
    elif args.action == "reconcile":
        reconcile(args.stage, args.plan_sha256)
    elif args.action == "training":
        print(json.dumps(checkpoint_receipt(args.root), indent=2))
    else:
        result = evaluate(args.root, args.stage, args.plan_sha256, args.review)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    main()
