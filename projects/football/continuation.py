"""RES-1084 continuation from the seven retained batches, one stage per T4."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from projects.football import comparison as study
from projects.football import review, worker
from projects.football.cases import build_cases
from projects.harness import charter, payload, runner
from projects.harness.colab import ColabRuntime
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runtime import Runtime

MODULE = "projects.football.continuation"
PARENT = "8590762e623de395803b5f4e862154f60ef7c0f4620a0de9c9716bbb4caf0f7a"
LEDGER = "689a5ec77dc78c3b1ed02563f5e6465848da28c42fda66c0178e14d96d1a8976"
SLOTS = ("continue_c", "begin_d", "finish_d", study.STAGE)
PREFIX = ("A_native.jsonl", "B_evidence.jsonl", "C_tools.turn1.jsonl")
QUOTE = (
    "Up to 4 sequential T4 allocations, 75 minutes and 2.5 existing CU each, "
    "300 minutes and 10 CU total"
)


def batches(slot: str) -> range:
    first = 7 + 3 * SLOTS.index(slot)
    return range(first, first + 3)


def plan(quote: str | None = None) -> bytes:
    body = json.loads(study.colab_proposal_charter())
    body["id"] += "-CONTINUATION"
    body["controls"].append(f"Retain batches 0-6 from {PARENT}, ledger {LEDGER}")
    body["bindings"].update(charter.bind([MODULE]))
    body["budget"].update(allocations=4, seconds=18000, units=10)
    if quote is not None:
        if quote != QUOTE:
            raise ValueError("authorization differs")
        body["authorization"]["gpu"] = dict(quote=quote, allocations=4, seconds=18000, units=10)
    stage = body["stages"][0]
    body["stages"] = [
        {
            **stage,
            "module": MODULE,
            "name": slot,
            "seconds": 3900,
            "outputs": [
                *(stage["outputs"] if slot == study.STAGE else ["runtime.json"]),
                *(f"batch-{i}.json" for i in batches(slot)),
            ],
        }
        for slot in SLOTS
    ]
    return canonical(body)


class Continuation(runner.Run):
    def _allocate(
        self,
        runtime: Runtime,
        pending: list[Mapping[str, Any]],
        payload: runner.Payload,
        validators: Mapping[str, runner.Validator],
        gate: runner.Gate | None,
        hold: float,
    ) -> None:
        # The shared runner normally pools the time of all pending stages.
        before = self.ledger.spent()
        super()._allocate(runtime, pending[:1], payload, validators, gate, min(hold, 4500))
        after = self.ledger.spent()
        if after["seconds"] - before["seconds"] > 4500 or after["units"] - before["units"] > 2.5:
            raise RuntimeError("single allocation exceeded its envelope")


def prefix(parent: Path) -> dict[str, bytes]:
    prior = runner.Run.open(parent, PARENT)
    if sha256(prior.ledger.path.read_bytes()) != LEDGER or prior.ledger.unreleased():
        raise ValueError("wrong or unreleased parent")
    files = {}
    for name in PREFIX:
        raw = (parent / "inference.0" / name).read_bytes()
        (record,) = prior.ledger.of("artifact", name=name)
        if sha256(raw) != record["sha256"]:
            raise ValueError("parent output differs")
        files[name] = raw
    return files


def dispatch(run: runner.Run, slot: str) -> bytes:
    files = {name: run.attached(name) for name in PREFIX}
    for previous in SLOTS[: SLOTS.index(slot)]:
        for i in batches(previous):
            name = f"batch-{i}.json"
            files[name] = run.artifact(previous, name)
    request = {
        "stage": slot,
        "window": 3900,
        "generation": study.GENERATION,
        "foundation": study.FOUNDATION,
        "prefix": {k: sha256(v) for k, v in files.items()},
        "fixture": run.charter["purpose"] == "ENGINEERING_QUALIFICATION",
    }
    files.update({name: (run.root / name).read_bytes() for name in study.DATA_FILES})
    return payload.build(MODULE, request, files, root=run.root)


class StageCompleteError(Exception):
    """The next batch belongs to the next allocation."""


def run_worker(directory: Path) -> None:
    request = json.loads((directory / "dispatch.json").read_bytes())
    out = directory / "output"
    out.mkdir(exist_ok=True)
    for name, digest in request["prefix"].items():
        if sha256((directory / name).read_bytes()) != digest:
            raise ValueError("checkpoint mismatch")
    slot = request["stage"]
    work = batches(slot)
    fixture = request["fixture"]
    if fixture:
        publish(out / "runtime.json", canonical({"device": "CPU_FIXTURE"}))
    else:
        from projects.reason.conversation import recovery_remote

        recovery_remote._verify_runtime(out)
    cases = build_cases()
    cached = []
    for name, n in zip(PREFIX, (24, 24, 8), strict=True):
        rows = list(map(json.loads, (directory / name).read_bytes().splitlines()))
        if [r["id"] for r in rows] != [c.case_id for c in cases[:n]]:
            raise ValueError("wrong parent order")
        cached.extend([rows[j : j + 8] for j in range(0, n, 8)])
    generate = worker._generate_batch
    index = 0

    def resume(
        tokenizer: Any, model: Any, message_lists: Any, **kwargs: Any
    ) -> list[dict[str, Any]]:
        nonlocal index
        i = index
        if i >= work.stop:
            raise ValueError("unexpected extra batch")
        index += 1
        if i < 7:
            return cached[i]
        key = sha256(canonical([i, message_lists, kwargs]))
        name = f"batch-{i}.json"
        if i < work.start:
            record = json.loads((directory / name).read_bytes())
            if record["request"] != key:
                raise ValueError("prompt or generation settings changed")
            return list(record["rows"])
        if fixture:
            rows = [
                dict(
                    text="Synthetic reply",
                    completed=True,
                    finish="eos",
                    prompt_tokens=1,
                    completion_tokens=2,
                    elapsed_seconds=0.0,
                )
                for _ in message_lists
            ]
        else:
            rows = generate(tokenizer, model, message_lists, **kwargs)
        publish(out / name, canonical(dict(request=key, rows=rows)))
        print(f"saved batch {i} ({len(rows)} generations)", flush=True)
        if index == work.stop and slot != study.STAGE:
            raise StageCompleteError
        return rows

    # Only this isolated worker process redirects generation. Reuse the frozen turn loop.
    worker._generate_batch = resume
    try:
        worker._run_native(
            request, cases, out, model_loader=(lambda *_: (None, None)) if fixture else None
        )
    except StageCompleteError:
        if slot == study.STAGE:
            raise
    finally:
        worker._generate_batch = generate
    if index != work.stop:
        raise ValueError("unexpected batch count")
    outputs = ["runtime.json", *(f"batch-{i}.json" for i in work)]
    if slot == study.STAGE:
        outputs.extend((*worker.OUTPUT_FILES, *worker.TURN_FILES))
    runner.write_receipt(directory, outputs)


def validate(files: Mapping[str, bytes], parent: Mapping[str, bytes]) -> None:
    study._validate_outputs(files)
    for name in PREFIX:
        if not files[name].startswith(parent[name]):
            raise ValueError("retained rows changed")


def execute(run: runner.Run, runtime: Runtime) -> None:
    originals = {name: run.attached(name) for name in PREFIX}
    for slot in SLOTS:
        if run.completed(slot):
            continue
        run.execute(
            runtime, dispatch, validators={study.STAGE: lambda files: validate(files, originals)}
        )
        if not run.completed(slot):
            raise RuntimeError(str(run.status()))
        print(run.status(), flush=True)
    publish(run.directory / "packets.json", canonical(study.review_packets(run)))
    publish(
        run.directory / "controls.json",
        canonical(review.controls(run.charter.digest, build_cases())),
    )


def start(directory: Path) -> int:
    worker.MODULE = MODULE
    return worker.start(directory)


if __name__ == "__main__":
    command, path = sys.argv[1:3]
    directory = Path(path)
    if command == "launch":
        worker.MODULE = MODULE
        sys.exit(worker.launch(directory))
    elif command == "run":
        run_worker(directory)
    elif command == "plan":
        publish(directory, plan(sys.argv[3] if len(sys.argv) > 3 else None))
    elif command == "dispatch":
        raw = Path(sys.argv[3]).read_bytes()
        if raw != plan(QUOTE):
            raise ValueError("wrong continuation charter")
        inputs = prefix(Path(sys.argv[4]))
        campaign = Continuation.create(directory, raw, sha256(raw))
        for name, content in inputs.items():
            campaign.attach(name, content)
        execute(campaign, ColabRuntime(directory))
    else:
        raise SystemExit("expected plan or dispatch")
