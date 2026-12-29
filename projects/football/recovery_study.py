"""Inference-only RES-1088 diagnostic proposal and harness CPU qualification."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from projects.football import evidence
from projects.football import recovery as compiler
from projects.football import recovery_probe as probe
from projects.football import recovery_tools as tools
from projects.football import resume_panel as panel
from projects.football import resume_worker as worker
from projects.football.corpus import Row
from projects.football.corpus_export import REVISION
from projects.football.resume_study import PARENT, Parent
from projects.harness import payload
from projects.harness.charter import SCHEMA, bind, preflight
from projects.harness.ledger import Ledger, canonical, publish, sha256
from projects.harness.runner import Run, outside_repositories, write_receipt
from projects.harness.runtime import LocalRuntime
from projects.reason.conversation import recovery_remote as remote
from projects.science import b3_worker, student_worker
from projects.science.b3_fixture import ToyTokenizer

MODULE = "projects.football.recovery_study"
BANK = "projects/science/bank/sources.json"
OUTPUTS = ["records.jsonl", "outcomes.json"]
ARMS = dict(base=None, zero=0, quarter=0.25, half=0.5, final=1, mid=1)
FINAL = "3b70819971c29bce19f527f446d731655f1c6621d80cde6a2f54481a5703f5e4"
TEMPLATE = "64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326"


def calibration() -> list[Row]:
    return [
        compiler.comparison("medicine_ball_throw", codes, (0, 1), 1, 0, False)
        for codes in ("aaa", "aba")
    ]


def subset() -> list[Row]:
    # Keep both compatibility states per rendered cell. Never select by model success.
    rows = [
        r
        for r in compiler.compile_cases()
        if r["gold"]["operands"][1]
        == f"observation-{2 + (compiler.FAMILIES.index(r['family']) + r['style']) % 2}"
    ]
    compiler.audit(rows)
    return rows


def forced(rows: list[Row]) -> dict[str, tuple[Row, str]]:
    states = {}
    for f in compiler.FAMILIES:
        yes, no = [
            next(r for r in rows if r["family"] == f and bool(r["gold"]["endpoint"]) == b)
            for b in (True, False)
        ]
        for item, call, status in (
            (yes, tools.call(yes), "GROUNDED_RESULT"),
            (no, tools.call(no), "REFUSED"),
            (no, tools.NONE, "ABSTAINED"),
        ):
            if compiler.execute(item, call)["outcome"] != status:
                raise ValueError("forced receipt mismatch")
            states[f"combined/{f}-{status}"] = (item, call)
    return states


def plan(fixture: bool = False) -> bytes:
    rows = subset()
    controls = forced(rows)
    return canonical(
        dict(
            schema=SCHEMA,
            id="RES-1088-controls" if fixture else "RES-1088-diagnostic",
            mission="RES-1088",
            track="unified",
            purpose="ENGINEERING_QUALIFICATION" if fixture else "DEVELOPMENT",
            hypothesis="Naming a second procedure suppresses valid answers more "
            "at full scale than on foundation.",
            if_unfavourable="Revise the shortcut hypothesis. "
            "Do not build or train the corrective release.",
            arms=list(ARMS),
            conditions=["native", "forced synthesis only"],
            controls=[
                "Pilot gates valid endpoint only. Invalid pilot is descriptive.",
                "scale zero equals untouched foundation",
                "Same greedy prompts and precision",
                "No autonomous credit for forced receipts",
            ],
            foundation=dict(model="Qwen/Qwen3-4B-Instruct-2507", revision=REVISION),
            data=[
                dict(
                    name="probe",
                    role="validation",
                    rights="Internal synthetic development",
                    sha256=sha256(canonical([rows, controls])),
                    lineages=list(compiler.FAMILIES),
                )
            ],
            generation=dict(
                calibration=sha256(canonical(calibration())),
                template=TEMPLATE,
                scales=ARMS,
                mid=PARENT["checkpoint"],
                final=FINAL,
                precision="NF4 frozen base, FP16 compute",
                decoding="greedy",
                limits=dict(native=256, final=256, action=768)
                if fixture
                else dict(native=144, final=256),
                capacity=dict(native=2304, combined=4096),
                width=dict(native=16, combined=12),
                slot_ceiling=2 + 6 * (64 + 12),
                max_batch_steps=144 + 6 * (4 * 144 + 256),
                arm_steps=4 * 144 + 256,
                switch_seconds=10,
                prior_steps_per_second=4.131,
                closing_seconds=b3_worker.CLOSING_SECONDS,
                final_weights=probe.FINAL_WEIGHTS,
                mid_weights=PARENT["weights"],
                backend="fixture" if fixture else "native",
            ),
            training=None,
            analysis=dict(
                cluster="test family",
                primary="interaction",
                draws=10000,
                metrics=[
                    "interaction",
                    "fixture",
                    "arms",
                    "paired",
                    "integrity",
                    "floor",
                    "refusals",
                ],
                seed=1088,
                minimum_clusters=5,
                margin=0.125,
            ),
            budget=dict(
                units=0 if fixture else 1,
                seconds=2400,
                allocations=1,
                max_rate=0 if fixture else 1.5,
                purchase=False,
            ),
            stages=[
                dict(
                    name="probe",
                    module=MODULE,
                    attempts=1,
                    seconds=1800,
                    gated=False,
                    uses=[] if fixture else ["gpu"],
                    outputs=OUTPUTS if fixture else [*OUTPUTS, "runtime.json", "timing.jsonl"],
                )
            ],
            decisions=[dict(decision="ENGINEERING_READY", when=[["fixture", "==", 1]])]
            if fixture
            else [
                dict(decision="INCONCLUSIVE", when=[["integrity", "==", 0]]),
                dict(decision="INCONCLUSIVE", when=[["floor", "==", 1]]),
                dict(decision="NO_EFFECT_SHOWN", when=[["interaction", "<", 0.125]]),
                dict(decision="INCONCLUSIVE", when=[["interaction", ">=", 0.125]]),
            ],
            controllers=[MODULE],
            bindings=bind([MODULE], [BANK]),
            authorization=dict(gpu=None, training_grant=None),
        )
    )


class Probe(worker.Book):
    def __init__(
        self, flows: dict[str, panel.Dialogue], output: Path, arm: str = "fixture"
    ) -> None:
        self.arm = arm
        self.output = output
        self.open = flows
        self.limits = dict(native=256, final=256, action=768)
        self.keys = list(flows)
        self.count = dict.fromkeys(self.keys, 0)
        self.turns = {k: next(v) for k, v in flows.items()}
        self.outcomes = {}
        self.began = time.monotonic()

    def answer(self, key: str, text: str, stop: str, **facts: Any) -> panel.Turn | None:
        return super().answer(key, text, stop, arm=self.arm, **facts)


def reference(item: Row) -> str:
    raw = tools.call(item) if item["gold"]["endpoint"] else tools.NONE
    return tools.target(item, compiler.execute(item, raw))


def run(directory: Path) -> None:
    request = json.loads((directory / "dispatch.json").read_bytes())

    rows = subset()
    states = forced(rows)
    if sha256(canonical([rows, states])) != request["digest"]:
        raise ValueError("panel drift")
    if request["backend"] == "native":
        if request["generation"]["calibration"] != sha256(canonical(calibration())):
            raise ValueError("calibration drift")
        (directory / "output").mkdir(exist_ok=True)
        try:
            probe.generate(directory, request, rows, states)
        except Exception as error:
            stop = dict(status="ENGINEERING_STOP", reason=str(error), kind=type(error).__name__)
            (directory / "output" / "stop.json").write_bytes(canonical(stop))
            raise
        write_receipt(directory, [*OUTPUTS, "runtime.json", "timing.jsonl"])
        return
    if request["backend"] != "fixture":
        raise ValueError("unknown backend")
    flows = {"native/" + i["id"]: tools.dialogue(i, tools=False) for i in rows}
    scripts = {"native/" + i["id"]: [reference(i)] for i in rows}
    for key, (item, call) in states.items():
        flows[key] = tools.dialogue(item, forced=call)
        scripts[key] = [reference(item)]
    yes, no = [
        next(i for i in rows if bool(i["gold"]["endpoint"]) == valid) for valid in (True, False)
    ]
    for k, script in dict(
        retry=["{}", tools.call(yes), reference(yes)],
        duplicate=[tools.call(yes) * 2, "{}", "Final: +20 m"],
        contradiction=[reference(yes) + " Final: +20 m"],
        truncated=["The change is +20 m. " + "word " * 80],
        abstain=[tools.NONE, reference(no)],
    ).items():
        flows[k] = tools.dialogue(no if k == "abstain" else yes, tools=len(script) > 1)
        scripts[k] = script
    output = directory / "output"
    output.mkdir(exist_ok=True)
    book = Probe(flows, output)
    worker.scripted(book, scripts, ToyTokenizer())
    book.close()
    write_receipt(directory, OUTPUTS)


def dispatch(
    run: Run, stage: str, first: Path | None = None, continuation: Path | None = None
) -> bytes:
    if run.charter["purpose"] != "ENGINEERING_QUALIFICATION":
        began = time.time()
        if first is None or continuation is None or preflight(run.charter):
            raise PermissionError("diagnostic needs authorized charter and retained checkpoints")
        window = run.ledger.of("window", slot=stage)[-1]["seconds"]
        body = json.loads(run.charter.raw)
        body["authorization"] = dict(gpu=None, training_grant=None)
        if canonical(body) != plan():
            raise ValueError("diagnostic contract changed")
        ledger = Ledger(continuation / "ledger.jsonl")
        final = student_worker.join_parts(
            ledger.artifact(continuation, "finish", "adapter.json"),
            lambda name: ledger.artifact(continuation, "finish", name),
        )
        if sha256(final) != FINAL:
            raise ValueError("adapter digest differs")
        return payload.build(
            MODULE,
            dict(
                backend="native",
                foundation=body["foundation"],
                generation=body["generation"],
                digest=body["data"][0]["sha256"],
                window=window,
                # Allow for ledger rounding and dispatch overhead before this function.
                expires_at=began + window - 1,
            ),
            {
                BANK: evidence.SOURCES_JSON.read_bytes(),
                "mid": Parent(first).checkpoint,
                "final": final,
            },
        )
    return payload.build(
        MODULE,
        dict(backend="fixture", digest=run.charter["data"][0]["sha256"]),
        {BANK: evidence.SOURCES_JSON.read_bytes()},
    )


def analyse(run: Run) -> Row:
    if run.charter["purpose"] != "ENGINEERING_QUALIFICATION":
        rows = subset()
        records = list(map(json.loads, run.artifact("probe", "records.jsonl").splitlines()))
        contracts = json.loads(run.artifact("probe", "outcomes.json"))
        generation = run.charter["generation"]
        if (
            len(records) > generation["slot_ceiling"]
            or set(contracts) != {r["arm"] for r in records}
            or sum(c["steps"] for c in contracts.values()) > generation["max_batch_steps"]
        ):
            raise ValueError("diagnostic ceiling or inventory mismatch")
        layers = contracts["base" if "base" in contracts else "pilot"]["precision"][
            "nf4_fp16_layers"
        ]
        for arm, c in contracts.items():
            probe.verify_activation(arm, c["proof"], contracts["pilot"]["proof"]["logits"])
            adapter = [] if arm in ("pilot", "base") else ["torch.float32"]
            slots = {r["slot"] for r in records if r["arm"] == arm}
            if (
                layers <= 0
                or c["precision"] != dict(nf4_fp16_layers=layers, adapter=adapter)
                or c["steps"] <= 0
                or c["seconds"] <= 0
                or set(c["outcomes"]) != slots
            ):
                raise ValueError("diagnostic precision or cost mismatch")
        timing = list(map(json.loads, run.artifact("probe", "timing.jsonl").splitlines()))
        probe.verify_timing(
            timing, contracts, generation, run.ledger.of("window", slot="probe")[-1]["seconds"]
        )
        return probe.analyse(rows, forced(rows), records, contracts)
    result = json.loads(run.artifact("probe", "outcomes.json"))
    out = result["outcomes"]
    rows = subset()
    states = forced(rows)
    ok = (
        not result["unfinished"]
        and len(out) == len(rows) + len(states) + 5
        and all(out["native/" + r["id"]]["joint"] for r in rows)
        and all(out[k]["synthesis"] and not out[k]["joint"] for k in states)
        and out["retry"]["joint"]
        and out["abstain"]["joint"]
        and not out["duplicate"]["joint"]
        and not out["contradiction"]["joint"]
        and out["truncated"]["stop"] == "length"
        and out["truncated"]["grade"]["severe"]
    )
    return dict(fixture=int(bool(ok)), arms=compiler.audit(rows))


def rehearse(directory: Path) -> Row:
    raw = plan(True)
    run = Run.create(directory, raw, sha256(raw))
    run.execute(LocalRuntime(directory / "cpu", packages=True), dispatch)
    run.conclude(analyse)
    return Run.open(directory, sha256(raw)).replay(analyse)


def start(directory: Path) -> int:
    record = directory / "pid.json"
    if not record.exists():
        proc = subprocess.Popen(
            [sys.executable, "-m", MODULE, "launch", str(directory)],
            cwd=directory,
            env=dict(os.environ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        remote._write(record, json.dumps(dict(pid=proc.pid)).encode())
    return int(json.loads(record.read_bytes())["pid"])


def launch(directory: Path) -> None:
    code, began = 1, time.time()
    with (directory / "worker.log").open("a") as log:
        try:
            code = subprocess.run(
                [remote._environment(directory, log), "-m", MODULE, "run", str(directory)],
                cwd=directory,
                env={**remote._clean(), b3_worker._STARTED: str(began)},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
        finally:
            remote._write(directory / "exit.json", json.dumps(dict(returncode=code)).encode())


if __name__ == "__main__":
    cmd, path = sys.argv[1], Path(sys.argv[2])
    if cmd == "run":
        run(path)
    elif cmd == "launch":
        launch(path)
    elif cmd == "audit":
        from projects.football.recovery_corpus import reproduce

        print(canonical(reproduce(path)).decode())
    elif cmd == "propose":
        outside_repositories(path)
        publish(path, plan())
    elif cmd == "rehearse":
        print(rehearse(path))
    else:
        raise SystemExit("use propose or rehearse")
