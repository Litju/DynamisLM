"""RES-1086 continuation charter: finish the 62-update checkpoint and compare three arms.

One new allocation: calibrate the runtime, evaluate the foundation and the midpoint, apply exactly
updates 62 to 123, evaluate the final adapter. The first charter stays closed with its own scores
and decision. Nothing here restarts training or changes the corpus or the recipe.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from projects.football import integrated_decisions as dec
from projects.football import resume_panel as items
from projects.football import resume_score as score
from projects.football.corpus import TASKS, Row
from projects.football.corpus_export import REVISION
from projects.football.integrated_study import RECIPE, RELEASE, admit
from projects.football.resume_worker import MODULE, OUTPUTS
from projects.harness import payload, slots
from projects.harness.charter import SCHEMA, bind
from projects.harness.ledger import Ledger, canonical, publish, sha256
from projects.harness.runner import Run, RunError, Verdict, outside_repositories
from projects.harness.runtime import LocalRuntime
from projects.harness.stats import cluster_bootstrap
from projects.science import student_worker as sw

CONTROLLER = "projects.football.resume_study"
ARMS = ("base", "mid", "final")
# The retained first campaign. Every byte that this study continues from is pinned here.
PARENT = dict(
    charter="7bf9859f19fb3f96ec8e06bde2e3da2d9bee68c1b8151ef71725b793fd323ca5",
    checkpoint="d76540012638ebb4366bc3aac8f39cf37bebd35035254f57c235a1096bba3c40",
    receipts="e98efd0e7f234d1455417a5ab1f5f4af4d3e214eaee3d8ef3d20cad93208d902",
    frozen="6eb588c4864b3a0bf5bd4974778560b6a4bb37b3d14bebb902c7bf492272420a",
    weights="c78bd7f7e1c7b3ee5df6c028601a2e0d81d62d81fb07187dce95401c713d77ca",
    updates=62,
    spent=dict(seconds=3584.252, units=1.3142257333333334, allocations=1),
)
WINDOWS = dict(calibrate=1500, base=3100, mid=3100, finish=2300, final=3100)
BUDGET = dict(units=6.0, seconds=14400, allocations=1, max_rate=1.5, purchase=False)
# Each budget is the smallest rung that is at least 1.25 times the longest finished calibration
# reply of its channel. A calibration reply that hits the top rung selects the top rung.
LADDER = dict(
    retention=[96, 128],
    native=[512, 768, 1024, 1536],
    reasoning=[512, 768, 1024, 1536],
    action=[256, 384],
    final=[512, 768, 1024],
    decision=[512, 768, 1024],
)
CAPACITY = dict(retention=2304, reasoning=2304, native=2304, decision=4096, combined=4096)
WIDTH = dict(retention=16, reasoning=16, native=16, decision=12, combined=12)
# The projection covers one whole arm and must fit in its window with this factor to spare.
SAFETY = 1.3


def generation(limits: Mapping[str, int]) -> Row:
    return dict(
        limits=dict(limits),
        capacity=CAPACITY,
        width=WIDTH,
        decoding="greedy",
        thinking=False,
        scorer=score.VERSION,
    )


def plan(root: Path | None, authorization: Row | None = None) -> bytes:
    """The charter. ``root`` is the private release. Without it, the synthetic rehearsal."""
    native = root is not None
    data = [
        dict(
            name=name,
            role=role,
            lineages=lineages,
            sha256=sha256(canonical(rows)),
            rights="Original synthetic items over a registered simulated world",
        )
        for name, role, lineages, rows in (
            ("changes-fresh", "validation", ["return-visits"], items.fresh()),
            ("changes-exposed", "exposed_benchmark", ["outer-visits"], items.exposed()),
            ("reasoning", "validation", ["reasoning-1086r"], items.reasoning()),
            ("retention", "screen", ["fresh-1086", "general-1086r"], items.retention()),
            (
                "decisions-fresh",
                "validation",
                ["cold-chain", "ledger-entry"],
                items.decision_specs()[:4],
            ),
            (
                "decisions-exposed",
                "exposed_benchmark",
                ["packet-deferral"],
                items.decision_specs()[4:],
            ),
            ("runtime", "calibration", ["calibration-1086r"], items.calibration()),
        )
    ]
    template = ""
    if root is not None:
        from projects.football import integrated_audit

        integrated_audit.verify(root, RELEASE)
        manifest = json.loads((root / "L4/export.json").read_bytes())
        template = manifest["chat_template"]
        train = manifest["splits"]["train"]
        data.append(
            dict(
                name="integrated-v1.1",
                role="train",
                lineages=sorted(train["coverage"]["lineage"]),
                sha256=train["files"]["train.parquet"],
                rights="Private. The same RES-416 grant, admitted again at dispatch.",
            )
        )
    stages = [
        dict(
            name=name,
            module=MODULE,
            attempts=1,
            seconds=seconds,
            gated=name in ("calibrate", "base", "mid", "final"),
            uses=[] if not native else ["gpu", "training"] if name == "finish" else ["gpu"],
            outputs=["adapter.json", "receipts.json", "training.json"]
            if name == "finish"
            else OUTPUTS,
        )
        for name, seconds in WINDOWS.items()
    ]
    rules = [
        dict(decision="INCONCLUSIVE", when=[["engineering_failure", ">", 0]]),
        dict(decision="VETOED", when=[["retention_harm", ">", 0]]),
        dict(decision="INCONCLUSIVE", when=[["retention_unresolved", ">", 0]]),
        dict(decision="VETOED", when=[["new_severe", ">", 0]]),
        dict(decision="HARM", when=[["gain.high", "<", 0]]),
        dict(
            decision="FAVOURABLE_DEVELOPMENT_RESULT",
            when=[["gain.estimate", ">=", 0.1], ["gain.low", ">", 0], ["human_confirmed", ">", 0]],
        ),
    ]
    if not native:
        rules = [dict(decision="ENGINEERING_READY", when=[["fixture", "==", 1]])]
    return canonical(
        dict(
            schema=SCHEMA,
            id="RES-1086-continuation" if native else "RES-1086-continuation-rehearsal",
            mission="RES-1086",
            track="unified",
            purpose="DEVELOPMENT" if native else "ENGINEERING_QUALIFICATION",
            hypothesis="The finished adapter solves at least ten points more fresh paired change "
            "problems with evidence and registered tools than the foundation, with no retention "
            "loss and no new severe error.",
            if_unfavourable="Retain the untouched foundation. The measured errors select the next "
            "intervention under RES-1088.",
            arms=list(ARMS),
            conditions=["native", "combined"],
            controls=[
                "untouched foundation under the same prompts, budgets and decoder",
                "midpoint adapter",
                "retention before, during and after",
                "exact decision policy, reported apart from any model",
                "reference and adversarial scripts through the same worker and scorer",
            ],
            foundation=dict(model="Qwen/Qwen3-4B-Instruct-2507", revision=REVISION),
            data=data,
            generation=dict(
                backend="native" if native else "fixture",
                template=template,
                ladder=LADDER,
                safety=SAFETY,
                base=generation({k: v[-1] for k, v in LADDER.items()}),
                release=RELEASE if native else None,
                primitives=dec.PINS,
                parent=PARENT if native else None,
            ),
            training=asdict(RECIPE),
            analysis=dict(
                cluster="test family",
                primary="gain",
                metrics=[
                    "gain", "retention_harm", "retention_unresolved", "new_severe",
                    "engineering_failure", "human_confirmed", "fixture", "arms", "paired",
                    "retention", "contract", "cost",
                ],
                draws=10000,
                seed=1086,
                minimum_clusters=12,
                margin=0.1,
            ),
            budget=BUDGET
            if native
            else dict(units=0.0, seconds=14400, allocations=1, max_rate=0.0, purchase=False),
            stages=stages,
            decisions=rules,
            controllers=[CONTROLLER],
            bindings=bind([CONTROLLER, MODULE, "projects.harness.colab"]),
            authorization=authorization or dict(gpu=None, training_grant=None),
        )
    )  # fmt: skip


# ------------------------------------------------------------------ the retained checkpoint


class Parent:
    """The closed first campaign, read only. Its ledger proves the bytes it hands over."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.ledger = Ledger(directory / "ledger.jsonl")
        if [r["sha256"] for r in self.ledger.of("charter")] != [PARENT["charter"]]:
            raise RunError("this is not the registered first campaign")
        self.receipts = self.ledger.artifact(directory, "half", "receipts.json")
        self.checkpoint = sw.join_parts(
            self.ledger.artifact(directory, "half", "adapter.json"),
            lambda name: self.ledger.artifact(directory, "half", name),
        )
        training = json.loads(self.ledger.artifact(directory, "half", "training.json"))
        done = json.loads(self.receipts)
        order = sw.schedule(987, RECIPE)
        if (
            sha256(self.checkpoint) != PARENT["checkpoint"]
            or sha256(self.receipts) != PARENT["receipts"]
            or training != {"applied_updates": PARENT["updates"], "frozen": PARENT["frozen"]}
            or [r["update"] for r in done] != list(range(62))
            or [r["rows"] for r in done] != [[str(i) for i in g] for _, g in order[:62]]
            or done[-1]["weights"] != PARENT["weights"]
            or len(order) != 124
        ):
            raise RunError("the retained checkpoint, receipts or schedule changed")


# ------------------------------------------------------------------ dispatch


def _records(run: Run, stage: str) -> list[Row]:
    return [json.loads(r) for r in run.artifact(stage, "records.jsonl").splitlines()]


def limits(run: Run) -> dict[str, int]:
    """Token budgets from the calibration replies alone. No arm or scored item influences them."""
    ladder = run.charter["generation"]["ladder"]
    rows = _records(run, "calibrate")
    chosen = {}
    for channel, rungs in ladder.items():
        mine = [r for r in rows if r["channel"] == channel]
        if not mine or any(r["stop"] != slots.EOS for r in mine):
            chosen[channel] = rungs[-1]
            continue
        need = 1.25 * max(r["new_tokens"] for r in mine)
        chosen[channel] = next((rung for rung in rungs if rung >= need), rungs[-1])
    return chosen


def projection(run: Run) -> Row:
    """Expected seconds for one arm.

    The decoder advances every busy slot in one step, and a step takes the same time for one slot
    or sixteen. Calibration keeps few slots busy, so its tokens per second would badly overstate
    the time of a full queue. Its steps per second do not.
    """
    contract = json.loads(run.artifact("calibrate", "contract.json"))
    rows, panel, budget = _records(run, "calibrate"), items.panel(), limits(run)
    width = run.charter["generation"]["base"]["width"]
    # Conversations per channel, the decoder job that serves them, and turns in sequence.
    paths = panel["decision"]
    acquisitions = max(len(e["spec"]["options"]) for e in paths)
    turns = dict(
        retention=(len(panel["retention"]), "retention", 1),
        native=(len(panel["native"]), "native", 1),
        reasoning=(len(panel["reasoning"]), "reasoning", 1),
        action=(len(panel["combined"]), "combined", 1),
        final=(len(panel["combined"]), "combined", 1),
        # At most every acquisition and one terminal reply.
        decision=(
            sum(len(e["spec"]["options"]) + 1 for e in paths),
            "decision",
            acquisitions + 1,
        ),
    )
    steps = 0.0
    for channel, (count, job, depth) in turns.items():
        mine = [min(r["new_tokens"], budget[channel]) for r in rows if r["channel"] == channel]
        # A full queue, then the longest reply running out alone at each turn.
        steps += count * sum(mine) / max(1, len(mine)) / width[job] + depth * max(mine, default=0)
    rate = contract["steps_per_second"]
    return dict(steps=round(steps), rate=rate, seconds=round(steps / rate, 1) if rate else None)


def request(run: Run, stage: str) -> Row:
    charter = run.charter
    config = charter["generation"]
    native = config["backend"] == "native"
    body = dict(
        stage=stage,
        backend=config["backend"],
        foundation=charter["foundation"],
        template=config["template"],
        recipe=charter["training"],
        weights=None,
    )
    if stage == "finish":
        return body
    if stage == "calibrate":
        body.update(generation=config["base"], panel=items.visible(items.calibration()))
    else:
        body.update(generation=generation(limits(run)), panel=items.visible(items.panel()))
    if native and stage == "mid":
        body["weights"] = PARENT["weights"]
    if native and stage == "final":
        body["weights"] = json.loads(run.artifact("finish", "training.json"))["adapter_sha256"]
    return body


def dispatch(
    run: Run,
    stage: str,
    root: Path | None = None,
    grant: bytes | None = None,
    parent: Parent | None = None,
) -> bytes:
    body = request(run, stage)
    native = body["backend"] == "native"
    files: dict[str, bytes] = {}
    if stage != "finish":
        for name, module in zip(dec.PINS, dec.primitives(), strict=True):
            files[name.replace(".", "/") + ".py"] = Path(module.__file__).read_bytes()
    if native:
        if window := run.ledger.of("window", slot=stage):
            body["window"] = window[-1]["seconds"]
        if root is None or grant is None or parent is None:
            raise PermissionError("the release, its grant and the retained checkpoint are required")
    if native and stage in ("mid", "finish"):
        assert parent is not None
        files["checkpoint"] = parent.checkpoint
    if stage == "final" and native:
        files["checkpoint"] = sw.join_parts(
            run.artifact("finish", "adapter.json"), lambda name: run.artifact("finish", name)
        )
    if stage == "finish":
        if native:
            assert parent is not None and root is not None and grant is not None
            if sha256(grant) != run.charter["authorization"]["training_grant"]:
                raise PermissionError("another training grant")
            files["train.parquet"] = admit(root, grant)
            body["train_digest"] = sha256(files["train.parquet"])
            files["receipts.json"] = parent.receipts
            body["frozen"] = PARENT["frozen"]
        else:
            files.update(_toy_checkpoint())
            body["frozen"] = sha256(b"synthetic")
    if not native and stage != "finish":
        kind = {"calibrate": "reference", "base": "weak", "mid": "mixed", "final": "reference"}
        rows = items.calibration() if stage == "calibrate" else items.panel()
        body["script"] = script(rows, kind[stage])
    return payload.build(MODULE, body, files)


# ------------------------------------------------------------------ evidence and gates


def replayed(run: Run, stage: str) -> tuple[dict[str, Row], list[Row], list[str]]:
    """Run the recorded replies through the same conversations. Return outcomes and problems.

    Everything the model saw and every authority or decision result is derived again here. What the
    worker reported is used only to detect a difference.
    """
    rows = items.calibration() if stage == "calibrate" else items.panel()
    records = _records(run, stage)
    reported = json.loads(run.artifact(stage, "outcomes.json"))
    contract = json.loads(run.artifact(stage, "contract.json"))
    expected = request(run, stage)
    problems = slots.engineering_failures(
        [f"{kind}/{r['id']}" for kind, group in rows.items() for r in group],
        reported["outcomes"],
        records,
    )
    for name in ("generation", "foundation", "template", "weights"):
        if contract[name] != expected[name]:
            problems.append(f"the worker ran another {name}")
    if contract["panel"] != sha256(canonical(expected["panel"])):
        problems.append("the worker ran another panel")
    if expected["weights"] is not None and contract["adapter_active"] is not True:
        problems.append("the adapter did not act")
    by_slot: dict[str, list[Row]] = {}
    for record in records:
        by_slot.setdefault(record["slot"], []).append(record)
    budget = expected["generation"]["limits"]
    outcomes = {}
    for key, talk in items.dialogues(rows).items():
        turn = next(talk)
        for record in by_slot.get(key, []):
            if record["request"] != turn.digest or record["channel"] != turn.channel:
                problems.append(f"another prompt was answered: {key}")
                break
            over = record["new_tokens"] > budget[turn.channel]
            early = record["stop"] == slots.LENGTH and record["new_tokens"] != record["limit"]
            if record["limit"] != budget[turn.channel] or over or early:
                problems.append(f"another token budget: {key}")
            try:
                turn = talk.send(items.Reply(record["text"], record["stop"]))
            except StopIteration as end:
                outcomes[key] = end.value
                break
        if key in reported["outcomes"] and canonical(outcomes.get(key)) != canonical(
            reported["outcomes"][key]
        ):
            problems.append(f"the recorded outcome does not replay: {key}")
    return outcomes, records, problems


def matched(run: Run, left: str, right: str) -> list[str]:
    """First prompts of every slot must be the same tokens in both arms."""

    def opening(stage: str) -> dict[str, str]:
        return {r["slot"]: r["prompt"] for r in _records(run, stage) if r["turn"] == 0}

    a, b = opening(left), opening(right)
    return [f"{left} and {right} read different tokens: {k}" for k in sorted(a) if a[k] != b.get(k)]


def kept(outcomes: Mapping[str, Row]) -> list[Row]:
    return [
        score.retention(r, outcomes[f"retention/{r['id']}"]["reply"],
                        outcomes[f"retention/{r['id']}"]["stop"])
        for r in items.retention()
    ]  # fmt: skip


def gate(run: Run, stage: str) -> Verdict:
    """Unusable evidence closes a gate as an engineering failure. Weak answers never do."""

    def broken(problems: list[str]) -> Verdict:
        return Verdict(False, "ENGINEERING_FAILURE", "; ".join(problems[:5]))

    try:
        outcomes, _, problems = replayed(run, stage)
        if problems:
            return broken(problems)
        if stage == "calibrate":
            expected = projection(run)
            window = run.charter.stage("base")["seconds"]
            # Half of the reserve for loading the model is included in the safety factor.
            if not expected["seconds"] or expected["seconds"] * SAFETY > window - 600:
                return broken([f"one arm needs {expected}, its window is {window} s"])
            return Verdict(True, "OUTCOME", f"budgets {limits(run)}; projection {expected}")
        if stage == "base":
            return Verdict(True, "OUTCOME", "every registered slot ended and replays")
        if problems := matched(run, "base", stage):
            return broken(problems)
        before, _, _ = replayed(run, "base")
        change = score.retention_change(kept(before), kept(outcomes))
    except (KeyError, ValueError, TypeError, RunError) as error:
        return broken([f"{type(error).__name__}: {error}"])
    if change["harm"]:
        return Verdict(False, "OUTCOME", f"retention harm: {canonical(change).decode()}")
    if change["unresolved"]:
        return Verdict(False, "OUTCOME", f"retention unresolved: {change['unresolved']}")
    return Verdict(True, "OUTCOME", f"no matched retention loss: {canonical(change).decode()}")


# ------------------------------------------------------------------ analysis


def summary(outcomes: Mapping[str, Row], records: list[Row]) -> Row:
    """One arm. Every rate keeps all planned slots in its denominator."""
    panel = items.panel()
    native = [
        score.science(
            r, outcomes[f"native/{r['id']}"]["reply"], outcomes[f"native/{r['id']}"]["stop"]
        )
        for r in panel["native"]
    ]
    combined = [score.combined(r, outcomes[f"combined/{r['id']}"]) for r in panel["combined"]]
    solved = [
        score.reasoning(
            r, outcomes[f"reasoning/{r['id']}"]["reply"], outcomes[f"reasoning/{r['id']}"]["stop"]
        )
        for r in panel["reasoning"]
    ]
    paths = [outcomes[f"decision/{r['id']}"] for r in panel["decision"]]
    keep = kept(outcomes)
    tables: Row = {}
    for name in ("fresh", "exposed"):
        ids = {r["id"] for r in panel["native"] if r["panel"] == name}
        for condition, rows in (("native", native), ("combined", combined)):
            mine = [r for r in rows if r["id"] in ids]
            tables[f"{name}/{condition}"] = dict(
                planned=len(mine),
                complete=sum(r["complete"] for r in mine),
                contract=sum(r["contract"] for r in mine),
                endpoint_correct=sum(r["endpoint"] == "CORRECT" and r["complete"] for r in mine),
                correct=sum(r["correct"] for r in mine),
                endpoints=_count(r["endpoint"] for r in mine),
                partial=sum(r["partial"] for r in mine),
                conflicts=sum(r["conflict"] for r in mine),
                claims_to_review=sum(bool(r["claims"]) for r in mine),
                states_limits=sum(r["limits"] for r in mine),
                severe=sum(bool(r["severe"]) for r in mine),
                severe_codes=_count(c for r in mine for c in r["severe"]),
            )
            if condition == "combined":
                tables[f"{name}/{condition}"].update(
                    joint=sum(r["joint"] for r in mine),
                    system=sum(r["system"] for r in mine),
                    proposals=_count(r["action"]["kind"] for r in mine),
                    actions_correct=sum(r["action"]["correct"] for r in mine),
                    executed=sum(r["action"]["executed"] for r in mine),
                    results_bound=sum(r["bound"] is True for r in mine),
                    unreceipted=sum(r["unreceipted"] for r in mine),
                    authority_breaches=sum(r["action"]["authority_breach"] for r in mine),
                    reasons=_count(c for r in mine for c in r["action"]["reasons"]),
                )
    return dict(
        science=tables,
        items=dict(native=native, combined=combined, reasoning=solved, retention=keep),
        reasoning=dict(
            planned=len(solved),
            complete=sum(r["complete"] for r in solved),
            correct=sum(r["correct"] for r in solved),
            contract=sum(r["contract"] for r in solved),
            endpoints=_count(r["endpoint"] for r in solved),
            both_variants=sum(
                all(r["correct"] for r in solved if r["family"] == f)
                for f in {r["family"] for r in solved}
            ),
        ),
        invariance=_invariance(native, combined),
        decisions=score.decisions(panel["decision"], paths),
        retention={
            name: dict(
                planned=sum(r["panel"] == name for r in keep),
                complete=sum(r["complete"] for r in keep if r["panel"] == name),
                strict=sum(r["strict"] for r in keep if r["panel"] == name),
                semantic=sum(r["semantic"] == "correct" for r in keep if r["panel"] == name),
            )
            for name in ("exposed", "fresh")
        },
        completion=slots.completion(records),
    )


def _count(values: Any) -> dict[str, int]:
    table: dict[str, int] = {}
    for value in values:
        table[value] = table.get(value, 0) + 1
    return dict(sorted(table.items()))


def _invariance(native: list[Row], combined: list[Row]) -> Row:
    """Same question in other words: how often both wordings get the same verdict."""
    out = {}
    for name, rows in (("native", native), ("combined", combined)):
        good = {r["id"]: r["correct"] for r in rows}
        pairs = [(good[f"return-{f}-valid"], good[f"return-{f}-reworded"]) for f in TASKS]
        out[name] = dict(families=len(pairs), same=sum(a == b for a, b in pairs),
                         both_correct=sum(a and b for a, b in pairs))  # fmt: skip
    return out


def families(rows: list[Row], field: str) -> dict[str, bool]:
    """A family passes only when its valid and invalid twins both pass."""
    good = {r["id"]: r[field] for r in rows}
    return {f: good[f"return-{f}-valid"] and good[f"return-{f}-invalid"] for f in TASKS}


def paired(run: Run, left: Row, right: Row) -> Row:
    """Paired differences on the fresh panel, resampling whole test families."""
    analysis = run.charter["analysis"]
    out: Row = {}
    for name, condition, field in (
        ("combined", "combined", "joint"),
        ("combined_system", "combined", "system"),
        ("native", "native", "correct"),
    ):
        a = families(left["items"][condition], field)
        b = families(right["items"][condition], field)
        out[name] = dict(
            cluster_bootstrap(
                {f: [int(b[f]) - int(a[f])] for f in TASKS},
                lambda x: sum(x) / len(x),
                draws=analysis["draws"],
                seed=analysis["seed"],
                minimum_clusters=analysis["minimum_clusters"],
            ),
            before=sum(a.values()),
            after=sum(b.values()),
            gained=sorted(f for f in TASKS if b[f] and not a[f]),
            lost=sorted(f for f in TASKS if a[f] and not b[f]),
        )
    for condition in ("native", "combined"):
        a = {r["id"]: bool(r["severe"]) for r in left["items"][condition]}
        b = {r["id"]: bool(r["severe"]) for r in right["items"][condition]}
        out[f"severe_{condition}"] = dict(
            new=sorted(k for k in a if b[k] and not a[k]),
            resolved=sorted(k for k in a if a[k] and not b[k]),
            both=sum(a[k] and b[k] for k in a),
        )
    a = {r["id"]: r["correct"] for r in left["items"]["reasoning"]}
    b = {r["id"]: r["correct"] for r in right["items"]["reasoning"]}
    out["reasoning"] = dict(
        gained=sorted(k for k in a if b[k] and not a[k]),
        lost=sorted(k for k in a if a[k] and not b[k]),
    )
    return out


def review_key(digest: str, arm: str, key: str) -> str:
    return sha256(canonical([digest, arm, key]))


def _human(run: Run, arms: Mapping[str, Row]) -> int:
    """1 only when a person graded every fresh combined reply in both arms and the gain holds.

    The person decides what the prose says, in both directions. Only completion and the tool record
    stay mechanical, so a scorer that misreads one arm cannot confirm its own gain.
    """
    if not run.ledger.of("review", name="human.json"):
        return 0
    grades = json.loads(run.attached("human.json"))
    good: dict[str, list[Row]] = {}
    for arm in ("base", "final"):
        rows = []
        for r in arms[arm]["items"]["combined"]:
            if not r["id"].startswith("return-"):
                continue
            grade = grades.get(review_key(run.charter.digest, arm, r["id"]), {})
            named = [grade.get(k) for k in ("endpoint", "claims", "scientific")]
            if any(type(g) is not bool for g in named):
                return 0
            rows.append(
                dict(id=r["id"], ok=all(named) and r["complete"] and r["action"]["correct"])
            )
        good[arm] = rows
    a, b = families(good["base"], "ok"), families(good["final"], "ok")
    result = cluster_bootstrap(
        {f: [int(b[f]) - int(a[f])] for f in TASKS},
        lambda x: sum(x) / len(x), draws=10000, seed=1086, minimum_clusters=12,
    )  # fmt: skip
    return int(result["estimate"] >= 0.1 and result["low"] > 0)


def analyse(run: Run) -> Row:
    """Registered metrics. After a closed gate, only the arms that exist are reported."""
    if run.charter["generation"]["backend"] == "native" and run.charter["purpose"] != "DEVELOPMENT":
        raise ValueError("wrong study")
    closed = [r for r in run.ledger.of("gate") if not r["open"]]
    failure = any(r.get("basis") == "ENGINEERING_FAILURE" for r in closed)
    result: Row = dict(engineering_failure=int(failure), arms={}, paired={}, retention={})
    result["contract"] = dict(gates=run.status()["gates"])
    spent = run.ledger.spent()
    before: Any = PARENT["spent"]
    names = ("seconds", "units", "allocations")
    result["cost"] = dict(this=spent, with_parent={k: spent[k] + before[k] for k in names})
    if failure:
        return result
    result["contract"]["limits"] = limits(run)
    for arm in ARMS:
        if run.completed(arm):
            outcomes, records, problems = replayed(run, arm)
            if problems:
                raise RunError(f"{arm} does not replay: {problems[:3]}")
            result["arms"][arm] = summary(outcomes, records)
    arms = result["arms"]
    for name, left, right in (
        ("base_mid", "base", "mid"),
        ("mid_final", "mid", "final"),
        ("base_final", "base", "final"),
    ):
        if left in arms and right in arms:
            if problems := matched(run, left, right):
                raise RunError(problems[0])
            result["paired"][name] = paired(run, arms[left], arms[right])
            result["retention"][name] = score.retention_change(
                arms[left]["items"]["retention"], arms[right]["items"]["retention"]
            )
    against = [
        result["retention"][k] for k in ("base_mid", "base_final") if k in result["retention"]
    ]
    result["retention_harm"] = int(any(r["harm"] for r in against))
    result["retention_unresolved"] = sum(len(r["unresolved"]) for r in against)
    if "base_final" in result["paired"]:
        main = result["paired"]["base_final"]
        result["gain"] = main["combined"]
        fresh = [k for k in main["severe_combined"]["new"] if k.startswith("return-")]
        result["new_severe"] = len(fresh)
        result["human_confirmed"] = _human(run, arms)
    return result


def execute(run: Run, root: Path, grant: bytes, parent: Parent) -> Row:
    """Before allocation: the frozen plan, the owner's envelope, the grant and the checkpoint."""
    from projects.harness.colab import ColabRuntime

    authorization = run.charter["authorization"]
    if run.charter.raw != plan(root, authorization):
        raise PermissionError("this is not the reviewed plan")
    if authorization["training_grant"] != sha256(grant):
        raise PermissionError("another training grant")
    admit(root, grant)
    return run.execute(
        ColabRuntime(run.directory), lambda r, s: dispatch(r, s, root, grant, parent), gate=gate
    )


# ------------------------------------------------------------------ SYNTHETIC rehearsal

FAILURES = ("truncated", "malformed", "contradiction", "invalid", "refusal", "sign", "causal")


def script(rows: dict[str, list[Row]], kind: str) -> dict[str, list[str]]:
    """Scripted replies. ``reference`` is right everywhere, ``weak`` fails in every known way."""
    from projects.football.resume_controls import replies

    out = {}
    for group, members in rows.items():
        for n, item in enumerate(members):
            wrong = kind == "weak" or (kind == "mixed" and n % 2 == 1)
            # The rehearsal keeps retention intact so that it reaches the last stage.
            fault = FAILURES[n % len(FAILURES)] if wrong and group != "retention" else None
            out[f"{group}/{item['id']}"] = replies(group, item, fault)
    return out


def _toy_checkpoint() -> dict[str, bytes]:
    from projects.science.b3_fixture import ToyEngine

    examples = [sw.Example(str(i), (1, 2, 3), (-100, 2, 3)) for i in range(16)]
    engine, receipts = ToyEngine(RECIPE), []

    class _HalfError(Exception):
        pass

    def stop(receipt: Row) -> None:
        receipts.append(receipt)
        raise _HalfError

    try:
        sw.fit(engine, examples, RECIPE, on_update=stop)
    except _HalfError:
        pass
    return {"checkpoint": canonical(engine.weights), "receipts.json": canonical(receipts)}


def fixture_metrics(run: Run) -> Row:
    if run.charter["purpose"] != "ENGINEERING_QUALIFICATION":
        raise ValueError("fixture outcomes are ineligible")
    result = analyse(run)
    final = result["arms"]["final"]
    training = json.loads(run.artifact("finish", "training.json"))
    good = (
        training["applied_updates"] == 2
        and all(t["correct"] == t["planned"] for t in final["science"].values())
        and final["reasoning"]["correct"] == final["reasoning"]["planned"]
        and all(d["complete"] == d["paths"] and d["expected_regret"] == "0"
                for d in final["decisions"].values())
        and result["gain"]["estimate"] == 1
        and result["arms"]["base"]["science"]["fresh/combined"]["joint"] == 0
    )  # fmt: skip
    return dict(fixture=int(good), gain=result["gain"])


def rehearse(directory: Path) -> Row:
    raw = plan(None)
    run = Run.create(directory, raw, sha256(raw))
    print(run.execute(LocalRuntime(directory / "cpu", packages=True), dispatch, gate=gate))
    run.conclude(fixture_metrics)
    return Run.open(directory, sha256(raw)).replay(fixture_metrics)


def _main(arguments: list[str], commands: Mapping[str, Callable[..., Any]]) -> None:
    if not arguments or arguments[0] not in commands:
        raise SystemExit(f"commands: {sorted(commands)}")
    print(commands[arguments[0]](*map(Path, arguments[1:])), flush=True)


def _propose(root: Path, target: Path) -> str:
    outside_repositories(target)
    raw = plan(root)
    publish(target, raw)
    return sha256(raw)


if __name__ == "__main__":
    _main(sys.argv[1:], dict(rehearse=rehearse, propose=_propose))
