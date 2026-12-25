"""RES-1029 corrective campaign: freeze one plan, spend one allocation on it, admit by replay.

    prepare  --corpus BUILD --controls DIR --archive OASST --root CAMPAIGN    CPU; prints the digest
    dispatch --root CAMPAIGN --plan DIGEST --evidence STORE                   spends one allocation
    replay   --root CAMPAIGN --plan DIGEST --evidence STORE                   CPU; checks every gate

The plan binds every stage bundle and every file that can change a decision: split, lineage,
prompts, workers, checks, thresholds, controls and models. Each gate is computed from retained
bytes, written once and bound to the ledger. A later stage recomputes the gates before it.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.experiment_ledger import publish, read_bytes
from projects.reason.pilot_run import Ledger
from projects.science import (
    b2_corpus,
    b2_split,
    benchmark,
    campaign,
    retention,
    retention_remote,
    teacher_prompts,
    teacher_rows,
    teacher_serve,
)
from projects.science.b2_recovery_screen import load_exclusions

DATA = b2_corpus.DATA
INPUTS, LINEAGE, SPLIT = (
    DATA / "split-v2-inputs.json",
    DATA / "lineage-v3.json",
    DATA / "split-v3.json",
)
BATCHES = tuple(f"corpus-{letter}" for letter in "abcdef")
# In running order. The retention replies are needed for any training, so they do not wait for the
# last corpus batches. The number is the time a stage must still have before it starts: a batch is
# judged only after all its replies exist, so one that cannot finish is not begun.
STAGES = {
    "qualify": 25,
    "correct-pilot": 40,
    **dict.fromkeys(BATCHES[:3], 50),
    "retention": 20,
    **dict.fromkeys(BATCHES[3:], 50),
}
BASES = {name: 200_000 * (n + 1) for n, name in enumerate(STAGES)}
HOLD_MINUTES = 340
# Ceilings. A window yields at most three question kinds, so a scarce domain gets fewer rows.
QUOTAS = {
    "train": {d: 45 if d in teacher_rows.PRIORITY else 28 for d in b2_split.DOMAINS},
    "validation": dict.fromkeys(b2_split.DOMAINS, 5),
    "screen": dict.fromkeys(b2_split.DOMAINS, 4),
}
# Fewer packets than this in any domain is a coverage failure, not a smaller corpus.
FLOORS = {"train": 20, "validation": 4, "screen": 2}
# Everything that can change a prompt, a verdict or an admission.
BOUND = (
    *(
        f"projects/science/{name}.py"
        for name in (
            "b2_corpus",
            "b2_raw",
            "b2_recovery_screen",
            "b2_split",
            "benchmark",
            "campaign",
            "quantities",
            "retention",
            "retention_remote",
            "teacher_prompts",
            "teacher_rows",
            "teacher_run",
            "teacher_serve",
        )
    ),
    *(
        f"projects/science/b2/{name}.json"
        for name in (
            "concept-split",
            "controls-v3",
            "corpus-report",
            "lineage-v3",
            "recovery-sources",
            "retention-v2",
            "split-v2-inputs",
            "split-v3",
        )
    ),
    "projects/reason/conversation/recovery_colab.py",
    "projects/reason/pilot_run.py",
    *campaign.SHARED,
)
type Row = dict[str, Any]


def bound_files() -> dict[str, str]:
    return {name: b2_corpus.sha256(read_bytes(campaign.ROOT / name)) for name in sorted(set(BOUND))}


def _load(corpus: Path, role: str) -> list[Row]:
    """Raw rows of one role, only if they are the committed split's exact bytes."""
    raw = read_bytes(corpus / f"raw-{role}.jsonl")
    frozen = json.loads(SPLIT.read_bytes())["files"][f"raw-{role}.jsonl"]
    if b2_corpus.sha256(raw) != frozen["sha256"]:
        raise b2_corpus.CorpusError(f"raw {role} rows differ from the frozen split")
    return [json.loads(line) for line in raw.splitlines()]


def _lines(raw: bytes) -> list[Row]:
    return [json.loads(line) for line in raw.splitlines()]


def load_controls(directory: Path) -> list[Row]:
    """The frozen pairs, only if they match the committed digests."""
    frozen = json.loads((DATA / "controls-v3.json").read_bytes())
    documents = {}
    for name, expected in frozen["files"].items():
        raw = read_bytes(directory / name)
        if b2_corpus.sha256(raw) != expected:
            raise b2_corpus.CorpusError(f"controls differ from their commitment: {name}")
        documents[name] = json.loads(raw)
    passages = {p["passage_id"]: p["passage"] for p in documents["passages.json"]}
    roles = json.loads(SPLIT.read_bytes())["roles"]
    return teacher_rows.controls(documents["pairs.json"], passages, roles)


def plan_packets(corpus: Path, earlier: Sequence[Row]) -> tuple[list[Row], dict[str, list[Row]]]:
    """The fresh pilot packets and the corpus packets, which never repeat an earlier request."""
    declared = json.loads(INPUTS.read_bytes())["domains"]
    exposed = frozenset(p for packet in earlier for p in packet["passages"])
    train = _load(corpus, "train")
    fresh = teacher_rows.packets(train, declared, teacher_rows.PILOT, exposed=exposed)
    used: dict[str, list[str]] = {}
    for packet in [*earlier, *fresh]:
        used.setdefault(packet["window"], []).append(packet["kind"])
    everything: list[Row] = []
    for role in b2_split.ROLES:
        rows = train if role == "train" else _load(corpus, role)
        found = teacher_rows.packets(
            rows,
            declared,
            QUOTAS[role],
            used if role == "train" else None,
            # The behaviour screen needs answers whose final value can be recomputed.
            only=("calculation",) if role == "screen" else None,
            exact=False,
        )
        supplied = collections.Counter(p["domain"] for p in found)
        if short := {d for d in b2_split.DOMAINS if supplied[d] < FLOORS[role]}:
            raise b2_corpus.CorpusError(f"{role}: too few windows for {sorted(short)}")
        everything += [{**p, "role": role} for p in found]
    # Each batch holds an equal share of every role and domain, so stopping early keeps coverage.
    batches = {name: everything[n :: len(BATCHES)] for n, name in enumerate(BATCHES)}
    return [{**p, "role": "train"} for p in fresh], batches


def stage_files(
    corpus: Path, controls: Path, archive: Path, earlier: Sequence[Row]
) -> dict[str, dict[str, bytes]]:
    fresh, batches = plan_packets(corpus, earlier)
    out: dict[str, dict[str, bytes]] = {}

    def dispatch(stage: str, jobs: list[str], every: bool) -> bytes:
        return b2_corpus.canonical(
            {
                "mission": "RES-1029",
                "stage": stage,
                "base": BASES[stage],
                "jobs": jobs,
                "review_every": every,
            }
        )

    out["qualify"] = {
        "controls.jsonl": teacher_rows.jsonl(load_controls(controls)),
        "dispatch.json": dispatch("qualify", ["controls"], True),
    }
    out["correct-pilot"] = {
        "packets.jsonl": teacher_rows.jsonl(fresh),
        "dispatch.json": dispatch("correct-pilot", ["teacher", "reviews"], True),
    }
    for name, packets in batches.items():
        out[name] = {
            "packets.jsonl": teacher_rows.jsonl(packets),
            "dispatch.json": dispatch(name, ["teacher", "reviews"], False),
        }
    prompts = retention.select(archive, benchmark.load())
    if retention.record(archive, prompts) != json.loads((DATA / "retention-v2.json").read_bytes()):
        raise b2_corpus.CorpusError("retention prompts differ from their commitment")
    out["retention"] = {
        "retention.jsonl": teacher_rows.jsonl(
            [{"id": p["id"], "messages": [{"role": "user", "content": p["text"]}]} for p in prompts]
        ),
        "dispatch.json": b2_corpus.canonical({"mission": "RES-1029", "stage": "retention"}),
    }
    return {name: out[name] for name in STAGES}


def _module(stage: str) -> str:
    return retention_remote.MODULE if stage == "retention" else teacher_serve.MODULE


def prepare(corpus: Path, controls: Path, archive: Path, root: Path) -> str:
    head = pilot.source_head()
    earlier = _lines(read_bytes(root / "pilot" / "packets.jsonl"))
    files = stage_files(corpus, controls, archive, earlier)
    home = root / "corrective"
    home.mkdir(mode=0o700)
    stages = {}
    for name, found in files.items():
        raw = campaign.bundle(_module(name), found)
        (home / name).mkdir(mode=0o700)
        for filename, data in {**found, "dispatch.tar": raw}.items():
            publish(home / name / filename, data)
        stages[name] = {
            "bundle_sha256": b2_corpus.sha256(raw),
            "minutes": STAGES[name],
            "rows": {n: len(d.splitlines()) for n, d in found.items() if n.endswith(".jsonl")},
        }
    plan = {
        "schema": "RES1029-CORRECTIVE-PLAN-1",
        "source": head,
        "ledger_head": Ledger(root / "ledger.jsonl", atomic=True).head,
        "bound": bound_files(),
        "stages": stages,
        "models": {
            role: {k: spec[k] for k in ("repository", "revision", "file", "sha256", "licence")}
            for role, spec in teacher_serve.MODELS.items()
        },
        "engine": teacher_serve.ENGINE,
        "thresholds": {
            "calibration": teacher_rows.CONTROL_LIMITS,
            "pilot_accepted": teacher_rows.PILOT_ACCEPTED,
            "pilot_domain_accepted": teacher_rows.PILOT_DOMAIN_ACCEPTED,
        },
        "axes": teacher_prompts.AXES,
        "quotas": QUOTAS,
        "hold_minutes": HOLD_MINUTES,
        "authorization": campaign.AUTHORIZATION,
    }
    raw = b2_corpus.canonical(plan)
    publish(home / "plan.json", raw)
    return b2_corpus.sha256(raw)


def check_plan(root: Path, expected: str) -> tuple[Row, list[campaign.Stage]]:
    """The exact frozen plan, with every bound file and bundle still as it was."""
    home = root / "corrective"
    raw = read_bytes(home / "plan.json")
    if b2_corpus.sha256(raw) != expected:
        raise ValueError("plan differs from the reviewed digest")
    plan: Row = json.loads(raw)
    current = bound_files()
    if moved := sorted(
        n for n in plan["bound"].keys() | current if plan["bound"].get(n) != current.get(n)
    ):
        raise ValueError(f"bound files changed after preparation: {moved}")
    stages = []
    if set(plan["stages"]) != set(STAGES):
        raise ValueError("the plan does not hold the registered stages")
    # The plan is stored with sorted keys, so the running order comes from the registration.
    for name in STAGES:
        entry = plan["stages"][name]
        bundle = read_bytes(home / name / "dispatch.tar")
        inputs = {
            path.name: read_bytes(path)
            for path in (home / name).iterdir()
            if path.name != "dispatch.tar" and path.is_file()
        }
        if (
            b2_corpus.sha256(bundle) != entry["bundle_sha256"]
            or campaign.bundle(_module(name), inputs) != bundle
        ):
            raise ValueError(f"{name}: bundle differs from the plan")
        stages.append(
            campaign.Stage(name, _module(name), bundle, entry["bundle_sha256"], entry["minutes"])
        )
    return plan, stages


class Gates:
    """Every decision of the campaign, recomputed from retained and registered bytes."""

    def __init__(self, root: Path, plan_sha256: str, screen: Any) -> None:
        self.root, self.plan, self.screen = root, plan_sha256, screen

    def _artifact(self, stage: str, name: str) -> bytes:
        repaired = self.root / f"{stage}-r1"
        return campaign.artifact(self.root, repaired.name if repaired.is_dir() else stage, name)

    def _input(self, stage: str, name: str) -> bytes:
        return read_bytes(self.root / "corrective" / stage / name)

    def compute(self, stage: str) -> tuple[Row, dict[str, bytes]]:
        decision: Row = {"stage": stage, "plan_sha256": self.plan}
        if stage == "qualify":
            controls = self._input(stage, "controls.jsonl")
            replies = self._artifact(stage, "controls.jsonl")
            result = teacher_rows.calibration(_lines(controls), teacher_rows.by_id(replies))
            return {
                **decision,
                "calibration": result,
                "controls_sha256": b2_corpus.sha256(controls),
                "replies_sha256": b2_corpus.sha256(replies),
                "open": result["passed"],
            }, {}
        if stage == "retention":
            raw = self._artifact(stage, "retention.jsonl")
            found = teacher_rows.by_id(raw)
            done = sum(r["finish"] == "eos" for r in found.values())
            return {
                **decision,
                "replies": len(found),
                "complete": done,
                "replies_sha256": b2_corpus.sha256(raw),
                "open": done > 0,
            }, {}
        packets_raw = self._input(stage, "packets.jsonl")
        packets = _lines(packets_raw)
        teacher, reviews = (
            self._artifact(stage, "teacher.jsonl"),
            self._artifact(stage, "reviews.jsonl"),
        )
        rows, records, reasons = teacher_rows.admit(
            packets, teacher_rows.by_id(teacher), teacher_rows.by_id(reviews), self.screen
        )
        files = {
            "rows.jsonl": teacher_rows.jsonl(rows),
            "provenance.jsonl": teacher_rows.jsonl(records),
        }
        decision |= {
            "candidates": len(packets),
            "accepted": len(rows),
            "rejected": reasons,
            "summary": teacher_rows.summary(reasons),
            "packets_sha256": b2_corpus.sha256(packets_raw),
            "teacher_sha256": b2_corpus.sha256(teacher),
            "reviews_sha256": b2_corpus.sha256(reviews),
            "files": {n: b2_corpus.sha256(d) for n, d in files.items()},
            "open": True,
        }
        if stage == "correct-pilot":
            decision["gate"] = teacher_rows.pilot_decision(packets, rows)
            decision["open"] = decision["gate"]["qualified"]
        return decision, files

    def verify(self, stage: str) -> Row:
        """A recorded decision counts only if it recomputes and the ledger names it."""
        raw = read_bytes(self.root / "corrective" / stage / "decision" / "decision.json")
        recorded = Ledger(self.root / "ledger.jsonl", atomic=True).of("decision", stage=stage)
        decision, files = self.compute(stage)
        if (
            b2_corpus.canonical(decision) != raw
            or [r["sha256"] for r in recorded] != [b2_corpus.sha256(raw)]
            or any(
                read_bytes(self.root / "corrective" / stage / "decision" / n) != d
                for n, d in files.items()
            )
        ):
            raise ValueError(f"{stage}: the recorded decision does not replay")
        return decision

    def decide(self, stage: str, ledger: Ledger) -> bool:
        """Compute, write once and bind one decision. Earlier gates must still replay as open."""
        for earlier in list(STAGES)[: min(list(STAGES).index(stage), 2)]:
            if not self.verify(earlier)["open"]:
                raise ValueError(f"{stage} ran although {earlier} is closed")
        decision, files = self.compute(stage)
        raw = b2_corpus.canonical(decision)
        home = self.root / "corrective" / stage / "decision"
        home.mkdir(mode=0o700)
        for name, data in {**files, "decision.json": raw}.items():
            publish(home / name, data)
        ledger.append("decision", stage=stage, sha256=b2_corpus.sha256(raw), open=decision["open"])
        shown = {k: v for k, v in decision.items() if k not in ("rejected", "files")}
        print(json.dumps(shown, sort_keys=True), flush=True)
        return bool(decision["open"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "dispatch", "replay"))
    parser.add_argument("--root", type=Path, required=True)
    for name in ("corpus", "controls", "archive", "evidence"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--plan")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        print(prepare(args.corpus, args.controls, args.archive, root))
        return
    _, stages = check_plan(root, args.plan)
    screen = load_exclusions(args.evidence / "RES-1028", args.evidence / "RES-1029")
    gates = Gates(root, args.plan, screen)
    if args.action == "replay":
        ledger = Ledger(root / "ledger.jsonl", atomic=True)
        for record in ledger.of("decision"):
            decision = gates.verify(record["stage"])
            print(json.dumps({"stage": record["stage"], "open": decision["open"]}))
        return
    if pilot.source_head() != json.loads(read_bytes(root / "corrective/plan.json"))["source"]:
        raise ValueError("dispatch requires the clean source commit the plan was made from")
    campaign.session(root, "corrective", stages, gates.decide, HOLD_MINUTES)


if __name__ == "__main__":
    os.umask(0o077)
    main()
