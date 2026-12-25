"""RES-1029 teacher stages: prepare a frozen bundle, dispatch it once, admit rows from its bytes.

    prepare  STAGE --corpus BUILD --root CAMPAIGN     CPU; writes the bundle and prints its digest
    dispatch STAGE --root CAMPAIGN --sha256 DIGEST    spends one allocation
    admit    STAGE --corpus BUILD --root CAMPAIGN     CPU; deterministic, replayable

The pilot stage carries the reviewer controls. The corpus stage can only be prepared after the
pilot decision, recomputed from the retained bytes, says the teacher and reviewer qualified.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.experiment_ledger import publish, read_bytes
from projects.science import b2_corpus, b2_split, benchmark, campaign, teacher_remote, teacher_rows
from projects.science.b2_recovery_screen import load_exclusions

MODULE = "projects.science.teacher_remote"
STAGES = {"pilot": 120, "corpus": 380}
INPUTS = b2_corpus.DATA / "split-v2-inputs.json"
SPLIT = b2_corpus.DATA / "split-v2.json"
type Row = dict[str, Any]


def _load(corpus: Path, role: str) -> list[Row]:
    """Raw rows of one role, only if they are the committed split's exact bytes."""
    raw = read_bytes(corpus / f"raw-{role}.jsonl")
    frozen = json.loads(SPLIT.read_bytes())["files"][f"raw-{role}.jsonl"]
    if b2_corpus.sha256(raw) != frozen["sha256"]:
        raise b2_corpus.CorpusError(f"raw {role} rows differ from the frozen split")
    return [json.loads(line) for line in raw.splitlines()]


def stage_files(stage: str, corpus: Path, root: Path, quotas: dict[str, dict[str, int]]) -> Row:
    """Every input of one stage, derived only from the frozen split and earlier stages."""
    declared = json.loads(INPUTS.read_bytes())["domains"]
    files: dict[str, bytes] = {}
    if stage == "pilot":
        packets = teacher_rows.packets(_load(corpus, "train"), declared, teacher_rows.PILOT)
        controls = teacher_rows.controls(benchmark.load(), _load(corpus, "train"))
        files["controls.jsonl"] = teacher_rows.jsonl(controls)
    else:
        if not json.loads(read_bytes(root / "pilot" / "decision.json"))["qualified"]:
            raise b2_corpus.CorpusError("the pilot did not qualify the teacher")
        used: dict[str, list[str]] = {}
        for line in read_bytes(root / "pilot" / "packets.jsonl").splitlines():
            packet = json.loads(line)
            used.setdefault(packet["window"], []).append(packet["kind"])
        packets = []
        for role in b2_split.ROLES:
            packets += teacher_rows.packets(
                _load(corpus, role), declared, quotas[role], used if role == "train" else None
            )
    files["packets.jsonl"] = teacher_rows.jsonl(packets)
    files["dispatch.json"] = b2_corpus.canonical(
        {
            "mission": "RES-1029",
            "stage": stage,
            "base": {"pilot": 0, "corpus": 10_000}[stage],
            "jobs": ["teacher", "reviewer"],
        }
    )
    return files


def prepare(stage: str, corpus: Path, root: Path, quotas: dict[str, dict[str, int]]) -> str:
    pilot.source_head()
    files = stage_files(stage, corpus, root, quotas)
    raw = campaign.bundle(MODULE, files)
    digest = b2_corpus.sha256(raw)
    home = root / f"prepared-{stage}"
    home.mkdir(mode=0o700, parents=True)
    for name, data in {**files, "dispatch.tar": raw}.items():
        publish(home / name, data)
    publish(
        home / "plan.json",
        b2_corpus.canonical(
            {
                "stage": stage,
                "source": pilot.source_head(),
                "bundle_sha256": digest,
                "split_sha256": b2_corpus.sha256(SPLIT.read_bytes()),
                "models": {k: v["revision"] for k, v in teacher_remote.MODELS.items()},
                "packets": len(files["packets.jsonl"].splitlines()),
                "quotas": teacher_rows.PILOT if stage == "pilot" else quotas,
                "minutes": STAGES[stage],
            }
        ),
    )
    return digest


def check_prepared(stage: str, root: Path) -> None:
    """Refuse a bundle made from other source or from a split that has since moved."""
    home = root / f"prepared-{stage}"
    plan = json.loads(read_bytes(home / "plan.json"))
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=campaign.ROOT):
        raise ValueError("clean committed source required")
    files = {
        path.name: read_bytes(path)
        for path in home.iterdir()
        if path.name not in {"plan.json", "dispatch.tar"}
    }
    if b2_corpus.sha256(campaign.bundle(MODULE, files)) != plan["bundle_sha256"]:
        raise ValueError("the worker sources changed after preparation")
    roles = json.loads(SPLIT.read_bytes())["roles"]
    packets = [json.loads(line) for line in files["packets.jsonl"].splitlines()]
    if plan["split_sha256"] != b2_corpus.sha256(SPLIT.read_bytes()) or (
        stage == "pilot" and any(roles.get(p["source"]) != "train" for p in packets)
    ):
        raise ValueError("the frozen split changed after preparation")


def admit(stage: str, corpus: Path, root: Path, screen: Any) -> Row:
    """Recompute admission from retained bytes. The reviewer's controls gate every row."""
    packets_raw = read_bytes(root / f"prepared-{stage}" / "packets.jsonl")
    packets = [json.loads(line) for line in packets_raw.splitlines()]
    replies = teacher_rows.by_id(campaign.artifact(root, stage, "teacher.jsonl"))
    reviews = teacher_rows.by_id(campaign.artifact(root, stage, "reviews.jsonl"))
    controls = [
        json.loads(line)
        for line in read_bytes(root / "prepared-pilot" / "controls.jsonl").splitlines()
    ]
    calibration = teacher_rows.calibration(
        controls, teacher_rows.by_id(campaign.artifact(root, "pilot", "controls.jsonl"))
    )
    if stage != "pilot" and not calibration["passed"]:
        raise b2_corpus.CorpusError("the reviewer did not pass its controls")
    rows, reasons = teacher_rows.admit(packets, replies, reviews, screen)
    decision: Row = {
        "stage": stage,
        "calibration": calibration,
        "candidates": len(packets),
        "accepted": len(rows),
        "rejected": reasons,
        "rows_sha256": b2_corpus.sha256(teacher_rows.jsonl(rows)),
        "packets_sha256": b2_corpus.sha256(packets_raw),
    }
    if stage == "pilot":
        gate = teacher_rows.pilot_decision(packets, rows)
        decision["gate"] = gate
        decision["qualified"] = gate["qualified"] and calibration["passed"]
    home = root / stage
    for name, data in (
        ("rows.jsonl", teacher_rows.jsonl(rows)),
        ("packets.jsonl", packets_raw),
        ("decision.json", (json.dumps(decision, indent=1, sort_keys=True) + "\n").encode()),
    ):
        publish(home / name, data)
    return decision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "dispatch", "admit"))
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--quotas", type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        quotas = json.loads(args.quotas.read_bytes()) if args.quotas else {}
        print(prepare(args.stage, args.corpus, root, quotas))
    elif args.action == "dispatch":
        raw = read_bytes(root / f"prepared-{args.stage}" / "dispatch.tar")
        check_prepared(args.stage, root)
        campaign.dispatch(root, args.stage, MODULE, raw, args.sha256, STAGES[args.stage])
    else:
        screen = load_exclusions(args.evidence / "RES-1028", args.evidence / "RES-1029")
        print(json.dumps(admit(args.stage, args.corpus, root, screen), indent=1))


if __name__ == "__main__":
    os.umask(0o077)
    main()
