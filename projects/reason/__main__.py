"""Public DynamisLM-Reason engineering pipeline."""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
import time
from pathlib import Path

from projects.reason import native_response, reserve_isolation, sft, supervision
from projects.reason.evaluation import public_cases
from projects.reason.experiment import Assets, finish, generate
from projects.reason.experiment_ledger import init, read_bytes
from projects.reason.experiment_plan import ROOT, prepare_plan
from projects.reason.pilot_experiment import ARMS, PilotArm

TRAINED_PILOT_ARMS = [arm for arm, spec in ARMS.items() if spec.trained]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cases", help="list the public synthetic case inventory")
    native_response.arguments(
        commands.add_parser(
            "native", help="verify a visible native answer or replay a bounded repair"
        )
    )
    prepare = commands.add_parser("prepare", help="freeze an experiment manifest")
    prepare.add_argument("--output", type=Path, required=True)
    mode = prepare.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture", action="store_true")
    mode.add_argument("--spec", type=Path)
    corpus = commands.add_parser("prepare-supervision", help="build public C04 supervision")
    corpus.add_argument("--output", type=Path, required=True)
    corpus.add_argument("--tokenizer", type=Path, required=True)

    for name in ("generate", "verify", "score", "replay"):
        command = commands.add_parser(name)
        command.add_argument("--experiment", type=Path, required=True)
        command.add_argument("--manifest-sha256", required=True)
        command.add_argument("--native", type=Path, help="verified local tokenizer snapshot")
        if name == "generate":
            command.add_argument(
                "--session-seconds", type=float, help="assert the frozen session reservation"
            )
            command.add_argument("--limit", type=int, help="maximum new matrix slots this session")
            command.add_argument("--weights", type=Path)
            command.add_argument("--binary", type=Path)
            command.add_argument(
                "--prior-runtime-stopped",
                action="store_true",
                help="confirm offline runtime shutdown after an unclean exit",
            )
            command.add_argument(
                "--authorization", help="owner approval reference frozen in the plan"
            )

    commands.add_parser(
        "reserve-isolation",
        add_help=False,
        help="custodian-run RES-947 reserve isolation check; prints one JSON object",
    )
    training = commands.add_parser("train", help="run C07 on the exact internal C04 TRAIN shard")
    training.add_argument("--native", type=Path, required=True)
    training.add_argument("--bundle", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument(
        "--arm", type=sft.SupervisionArm, choices=list(sft.SupervisionArm), required=True
    )
    training.add_argument("--grant", type=Path, help="apply the live RES-416 grant path")
    training.add_argument("--resume", type=Path)
    training.add_argument("--resume-sha256")
    training.add_argument("--stop-at", type=int)
    training.add_argument("--deadline-seconds", type=float, help="stop cleanly after this")

    shards = commands.add_parser(
        "prepare-pilot-shards", help="write the five exact RES-947 pilot TRAIN shards"
    )
    shards.add_argument("--output", type=Path, required=True)
    pilot = commands.add_parser(
        "train-pilot", help="run the frozen singleton pilot schedule on one exact TRAIN shard"
    )
    pilot.add_argument("--native", type=Path, required=True)
    pilot.add_argument("--bundle", type=Path, required=True)
    pilot.add_argument("--output", type=Path, required=True)
    pilot.add_argument("--arm", type=PilotArm, choices=TRAINED_PILOT_ARMS, required=True)
    pilot.add_argument("--resume", type=Path)
    pilot.add_argument("--resume-sha256")
    pilot.add_argument("--stop-at", type=int)
    pilot.add_argument("--deadline-seconds", type=float, help="stop cleanly after this")
    return parser


def _resume(args: argparse.Namespace) -> sft.ResumeCheckpoint | None:
    if (args.resume is None) != (args.resume_sha256 is None):
        raise ValueError("resume requires both checkpoint path and retained SHA-256")
    return sft.ResumeCheckpoint(args.resume, args.resume_sha256) if args.resume else None


def _deadline(seconds: float | None) -> float:
    """Convert a relative training budget to the trainer's absolute monotonic deadline."""
    if seconds is None:
        return float("inf")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("--deadline-seconds must be positive and finite")
    return time.monotonic() + seconds


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments[:1] == ["reserve-isolation"]:
        # Its own fail-closed parser: exactly one JSON object, never argument or exception text.
        return reserve_isolation.main(arguments[1:])
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "native":
            native_response.respond(args)
            return 0
        if args.command == "cases":
            output: object = [
                {"id": case.task.id, "cluster": case.scenario.cluster} for case in public_cases()
            ]
        elif args.command == "prepare":
            spec = None if args.fixture else read_bytes(args.spec).decode()
            print(init(args.output, prepare_plan(spec)))
            return 0
        elif args.command == "prepare-supervision":
            supervision._outside_repository(args.output, ROOT)
            count, identity = supervision._tokenizer(args.tokenizer)
            files, report = supervision.build(None, count, identity, ROOT)
            supervision.write_bundle(args.output, files, report, ROOT)
            output = {"report": str(args.output / "report.json")}
        elif args.command == "train":
            resume = _resume(args)
            output = sft.train(
                args.native,
                args.bundle,
                args.output,
                arm=args.arm,
                grant=read_bytes(args.grant) if args.grant is not None else None,
                resume=resume,
                stop_at=args.stop_at,
                deadline=_deadline(args.deadline_seconds),
            )
        elif args.command == "prepare-pilot-shards":
            output = sft.write_pilot_shards(args.output)
        elif args.command == "train-pilot":
            resume = _resume(args)
            output = sft.train_pilot(
                args.native,
                args.bundle,
                args.output,
                arm=args.arm,
                resume=resume,
                stop_at=args.stop_at,
                deadline=_deadline(args.deadline_seconds),
            )
        elif args.command == "generate":
            output = generate(
                args.experiment,
                args.manifest_sha256,
                session_seconds=args.session_seconds,
                limit=args.limit,
                assets=Assets(args.native, args.weights, args.binary),
                authorization=args.authorization,
                prior_runtime_stopped=args.prior_runtime_stopped,
            )
        else:
            print(
                finish(
                    args.experiment,
                    args.manifest_sha256,
                    stage=args.command,
                    assets=Assets(args.native),
                )
            )
            return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, sqlite3.Error, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"reason: {exc}\n")
    print(supervision._json(output).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
