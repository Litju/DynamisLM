"""Executable CLI for RES-1084: ``python -m projects.football <command>``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from projects.football.cases import audit_no_historical_overlap, build_cases, group_pairs
from projects.football.comparison import (
    analyse,
    colab_proposal_charter,
    colab_proposal_summary,
    finalize,
    rehearsal_charter,
    run_colab_baseline,
    run_cpu_rehearsal,
)
from projects.football.inventory import build_inventory, render_inventory_markdown
from projects.football.world import build_world
from projects.harness.charter import load
from projects.harness.runner import Run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m projects.football",
        description=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inv = sub.add_parser("inventory")
    p_inv.add_argument("--format", choices=("json", "md"), default="md")

    p_world = sub.add_parser("world")
    p_world.add_argument("--summary", action="store_true")

    p_cases = sub.add_parser("cases")
    p_cases.add_argument("--audit", action="store_true")

    p_charter = sub.add_parser("charter")
    p_charter.add_argument("--mode", choices=("rehearsal", "colab-proposal"), default="rehearsal")
    p_charter.add_argument("--out", type=Path, default=None)

    p_rehearse = sub.add_parser("rehearse")
    p_rehearse.add_argument("--out-dir", type=Path, required=True)
    p_rehearse.add_argument("--test-interruption", action="store_true")

    p_native = sub.add_parser("run-native")
    p_native.add_argument("--out-dir", type=Path, required=True)
    p_native.add_argument("--charter", type=Path, required=True)

    p_final = sub.add_parser("finalize")
    p_final.add_argument("--run-dir", type=Path, required=True)
    p_final.add_argument("--grades", type=Path, required=True)

    p_replay = sub.add_parser("replay")
    p_replay.add_argument("--run-dir", type=Path, required=True)

    p_prop = sub.add_parser("proposal")
    p_prop.add_argument("--format", choices=("json", "md"), default="json")

    args = parser.parse_args(argv)
    if args.command == "inventory":
        inv = build_inventory()
        print(render_inventory_markdown(inv) if args.format == "md" else json.dumps(inv, indent=2))
    elif args.command == "world":
        world = build_world()
        print(json.dumps(world.summary(), indent=2))
    elif args.command == "cases":
        cases = build_cases()
        pairs = group_pairs(cases)
        payload = {
            "cases": len(cases),
            "pairs": len(pairs),
            "families": sorted({c.family for c in cases}),
            "clusters": sorted({c.cluster_id for c in cases}),
        }
        if args.audit:
            payload["contamination_audit"] = audit_no_historical_overlap(cases)
        print(json.dumps(payload, indent=2))
    elif args.command == "charter":
        raw = rehearsal_charter() if args.mode == "rehearsal" else colab_proposal_charter()
        if args.out is not None:
            args.out.write_bytes(raw)
        else:
            print(raw.decode("utf-8"))
    elif args.command == "rehearse":
        result = run_cpu_rehearsal(args.out_dir, simulate_interruption=args.test_interruption)
        print(json.dumps(result, indent=2))
    elif args.command == "run-native":
        try:
            result = run_colab_baseline(args.out_dir, charter_path=args.charter)
        except RuntimeError as error:
            print(json.dumps({"error": str(error)}, indent=2))
            return 2
        print(json.dumps(result, indent=2))
    elif args.command in ("replay", "finalize"):
        charter = load((args.run_dir / "charter.json").read_bytes())
        run = Run.open(args.run_dir, charter.digest)
        if args.command == "finalize":
            print(json.dumps(finalize(run, args.grades.read_bytes()), indent=2))
            return 0
        outcome = run.replay(analyse)
        print(json.dumps({"charter_sha256": charter.digest, "replayed": outcome}, indent=2))
    elif args.command == "proposal":
        summary = colab_proposal_summary()
        if args.format == "json":
            print(json.dumps(summary, indent=2))
        else:
            print(
                "\n".join(
                    [
                        "# RES-1084 Measured Colab T4 Inference Proposal",
                        "",
                        f"- Charter: `{summary['charter_id']}` (`{summary['charter_sha256']}`)",
                        f"- Model: `{summary['foundation']['model']}` @ "
                        f"`{summary['foundation']['revision']}`",
                        f"- Workload: **{summary['generations']['total']} generations** in "
                        f"**{summary['batches']} batches** "
                        f"(**{summary['model_loads']} model load**)",
                        f"- Allocations: **{summary['envelope']['allocations']}** "
                        f"({summary['envelope']['hardware']})",
                        f"- Estimated wall time: {summary['envelope']['estimated_wall_minutes']} "
                        f"(stage window {summary['envelope']['stage_window_seconds']} s, "
                        f"cap {summary['envelope']['cap_seconds']} s)",
                        f"- Estimated compute: {summary['envelope']['estimated_cu']} "
                        f"(cap {summary['envelope']['cap_cu']} CU)",
                        f"- Preflight blockers: `{summary['preflight_blockers']}`",
                        f"- Status: **{summary['status']}**",
                    ]
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
