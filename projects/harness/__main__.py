"""Inspect experiments. This command never allocates hardware or starts training.

template            print a charter to fill in
check CHARTER       validate a charter, print its digest and every blocker with its action
status DIRECTORY    show stages, compute charged and any session that may still run
bind MODULE...      print the digests of the code those modules execute
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from projects.harness.charter import SCHEMA, CharterError, bind, load, preflight
from projects.harness.ledger import Ledger, LedgerError, canonical, sha256

TEMPLATE: dict[str, Any] = {
    "schema": SCHEMA,
    "id": "EXP-TRACK-NAME-1",
    "mission": "RES-0000",
    "track": "science",
    "purpose": "DEVELOPMENT",
    "hypothesis": "One sentence that the primary metric can contradict.",
    "if_unfavourable": "What an unfavourable result would mean, and what it would stop.",
    "arms": ["base", "adapted"],
    "conditions": ["closed_book", "evidence"],
    "controls": ["the untouched foundation, generated in the same session"],
    "foundation": {"model": "Qwen/Qwen3-4B-Instruct-2507", "revision": "0" * 40},
    "data": [],
    "generation": {},
    "training": None,
    "analysis": {
        "cluster": "concept group",
        "metrics": ["gain", "new_severe_errors"],
        "primary": "gain",
        "draws": 10000,
        "seed": 1,
        "minimum_clusters": 10,
        "margin": 0.05,
    },
    "budget": {
        "units": 0.0,
        "seconds": 600,
        "allocations": 1,
        "max_rate": 0.0,
        "purchase": False,
    },
    "stages": [],
    "decisions": [
        {"decision": "VETOED", "when": [["new_severe_errors", ">", 0]]},
        {"decision": "HARM", "when": [["gain.high", "<", 0]]},
        {"decision": "FAVOURABLE_DEVELOPMENT_RESULT", "when": [["gain.low", ">", 0]]},
        {"decision": "NO_EFFECT_SHOWN", "when": [["gain.low", "<=", 0]]},
    ],
    "controllers": ["projects.harness.runner"],
    "bindings": {},
    "authorization": {"gpu": None, "training_grant": None},
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m projects.harness",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("template")
    commands.add_parser("check").add_argument("charter", type=Path)
    commands.add_parser("status").add_argument("directory", type=Path)
    commands.add_parser("bind").add_argument("modules", nargs="+")
    args = parser.parse_args(argv)
    try:
        if args.command == "template":
            print(json.dumps(TEMPLATE, indent=2))
        elif args.command == "bind":
            print(json.dumps(bind(args.modules), indent=2))
        elif args.command == "check":
            # An indented draft is accepted here. Freezing always uses the canonical bytes.
            charter = load(canonical(json.loads(args.charter.read_bytes())))
            blockers = preflight(charter)
            print(json.dumps({"sha256": charter.digest, "blockers": [asdict(b) for b in blockers]}))
            return 1 if blockers else 0
        else:
            ledger = Ledger(args.directory / "ledger.jsonl")
            charter = load((args.directory / "charter.json").read_bytes())
            if [r["sha256"] for r in ledger.of("charter")] != [sha256(charter.raw)]:
                raise LedgerError("the ledger belongs to another charter")
            released = {n for r in ledger.of("gate") for n in r.get("skip", ())}
            released |= {n for r in ledger.of("lapsed") for n in r["slots"]}
            print(
                json.dumps(
                    {
                        "stages": {
                            s["name"]: ledger.outcome(s["name"])
                            or ("SKIPPED" if s["name"] in released else "PENDING")
                            for s in charter["stages"]
                        },
                        "spent": ledger.spent(),
                        "possibly_running": ledger.unreleased(),
                    },
                    indent=2,
                )
            )
    except (CharterError, LedgerError, OSError, ValueError) as error:
        print(f"REFUSED: {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
