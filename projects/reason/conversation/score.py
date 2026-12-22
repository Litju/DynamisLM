"""Blind review packets and joint/pair scoring for conversational Reason outputs.

A deterministic screen checks that required values appear. A reviewer who cannot see the arm
judges the reasoning. A case passes only when both agree and the reply finished.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from projects.reason.conversation.core import Number, number_present

VERDICT_KEYS = {"key", "correct", "severe", "reason"}


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _key(record: dict[str, Any]) -> str:
    return hashlib.sha256(f"{record['label']}/{record['id']}/blind".encode()).hexdigest()[:10]


def packets(outputs: list[dict[str, Any]], references: list[dict[str, Any]], shards: int) -> Any:
    """Group by case so one reviewer sees every reply to a question, in label-free hash order."""
    by_id = {ref["id"]: ref for ref in references}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in outputs:
        grouped[record["id"]].append(record)
    result: list[list[dict[str, Any]]] = [[] for _ in range(shards)]
    for index, case in enumerate(sorted(grouped)):
        ref = by_id[case]
        result[index % shards].append(
            {
                "question": ref["prompt"],
                "required_numbers": ref["numbers"],
                "required_conclusion": ref["conclusion"],
                "disqualifier": ref["disqualifier"],
                "replies": [
                    {"key": _key(r), "finished": r["complete"], "text": r["text"]}
                    for r in sorted(grouped[case], key=_key)
                ],
            }
        )
    return result


def score(
    outputs: list[dict[str, Any]],
    references: list[dict[str, Any]],
    verdicts: list[dict[str, Any]],
) -> dict[str, Any]:
    by_id = {ref["id"]: ref for ref in references}
    judged = {item["key"]: item for item in verdicts}
    if len(judged) != len(verdicts) or any(set(v) != VERDICT_KEYS for v in verdicts):
        raise ValueError("duplicate or malformed verdicts")
    expected = {_key(record) for record in outputs}
    if set(judged) != expected or len(expected) != len(outputs):
        raise ValueError("every registered reply needs exactly one verdict")
    rows = []
    for record in outputs:
        ref, verdict = by_id[record["id"]], judged[_key(record)]
        if type(verdict["correct"]) is not bool or type(verdict["severe"]) is not bool:
            raise ValueError("verdicts must be explicit booleans")
        numbers = all(number_present(record["text"], Number(*n)) for n in ref["numbers"])
        rows.append(
            {
                "label": record["label"],
                "id": record["id"],
                "pair": ref["pair"],
                "domain": ref["domain"],
                "variant": ref["variant"],
                "tokens": record["tokens"],
                "complete": record["complete"],
                "numbers": numbers,
                "reviewer": verdict["correct"],
                "severe": verdict["severe"],
                "joint": bool(record["complete"] and numbers and verdict["correct"]),
                "disagreement": verdict["correct"] and not numbers,
                "reason": verdict["reason"],
            }
        )
    summary: dict[str, Any] = {}
    for label in sorted({row["label"] for row in rows}):
        arm = [row for row in rows if row["label"] == label]
        pairs: dict[str, list[bool]] = defaultdict(list)
        for row in arm:
            pairs[row["pair"]].append(row["joint"])
        if any(len(members) != 2 for members in pairs.values()):
            raise ValueError("a counterfactual pair is incomplete")
        summary[label] = {
            "cases": len(arm),
            "joint": sum(row["joint"] for row in arm),
            "pairs": sum(all(members) for members in pairs.values()),
            "pair_total": len(pairs),
            "numbers": sum(row["numbers"] for row in arm),
            "severe": sum(row["severe"] for row in arm),
            "complete": sum(row["complete"] for row in arm),
            "median_tokens": sorted(row["tokens"] for row in arm)[len(arm) // 2],
        }
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("packets", "score"):
        command = commands.add_parser(name)
        command.add_argument("--outputs", type=Path, nargs="+", required=True)
        command.add_argument("--references", type=Path, nargs="+", required=True)
        command.add_argument("--directory", type=Path, required=True)
    commands.choices["packets"].add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    outputs = [r for path in args.outputs for r in _read(path)]
    references = [r for path in args.references for r in _read(path)]
    if args.command == "packets":
        args.directory.mkdir(parents=True)
        for index, packet in enumerate(packets(outputs, references, args.shards)):
            (args.directory / f"packet-{index}.json").write_text(
                json.dumps(packet, ensure_ascii=False, indent=1)
            )
        return
    verdicts = [
        item
        for path in sorted(args.directory.glob("verdict-*.json"))
        for item in json.loads(path.read_text())
    ]
    report = score(outputs, references, verdicts)
    (args.directory / "scores.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    main()
