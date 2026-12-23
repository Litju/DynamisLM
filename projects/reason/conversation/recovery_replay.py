"""Read-only RES-957 replay plus versioned RES-960 diagnostics."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from projects.reason.conversation import recovery_curriculum as data
from projects.reason.conversation import score as legacy
from projects.reason.conversation import verified_evaluation as evaluator
from projects.reason.conversation.baseline import baseline_cases
from projects.reason.conversation.core import Number, number_present
from projects.reason.conversation.corpus import diagnostic_dev, structural_dev, train_probe
from projects.reason.conversation.recovery_worker import audit_targets, tokenizer_audit
from projects.reason.conversation.worker import read_rows
from projects.reason.experiment_ledger import read_bytes


def replay(root: Path, tokenizer: Path) -> dict[str, Any]:
    references = read_rows(root / "diagnostic/references.jsonl") + read_rows(
        root / "structural-dev/references.jsonl"
    )
    round1 = read_rows(root / "round1-outputs.jsonl")
    reviews = [
        v
        for path in sorted((root / "review1").glob("verdict-*.json"))
        for v in json.loads(read_bytes(path))
    ]
    result = legacy.score(round1, references, reviews)
    if json.dumps(result, ensure_ascii=False, indent=1).encode() != read_bytes(
        root / "review1/scores.json"
    ):
        raise ValueError("archived round-one scores no longer replay")
    corrective = root / "corrective"
    round2 = read_rows(corrective / "round2-outputs.jsonl")
    by_id = {case["id"]: case for case in references}
    by_key: dict[str, Any] = {}
    for index in range(8):
        packet = json.loads(read_bytes(corrective / "review" / f"packet-{index}.json"))
        path = corrective / "review" / f"verdict-{index}.json"
        if not path.exists():
            continue
        verdicts = json.loads(read_bytes(path))
        expected = {reply["key"] for question in packet for reply in question["replies"]}
        if len(expected) != len(verdicts) or expected != {v["key"] for v in verdicts}:
            raise ValueError("archived verdict coverage differs")
        by_key.update((v["key"], v) for v in verdicts)
    rows = []
    for output in round2:
        ref, verdict = by_id[output["id"]], by_key.get(legacy._key(output))
        number = all(number_present(output["text"], Number(*n)) for n in ref["numbers"])
        complete = output["complete"]
        eligible = complete and number
        rows.append(
            dict(
                label=output["label"],
                id=output["id"],
                pair=ref["pair"],
                domain=ref["domain"],
                graded=verdict is not None,
                num=number,
                complete=complete,
                lo=bool(eligible and verdict and verdict["correct"]),
                hi=bool(eligible and (verdict is None or verdict["correct"])),
                sev=bool(verdict and verdict["severe"]),
                rev=bool(verdict and verdict["correct"]),
                reason=verdict and verdict["reason"],
            )
        )
    if json.dumps(rows, indent=1).encode() != read_bytes(corrective / "partial-rows.json"):
        raise ValueError("archived round-two outcomes no longer replay")
    native = [row for row in round1 if row["label"].endswith("/base")] + [
        row for row in round2 if row["label"] == "hard/base-958"
    ]
    cases = {
        c.id: c for c in (*baseline_cases(), *train_probe(), *diagnostic_dev(), *structural_dev())
    }
    v2 = [evaluator.score(data.rubric(cases[row["id"]]), row) for row in native]
    loaded = tokenizer_audit(tokenizer)
    return {
        "round1_exact": len(round1),
        "round2_exact": len(round2),
        "historical_verdicts_missing": sum(not r["graded"] for r in rows),
        "versioned_native_replay": {
            "rows": len(v2),
            "completion": dict(Counter(row["completion"] for row in v2)),
            "correctness_without_fresh_review": dict(Counter(row["correctness"] for row in v2)),
        },
        "tokenizer_revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "train_target_audit": {
            "first": audit_targets(loaded, read_rows(root / "diagnostic/remote/train.jsonl")),
            "corrective": audit_targets(loaded, read_rows(corrective / "train.jsonl")),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.evidence, args.tokenizer), indent=2))


if __name__ == "__main__":
    main()
