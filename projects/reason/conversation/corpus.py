"""Frozen cohorts for the RES-957 diagnostic and the exact files sent to a worker."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from projects.reason.conversation.baseline import baseline_cases
from projects.reason.conversation.core import VERSION, Case, make, shingles, verify
from projects.reason.conversation.families_a import FAMILIES_A, UNSEEN_A
from projects.reason.conversation.families_b import FAMILIES_B
from projects.reason.conversation.families_dev import FAMILIES_DEV


def _pairs(families: dict[str, Any], names: Iterable[str], key: str) -> tuple[Case, ...]:
    return tuple(
        case for name in names for case in make(name, families[name][0], families[name][1], key)
    )


def diagnostic_train() -> tuple[Case, ...]:
    """32 examples: two families per domain, one counterfactual pair each."""
    return _pairs(FAMILIES_A, FAMILIES_A, "train-0")


# Fixed before any training: one pair from each of domains 1, 3, 5 and 7.
TRAIN_PROBE = ("total-or-net-force", "rise-formula-dimension", "session-bounds", "estimator-switch")


def train_probe() -> tuple[Case, ...]:
    return tuple(case for case in diagnostic_train() if case.family in TRAIN_PROBE)


def diagnostic_dev() -> tuple[Case, ...]:
    """Two pairs with new numbers in seen families, two pairs from unseen families."""
    return _pairs(FAMILIES_A, ("shared-offset", "supported-system-mass"), "dev-0") + _pairs(
        UNSEEN_A, UNSEEN_A, "dev-0"
    )


def structural_dev() -> tuple[Case, ...]:
    """32 cases in 16 counterfactual pairs from families that never enter training."""
    if set(FAMILIES_DEV) & (set(FAMILIES_A) | set(UNSEEN_A) | set(FAMILIES_B)):
        raise ValueError("a held-out family is also a training family")
    return _pairs(FAMILIES_DEV, FAMILIES_DEV, "dev-0")


def prior_public_texts() -> tuple[str, ...]:
    """Questions of the existing public Reason corpora. The sealed reserve is never generated."""
    from projects.reason.pilot_curriculum import pilot_cases
    from projects.reason.supervision_structures import development_cases, training_cases

    cases = (*pilot_cases(), *training_cases(), *development_cases())
    return tuple(sorted({case.task.question for case in cases}))


def audit(train: Sequence[Case], held_out: Sequence[Case]) -> dict[str, Any]:
    """Verify every solution and fail on any prompt shared across cohorts or prior corpora."""
    everything = (*train, *held_out)
    prompts = [case.item.prompt for case in everything]
    if len(set(prompts)) != len(prompts):
        raise ValueError("duplicate prompts")
    prior = {gram for text in prior_public_texts() for gram in shingles(text)}
    copied = [case.pair for case in everything if shingles(case.item.prompt) & prior]
    if copied:
        raise ValueError(f"prompt text overlaps an earlier public corpus: {sorted(set(copied))}")
    equations = sum(verify(case) for case in everything if case.item.solution)
    if any(not case.item.solution for case in train):
        raise ValueError("training rows need worked solutions")
    seen = {case.family for case in train}
    return {
        "version": VERSION,
        "train_rows": len(train),
        "train_families": len(seen),
        "held_out_rows": len(held_out),
        "held_out_unseen_families": sorted({c.family for c in held_out} - seen),
        "equations_recomputed": equations,
    }


def row(case: Case) -> dict[str, Any]:
    return {
        **case.visible(),
        "messages": [
            {"role": "user", "content": case.item.prompt},
            {"role": "assistant", "content": case.item.solution},
        ],
    }


def reference(case: Case) -> dict[str, Any]:
    item = case.item
    return {
        "id": case.id,
        "pair": case.pair,
        "family": case.family,
        "domain": case.domain,
        "variant": case.variant,
        "prompt": item.prompt,
        "numbers": [[n.label, n.value, n.unit, n.tolerance] for n in item.numbers],
        "conclusion": item.conclusion,
        "disqualifier": item.disqualifier,
    }


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def write_diagnostic(output: Path) -> dict[str, Any]:
    """Write prompts, training rows and references to separate files."""
    train, dev, probe = diagnostic_train(), diagnostic_dev(), baseline_cases()
    report = audit(train, (*dev, *probe))
    (output / "remote").mkdir(parents=True)
    files = {
        "remote/baseline.jsonl": [c.visible() for c in probe],
        "remote/train-probe.jsonl": [c.visible() for c in train_probe()],
        "remote/dev.jsonl": [c.visible() for c in dev],
        "remote/train.jsonl": [row(c) for c in train],
        "references.jsonl": [reference(c) for c in (*probe, *train_probe(), *dev)],
    }
    report["sha256"] = {name: write_jsonl(output / name, rows) for name, rows in files.items()}
    (output / "manifest.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report


def write_structural_dev(output: Path) -> dict[str, Any]:
    dev = structural_dev()
    report = audit(diagnostic_train(), (*diagnostic_dev(), *baseline_cases(), *dev))
    (output / "remote").mkdir(parents=True)
    report["sha256"] = {
        "remote/structural-dev.jsonl": write_jsonl(
            output / "remote/structural-dev.jsonl", (c.visible() for c in dev)
        ),
        "references.jsonl": write_jsonl(output / "references.jsonl", (reference(c) for c in dev)),
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("diagnostic", "structural-dev"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write = write_diagnostic if args.cohort == "diagnostic" else write_structural_dev
    print(json.dumps(write(args.output), indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
