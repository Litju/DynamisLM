"""RES-1030 B3: the real study. One fresh adapter against the untouched foundation.

``b3_run`` holds the comparison and its decision. This module fixes the material: the 96 benchmark
questions, 38 of them also with evidence, registered screen problems, taught problems in new
wording, and the retention probes. It also fixes the recipe and offers the command line.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from projects.harness.charter import load, preflight
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import Run
from projects.science import (
    b3_run,
    benchmark,
    checkpoint_screen,
    fact_corpus,
    fact_records,
    student_worker,
)

FOUNDATION = {
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
}
SEED = 1030
# One recipe, chosen before any result. Each value is a choice and not a finding.
RECIPE = student_worker.Recipe(
    rank=16,
    alpha=32,
    dropout=0.05,
    epochs=3,
    accumulation=8,
    learning_rate=1e-4,
    warmup_updates=12,
    weight_decay=0.01,
    max_grad_norm=1.0,
    seed=SEED,
    max_tokens=2560,
    initial_scale=1024.0,
)
GENERATION = {
    "seed": SEED,
    "budget": 4096,
    "sampling": {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20},
    "concurrency": 8,
}
# One lost retention probe in 24 is within sampling noise, and a reply may be up to 40% shorter.
LIMITS = checkpoint_screen.Limits(
    new_severe_errors=0,
    lost_correct=2,
    lost_pairs=1,
    lost_retention=2,
    minimum_length_ratio=0.6,
)
GATES = {
    "youden": 0.7,
    "severe_sensitivity": 0.85,
    "severe_specificity": 0.85,
    "controls_per_kind": 10,
    "human_anchors": 32,
}
ANALYSIS = {"draws": 10_000, "seed": SEED, "minimum_clusters": 5, "margin": 8 / 96}

# Problem types that training contains, asked in other words and with other numbers.
_TAUGHT: dict[int, str] = {
    0: "An athlete covered {0} in one training session. Express this in metres. Is it now a "
    "different kind of measurement?",
    3: "Two countermovement-jump tests of one footballer used the same platform, protocol and "
    "software. The first gave {0}, the second {1}. Give a single number that describes how far "
    "the height moved, and say what it means.",
    5: "Someone noted {0} for a player's first countermovement-jump test and {1} for the second. "
    "By how much did jump height change?",
    8: "We measured a jump height of {0} for a player in July, and the second test was cancelled. "
    "How much did the player change?",
    9: "I found two jump heights for one player in an old file, {0} and {1}, with no note about "
    "the equipment or the method. How much did the player's jump change?",
    10: "A player jumped {0} before four weeks of training and {1} afterwards, measured in the "
    "same way. How large was the effect of the training?",
}
_RATE = (
    "In {1} of play a footballer ran {0} in total. Give the average distance per minute, and name "
    "something that this average cannot tell the coach."
)


def taught_cases() -> list[b3_run.Case]:
    records = [
        (record, _TAUGHT[index])
        for index in _TAUGHT
        # The unit conversion has fixed numbers, so a second copy would be the same question.
        for seed in range({0: 1, 3: 3}.get(index, 2))
        for record in [fact_records.fact_record_from_scientific_sft(7000 + seed, index)]
    ]
    records += [(fact_records.fact_record_rate(7000 + seed), _RATE) for seed in range(3)]
    cases = []
    for record, wording in records:
        inputs = [q.parsed.text for q in record.quantities if q.role == "input"]
        question = wording.format(*inputs)
        item = checkpoint_screen.Item(record.record_id, record.lineage_group, record, question)
        cases.append(
            b3_run.Case(
                record.record_id, record.lineage_group[:12], question, taught=True, problem=item
            )
        )
    return cases


def study(bank: benchmark.Bank) -> b3_run.Study:
    return b3_run.Study(
        (*b3_run.bank_cases(bank), *taught_cases()),
        tuple(fact_corpus.screen_items()),
        bank.retention,
        LIMITS,
    )


def charter(
    bank: benchmark.Bank,
    train: bytes,
    *,
    budget: Mapping[str, Any],
    stage_seconds: Mapping[str, float],
    authorization: Mapping[str, Any],
    train_rights: str,
) -> bytes:
    rows = [json.loads(line) for line in train.splitlines()]
    shown = {m["content"] for r in rows for m in r["messages"] if m["role"] == "user"}
    asked = study(bank)
    if shown & {s.prompt for s in asked.slots()}:
        raise ValueError("a question of this study is a training prompt")
    return b3_run.charter(
        asked,
        identity="RES-1030-FACT-QLORA-1",
        purpose="DEVELOPMENT",
        backend="native",
        train=train,
        bank=bank,
        train_rights=train_rights,
        recipe=RECIPE,
        generation=GENERATION,
        judge_gates=GATES,
        foundation=FOUNDATION,
        budget=budget,
        stage_seconds=stage_seconds,
        analysis=ANALYSIS,
        authorization=authorization,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """prepare, check, dispatch, packets, conclude and replay, each on one run directory."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "action", choices=("prepare", "check", "dispatch", "packets", "conclude", "replay")
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--grant", type=Path)
    parser.add_argument("--plan", type=Path, help="JSON: budget, stage_seconds, authorization, ...")
    parser.add_argument("--charter", help="the reviewed SHA-256")
    args = parser.parse_args(argv)
    bank = benchmark.load()
    asked = study(bank)
    if args.action in ("prepare", "check"):
        raw = charter(bank, args.train.read_bytes(), **json.loads(args.plan.read_bytes()))
        blockers = preflight(load(raw))
        if args.action == "prepare":
            Run.create(args.run, raw, sha256(raw))
        print(json.dumps({"charter": sha256(raw), "slots": len(asked.slots())}))
        for blocker in blockers:
            print(f"{blocker.code}: {blocker.problem} -> {blocker.action}")
        return 0
    run = Run.open(args.run, args.charter)
    if args.action == "dispatch":
        from projects.harness.colab import ColabRuntime

        status = run.execute(
            ColabRuntime(args.run),
            b3_run.payloads(asked, args.train.read_bytes(), grant=args.grant.read_bytes()),
            validators=b3_run.validators(asked, SEED),
            gate=b3_run.gate(asked),
        )
        print(json.dumps(status))
    elif args.action == "packets":
        folder = args.run / "packets"
        folder.mkdir(mode=0o700, exist_ok=True)
        made = {"controls": b3_run.control_packets(run, bank)}
        if run.completed("adapted"):
            made["replies"] = b3_run.judge_packets(run, asked, bank)
            made["human"] = b3_run.human_packets(run, asked, bank)
        for name, packets in made.items():
            (folder / f"{name}.json").write_bytes(canonical(packets))
            print(name, len(packets), sha256(canonical(packets)))
    elif args.action == "conclude":
        print(json.dumps(run.conclude(b3_run.analyse(asked, bank))))
    else:
        print(json.dumps(run.replay(b3_run.analyse(asked, bank))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
