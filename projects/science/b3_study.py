"""RES-1030 B3: the real study. One fresh adapter against the untouched foundation.

``b3_run`` holds the comparison and its decision. This module fixes the material: the 96 benchmark
questions, 38 of them also with evidence, registered screen problems, taught problems in new
wording, and the retention probes. It also fixes the recipe and offers the command line.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime, timedelta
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
    # The longest of the 158 replies in B1 has 2,863 tokens.
    "budget": 3072,
    "sampling": {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20},
    "concurrency": 16,
    # Only the questions with evidence are this long.
    "long_prompts": 400,
    "long_concurrency": 12,
}
# The screen looks for a collapse. Its 12 items are 4 problems with 3 sets of numbers, and each arm
# answers once, so two arms of equal ability differ by chance. Severe errors are judged in the main
# comparison. The length rule only stops a model that says almost nothing: the targets have a median
# of 76 tokens, so a student that learns them well falls far below the foundation's usual length.
LIMITS = checkpoint_screen.Limits(
    new_severe_errors=None,
    lost_correct=None,
    lost_pairs=None,
    lost_retention=2,
    minimum_length_ratio=0.05,
    net_severe_errors=5,
    net_lost_correct=5,
    new_incomplete_replies=2,
)


def false_veto_rate(correct: float, severe: float, draws: int = 20_000) -> float:
    """How often two arms of equal ability differ enough on 12 items for a veto, by simulation."""
    rng, vetoed = random.Random(SEED), 0
    for _ in range(draws):
        arms = [[rng.random() for _ in range(12)] for _ in range(2)]
        right = [sum(v < correct for v in arm) for arm in arms]
        wrong = [sum(v > 1 - severe for v in arm) for arm in arms]
        vetoed += right[0] - right[1] > 5 or wrong[1] - wrong[0] > 5
    return vetoed / draws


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


def taught_cases(trained: Collection[str] | None = None) -> list[b3_run.Case]:
    """Questions on trained problem types. ``trained`` holds the lineages of the real corpus."""
    records = [
        (record, _TAUGHT[index])
        for index in _TAUGHT
        # The unit conversion has fixed numbers, so a second copy would be the same question.
        for seed in range(1 if index == 0 else 2)
        for record in [fact_records.fact_record_from_scientific_sft(7000 + seed, index)]
    ]
    records += [(fact_records.fact_record_rate(7000 + seed), _RATE) for seed in range(3)]
    cases = []
    for record, wording in records:
        if trained is not None and record.lineage_group not in trained:
            continue
        inputs = [q.parsed.text for q in record.quantities if q.role == "input"]
        question = wording.format(*inputs)
        item = checkpoint_screen.Item(record.record_id, record.lineage_group, record, question)
        cases.append(
            b3_run.Case(
                record.record_id, record.lineage_group[:12], question, taught=True, problem=item
            )
        )
    return cases


def study(bank: benchmark.Bank, train: bytes) -> b3_run.Study:
    return b3_run.Study(
        (*b3_run.bank_cases(bank), *taught_cases(b3_run._lineages(train))),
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
    asked = study(bank, train)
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
        notes=notes(asked, rows),
    )


def notes(asked: b3_run.Study, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """What a reader must know to weigh the result, frozen with the charter."""
    closed = sum(
        "Evidence:\n" not in r["messages"][0]["content"] and not r["id"].startswith("retention/")
        for r in rows
    )
    taught = sum(c.taught for c in asked.cases)
    rates = ", ".join(f"{false_veto_rate(c, s):.1%}" for c, s in ((0.9, 0.05), (0.7, 0.15)))
    return [
        f"{closed} of {len(rows)} training rows are self-contained science lessons. The others "
        "show their evidence or are general. The primary endpoint is closed book, so the contrast "
        "that matches the supervision is adaptation_with_evidence, which is reported and does not "
        "decide.",
        f"{taught} taught questions remain after removing problem types without a training row",
        "power is low: a simulation with 32 human anchors and assumed rates met both favourable "
        "rules in about 20% of runs for a true net gain of 10 points and 60% for 17 points",
        "before any reply existed, the owner lowered the screen's length rule from 0.3 to 0.05. "
        "The science targets have a median of 76 tokens, so correct learning alone would probably "
        "have met the old rule. Earlier collapsed adapters kept 0.13 of the length, so it alone "
        "no longer stops such a model; the counts of wrong, severe, unfinished and lost general "
        "replies still can. Shorter replies may also miss key points of the closed-book questions",
        "false vetoes of the screen between equal arms, simulated for 90% and 70% correct answers: "
        + rates,
    ]


TOKENIZER = Path.home() / ".cache/dynamislm-tokenizers/Qwen3-4B-Instruct-2507-cdbee75f"


def measure(train: bytes, tokenizer: Path = TOKENIZER) -> dict[str, int]:
    """Encode every row exactly as the worker will, before any compute is requested."""
    from transformers import AutoTokenizer  # type: ignore[import-not-found, unused-ignore]

    loaded = AutoTokenizer.from_pretrained(tokenizer)  # type: ignore[no-untyped-call, unused-ignore]
    rows = [json.loads(line) for line in train.splitlines()]
    examples = [student_worker.encode(loaded, row, RECIPE.max_tokens) for row in rows]
    return {
        "rows": len(examples),
        "tokens": sum(len(e.tokens) for e in examples),
        "supervised": sum(e.supervised for e in examples),
        "longest": max(len(e.tokens) for e in examples),
    }


def check_permission(run: Run, train: bytes, grant: bytes, audit: bytes, now: datetime) -> None:
    """Everything that would otherwise stop the training stage after the base stage was paid."""
    recorded = run.charter["authorization"]
    if sha256(audit) != recorded.get("human_audit") or sha256(grant) != recorded["training_grant"]:
        raise PermissionError("the audit or the grant is not the one in the charter")
    if not fact_corpus.audit_result(train, json.loads(audit))["passed"]:
        raise PermissionError("the human audit did not pass its registered gate")
    b3_run.admit(train, "native", grant)
    held = now + timedelta(seconds=float(run.charter["budget"]["seconds"]))
    if datetime.fromisoformat(json.loads(grant)["expires"]) <= held:
        raise PermissionError("the grant ends before the run does")


def main(argv: Sequence[str] | None = None) -> int:
    """prepare, check, dispatch, packets, conclude and replay, each on one run directory."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "action", choices=("prepare", "check", "dispatch", "packets", "conclude", "replay")
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--grant", type=Path)
    parser.add_argument("--audit", type=Path, help="the attached human audit")
    parser.add_argument("--plan", type=Path, help="JSON: budget, stage_seconds, authorization, ...")
    parser.add_argument("--charter", help="the reviewed SHA-256")
    args = parser.parse_args(argv)
    bank = benchmark.load()
    train = args.train.read_bytes()
    asked = study(bank, train)
    if args.action in ("prepare", "check"):
        raw = charter(bank, train, **json.loads(args.plan.read_bytes()))
        blockers = preflight(load(raw))
        shown = {"charter": sha256(raw), "slots": len(asked.slots()), **measure(train)}
        if args.action == "prepare":
            Run.create(args.run, raw, sha256(raw))
        print(json.dumps(shown))
        for blocker in blockers:
            print(f"{blocker.code}: {blocker.problem} -> {blocker.action}")
        return 0
    run = Run.open(args.run, args.charter)
    if args.action == "dispatch":
        from projects.harness.colab import ColabRuntime

        grant, audit = args.grant.read_bytes(), args.audit.read_bytes()
        check_permission(run, train, grant, audit, datetime.now(UTC))
        measure(train)
        for name, kept in {"audit.json": audit, "grant.json": grant, "train.jsonl": train}.items():
            run.attach(name, kept)
        status = run.execute(
            ColabRuntime(args.run),
            b3_run.payloads(asked, train, grant=grant),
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
