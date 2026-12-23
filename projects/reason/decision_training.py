"""Compile locally auditable C12D examples and a prospective request. No model execution."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dynamislm.training_data import Purpose, Request, Source, SourceClass, authorize_training_bytes
from projects.reason import decision_comparison as future
from projects.reason import native_diagnostic, native_response
from projects.reason.contracts import Assumption, Finding
from projects.reason.conversation import corpus
from projects.reason.conversation import recovery_pilot as pilot
from projects.reason.conversation import recovery_worker as worker
from projects.reason.conversation.core import Case, shingles, verify
from projects.reason.decision_cases import VERSION, Decision, probe
from projects.reason.decision_curriculum import retention, targeted
from projects.reason.decision_probe import WORKER_FILES
from projects.reason.experiment_ledger import publish, read_bytes
from projects.reason.supervision import _digest, _outside_repository

EXTRA = ("momentum-owner", "lower-display-limit")


def build() -> tuple[tuple[Decision, ...], tuple[Case, ...]]:
    examples = targeted(EXTRA)
    controls = retention()
    cases = tuple(d.case for d in examples) + controls
    panels = (probe(), future.cohort(True), future.cohort(False))
    lineages: set[str] = set()
    for split in (examples, *panels):
        families = {d.case.family for d in split}
        if lineages & families:
            raise ValueError("decision lineage crossed split")
        lineages.update(families)
    if lineages & {c.family for c in controls}:
        raise ValueError("retention lineage crossed split")
    prior = [
        *corpus.prior_public_texts(),
        *(c.item.prompt for split in pilot.cases().values() for c in split),
        *(
            c.item.prompt
            for c in (
                *corpus.diagnostic_train(),
                *corpus.diagnostic_dev(),
                *corpus.structural_dev(),
            )
        ),
    ]
    held = [x.case for panel in panels for x in panel]
    if {c.item.prompt for c in cases} & set(prior):
        raise ValueError("historical prompt repeated in TRAIN")
    all_cases = [*cases, *held]
    for identity in ([c.id for c in all_cases], [c.item.prompt for c in all_cases]):
        if len(identity) != len(set(identity)):
            raise ValueError("duplicate case")
    if set(Counter(c.pair for c in cases).values()) != {2} or {c.domain for c in cases} != set(
        range(1, 9)
    ):
        raise ValueError("invalid counterfactual coverage")
    held_grams = {g for c in held for g in shingles(c.item.prompt, 12)}
    for c in (*cases, *held):
        verify(c)
        if c in cases and held_grams & shingles(c.item.prompt, 12):
            raise ValueError("overlapping question template")
        if native_diagnostic._unit_errors(c.item.solution) or any(
            not x["consistent"] for x in native_response.arithmetic(c.item.solution)
        ):
            raise ValueError(f"explicit calculation differs for {c.id}")
    return examples, tuple(sorted(cases, key=lambda c: c.id))


def rows(cases: tuple[Case, ...]) -> list[dict[str, Any]]:
    return [
        dict(
            id=c.id,
            messages=[*c.visible()["messages"], dict(role="assistant", content=c.item.solution)],
        )
        for c in cases
    ]


def _control(c: Case) -> Decision:
    premises = {
        "total-or-net-force": "Subtract body weight from total force only.",
        "flight-time-posture": "Symmetric flight requires equal take-off and landing heights.",
        "rise-formula-dimension": "Start from rest and assume ballistic flight.",
        "minimal-detectable-change": "Use independent normal errors and add variances.",
    }
    missing = (
        "relative landing height"
        if c.family == "flight-time-posture" and c.variant == "counterfactual"
        else ""
    )
    return Decision(
        c,
        c.item.prompt,
        Assumption("applicability", premises[c.family]),
        c.item.prompt,
        Finding(c.item.conclusion),
        missing,
        c.item.solution,
    )


def request(raw: bytes) -> Request:
    return Request(
        Source("reason-res965-authored-decisions", VERSION, _digest(raw), SourceClass.INSTRUCTION),
        Purpose.SFT,
        ("render paired original synthetic scientific decisions and native retention answers",),
    )


def admitted(root: Path, grant: Path) -> bytes:
    """A future trainer must still obtain exact live RES-416 admission and compute authorization."""
    _, cases = build()
    content = read_bytes(root / "train.jsonl")
    if content != b"".join(pilot._json(r) for r in rows(cases)):
        raise ValueError("unreviewed TRAIN bytes")
    return authorize_training_bytes(request(content), content, read_bytes(grant))


def prepare(root: Path, tokenizer: Path) -> dict[str, Any]:
    _outside_repository(root, pilot.ROOT)
    examples, cases = build()
    train = rows(cases)
    raw = b"".join(pilot._json(r) for r in train)
    tok = worker.tokenizer_audit(tokenizer)
    stats = worker.audit_targets(tok, train)
    lengths = [
        len(tok.apply_chat_template(r["messages"][:1], tokenize=True, add_generation_prompt=True))
        for r in train
    ]
    document = future.proposal()
    files = {
        "train.jsonl": raw,
        "request.json": pilot._json(asdict(request(raw))),
        "decisions.json": pilot._json([asdict(d) for d in examples]),
        "retention.json": pilot._json([asdict(_control(c)) for c in retention()]),
        "comparison.json": pilot._json(document),
    }
    for name, screen in (("selection", True), ("comparison", False)):
        cohort = future.cohort(screen)
        prompts = [d.case.visible() for d in cohort]
        for prompt in prompts:
            worker._content(tok, prompt["messages"][0]["content"])
            if (
                len(
                    tok.apply_chat_template(
                        prompt["messages"], tokenize=True, add_generation_prompt=True
                    )
                )
                > worker.PROMPT_LIMIT
            ):
                raise ValueError("future prompt exceeds deployed bounds")
        files[f"{name}-prompts.jsonl"] = b"".join(pilot._json(p) for p in prompts)
        files[f"{name}-references.json"] = pilot._json([asdict(d) for d in cohort])
        files[f"{name}-retrieval.json"] = pilot._json(future.retrieval(examples, cohort))
    plan = dict(
        version=VERSION,
        tokens=stats,
        prompt_tokens=sum(lengths),
        max_prompt=max(lengths),
        decision_rows=len(examples),
        families=Counter(d.case.family for d in examples),
        domains=Counter(d.case.domain for d in examples),
        retention_rows=len(cases) - len(examples),
        base=document["model"],
        revision=document["revision"],
        initial_adapter=None,
        worker="recovery_worker.train",
        epochs=1,
        updates=len(train),
        batch=1,
        seed=worker.TRAIN_SEED,
        rank=16,
        alpha=32,
        dropout=0.05,
        target_modules="all-linear",
        quantization="NF4 FP16",
        learning_rate=5e-5,
        warmup_steps=5,
        scheduler="cosine",
        max_grad_norm=1.0,
        sequence_cap=worker.TRAIN_LIMIT,
        loss="completion mask including assistant body, chat EOS and trailing newline",
        training_authorization=None,
        release="not admitted, requires specific owner authority and an applicable admission route",
        provenance="original synthetic text, no teacher or prior replies",
        optimizer="adamw_torch",
        betas=[0.9, 0.999],
        epsilon=1e-8,
        weight_decay=0.0,
        runtime_source={f: pilot._sha(read_bytes(pilot.ROOT / f)) for f in WORKER_FILES},
        artifacts={name: pilot._sha(data) for name, data in files.items()},
    )
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, data in files.items():
        publish(root / name, data)
    publish(root / "training-plan.json", pilot._json(plan))
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    print(pilot._json(prepare(args.root, args.tokenizer)).decode())
