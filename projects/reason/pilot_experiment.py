"""RES-947 six-arm pilot: matched exports, frozen plan and C08 decoding per representation.

This module prepares and freezes; it never trains, generates or loads model weights. Real
execution requires separate owner authorization.

Arms (design record section 5):

* A: untouched pinned native model (no training; C04 decoding)
* B: steps-first JSON answer-only
* C: historical C04 answer-first worked
* D: steps-first worked
* E: compact worked
* F: compact answer-only

Primary contrast D vs B. Secondary E vs F. The predeclared primary outcomes are C08
``final_answer_joint_correctness`` per case over the frozen development inventory, and
registered counterfactual groups correct over all registered groups; worked scientific
correctness is reported separately for C, D and E.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from typing import Any

from dynamislm.serialization import canonical_hash
from projects.reason.contracts import WorkedSolution
from projects.reason.environments import Environment
from projects.reason.evaluation import EvaluationResult, evaluate_prediction, panel_digest
from projects.reason.inference_protocol import InferenceArm, build_prompt
from projects.reason.pilot_curriculum import (
    PILOT_VERSION,
    pilot_cases,
    pilot_registry,
    verify_pilot_case,
)
from projects.reason.representation import (
    COMPACT_VERSION,
    STEPS_FIRST_VERSION,
    compact_targets,
    expand_compact,
    expand_compact_answer,
    parse_steps_first,
    parse_steps_first_answer,
    steps_first_targets,
)
from projects.reason.sft import SupervisionArm
from projects.reason.supervision import VERSION as C04_VERSION
from projects.reason.supervision import _digest, _json, _targets

EXPERIMENT_VERSION = "reason-c12-pilot-experiment/1.0.0"
ORDER_SEED = 943
TRAINING_SEED = 943
LEARNING_RATE = 0.0002
EPOCHS = 1
GENERATION_CAP_TOKENS = 1792
DEADLINE_SECONDS = 600
MIN_ADAPTER_DECODE_TOKENS_PER_SECOND = 3.2
NONCOMPLETING_WORKED_RATE = 0.5
if TRAINING_SEED != ORDER_SEED:
    raise RuntimeError("the shuffle the plan freezes must be the trainer's own seed")


class PilotArm(StrEnum):
    A = "A-untouched"
    B = "B-steps-first-answer-only"
    C = "C-c04-answer-first-worked"
    D = "D-steps-first-worked"
    E = "E-compact-worked"
    F = "F-compact-answer-only"


@dataclass(frozen=True, slots=True)
class ArmSpec:
    arm: PilotArm
    trained: bool
    target: SupervisionArm
    representation: str
    encode: Callable[[WorkedSolution], str] | None


def _c04_worked(solution: WorkedSolution) -> str:
    return _json(_targets(solution)[1]).decode()


ARMS: dict[PilotArm, ArmSpec] = {
    PilotArm.A: ArmSpec(PilotArm.A, False, SupervisionArm.WORKED, C04_VERSION, None),
    PilotArm.B: ArmSpec(
        PilotArm.B,
        True,
        SupervisionArm.ANSWER_ONLY,
        STEPS_FIRST_VERSION,
        lambda solution: steps_first_targets(solution)[0],
    ),
    PilotArm.C: ArmSpec(PilotArm.C, True, SupervisionArm.WORKED, C04_VERSION, _c04_worked),
    PilotArm.D: ArmSpec(
        PilotArm.D,
        True,
        SupervisionArm.WORKED,
        STEPS_FIRST_VERSION,
        lambda solution: steps_first_targets(solution)[1],
    ),
    PilotArm.E: ArmSpec(
        PilotArm.E,
        True,
        SupervisionArm.WORKED,
        COMPACT_VERSION,
        lambda solution: compact_targets(solution)[1],
    ),
    PilotArm.F: ArmSpec(
        PilotArm.F,
        True,
        SupervisionArm.ANSWER_ONLY,
        COMPACT_VERSION,
        lambda solution: compact_targets(solution)[0],
    ),
}
PRIMARY_CONTRAST = (PilotArm.D, PilotArm.B)
SECONDARY_CONTRAST = (PilotArm.E, PilotArm.F)
SINGLE_FACTOR_CONTRASTS = ((PilotArm.D, PilotArm.B), (PilotArm.C, PilotArm.D))
NEAR_SINGLE_FACTOR_CONTRASTS = ((PilotArm.E, PilotArm.F),)
COMPLETE_REPRESENTATION_CONTRASTS = (
    (PilotArm.D, PilotArm.E),
    (PilotArm.B, PilotArm.F),
    (PilotArm.C, PilotArm.B),
)


@dataclass(frozen=True, slots=True)
class PilotRow:
    key: str
    case_id: str
    prompt: str
    target: str


def training_cases() -> tuple[Environment, ...]:
    """Pilot training cases in a fixed identity order shared by every arm."""
    return tuple(sorted(pilot_cases("train"), key=lambda case: case.task.id))


def development_cases() -> tuple[Environment, ...]:
    return tuple(sorted(pilot_cases("development"), key=lambda case: case.task.id))


def training_rows(arm: PilotArm) -> tuple[PilotRow, ...]:
    """Verified rows with identical prompts and order across arms; only targets differ."""
    spec = ARMS[arm]
    if spec.encode is None:
        raise ValueError(f"arm {arm} is not trained")
    rows = []
    for case in training_cases():
        solution = case.worked_solutions[0]
        verify_pilot_case(case, solution)
        prompt = build_prompt(case.task, InferenceArm.DIRECT)
        rows.append(PilotRow(_digest(prompt.encode()), case.task.id, prompt, spec.encode(solution)))
    if len({row.key for row in rows}) != len(rows):
        raise ValueError("pilot training requires distinct problem identities")
    return tuple(rows)


def shard_bytes(rows: Sequence[PilotRow]) -> bytes:
    """Private training shard; targets are stored as their exact emitted text."""
    return b"".join(
        _json(
            {
                "key": row.key,
                "case": row.case_id,
                "prompt": json.loads(row.prompt),
                "target": row.target,
            }
        )
        + b"\n"
        for row in rows
    )


def matched_order(count: int, seed: int = ORDER_SEED, epoch: int = 0) -> list[int]:
    """Exactly the shared trainer's shuffle; identical across arms with equal row counts."""
    order = list(range(count))
    random.Random(seed + epoch).shuffle(order)
    return order


def singleton_batch_tokens(costs: Sequence[int], seed: int = ORDER_SEED) -> int:
    """Token budget for which the shared greedy batcher yields one example per update.

    The batcher joins consecutive shuffled examples while their forwarded tokens fit. The
    smallest valid budget is the largest single cost; it yields singletons only if every
    consecutive pair in the shuffled order exceeds it. Fail closed otherwise.
    """
    if not costs or any(type(cost) is not int or cost <= 0 for cost in costs):
        raise ValueError("forwarded-token costs must be positive integers")
    budget = max(costs)
    order = matched_order(len(costs), seed)
    pairs = [costs[a] + costs[b] for a, b in pairwise(order)]
    if pairs and min(pairs) <= budget:
        raise ValueError(
            "the shared batcher cannot give singleton updates for this arm; a reviewed "
            "explicit singleton schedule is required"
        )
    return budget


# --- Evaluation decoding: strict representation parsing before C08 ---------------------------


_C04_ORDER = ("answer", "claim_bindings", "endpoint_bindings", "steps")
_C04_ANSWER_ORDER = ("claims", "endpoints")


def _require_c04_answer_first(raw: str) -> None:
    """Arm C's representation is the canonical answer-first C04 key order; enforce it."""

    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        keys = tuple(key for key, _ in items)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate response key")
        return {"__order__": keys, **dict(items)}

    try:
        value = json.loads(raw, object_pairs_hook=pairs)
    except (json.JSONDecodeError, RecursionError, TypeError) as exc:
        raise ValueError("malformed C04 response") from exc
    if not isinstance(value, dict) or value["__order__"] != _C04_ORDER:
        raise ValueError("C04 worked responses must use the answer-first key order")
    answer = value["answer"]
    if not isinstance(answer, dict) or answer["__order__"] != _C04_ANSWER_ORDER:
        raise ValueError("C04 answers must use the canonical key order")


def _require_typed_answer(answer: dict[str, Any]) -> None:
    """Steps-first endpoints are typed C04 objects; untyped (e.g. compact) endpoints are malformed.

    Claims are the same plain projection in both representations and are judged by C08.
    """
    if not all(
        isinstance(value, dict) and "__type__" in value for value in answer["endpoints"].values()
    ):
        raise ValueError("steps-first answers require typed endpoint objects")


def c04_text(arm: PilotArm, case: Environment, raw: str) -> str:
    """Strictly decode an arm's response to the C04 text C08 scores; raise if malformed.

    Arm A (untouched) is decoded leniently by the accepted C06 decoder: it was never taught
    an order. Arm C must emit the canonical answer-first order, like D must emit steps-first.
    """
    if arm is PilotArm.A:
        return raw
    if arm is PilotArm.C:
        _require_c04_answer_first(raw)
        return raw
    if arm is PilotArm.B:
        text = parse_steps_first_answer(raw)
        _require_typed_answer(json.loads(text))
        return text
    if arm is PilotArm.D:
        return _c04_worked(parse_steps_first(case.task, raw))
    if arm is PilotArm.E:
        return expand_compact(raw)
    if arm is PilotArm.F:
        return expand_compact_answer(raw)
    raise ValueError(f"no decoder for arm {arm}")


def score_response(
    arm: PilotArm, case: Environment, raw: str | None, *, response_status: str = "complete"
) -> EvaluationResult:
    """C08 score after strict representation parsing; parse failures are ``malformed``."""
    target = ARMS[arm].target
    if raw is None or response_status != "complete":
        return evaluate_prediction(case, None, target=target, response_status=response_status)
    try:
        text = c04_text(arm, case, raw)
    except ValueError:
        # Nothing the strict decoder rejected may earn any credit, worked or final.
        return evaluate_prediction(case, None, target=target, response_status="malformed")
    return evaluate_prediction(case, text, target=target)


# --- Frozen plan --------------------------------------------------------------------------------

TokenCounter = Callable[[str, str], tuple[int, int]]


def token_accounting(count: TokenCounter) -> dict[str, Any]:
    """Prompt, supervised and forwarded tokens per trained arm under one tokenizer counter.

    ``count(prompt, target)`` returns ``(prefix_tokens, target_tokens)`` exactly as the
    trainer aligns them (target tokens include one closing EOS).
    """
    out: dict[str, Any] = {}
    for arm, spec in ARMS.items():
        if not spec.trained:
            continue
        rows = training_rows(arm)
        pairs = [count(row.prompt, row.target) for row in rows]
        forwarded = [prefix + target - 1 for prefix, target in pairs]
        out[arm.value] = {
            "examples": len(rows),
            "prompt_tokens": sum(prefix for prefix, _ in pairs),
            "supervised_tokens": sum(target for _, target in pairs),
            "forwarded_tokens": sum(forwarded),
            "max_forwarded_tokens": max(forwarded),
            "max_supervised_tokens": max(target for _, target in pairs),
            "forwarded_costs": forwarded,
        }
    baseline = out[PilotArm.B.value]["supervised_tokens"]
    for value in out.values():
        value["supervised_ratio_to_B"] = round(value["supervised_tokens"] / baseline, 4)
    return out


def development_target_tokens(count: TokenCounter) -> dict[str, Any]:
    """Reference-target lengths on development cases, for generation-cost estimates only."""
    out: dict[str, Any] = {}
    for arm, spec in ARMS.items():
        encode = spec.encode or _c04_worked
        lengths = [
            count(build_prompt(case.task, InferenceArm.DIRECT), encode(case.worked_solutions[0]))
            for case in development_cases()
        ]
        out[arm.value] = {
            "cases": len(lengths),
            "prompt_tokens": sum(prefix for prefix, _ in lengths),
            "reference_target_tokens": sum(target for _, target in lengths),
            "max_reference_target_tokens": max(target for _, target in lengths),
        }
    return out


def frozen_plan(count: TokenCounter, *, tokenizer_identity: str) -> dict[str, Any]:
    """Every pre-execution decision, frozen into one digest-bound plan."""
    accounting = token_accounting(count)
    rows = {arm: training_rows(arm) for arm, spec in ARMS.items() if spec.trained}
    keys = {tuple(row.key for row in arm_rows) for arm_rows in rows.values()}
    prompts = {tuple(row.prompt for row in arm_rows) for arm_rows in rows.values()}
    if len(keys) != 1 or len(prompts) != 1:
        raise ValueError("arms must share problem identities, prompts and order")
    order = matched_order(len(next(iter(rows.values()))))
    compatible: dict[str, int | None] = {}
    for arm in rows:
        try:
            compatible[arm.value] = singleton_batch_tokens(accounting[arm.value]["forwarded_costs"])
        except ValueError:
            compatible[arm.value] = None
    blockers = [
        f"{arm}: the shared token-budget batcher cannot give singleton updates; an opt-in "
        "explicit singleton schedule is required before execution"
        for arm, budget in compatible.items()
        if budget is None
    ]
    development = development_cases()
    registry = pilot_registry("development")
    development_ids = {case.task.id for case in development}
    groups = registry.groups
    if {member for group in groups for member in group.members} != development_ids:
        raise ValueError("the development registry must cover the evaluation inventory exactly")
    plan: dict[str, Any] = {
        "version": EXPERIMENT_VERSION,
        "curriculum": PILOT_VERSION,
        "arms": {
            arm.value: {
                "trained": spec.trained,
                "target": spec.target.value,
                "representation": spec.representation,
                "corpus_sha256": _digest(shard_bytes(rows[arm])) if arm in rows else None,
            }
            for arm, spec in ARMS.items()
        },
        "contrasts": {
            "primary": [arm.value for arm in PRIMARY_CONTRAST],
            "secondary": [arm.value for arm in SECONDARY_CONTRAST],
            "single_factor": [[a.value, b.value] for a, b in SINGLE_FACTOR_CONTRASTS],
            "near_single_factor": [[a.value, b.value] for a, b in NEAR_SINGLE_FACTOR_CONTRASTS],
            "complete_representation": [
                [a.value, b.value] for a, b in COMPLETE_REPRESENTATION_CONTRASTS
            ],
        },
        "training": {
            "initialization": "pinned native Qwen3-1.7B, PRIMARY_PROFILE.native, identical per arm",
            "config": f"CheckpointedSftConfig(seed={TRAINING_SEED}, batch_tokens=per schedule)",
            "epochs": EPOCHS,
            "seed": TRAINING_SEED,
            "order_seed": ORDER_SEED,
            "learning_rate": LEARNING_RATE,
            "lora": {
                "rank": 4,
                "alpha": 8,
                "dropout": 0.05,
                "target_modules": ["q_proj", "v_proj"],
            },
            "schedule": "singleton: one example per optimizer update, identical order per arm",
            "shared_batcher_singleton_budget": compatible,
            "example_order": [rows[PilotArm.B][index].case_id for index in order],
            "example_exposures_per_arm": len(order),
            "optimizer_updates_per_arm": len(order),
            "runtime": "four CPU threads, FP32 adapters, monitored 14 GiB process tree",
        },
        "token_accounting": {
            "tokenizer": tokenizer_identity,
            "per_arm": {
                arm: {key: value for key, value in item.items() if key != "forwarded_costs"}
                for arm, item in accounting.items()
            },
            "policy": "supervised-token differences are reported and never normalized away",
        },
        "evaluation": {
            "inventory_case_ids": sorted(development_ids),
            "inventory_digest": panel_digest(development),
            "registry_digest": registry.digest,
            "registered_development_groups": len(groups),
            "primary_denominator_cases": len(development),
            "co_primary_denominator_groups": len(groups),
            "prompt": "C04 direct prompt (build_prompt DIRECT), identical across arms",
            "decoding": {
                "greedy": True,
                "temperature": 0.0,
                "max_output_tokens": GENERATION_CAP_TOKENS,
                "deadline_seconds": DEADLINE_SECONDS,
                "runtime": "pinned Q8_0 GGUF + converted GGUF LoRA, gated by the equivalence check",
                "min_adapter_decode_tokens_per_second": MIN_ADAPTER_DECODE_TOKENS_PER_SECOND,
            },
            "parsing": (
                "strict per-arm decoding: B/D steps-first and E/F compact parsers, C canonical "
                "answer-first key order: any decode failure scores malformed with no worked or "
                "final credit. Exception: A uses the lenient historical C06/C08 path (never "
                "taught an order), where malformed output may keep partial endpoint/claim "
                "credit but never final-answer credit"
            ),
            "outcomes": {
                "primary": "C08 final_answer_joint_correctness per case; absent = incorrect",
                "co_primary": "all-correct registered groups / all registered groups",
                "worked_only": [
                    "C03 acceptance",
                    "mathematical_validity",
                    "intermediate_step_correctness",
                    "operand_grounding",
                    "scientific_assumptions",
                    "applicability",
                    "representation order compliance",
                ],
                "inference": "family unit, clusters nested; exact sign test; descriptive bootstrap",
                "teacher_forced_loss": "diagnostic only; never sufficient evidence",
            },
        },
        "stopping_rules": [
            "equivalence gate fails: no accelerated free generation for that arm",
            f"worked completion below {NONCOMPLETING_WORKED_RATE:.0%}: non-completing; excluded "
            "from worked-correctness comparisons, kept in primary outcomes as incorrect",
            "neither D vs B nor E vs F improves a primary outcome at family level: do not scale",
            "over-claiming or missed refusals increase relative to A: stop",
        ],
        "authority": "exploratory development; no qualification, selection or release authority",
        "execution_blockers": blockers,
    }
    plan["plan_sha256"] = canonical_hash(json.loads(json.dumps(plan, sort_keys=True)))
    return plan
