"""Deterministic audit of Reason generation and registered-tool receipts.

These audits establish identity, replay, and accounting only. They never award
learned-reasoning credit; that remains a separate scorer decision.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import isfinite
from typing import Any, cast

from dynamislm.analysis.models import AnalysisAuthorizationRequest
from dynamislm.serialization import canonical_hash
from projects.reason.contracts import ReasonTask
from projects.reason.gguf_profile import PRIMARY_PROFILE
from projects.reason.inference import (
    INFERENCE_VERSION,
    GenerationEvidence,
    GenerationReceipt,
    InferenceBudget,
    InferenceResult,
    InferenceStatus,
    RecordedInferenceResult,
)
from projects.reason.inference_protocol import InferenceArm, build_prompt, parse_response
from projects.reason.inference_tools import ToolReceipt, ToolRequest, execute_tool
from projects.reason.local_profile import PromptBudgetError, _content, encode_prompt


@dataclass(frozen=True, slots=True)
class ToolTurnAudit:
    turn: int
    outcome: str
    receipt_hash: str | None
    reason: str | None = None
    request: ToolRequest | None = None


@dataclass(frozen=True, slots=True)
class ReceiptAudit:
    status: str
    failure_stage: str | None
    reason: str | None
    audited_generations: int
    tool_turns: tuple[ToolTurnAudit, ...]
    prompt_tokens: int
    charged_output_tokens: int
    context_tokens: int
    elapsed_seconds: float
    identity_hash: str | None
    earned_tool_credit: bool = False
    replayed_tools: tuple[ToolReceipt, ...] = ()
    candidate_outcomes: tuple[str, ...] = ()


def audit_inference_receipt(
    task: ReasonTask,
    result: InferenceResult,
    tokenizer: Any,
    *,
    oracle_requests: tuple[ToolRequest, ...] = (),
    authorization_request: AnalysisAuthorizationRequest | None = None,
    prompt_builder: Callable[..., str] = build_prompt,
    response_parser: Callable[..., object] = parse_response,
) -> ReceiptAudit:
    """Replay exact prompt/token evidence and all deterministic tool computations.

    Custom prompt/parser callbacks let a caller audit an answer-only or retrieval
    context, but the caller must provide the same fixed callbacks for the run.
    """
    tools: list[ToolReceipt] = []

    def fail(stage: str, reason: str, turns: tuple[ToolTurnAudit, ...] = ()) -> ReceiptAudit:
        elapsed = getattr(result, "elapsed_seconds", None)
        return ReceiptAudit(
            "rejected",
            stage,
            reason,
            0,
            turns,
            0,
            0,
            0,
            float(elapsed)
            if isinstance(elapsed, int | float) and _finite_nonnegative(elapsed)
            else 0.0,
            None,
            False,
            tuple(tools),
        )

    if not isinstance(task, ReasonTask) or not isinstance(result, RecordedInferenceResult):
        return fail("identity", "task or inference result has an unexpected type")
    try:
        task_hash = canonical_hash(task)
    except (TypeError, ValueError, RecursionError):
        return fail("identity", "task has no canonical identity")
    if result.task_hash != task_hash:
        return fail("identity", "result task hash does not bind the supplied task")
    if not isinstance(result.arm, InferenceArm):
        return fail("identity", "unknown inference arm")
    if not isinstance(result.status, InferenceStatus) or result.version != INFERENCE_VERSION:
        return fail("identity", "unknown inference status or receipt version")
    if not isinstance(result.budget, InferenceBudget):
        return fail("resource-accounting", "inference budget has an unexpected type")
    if (
        not isinstance(result.generations, tuple)
        or not isinstance(result.generation_evidence, tuple)
        or not all(isinstance(receipt, GenerationReceipt) for receipt in result.generations)
        or not all(_valid_evidence(evidence) for evidence in result.generation_evidence)
    ):
        return fail("generation-evidence", "inference generation ledger has an unexpected shape")
    if (
        not isinstance(result.tools, tuple)
        or not all(isinstance(receipt, ToolReceipt) for receipt in result.tools)
        or not all(isinstance(request, ToolRequest) for request in oracle_requests)
    ):
        return fail("tool-request", "inference tool ledger or oracle plan has an unexpected shape")
    if result.arm is not InferenceArm.ORACLE and oracle_requests:
        return fail("identity", "oracle requests supplied for a non-oracle arm")
    if result.arm is InferenceArm.ORACLE and not oracle_requests:
        return fail("tool-request", "oracle arm requires an explicit nonempty request plan")
    if result.arm is InferenceArm.ORACLE and len(oracle_requests) < len(result.tools):
        return fail("tool-request", "oracle plan omits one or more recorded tool turns")
    if result.profile_hash != PRIMARY_PROFILE.identity:
        return fail("identity", "result does not bind the pinned primary profile")
    if (
        type(result.elapsed_seconds) not in (int, float)
        or not _finite_nonnegative(result.elapsed_seconds)
        or (
            result.elapsed_seconds > result.budget.max_seconds
            and result.status is not InferenceStatus.BUDGET_EXHAUSTED
        )
    ):
        return fail("resource-accounting", "elapsed time is invalid or exceeds the budget")
    if len(result.generations) != len(result.generation_evidence):
        return fail("generation-evidence", "generation receipts and evidence count differ")
    if len(result.generations) > result.budget.max_generations:
        return fail("resource-accounting", "generation count exceeds the budget")
    if not result.generations and result.status in {
        InferenceStatus.VERIFIED,
        InferenceStatus.REFUSAL,
        InferenceStatus.ANSWER_ONLY,
        InferenceStatus.MALFORMED,
        InferenceStatus.TRUNCATED,
    }:
        return fail("run-status", "terminal response status has no generation evidence")

    turn_audits: list[ToolTurnAudit] = []
    if result.arm is InferenceArm.ORACLE:
        for request in oracle_requests[: len(result.tools)]:
            expected = execute_tool(
                task,
                request,
                arm=result.arm.value,
                prior=tuple(tools),
                authorization_request=authorization_request,
            )
            index = len(tools)
            if index >= result.budget.max_tool_turns:
                return fail(
                    "resource-accounting",
                    "recorded oracle dispatch exceeds the tool turn budget",
                    tuple(turn_audits),
                )
            recorded = result.tools[index]
            audit = _compare_tool_turn(index + 1, expected, recorded)
            audit = replace(audit, request=request)
            turn_audits.append(audit)
            if audit.outcome == "mismatch":
                return fail(
                    "tool-replay",
                    audit.reason or "oracle receipt differs from replay",
                    tuple(turn_audits),
                )
            tools.append(expected)
            if expected.status != "executed":
                if result.generations or index + 1 < len(result.tools):
                    return fail(
                        "tool-attribution",
                        "generation continued after a rejected oracle request",
                        tuple(turn_audits),
                    )
                if result.status is not InferenceStatus.REJECTED and not (
                    result.status is InferenceStatus.BUDGET_EXHAUSTED
                    and result.elapsed_seconds >= result.budget.max_seconds
                ):
                    return fail(
                        "run-status",
                        "rejected oracle request does not match result status",
                        tuple(turn_audits),
                    )
                break
    if result.arm is InferenceArm.ORACLE and len(tools) < len(oracle_requests):
        denied_by_limit = len(tools) >= result.budget.max_tool_turns
        denied_by_deadline = result.elapsed_seconds >= result.budget.max_seconds
        rejected_prior = bool(tools and tools[-1].status == "rejected")
        if result.generations or not (denied_by_limit or denied_by_deadline or rejected_prior):
            return fail(
                "tool-request", "oracle plan is only partially represented", tuple(turn_audits)
            )
        if not rejected_prior and result.status is not InferenceStatus.BUDGET_EXHAUSTED:
            return fail(
                "run-status",
                "omitted oracle dispatch lacks budget-exhausted status",
                tuple(turn_audits),
            )

    prompt_total = output_total = 0
    candidate_outcomes: list[str] = []
    cumulative_seconds = 0.0
    for i, (receipt, evidence) in enumerate(
        zip(result.generations, result.generation_evidence, strict=True), start=1
    ):
        if not isinstance(evidence, GenerationEvidence):
            return fail("generation-evidence", f"turn {i}: malformed evidence", tuple(turn_audits))
        if receipt.turn != i or receipt.prior_tool_turns != len(tools):
            return fail(
                "generation-identity",
                f"turn {i}: turn or tool-history identity mismatch",
                tuple(turn_audits),
            )
        if (
            type(receipt.prompt_tokens) is not int
            or receipt.prompt_tokens <= 0
            or any(type(token) is not int for token in evidence.prompt_token_ids)
        ):
            return fail(
                "generation-evidence", f"turn {i}: invalid prompt token IDs", tuple(turn_audits)
            )
        try:
            expected_prompt = _replay_prompt(
                prompt_builder, task, result.arm, tuple(tools), authorization_request
            )
            if evidence.prompt != expected_prompt:
                return fail(
                    "prompt-replay",
                    f"turn {i}: prompt differs from deterministic reconstruction",
                    tuple(turn_audits),
                )
            expected_ids = tuple(encode_prompt(tokenizer, PRIMARY_PROFILE.native, expected_prompt))
        except (TypeError, ValueError, RuntimeError, KeyError, AttributeError) as exc:
            return fail("prompt-replay", f"turn {i}: {type(exc).__name__}", tuple(turn_audits))
        if evidence.prompt_token_ids != expected_ids or tuple(evidence.prompt_token_ids) != tuple(
            expected_ids
        ):
            return fail(
                "prompt-tokenization",
                f"turn {i}: prompt token IDs do not replay",
                tuple(turn_audits),
            )
        if (
            receipt.prompt_hash != canonical_hash(expected_prompt)
            or receipt.prompt_tokens_hash != canonical_hash(list(expected_ids))
            or receipt.prompt_tokens != len(expected_ids)
        ):
            return fail(
                "generation-receipt",
                f"turn {i}: prompt receipt fields mismatch",
                tuple(turn_audits),
            )
        remaining_cap = min(
            PRIMARY_PROFILE.native.generation_limit,
            PRIMARY_PROFILE.native.context_limit - len(expected_ids),
            result.budget.max_output_tokens - output_total,
            result.budget.max_context_tokens - prompt_total - output_total - len(expected_ids),
        )
        if (
            type(receipt.output_limit) is not int
            or receipt.output_limit != remaining_cap
            or remaining_cap <= 0
        ):
            return fail(
                "resource-accounting",
                f"turn {i}: reserved generation limit exceeds a cap",
                tuple(turn_audits),
            )
        if type(receipt.seconds) not in (int, float) or not _finite_nonnegative(receipt.seconds):
            return fail(
                "resource-accounting", f"turn {i}: invalid generation duration", tuple(turn_audits)
            )
        cumulative_seconds += receipt.seconds
        prompt_total += len(expected_ids)
        if evidence.output_token_ids is None:
            if (
                evidence.response_text is not None
                or receipt.output_tokens is not None
                or receipt.output_tokens_hash is not None
                or receipt.response_hash is not None
            ):
                return fail(
                    "generation-evidence",
                    f"turn {i}: incomplete failed-generation evidence",
                    tuple(turn_audits),
                )
            if receipt.finish_reason not in {
                InferenceStatus.RUNTIME_ERROR.value,
                InferenceStatus.TRUNCATED.value,
                InferenceStatus.BUDGET_EXHAUSTED.value,
            }:
                return fail(
                    "generation-receipt",
                    f"turn {i}: failed generation has unknown recorded status",
                    tuple(turn_audits),
                )
            if result.status.value != receipt.finish_reason and not (
                result.status is InferenceStatus.BUDGET_EXHAUSTED
                and result.elapsed_seconds >= result.budget.max_seconds
            ):
                return fail(
                    "run-status",
                    f"turn {i}: result status conflicts with failed generation receipt",
                    tuple(turn_audits),
                )
            output_total += receipt.charged_output_tokens
            candidate_outcomes.append("generation-failed")
            if i != len(result.generations):
                return fail(
                    "generation-order",
                    "generation continued after a failed completion",
                    tuple(turn_audits),
                )
        else:
            ids = tuple(evidence.output_token_ids)
            if evidence.response_text is None or type(receipt.output_tokens) is not int:
                return fail(
                    "generation-evidence",
                    f"turn {i}: response/token count mismatch",
                    tuple(turn_audits),
                )
            if (
                not ids
                or any(type(token) is not int for token in ids)
                or receipt.output_tokens <= 0
            ):
                return fail(
                    "generation-evidence", f"turn {i}: invalid output token IDs", tuple(turn_audits)
                )
            count_matches = len(ids) == receipt.output_tokens or (
                receipt.finish_reason == "eos" and len(ids) == receipt.output_tokens - 1
            )
            if not count_matches or receipt.output_tokens > receipt.output_limit:
                return fail(
                    "resource-accounting",
                    f"turn {i}: decoded token count differs from generated-token accounting",
                    tuple(turn_audits),
                )
            eos = PRIMARY_PROFILE.native.candidate.eos
            content_tokens = ids[:-1] if ids and ids[-1] in eos else ids
            try:
                backend_decoded = tokenizer.decode(
                    ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
            except (TypeError, ValueError, RuntimeError) as exc:
                return fail(
                    "generation-decode", f"turn {i}: {type(exc).__name__}", tuple(turn_audits)
                )
            if backend_decoded != evidence.response_text:
                return fail(
                    "generation-decode",
                    f"turn {i}: backend decoded text differs from recorded response",
                    tuple(turn_audits),
                )
            if receipt.finish_reason not in {"eos", "length"}:
                return fail(
                    "generation-receipt",
                    f"turn {i}: unknown completion stop reason",
                    tuple(turn_audits),
                )
            if receipt.finish_reason == "length" and (
                receipt.output_tokens != receipt.output_limit or any(token in eos for token in ids)
            ):
                return fail(
                    "resource-accounting",
                    f"turn {i}: length stop did not consume its exact limit without EOS",
                    tuple(turn_audits),
                )
            if receipt.output_tokens_hash != canonical_hash(
                list(ids)
            ) or receipt.response_hash != canonical_hash(evidence.response_text):
                return fail(
                    "generation-receipt",
                    f"turn {i}: output receipt hashes mismatch",
                    tuple(turn_audits),
                )
            output_total += receipt.charged_output_tokens
            if output_total > result.budget.max_output_tokens:
                return fail(
                    "resource-accounting",
                    "cumulative output tokens exceed budget",
                    tuple(turn_audits),
                )
            if (
                i == len(result.generations)
                and len(result.tools) == len(tools)
                and result.status is InferenceStatus.BUDGET_EXHAUSTED
                and result.elapsed_seconds >= result.budget.max_seconds
            ):
                candidate_outcomes.append("deadline-unparsed")
                continue
            if receipt.finish_reason == "length":
                candidate_outcomes.append("truncated-candidate")
                if i != len(result.generations):
                    return fail(
                        "generation-order",
                        "generation continued after length stop",
                        tuple(turn_audits),
                    )
                continue
            if any(token in eos for token in content_tokens):
                candidate_outcomes.append("control-token-candidate")
                if i != len(result.generations):
                    return fail(
                        "generation-order",
                        "generation continued after an internal EOS token",
                        tuple(turn_audits),
                    )
                continue
            try:
                raw_decoded = tokenizer.decode(
                    content_tokens,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            except (TypeError, ValueError, RuntimeError) as exc:
                return fail(
                    "generation-decode", f"turn {i}: {type(exc).__name__}", tuple(turn_audits)
                )
            if raw_decoded != evidence.response_text:
                candidate_outcomes.append("control-token-candidate")
                if i != len(result.generations):
                    return fail(
                        "generation-order",
                        "generation continued after a special-token candidate",
                        tuple(turn_audits),
                    )
                continue
            if evidence.response_text is not None:
                try:
                    _content(tokenizer, evidence.response_text)
                except ValueError:
                    candidate_outcomes.append("control-token-candidate")
                    if i != len(result.generations):
                        return fail(
                            "generation-order",
                            "generation continued after a control-token candidate",
                            tuple(turn_audits),
                        )
                    continue
                try:
                    decoded_response = response_parser(task, result.arm, evidence.response_text)
                except (ValueError, RecursionError):
                    candidate_outcomes.append("malformed-candidate")
                    if i != len(result.generations):
                        return fail(
                            "generation-order",
                            "generation continued after malformed terminal candidate",
                            tuple(turn_audits),
                        )
                    continue
                if isinstance(decoded_response, ToolRequest):
                    candidate_outcomes.append("tool-request")
                    if result.arm is not InferenceArm.AUTONOMOUS:
                        return fail(
                            "tool-admission",
                            f"turn {i}: tool request outside autonomous arm",
                            tuple(turn_audits),
                        )
                    expected = execute_tool(
                        task,
                        decoded_response,
                        arm=result.arm.value,
                        prior=tuple(tools),
                        allow_execution=len(tools) < result.budget.max_tool_turns,
                        authorization_request=authorization_request,
                    )
                    index = len(tools)
                    if index >= len(result.tools):
                        return fail(
                            "tool-replay", f"turn {i}: missing tool receipt", tuple(turn_audits)
                        )
                    audit = _compare_tool_turn(index + 1, expected, result.tools[index])
                    audit = replace(audit, request=decoded_response)
                    turn_audits.append(audit)
                    if audit.outcome == "mismatch":
                        return fail(
                            "tool-replay",
                            audit.reason or "receipt differs from replay",
                            tuple(turn_audits),
                        )
                    tools.append(expected)
                    if expected.status == "budget-denied" and i != len(result.generations):
                        return fail(
                            "generation-order",
                            "generation continued after tool budget denial",
                            tuple(turn_audits),
                        )
                    continue
                candidate_outcomes.append("answer-only" if decoded_response is None else "solution")
                if i != len(result.generations):
                    return fail(
                        "generation-order",
                        "generation continued after a final candidate",
                        tuple(turn_audits),
                    )
        if prompt_total + output_total > result.budget.max_context_tokens:
            return fail(
                "resource-accounting", "cumulative context tokens exceed budget", tuple(turn_audits)
            )
    if len(tools) != len(result.tools):
        return fail("tool-replay", "unmatched extra tool receipts", tuple(turn_audits))
    if not result.generations and not _valid_empty_run(
        task,
        result,
        tokenizer,
        tuple(tools),
        oracle_requests,
        prompt_builder,
        authorization_request,
    ):
        return fail(
            "run-status",
            "empty generation ledger has no reproducible stopping condition",
            tuple(turn_audits),
        )
    if cumulative_seconds > result.elapsed_seconds + 1e-6:
        return fail(
            "resource-accounting",
            "generation durations exceed reported elapsed time",
            tuple(turn_audits),
        )
    if candidate_outcomes:
        last = candidate_outcomes[-1]
        expected_statuses = {
            "truncated-candidate": {InferenceStatus.TRUNCATED},
            "malformed-candidate": {InferenceStatus.MALFORMED},
            "control-token-candidate": {InferenceStatus.MALFORMED},
            "answer-only": {InferenceStatus.ANSWER_ONLY},
            "solution": {
                InferenceStatus.VERIFIED,
                InferenceStatus.REFUSAL,
                InferenceStatus.REJECTED,
            },
            "generation-failed": {
                InferenceStatus.RUNTIME_ERROR,
                InferenceStatus.TRUNCATED,
                InferenceStatus.BUDGET_EXHAUSTED,
            },
            "tool-request": {InferenceStatus.BUDGET_EXHAUSTED, InferenceStatus.RUNTIME_ERROR},
            "deadline-unparsed": {InferenceStatus.BUDGET_EXHAUSTED},
        }
        allowed = expected_statuses.get(last)
        if (
            allowed is not None
            and result.status not in allowed
            and not (
                result.status is InferenceStatus.BUDGET_EXHAUSTED
                and result.elapsed_seconds >= result.budget.max_seconds
            )
        ):
            return fail(
                "run-status",
                f"result status {result.status.value} conflicts with terminal candidate "
                f"outcome {last}",
                tuple(turn_audits),
            )
    try:
        identity = canonical_hash(
            (
                task_hash,
                result.arm,
                result.profile_hash,
                result.budget,
                result.status,
                result.reason,
                result.generations,
                result.generation_evidence,
                result.tools,
                tuple(request.payload for request in oracle_requests),
                authorization_request,
                result.version,
                result.elapsed_seconds,
            )
        )
    except (ValueError, TypeError, RecursionError):
        return fail("identity", "inference ledger has no canonical identity", tuple(turn_audits))
    return ReceiptAudit(
        "audited",
        None,
        None,
        len(result.generations),
        tuple(turn_audits),
        prompt_total,
        output_total,
        prompt_total + output_total,
        float(result.elapsed_seconds),
        identity,
        False,
        tuple(tools),
        tuple(candidate_outcomes),
    )


def _replay_prompt(
    builder: Callable[..., str],
    task: ReasonTask,
    arm: InferenceArm,
    tools: tuple[ToolReceipt, ...],
    authorization_request: AnalysisAuthorizationRequest | None,
) -> str:
    if builder is build_prompt:
        return builder(task, arm, tools, authorization_request=authorization_request)
    return builder(task, arm, tools)


def _valid_empty_run(
    task: ReasonTask,
    result: RecordedInferenceResult,
    tokenizer: Any,
    tools: tuple[ToolReceipt, ...],
    oracle: tuple[ToolRequest, ...],
    prompt_builder: Callable[..., str],
    authorization_request: AnalysisAuthorizationRequest | None,
) -> bool:
    """Reproduce a terminal state reached before the first generation call."""
    if result.solution is not None or result.verification is not None:
        return False
    if result.elapsed_seconds >= result.budget.max_seconds:
        return result.status is InferenceStatus.BUDGET_EXHAUSTED
    if tools and tools[-1].status != "executed":
        return result.status is InferenceStatus.REJECTED
    if len(tools) < len(oracle):
        return (
            result.status is InferenceStatus.BUDGET_EXHAUSTED
            and len(tools) == result.budget.max_tool_turns
        )
    try:
        prompt = _replay_prompt(prompt_builder, task, result.arm, tools, authorization_request)
    except (ValueError, TypeError, RuntimeError, KeyError, RecursionError):
        return False
    try:
        prefix = encode_prompt(tokenizer, PRIMARY_PROFILE.native, prompt)
    except PromptBudgetError:
        return result.status is InferenceStatus.BUDGET_EXHAUSTED
    except ValueError:
        return result.status is InferenceStatus.REJECTED
    except (TypeError, RuntimeError, KeyError, AttributeError):
        return False
    return result.status is InferenceStatus.BUDGET_EXHAUSTED and len(prefix) >= min(
        result.budget.max_context_tokens, PRIMARY_PROFILE.native.context_limit
    )


def _valid_evidence(evidence: object) -> bool:
    if not isinstance(evidence, GenerationEvidence):
        return False
    for ids in (evidence.prompt_token_ids, evidence.output_token_ids):
        if ids is not None and (
            not isinstance(ids, tuple) or any(type(token) is not int or token < 0 for token in ids)
        ):
            return False
    return (
        isinstance(evidence.prompt, str)
        and isinstance(evidence.prompt_token_ids, tuple)
        and (evidence.response_text is None or isinstance(evidence.response_text, str))
    )


def _compare_tool_turn(turn: int, expected: ToolReceipt, recorded: ToolReceipt) -> ToolTurnAudit:
    try:
        equal = canonical_hash(expected) == canonical_hash(recorded)
    except (TypeError, ValueError, RecursionError):
        equal = False
    if not equal:
        return ToolTurnAudit(
            turn, "mismatch", None, "recorded tool result differs from deterministic replay"
        )
    receipt_hash = expected.provenance_hash
    if expected.status == "executed":
        return ToolTurnAudit(turn, "executed-replayed", receipt_hash)
    if expected.status == "budget-denied":
        return ToolTurnAudit(turn, "budget-denied-replayed", receipt_hash, expected.reason)
    return ToolTurnAudit(turn, "rejected-replayed", receipt_hash, expected.reason)


def _finite_nonnegative(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    numeric = cast(int | float, value)
    return isfinite(numeric) and numeric >= 0
