"""Bounded Reason inference with pinned local generation and independent verification."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from http.client import HTTPException
from math import isfinite
from time import monotonic

from dynamislm.analysis import AnalysisAuthorizationRequest
from dynamislm.measurement.observation import ScientificMeasurementObservation
from dynamislm.serialization import canonical_hash
from projects.reason.contracts import ReasonTask, ReferenceSet, ValidationReceipt, WorkedSolution
from projects.reason.environments import Environment
from projects.reason.gguf_profile import PRIMARY_PROFILE, ContextTruncatedError, LocalGguf
from projects.reason.inference_protocol import InferenceArm as InferenceArm
from projects.reason.inference_protocol import build_prompt, parse_response
from projects.reason.inference_tools import ToolReceipt, ToolRequest, execute_tool
from projects.reason.local_profile import PromptBudgetError, _content, encode_prompt
from projects.reason.supervision_structures import require_public_case, verify_case
from projects.reason.validation import ReasonAuthority, validate_solution

INFERENCE_VERSION = "reason-inference/1.0.0"


class InferenceStatus(StrEnum):
    VERIFIED = "verified"
    REFUSAL = "refusal"
    MALFORMED = "malformed"
    TRUNCATED = "truncated"
    BUDGET_EXHAUSTED = "budget-exhausted"
    REJECTED = "rejected"
    RUNTIME_ERROR = "runtime-error"
    ANSWER_ONLY = "answer-only"


@dataclass(frozen=True, slots=True)
class InferenceBudget:
    max_generations: int = 4
    max_tool_turns: int = 3
    max_context_tokens: int = 12_000
    max_output_tokens: int = 4096
    max_seconds: float = 600

    def __post_init__(self) -> None:
        token_limits = (self.max_generations, self.max_context_tokens, self.max_output_tokens)
        if (
            any(type(value) is not int or value <= 0 for value in token_limits)
            or type(self.max_tool_turns) is not int
            or self.max_tool_turns < 0
            or type(self.max_seconds) not in (int, float)
            or not isfinite(self.max_seconds)
            or self.max_seconds <= 0
        ):
            raise ValueError("invalid Reason inference budget")


DEFAULT_BUDGET = InferenceBudget()


@dataclass(frozen=True, slots=True)
class GenerationReceipt:
    turn: int
    prior_tool_turns: int
    prompt_hash: str
    prompt_tokens_hash: str
    prompt_tokens: int
    output_limit: int
    output_tokens: int | None
    output_tokens_hash: str | None
    response_hash: str | None
    finish_reason: str
    seconds: float

    @property
    def charged_output_tokens(self) -> int:
        # The server may have decoded up to the reserved limit before transport failed.
        return self.output_limit if self.output_tokens is None else self.output_tokens


@dataclass(frozen=True, slots=True)
class GenerationEvidence:
    """Exact deterministic inputs and outputs needed to audit a generation receipt."""

    prompt: str
    prompt_token_ids: tuple[int, ...]
    response_text: str | None
    output_token_ids: tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class InferenceResult:
    arm: InferenceArm
    task_hash: str
    profile_hash: str
    budget: InferenceBudget
    status: InferenceStatus
    reason: str
    solution: WorkedSolution | None
    verification: ValidationReceipt | None
    generations: tuple[GenerationReceipt, ...]
    tools: tuple[ToolReceipt, ...]
    elapsed_seconds: float
    version: str = INFERENCE_VERSION

    @property
    def prompt_tokens(self) -> int:
        return sum(turn.prompt_tokens for turn in self.generations)

    @property
    def output_tokens(self) -> int:
        return sum(turn.charged_output_tokens for turn in self.generations)

    @property
    def context_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


@dataclass(frozen=True, slots=True, kw_only=True)
class RecordedInferenceResult(InferenceResult):
    """Opt-in C08 evidence, leaving ordinary C06 results in their original shape."""

    generation_evidence: tuple[GenerationEvidence, ...]


def run_reason(
    engine: LocalGguf,
    case: Environment,
    *,
    arm: InferenceArm = InferenceArm.DIRECT,
    budget: InferenceBudget = DEFAULT_BUDGET,
    oracle: tuple[ToolRequest, ...] = (),
    record_evidence: bool = False,
) -> InferenceResult:
    """Run a public C02 or C04 engineering case through its fixed verifier."""
    require_public_case(case)
    return _run(
        engine,
        case.task,
        lambda solution: verify_case(case, solution),
        arm,
        budget,
        oracle,
        record_evidence=record_evidence,
    )


def run_typed_reason(
    engine: LocalGguf,
    task: ReasonTask,
    references: ReferenceSet,
    authority: ReasonAuthority,
    *,
    arm: InferenceArm = InferenceArm.DIRECT,
    budget: InferenceBudget = DEFAULT_BUDGET,
    oracle: tuple[ToolRequest, ...] = (),
    authorization_request: AnalysisAuthorizationRequest | None = None,
    record_evidence: bool = False,
) -> InferenceResult:
    """Run a typed task with independently supplied C01 references and verification authority."""
    if not any(
        isinstance(item.value, ScientificMeasurementObservation) for item in task.inputs
    ) or references.task_hash != canonical_hash(task):
        raise ValueError("typed Reason inference requires task-bound observations and references")
    return _run(
        engine,
        task,
        lambda solution: validate_solution(task, solution, references, authority),
        arm,
        budget,
        oracle,
        authorization_request,
        record_evidence=record_evidence,
    )


def _run(
    engine: LocalGguf,
    task: ReasonTask,
    verify: Callable[[WorkedSolution], ValidationReceipt],
    arm: InferenceArm,
    budget: InferenceBudget,
    oracle: tuple[ToolRequest, ...],
    authorization_request: AnalysisAuthorizationRequest | None = None,
    *,
    record_evidence: bool = False,
    prompt_builder: Callable[[ReasonTask, InferenceArm, tuple[ToolReceipt, ...]], str]
    | None = None,
    response_parser: Callable[
        [ReasonTask, InferenceArm, str], WorkedSolution | ToolRequest | None
    ] = parse_response,
    before_generation: Callable[[int, str, tuple[int, ...], int], None] | None = None,
    after_generation: Callable[[GenerationReceipt, GenerationEvidence], None] | None = None,
) -> InferenceResult:
    if engine.profile != PRIMARY_PROFILE:
        raise ValueError("Reason inference requires the pinned C05 primary profile")
    if not isinstance(arm, InferenceArm) or (arm is InferenceArm.ORACLE) != bool(oracle):
        raise ValueError("oracle requests must be supplied explicitly and only in the oracle arm")

    started = monotonic()
    native = engine.profile.native
    profile_hash = engine.profile.identity
    task_hash = canonical_hash(task)
    generations: list[GenerationReceipt] = []
    generation_evidence: list[GenerationEvidence] = []
    tools: list[ToolReceipt] = []

    def record(prompt: str, prefix: list[int], text: str | None, tokens: list[int] | None) -> None:
        if record_evidence or after_generation is not None:
            evidence = GenerationEvidence(
                prompt, tuple(prefix), text, None if tokens is None else tuple(tokens)
            )
            if record_evidence:
                generation_evidence.append(evidence)
            if after_generation is not None:
                after_generation(generations[-1], evidence)

    def remaining() -> float:
        return budget.max_seconds - (monotonic() - started)

    def finish(
        status: InferenceStatus,
        reason: str,
        solution: WorkedSolution | None = None,
        verification: ValidationReceipt | None = None,
    ) -> InferenceResult:
        elapsed = monotonic() - started
        if elapsed >= budget.max_seconds:
            status, reason = InferenceStatus.BUDGET_EXHAUSTED, "elapsed time limit reached"
            verification = None
        summary = (
            arm,
            task_hash,
            profile_hash,
            budget,
            status,
            reason,
            solution,
            verification,
            tuple(generations),
            tuple(tools),
            elapsed,
        )
        if record_evidence:
            return RecordedInferenceResult(*summary, generation_evidence=tuple(generation_evidence))
        return InferenceResult(*summary)

    for request in oracle:
        if remaining() <= 0 or len(tools) >= budget.max_tool_turns:
            return finish(InferenceStatus.BUDGET_EXHAUSTED, "oracle tool limit reached")
        receipt = execute_tool(
            task,
            request,
            prior=tuple(tools),
            arm=arm.value,
            authorization_request=authorization_request,
        )
        tools.append(receipt)
        if receipt.status != "executed":
            return finish(InferenceStatus.REJECTED, "oracle request failed admission or execution")

    prompt_tokens = output_tokens = 0
    for turn in range(1, budget.max_generations + 1):
        if remaining() <= 0 or output_tokens >= budget.max_output_tokens:
            return finish(InferenceStatus.BUDGET_EXHAUSTED, "generation budget exhausted")
        prompt = (
            build_prompt(task, arm, tuple(tools), authorization_request=authorization_request)
            if prompt_builder is None
            else prompt_builder(task, arm, tuple(tools))
        )
        try:
            prefix = encode_prompt(engine.tokenizer, native, prompt)
        except PromptBudgetError:
            return finish(InferenceStatus.BUDGET_EXHAUSTED, "pinned prompt limit reached")
        except ValueError:
            return finish(InferenceStatus.REJECTED, "prompt violates pinned template controls")
        cap = min(
            native.generation_limit,
            native.context_limit - len(prefix),
            budget.max_output_tokens - output_tokens,
            budget.max_context_tokens - prompt_tokens - output_tokens - len(prefix),
        )
        if cap <= 0:
            return finish(InferenceStatus.BUDGET_EXHAUSTED, "cumulative context limit reached")
        prompt_hash, prefix_hash = canonical_hash(prompt), canonical_hash(prefix)
        timeout = remaining()
        if timeout <= 0:
            return finish(InferenceStatus.BUDGET_EXHAUSTED, "elapsed time limit reached")
        if before_generation is not None:
            before_generation(turn, prompt, tuple(prefix), cap)
        turn_start = monotonic()
        try:
            result = engine.generate(prompt, max_new_tokens=cap, timeout_seconds=timeout)
        except (OSError, HTTPException, RuntimeError, ValueError, KeyError, TypeError) as exc:
            status = InferenceStatus.RUNTIME_ERROR
            if isinstance(exc, ContextTruncatedError):
                status = InferenceStatus.TRUNCATED
            elif isinstance(exc, TimeoutError) and timeout <= native.timeout_seconds:
                status = InferenceStatus.BUDGET_EXHAUSTED
            generations.append(
                GenerationReceipt(
                    turn,
                    len(tools),
                    prompt_hash,
                    prefix_hash,
                    len(prefix),
                    cap,
                    None,
                    None,
                    None,
                    status.value,
                    monotonic() - turn_start,
                )
            )
            record(prompt, prefix, None, None)
            return finish(status, "local GGUF completion failed")
        tokens = result["token_ids"]
        text = result["text"]
        stop = result["finish_reason"]
        generated = result["new_tokens"]
        generations.append(
            GenerationReceipt(
                turn,
                len(tools),
                prompt_hash,
                prefix_hash,
                len(prefix),
                cap,
                generated,
                canonical_hash(tokens),
                canonical_hash(text),
                stop,
                monotonic() - turn_start,
            )
        )
        record(prompt, prefix, text, tokens)
        prompt_tokens += len(prefix)
        output_tokens += generated
        if remaining() <= 0:
            return finish(InferenceStatus.BUDGET_EXHAUSTED, "elapsed time limit reached")
        if stop == "length":
            return finish(InferenceStatus.TRUNCATED, "generation reached its output limit")
        content_tokens = tokens[:-1] if tokens and tokens[-1] in native.candidate.eos else tokens
        if any(token in native.candidate.eos for token in content_tokens) or (
            engine.tokenizer.decode(
                content_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            != text
        ):
            return finish(InferenceStatus.MALFORMED, "generated response contains control tokens")
        try:
            _content(engine.tokenizer, text)
            response = response_parser(task, arm, text)
        except (ValueError, RecursionError):
            return finish(InferenceStatus.MALFORMED, "response does not conform to the protocol")
        if isinstance(response, ToolRequest):
            allowed = len(tools) < budget.max_tool_turns and remaining() > 0
            tools.append(
                execute_tool(
                    task,
                    response,
                    prior=tuple(tools),
                    arm=arm.value,
                    allow_execution=allowed,
                    authorization_request=authorization_request,
                )
            )
            if not allowed:
                return finish(InferenceStatus.BUDGET_EXHAUSTED, "tool turn limit reached")
            continue
        if response is None:
            return finish(InferenceStatus.ANSWER_ONLY, "final answer received")
        if remaining() <= 0:
            return finish(InferenceStatus.BUDGET_EXHAUSTED, "elapsed time limit reached", response)
        try:
            verification = verify(response)
        except (ValueError, ArithmeticError, RecursionError) as exc:
            return finish(InferenceStatus.REJECTED, str(exc), response)
        status = (
            InferenceStatus.REFUSAL
            if any(claim.refusal is not None for claim in response.claims)
            else InferenceStatus.VERIFIED
        )
        return finish(status, "independent verification passed", response, verification)
    return finish(InferenceStatus.BUDGET_EXHAUSTED, "generation turn limit reached")
