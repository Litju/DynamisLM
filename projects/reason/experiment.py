"""Preparation, durable execution, and deterministic replay of Reason experiments."""

from __future__ import annotations

import signal
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from sqlite3 import Connection
from time import monotonic
from typing import Any

from dynamislm.serialization import canonical_bytes, canonical_hash, from_canonical_json
from projects.reason.environments import Environment
from projects.reason.evaluation import (
    _CONTROLS,
    _RUNTIME_ARMS,
    EvaluationResult,
    _runtime_spec,
    compare_treatments,
    evaluate_control,
    evaluate_model,
    evaluate_receipt,
)
from projects.reason.experiment_fixture import ScriptedEngine, ScriptedTokenizer, responses
from projects.reason.experiment_ledger import (
    close_session,
    open_ledger,
    publish,
    read_bytes,
    reconcile,
    resource_use,
    session_closes,
    snapshot,
)
from projects.reason.experiment_plan import PINNED, ROOT, SCRIPTED, Entry, Plan
from projects.reason.gguf_profile import PRIMARY_PROFILE, LocalGguf, open_gguf
from projects.reason.inference import GenerationEvidence, GenerationReceipt, RecordedInferenceResult
from projects.reason.inference_tools import ToolReceipt, ToolRequest, execute_tool
from projects.reason.local_profile import _content, encode_prompt, load_tokenizer
from projects.reason.supervision import _digest, _json, _outside_repository

type Slot = tuple[Environment, Entry]


@dataclass(frozen=True, slots=True)
class Dispatch:
    turn: int
    prompt: str
    prefix: tuple[int, ...]
    cap: int


@dataclass(frozen=True, slots=True)
class Completion:
    receipt: GenerationReceipt
    evidence: GenerationEvidence


@dataclass(frozen=True, slots=True)
class Attempt:
    manifest: str
    slot: int
    case_id: str
    treatment: str
    control_output: str | None
    inference: RecordedInferenceResult | None


@dataclass(frozen=True, slots=True)
class Assets:
    native: Path | None = None
    weights: Path | None = None
    binary: Path | None = None

    def native_path(self) -> Path:
        if self.native is None:
            raise ValueError("pinned tokenizer snapshot is required")
        _outside_repository(self.native, ROOT)
        return self.native

    def engine(self) -> AbstractContextManager[LocalGguf]:
        if self.weights is None or self.binary is None:
            raise ValueError("pinned GGUF weights and executable are required")
        for path in (self.weights, self.binary):
            _outside_repository(path, ROOT)
        return open_gguf(self.native_path(), self.weights, self.binary)


NO_ASSETS = Assets()


class SessionExpired(KeyboardInterrupt):
    """Exit through the offline engine context and keep all durable reservations."""


@contextmanager
def _deadline(seconds: float) -> Iterator[None]:
    def expired(_signal: int, _frame: object) -> None:
        raise SessionExpired("experiment session stopped")

    alarm = signal.signal(signal.SIGALRM, expired)
    terminate = signal.signal(signal.SIGTERM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, alarm)
        signal.signal(signal.SIGTERM, terminate)


def _decode[T](raw: bytes, kind: type[T]) -> T:
    out = from_canonical_json(raw.decode(), kind)
    if canonical_bytes(out) != raw:
        raise ValueError("ledger record is not in exact canonical form")
    return out


def _slots(plan: Plan) -> tuple[Slot, ...]:
    return tuple((case, entry) for case in plan.cases() for entry in plan.entries)


def _check_completion(dispatch: Dispatch, item: Completion) -> None:
    receipt, evidence = item.receipt, item.evidence
    if (
        receipt.turn != dispatch.turn
        or receipt.output_limit != dispatch.cap
        or receipt.prompt_tokens != len(dispatch.prefix)
        or evidence.prompt != dispatch.prompt
        or evidence.prompt_token_ids != dispatch.prefix
        or receipt.prompt_hash != canonical_hash(dispatch.prompt)
        or receipt.prompt_tokens_hash != canonical_hash(list(dispatch.prefix))
        or not isfinite(receipt.seconds)
        or receipt.seconds < 0
    ):
        raise ValueError("generation completion differs from its durable dispatch")
    if evidence.output_token_ids is None:
        if any(
            value is not None
            for value in (
                evidence.response_text,
                receipt.response_hash,
                receipt.output_tokens,
                receipt.output_tokens_hash,
            )
        ):
            raise ValueError("failed generation has inconsistent output evidence")
    elif (
        evidence.response_text is None
        or receipt.output_tokens is None
        or not 0 < receipt.output_tokens <= dispatch.cap
        or len(evidence.output_token_ids)
        not in (
            {receipt.output_tokens, receipt.output_tokens - 1}
            if receipt.finish_reason == "eos"
            else {receipt.output_tokens}
        )
        or receipt.response_hash != canonical_hash(evidence.response_text)
        or receipt.output_tokens_hash != canonical_hash(list(evidence.output_token_ids))
    ):
        raise ValueError("generation completion output or token accounting drifted")


def _read_attempts(
    db: Connection, plan: Plan, expected: str, slots: tuple[Slot, ...]
) -> dict[int, Attempt | None]:
    sessions = {}
    used: dict[int, float] = {}
    for key, disposition, reserved, charged, load in db.execute(
        "SELECT id,disposition,reserved,charged,engine_load FROM sessions"
    ):
        if not (
            disposition in {"closed", "interrupted"}
            and isfinite(reserved)
            and reserved > 0
            and charged is not None
            and isfinite(charged)
            and charged >= 0
            and (disposition != "interrupted" or charged == reserved)
            and (load is None or (isfinite(load) and 0 <= load <= charged))
        ):
            raise ValueError("generation session has invalid resource accounting")
        sessions[key] = (disposition, charged)
        used[key] = 0.0
    records: dict[int, Attempt | None] = {}
    for slot_id, session, disposition, data in db.execute("SELECT * FROM attempts ORDER BY slot"):
        if not 0 <= slot_id < len(slots) or session not in sessions:
            raise ValueError("attempt is outside the frozen matrix or generation session")
        case, entry = slots[slot_id]
        turns = db.execute(
            "SELECT turn,request,completion FROM dispatches WHERE slot=? ORDER BY turn",
            (slot_id,),
        ).fetchall()
        if len(turns) > entry.treatment.budget.max_generations or (
            turns and entry.treatment.arm not in _RUNTIME_ARMS
        ):
            raise ValueError("dispatch count disagrees with the frozen treatment")
        completed = []
        spent_context = spent_output = 0
        native = PRIMARY_PROFILE.native
        budget = entry.treatment.budget
        for i, (turn, request, completion) in enumerate(turns, 1):
            dispatch = _decode(request, Dispatch)
            prefix_tokens = len(dispatch.prefix)
            exact_cap = min(
                native.generation_limit,
                native.context_limit - prefix_tokens,
                budget.max_output_tokens - spent_output,
                budget.max_context_tokens - spent_context - prefix_tokens,
            )
            if not (
                i == turn == dispatch.turn
                and 0 < prefix_tokens <= native.prompt_limit
                and 0 < dispatch.cap == exact_cap
            ):
                raise ValueError("dispatch differs from the frozen token reservation or turn order")
            if completion is None:
                if i != len(turns):
                    raise ValueError("dispatch followed an unfinished generation")
                continue
            item = _decode(completion, Completion)
            _check_completion(dispatch, item)
            completed.append(item)
            spent_context += prefix_tokens + item.receipt.charged_output_tokens
            spent_output += item.receipt.charged_output_tokens
        if disposition == "interrupted" and data is None:
            used[session] += sum(item.receipt.seconds for item in completed)
            records[slot_id] = None
            continue
        if disposition != "completed" or data is None:
            raise ValueError("experiment contains an unreconciled attempt")
        record = _decode(data, Attempt)
        if (record.manifest, record.slot, record.case_id, record.treatment) != (
            expected,
            slot_id,
            case.task.id,
            entry.treatment.label,
        ):
            raise ValueError("completed attempt identity drifted")
        if entry.treatment.arm in _RUNTIME_ARMS:
            result = record.inference
            if (
                result is None
                or record.control_output is not None
                or len(completed) != len(turns)
                or tuple(item.receipt for item in completed) != result.generations
                or tuple(item.evidence for item in completed) != result.generation_evidence
            ):
                raise ValueError("completed inference differs from its generation ledger")
            used[session] += result.elapsed_seconds
        elif record.inference is not None or record.control_output is None:
            raise ValueError("conventional or fixed control artifact has the wrong shape")
        records[slot_id] = record
    if any(seconds > sessions[key][1] + 1e-6 for key, seconds in used.items()):
        raise ValueError("recorded inference elapsed time exceeds charged session duration")
    if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise ValueError("experiment ledger has dangling records")
    if resource_use(db)["generation_dispatches_charged"] > plan.max_generations:
        raise ValueError("generation ledger exceeds the frozen ceiling")
    return records


def _callbacks(
    db: Connection, plan: Plan, slot: int
) -> tuple[
    Callable[[int, str, tuple[int, ...], int], None],
    Callable[[GenerationReceipt, GenerationEvidence], None],
]:
    def before(turn: int, prompt: str, prefix: tuple[int, ...], cap: int) -> None:
        if db.execute("SELECT count(*) FROM dispatches").fetchone()[0] >= plan.max_generations:
            raise ValueError("generation ceiling reached before dispatch")
        db.execute(
            "INSERT INTO dispatches VALUES (?,?,?,NULL)",
            (slot, turn, canonical_bytes(Dispatch(turn, prompt, prefix, cap))),
        )

    def after(receipt: GenerationReceipt, evidence: GenerationEvidence) -> None:
        cursor = db.execute(
            "UPDATE dispatches SET completion=? WHERE slot=? AND turn=? AND completion IS NULL",
            (canonical_bytes(Completion(receipt, evidence)), slot, receipt.turn),
        )
        if cursor.rowcount != 1:
            raise ValueError("generation completion has no unique durable dispatch")

    return before, after


def generate(
    root: Path,
    expected: str,
    *,
    session_seconds: float | None = None,
    limit: int | None = None,
    assets: Assets = NO_ASSETS,
    authorization: str | None = None,
    prior_runtime_stopped: bool = False,
) -> dict[str, Any]:
    """Execute unused slots and leave completed or interrupted slots in their original positions."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("attempt limit must be positive")
    with open_ledger(root, expected) as (plan, db):
        if session_seconds is not None and session_seconds != plan.session_seconds:
            raise ValueError("session duration differs from the frozen manifest")
        session_seconds = plan.session_seconds
        if plan.backend == PINNED and authorization != plan.authorization:
            raise PermissionError("pinned generation requires the frozen owner approval reference")
        if plan.backend == SCRIPTED and (assets != NO_ASSETS or authorization is not None):
            raise ValueError("scripted generation accepts no real artifacts or approval reference")
        if any((root / name).exists() for name in ("verified.json", "scores.json")):
            raise ValueError("a verified experiment is closed to generation")
        closes = session_closes(root, db, expected)
        unclean = any(
            key not in closes
            for (key,) in db.execute("SELECT id FROM sessions WHERE disposition IS NULL")
        )
        if plan.backend == PINNED and unclean and not prior_runtime_stopped:
            raise ValueError(
                "confirm the prior pinned runtime is stopped before hard-stop recovery"
            )
        reconcile(db, closes)
        slots = _slots(plan)
        prior = _read_attempts(db, plan, expected, slots)
        pending = [index for index in range(len(slots)) if index not in prior][:limit]
        if not pending:
            return {"planned": len(slots), "terminal": len(prior), **resource_use(db)}
        if not _session_ceiling_met(db):
            raise ValueError("a prior run exceeded its frozen session reservation")
        charged = resource_use(db)["wall_seconds_charged"]
        if charged + session_seconds > plan.max_seconds:
            raise ValueError("session reservation exceeds the remaining experiment time ceiling")
        first = slots[pending[0]][1].treatment
        if first.arm in _RUNTIME_ARMS and first.budget.max_seconds >= session_seconds:
            raise ValueError("session must fit the next frozen attempt budget and startup")
        needs_model = any(slots[index][1].treatment.arm in _RUNTIME_ARMS for index in pending)
        cursor = db.execute("INSERT INTO sessions(reserved) VALUES (?)", (session_seconds,))
        session = cursor.lastrowid
        assert session is not None
        started = monotonic()
        try:
            context = assets.engine() if plan.backend == PINNED and needs_model else nullcontext()
            with _deadline(session_seconds), context as runtime:
                if runtime is not None:
                    db.execute(
                        "UPDATE sessions SET engine_load=? WHERE id=?",
                        (runtime.load_seconds, session),
                    )
                for index in pending:
                    case, entry = slots[index]
                    treatment = entry.treatment
                    is_model = treatment.arm in _RUNTIME_ARMS
                    if is_model and monotonic() - started + treatment.budget.max_seconds >= (
                        session_seconds
                    ):
                        break
                    db.execute("INSERT INTO attempts (slot,session) VALUES (?,?)", (index, session))
                    if is_model:
                        if plan.backend == SCRIPTED:
                            engine: LocalGguf = ScriptedEngine(
                                PRIMARY_PROFILE,
                                ScriptedTokenizer(),
                                Path("scripted"),
                                0,
                                0.0,
                                iter(responses(case, treatment)),
                            )
                        else:
                            if runtime is None:
                                raise ValueError("pinned model was not loaded for a model slot")
                            engine = runtime
                        before, after = _callbacks(db, plan, index)
                        evaluated = evaluate_model(
                            engine,
                            case,
                            arm=treatment.arm,
                            target=treatment.target,
                            budget=treatment.budget,
                            oracle_requests=entry.oracle(case.task.id),
                            before_generation=before,
                            after_generation=after,
                        )
                        record = Attempt(
                            expected,
                            index,
                            case.task.id,
                            treatment.label,
                            None,
                            evaluated.inference,
                        )
                    else:
                        record = Attempt(
                            expected,
                            index,
                            case.task.id,
                            treatment.label,
                            _CONTROLS[treatment.arm](case),
                            None,
                        )
                    db.execute(
                        "UPDATE attempts SET disposition='completed', record=? WHERE slot=?",
                        (canonical_bytes(record), index),
                    )
        finally:
            close_session(root, db, expected, session, monotonic() - started)
        return {
            "planned": len(slots),
            "terminal": db.execute("SELECT count(*) FROM attempts").fetchone()[0],
            **resource_use(db),
        }


def _review(
    db: Connection, plan: Plan, expected: str, assets: Assets
) -> tuple[bytes, tuple[Environment, ...], dict[str, dict[str, EvaluationResult]]]:
    if db.execute("SELECT id FROM sessions WHERE disposition IS NULL").fetchone() is not None:
        raise ValueError(
            "generation recovery must reconcile interrupted sessions before verification"
        )
    slots = _slots(plan)
    attempts = _read_attempts(db, plan, expected, slots)
    if len(attempts) != len(slots):
        raise ValueError("generation is incomplete for the frozen matrix")
    tokenizer = (
        ScriptedTokenizer()
        if plan.backend == SCRIPTED
        else load_tokenizer(assets.native_path(), PRIMARY_PROFILE.native)
    )
    results: dict[str, dict[str, EvaluationResult]] = {
        entry.treatment.label: {} for entry in plan.entries
    }
    checks: list[tuple[int, str, str | None]] = []
    for index, record in sorted(attempts.items()):
        case, entry = slots[index]
        treatment = entry.treatment
        if record is None:
            _review_partial(db, index, case, entry, tokenizer)
            checks.append((index, "interrupted", None))
            continue
        if record.inference is None:
            if record.control_output != _CONTROLS[treatment.arm](case):
                raise ValueError("fixed control output drifted")
            evaluated = evaluate_control(case, treatment.arm)
            checks.append((index, "deterministic-control", canonical_hash(evaluated)))
        else:
            evaluated = evaluate_receipt(
                case,
                record.inference,
                tokenizer,
                arm=treatment.arm,
                target=treatment.target,
                budget=treatment.budget,
                oracle_requests=entry.oracle(case.task.id),
            )
            audit = evaluated.receipt_audit
            if audit is None or audit.status != "audited":
                stage = audit.failure_stage if audit else "missing"
                raise ValueError(f"attempt {index} cannot be replayed at receipt stage {stage}")
            checks.append((index, record.inference.status.value, evaluated.recorded_run_hash))
        results[treatment.label][case.task.id] = evaluated
    resources = resource_use(db)
    prompt_tokens = charged_tokens = 0
    for request, completion in db.execute("SELECT request,completion FROM dispatches"):
        dispatch = _decode(request, Dispatch)
        prompt_tokens += len(dispatch.prefix)
        charged_tokens += (
            _decode(completion, Completion).receipt.charged_output_tokens
            if completion is not None
            else dispatch.cap
        )
    receipt = (
        _json(
            {
                "manifest": expected,
                "ledger": snapshot(db),
                "backend": plan.backend,
                "attempts": checks,
                "resources": {
                    **resources,
                    "prompt_tokens_charged": prompt_tokens,
                    "output_tokens_charged": charged_tokens,
                },
                "wall_ceiling_met": resources["wall_seconds_charged"] <= plan.max_seconds,
                "session_ceiling_met": _session_ceiling_met(db),
            }
        )
        + b"\n"
    )
    return receipt, plan.cases(), results


def _session_ceiling_met(db: Connection) -> bool:
    return db.execute("SELECT id FROM sessions WHERE charged > reserved LIMIT 1").fetchone() is None


def _review_partial(
    db: Connection, slot: int, case: Environment, entry: Entry, tokenizer: Any
) -> None:
    """Replay a dispatched prefix of an interrupted attempt without generating again."""
    turns = db.execute(
        "SELECT request,completion FROM dispatches WHERE slot=? ORDER BY turn", (slot,)
    ).fetchall()
    if not turns:
        return
    treatment = entry.treatment
    arm, _, prompt_builder, parse = _runtime_spec(case, treatment.arm, treatment.target)
    tools: tuple[ToolReceipt, ...] = ()
    oracle = entry.oracle(case.task.id)
    if len(oracle) > treatment.budget.max_tool_turns:
        raise ValueError("interrupted run dispatched after the oracle budget was exhausted")
    for request in oracle:
        receipt = execute_tool(case.task, request, prior=tools, arm=arm.value)
        if receipt.status != "executed":
            raise ValueError("interrupted run dispatched after rejected oracle assistance")
        tools = (*tools, receipt)
    native = PRIMARY_PROFILE.native
    for index, (request_bytes, completion_bytes) in enumerate(turns):
        dispatch = _decode(request_bytes, Dispatch)
        expected = prompt_builder(case.task, arm, tools)
        if dispatch.prompt != expected or dispatch.prefix != tuple(
            encode_prompt(tokenizer, native, expected)
        ):
            raise ValueError("interrupted dispatch does not replay its exact prompt and token IDs")
        if completion_bytes is None:
            continue
        completion = _decode(completion_bytes, Completion)
        generation, evidence = completion.receipt, completion.evidence
        if generation.prior_tool_turns != len(tools):
            raise ValueError("interrupted generation does not bind its tool history")
        if (
            evidence.output_token_ids is not None
            and tokenizer.decode(
                evidence.output_token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            != evidence.response_text
        ):
            raise ValueError("interrupted generation text differs from its token IDs")
        if index + 1 == len(turns):
            continue
        if (
            generation.finish_reason != "eos"
            or evidence.response_text is None
            or len(tools) >= treatment.budget.max_tool_turns
        ):
            raise ValueError("interrupted transcript continued after a terminal generation")
        _content(tokenizer, evidence.response_text)
        response = parse(case.task, arm, evidence.response_text)
        if not isinstance(response, ToolRequest):
            raise ValueError("interrupted transcript continued without an autonomous tool request")
        receipt = execute_tool(case.task, response, prior=tools, arm=arm.value)
        tools = (*tools, receipt)


def finish(root: Path, expected: str, *, stage: str, assets: Assets = NO_ASSETS) -> str:
    """Check receipts, publish immutable scores, or compare both artifacts byte for byte."""
    if stage not in {"verify", "score", "replay"}:
        raise ValueError("unknown experiment finish stage")
    with open_ledger(root, expected) as (plan, db):
        if (
            assets.weights is not None
            or assets.binary is not None
            or (plan.backend == SCRIPTED and assets.native is not None)
        ):
            raise ValueError("evaluation replay accepts only its frozen tokenizer")
        proof, cases, runs = _review(db, plan, expected, assets)
        proof_path = root / "verified.json"
        if stage == "verify":
            publish(proof_path, proof)
            return _digest(proof)
        if read_bytes(proof_path) != proof:
            raise ValueError("verification receipt drifted")
        if resource_use(db)["wall_seconds_charged"] > plan.max_seconds:
            raise ValueError("experiment exceeded the frozen wall-time ceiling")
        if not _session_ceiling_met(db):
            raise ValueError("experiment exceeded a frozen session reservation")
        treatments = {entry.treatment.label: entry.treatment for entry in plan.entries}
        proof_hash = _digest(proof)
        scores = canonical_bytes(
            {
                "manifest": expected,
                "verification": proof_hash,
                "backend": plan.backend,
                "pairs": tuple(
                    compare_treatments(
                        cases, treatments[left], runs[left], treatments[right], runs[right]
                    )
                    for left, right in plan.pairs
                ),
            }
        )
        score_path = root / "scores.json"
        if stage == "score":
            publish(score_path, scores)
        elif read_bytes(score_path) != scores:
            raise ValueError("score replay differs from the immutable artifact")
        return _digest(scores)
