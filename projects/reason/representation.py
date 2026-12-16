"""Opt-in experimental Reason supervision representations (RES-947 exploration).

C04 (``reason-c04-corpus/1.0.0``) serializes targets with sorted keys, so worked targets emit
the final ``answer`` (claims before endpoints) before ``steps``. This module adds two separately
versioned representations for exploratory development only. It never changes C04 bytes, C04
hashes, training admission or the accepted verifier.

``reason-steps-first/1.0.0`` reorders the exact C04 objects: steps, endpoint and claim
bindings, then the answer with endpoints before claims. Step fields follow causal order. Values,
type tags and duplication are unchanged, so the only difference from C04 is emission order.

``reason-compact/1.0.0`` is a lossless model-facing form without type tags, null fields,
unit-identity boilerplate or the duplicated answer. Expansion is syntactic: it rebuilds the exact
C04 worked-target text from model-supplied values only and never consults a task, reference,
verifier or calculator. A bound endpoint is a copy of the model's own step result. Every
scientific decision is then checked by the unchanged C06 parser and C03 verifier.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
from typing import Any

from dynamislm.measurement.identity import UnitReference
from dynamislm.serialization import canonical_data
from projects.reason.contracts import (
    Comparison,
    Expression,
    Finding,
    Operator,
    Quantity,
    ReasonTask,
    Relation,
    Step,
    StepKind,
    StepResult,
    WorkedSolution,
)
from projects.reason.inference_protocol import InferenceArm, _strict_load, parse_response
from projects.reason.supervision import VERSION as C04_VERSION
from projects.reason.supervision import _json, _targets
from projects.reason.validation import _DIMENSIONS

STEPS_FIRST_VERSION = "reason-steps-first/1.0.0"
COMPACT_VERSION = "reason-compact/1.0.0"
REPRESENTATIONS = (C04_VERSION, STEPS_FIRST_VERSION, COMPACT_VERSION)
type Record = dict[str, Any]

_WORKED_ORDER = ("steps", "endpoint_bindings", "claim_bindings", "answer")
_ANSWER_ORDER = ("endpoints", "claims")
_STEP_ORDER = (
    "__type__",
    "id",
    "kind",
    "input_ids",
    "dependencies",
    "assumption_ids",
    "evidence_ids",
    "expression",
    "operation",
    "result",
)
_REFUSAL_FIELDS = ("status", "class", "reasons", "missing", "safe")
_COMPACT_TOP = ("steps", "endpoints", "claims")
_COMPACT_ANSWER = ("endpoints", "claims")
# Field order is part of the canonical compact grammar, so every solution has one encoding.
_COMPACT_STEP = ("id", "kind", "inputs", "after", "assume", "cite", "expr", "result")
_COMPACT_CLAIM = ("id", "level", "statement", "support", "refusal")
_LIST_FIELDS = {
    "inputs": "input_ids",
    "after": "dependencies",
    "assume": "assumption_ids",
    "cite": "evidence_ids",
}
_UNIT_BY_KEY: Mapping[str, UnitReference] = {unit.identifier.key: unit for unit in _DIMENSIONS}
if len(_UNIT_BY_KEY) != len(_DIMENSIONS):
    raise RuntimeError("Reason V1 unit keys must be unique for the compact representation")
_OPERATORS = {item.value: item for item in Operator}
_COMPARISONS = {item.value: item for item in Comparison}
_KINDS = {item.value: item for item in StepKind}


def _fail_closed[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Callers treat ValueError as rejection; no adversarial input may escape as another type."""

    @wraps(function)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return function(*args, **kwargs)
        except (TypeError, KeyError, IndexError, AttributeError, RecursionError) as exc:
            raise ValueError("malformed representation") from exc

    return guarded


def dumps_ordered(value: object) -> str:
    """Serialize with C04 separators and escaping but the caller's key order."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _load(raw: str) -> object:
    # Shared strict decoding: duplicate keys, non-finite numbers and underflow are rejected.
    try:
        return _strict_load(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("representation is not strict JSON") from exc


def _exact_keys(value: object, order: Sequence[str], label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or tuple(value) != tuple(order):
        raise ValueError(f"{label} must contain exactly {', '.join(order)} in that order")
    return value


def _ordered_keys(value: object, order: Sequence[str], required: set[str], label: str) -> Record:
    """Accept an order-respecting subset of known keys that includes every required key."""
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    keys = tuple(value)
    if not required <= set(keys) or keys != tuple(key for key in order if key in value):
        raise ValueError(f"{label} keys are missing, unknown or out of canonical order")
    return value


# ---------------------------------------------------------------- steps-first


def require_emission_order(steps: Sequence[Step]) -> None:
    """Require every declared dependency to name a step emitted earlier in the sequence.

    The accepted C03 verifier topologically sorts dependencies and therefore accepts any
    emission order. The opt-in representations exist to supervise derivations in causal order,
    so they additionally reject forward and self references. Independent steps may appear in
    any order; only declared dependencies constrain emission. Symbols that reference other
    steps are bound only through declared dependencies (C03 ``_step_symbols``), so declared
    dependencies cover every step-to-step reference inside a derivation.
    """
    emitted: set[str] = set()
    for step in steps:
        missing = [item for item in step.dependencies if item not in emitted]
        if missing:
            raise ValueError(f"step {step.id!r} depends on steps not yet emitted: {missing}")
        emitted.add(step.id)


def _c04(solution: WorkedSolution) -> tuple[Record, Record]:
    # The accepted C04 projection is decoded to plain JSON data so enum values serialize alike.
    answer, worked = _targets(solution)
    plain_answer = json.loads(_json(answer))
    plain_worked = json.loads(_json(worked))
    if not isinstance(plain_answer, dict) or not isinstance(plain_worked, dict):
        raise ValueError("C04 targets must be objects")
    return plain_answer, plain_worked


def _answer_first_endpoints(solution: WorkedSolution, answer: Record) -> Record:
    endpoints = answer["endpoints"]
    return {
        "endpoints": {item.id: endpoints[item.id] for item in solution.endpoints},
        "claims": answer["claims"],
    }


def steps_first_targets(solution: WorkedSolution) -> tuple[str, str]:
    """Return answer-only and worked texts in the steps-first order.

    Endpoints keep the solution order, which follows the task request. Within each answer the
    endpoint values precede claim conclusions.
    """
    require_emission_order(solution.steps)
    answer, worked = _c04(solution)
    ordered_answer = _answer_first_endpoints(solution, answer)
    steps = []
    for step in worked["steps"]:
        if set(step) != set(_STEP_ORDER):
            raise ValueError("C04 step fields differ from the steps-first field order")
        steps.append({key: step[key] for key in _STEP_ORDER})
    ordered = {
        "steps": steps,
        "endpoint_bindings": {item.id: item.step_id for item in solution.endpoints},
        "claim_bindings": {item.id: list(item.support_ids) for item in solution.claims},
        "answer": ordered_answer,
    }
    return dumps_ordered(ordered_answer), dumps_ordered(ordered)


@_fail_closed
def parse_steps_first(task: ReasonTask, raw: str) -> WorkedSolution:
    """Require steps-first emission order, then defer to the accepted C06 decoder."""
    value = _exact_keys(_load(raw), _WORKED_ORDER, "steps-first worked target")
    _exact_keys(value["answer"], _ANSWER_ORDER, "steps-first answer")
    steps = value["steps"]
    if not isinstance(steps, list):
        raise ValueError("steps-first steps must be a list")
    for step in steps:
        _exact_keys(step, _STEP_ORDER, "steps-first step")
    solution = parse_response(task, InferenceArm.DIRECT, raw)
    if not isinstance(solution, WorkedSolution):  # pragma: no cover - direct arm only
        raise ValueError("steps-first decoding requires a worked solution")
    if tuple(step.id for step in solution.steps) != tuple(
        step["id"] for step in steps if isinstance(step, dict)
    ):  # pragma: no cover - the accepted decoder preserves emitted step order
        raise ValueError("decoded steps differ from emitted order")
    require_emission_order(solution.steps)
    return solution


@_fail_closed
def parse_steps_first_answer(raw: str) -> str:
    """Check top-level order and collection types, then return the equivalent C04 text.

    Endpoint and claim content is judged downstream by the unchanged C08 scorer.
    """
    value = _exact_keys(_load(raw), _ANSWER_ORDER, "steps-first answer")
    if not isinstance(value["endpoints"], dict) or not isinstance(value["claims"], list):
        raise ValueError("steps-first answer requires an endpoint object and a claim list")
    return _json(dict(value)).decode()


# ---------------------------------------------------------------- compact encode


def _unit_key(unit: UnitReference) -> str:
    key = unit.identifier.key
    if _UNIT_BY_KEY.get(key) != unit:
        raise ValueError("unit is outside the exact Reason V1 compact unit scope")
    return key


def _term(term: Expression | str) -> object:
    if isinstance(term, str):
        return term
    return [term.operator.value, *(_term(item) for item in term.operands)]


def _result(result: StepResult) -> object:
    if isinstance(result, Quantity):
        return [result.magnitude, _unit_key(result.unit)]
    if isinstance(result, Relation):
        return [result.comparison.value, _term(result.left), _term(result.right)]
    return result.statement


def _compact_claims(answer: Record, solution: WorkedSolution, *, support: bool) -> list[Record]:
    claims: list[Record] = []
    bindings = {item.id: list(item.support_ids) for item in solution.claims}
    for item in answer["claims"]:
        claim: Record = {"id": item["id"]}
        for key in ("level", "statement"):
            if item[key] is not None:
                claim[key] = item[key]
        # Support binds derivation steps, so it exists only in worked targets.
        if support and bindings[item["id"]]:
            claim["support"] = bindings[item["id"]]
        if item["refusal"] is not None:
            claim["refusal"] = {key: item["refusal"][key] for key in _REFUSAL_FIELDS}
        claims.append(claim)
    return claims


def compact_targets(solution: WorkedSolution) -> tuple[str, str]:
    """Return compact answer-only and worked texts, failing closed outside the grammar."""
    require_emission_order(solution.steps)
    answer, _ = _c04(solution)
    steps: list[Record] = []
    for step in solution.steps:
        if step.operation is not None:
            raise ValueError("registered operations are outside the compact representation")
        item: Record = {"id": step.id, "kind": step.kind.value}
        for short, field in _LIST_FIELDS.items():
            values = getattr(step, field)
            if values:
                item[short] = list(values)
        if step.expression is not None:
            item["expr"] = _term(step.expression)
        item["result"] = _result(step.result)
        steps.append(item)
    by_id = {step.id: step for step in solution.steps}
    claims = _compact_claims(answer, solution, support=True)
    compact_answer = {
        "endpoints": {item.id: _result(by_id[item.step_id].result) for item in solution.endpoints},
        "claims": _compact_claims(answer, solution, support=False),
    }
    worked = {
        "steps": steps,
        "endpoints": {item.id: item.step_id for item in solution.endpoints},
        "claims": claims,
    }
    return dumps_ordered(compact_answer), dumps_ordered(worked)


# ---------------------------------------------------------------- compact expansion


def _strings(value: object, label: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or any(type(item) is not str or not item for item in value)
    ):
        raise ValueError(f"{label} must be a non-empty list of identifiers")
    return tuple(value)


def _decode_term(value: object, depth: int = 0) -> Expression | str:
    if depth > 64:
        raise ValueError("compact expression nesting exceeds the bound")
    if type(value) is str:
        if not value:
            raise ValueError("empty compact reference")
        return value
    if not isinstance(value, list) or not value or type(value[0]) is not str:
        raise ValueError("compact expression must be a reference or [operator, operands...]")
    if value[0] not in _OPERATORS:
        raise ValueError("compact expression must be a reference or [operator, operands...]")
    operator = _OPERATORS[value[0]]
    return Expression(operator, tuple(_decode_term(item, depth + 1) for item in value[1:]))


def _decode_quantity(value: object) -> Quantity:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or type(value[0]) not in (int, float)
        or type(value[1]) is not str
        or value[1] not in _UNIT_BY_KEY
    ):
        raise ValueError("compact quantity must be [finite number, Reason V1 unit key]")
    return Quantity(value[0], _UNIT_BY_KEY[value[1]])


def _decode_relation(value: object) -> Relation:
    if (
        not isinstance(value, list)
        or len(value) != 3
        or type(value[0]) is not str
        or value[0] not in _COMPARISONS
    ):
        raise ValueError("compact relation must be [comparison, left, right]")
    return Relation(_COMPARISONS[value[0]], _decode_term(value[1]), _decode_term(value[2]))


def _decode_finding(value: object) -> Finding:
    if type(value) is not str:
        raise ValueError("compact finding must be text")
    return Finding(value)


def _decode_result(kind: StepKind, value: object) -> StepResult:
    # The model-declared step kind selects the result grammar; the shape is never guessed.
    if kind in (StepKind.DERIVATION, StepKind.EQUIVALENCE):
        return _decode_relation(value)
    if kind is StepKind.COMPUTATION:
        return _decode_quantity(value)
    return _decode_finding(value)


def _decode_endpoint_value(value: object) -> StepResult:
    """Decode an answer-only value by its unambiguous syntax, not by scientific content."""
    if type(value) is str:
        return _decode_finding(value)
    if isinstance(value, list) and value and type(value[0]) in (int, float):
        return _decode_quantity(value)
    return _decode_relation(value)


def _decode_step(value: object) -> Step:
    item = _ordered_keys(value, _COMPACT_STEP, {"id", "kind", "result"}, "compact step")
    if type(item["id"]) is not str or type(item["kind"]) is not str or item["kind"] not in _KINDS:
        raise ValueError("compact step requires a text ID and a registered kind")
    kind = _KINDS[item["kind"]]
    lists = {
        field: _strings(item[short], short) if short in item else ()
        for short, field in _LIST_FIELDS.items()
    }
    expression = _decode_term(item["expr"]) if "expr" in item else None
    return Step(
        item["id"],
        kind,
        _decode_result(kind, item["result"]),
        input_ids=lists["input_ids"],
        dependencies=lists["dependencies"],
        assumption_ids=lists["assumption_ids"],
        evidence_ids=lists["evidence_ids"],
        expression=expression,
    )


def _decode_claims(value: object, *, support: bool) -> tuple[list[Record], dict[str, list[str]]]:
    if not isinstance(value, list):
        raise ValueError("compact claims must be a list")
    claims: list[Record] = []
    bindings: dict[str, list[str]] = {}
    for raw in value:
        item = _ordered_keys(raw, _COMPACT_CLAIM, {"id"}, "compact claim")
        if any(field is None for field in item.values()):
            raise ValueError("compact claims omit absent fields instead of writing null")
        if "support" in item and not support:
            raise ValueError("answer-only compact claims carry no derivation support")
        claim_id = item["id"]
        if type(claim_id) is not str or claim_id in bindings:
            raise ValueError("compact claims require distinct text IDs")
        for key in ("level", "statement"):
            if key in item and (type(item[key]) is not str or not item[key]):
                raise ValueError(f"compact claim {key} must be non-empty text when present")
        refusal = item.get("refusal")
        if refusal is not None:
            refusal = dict(_exact_keys(refusal, _REFUSAL_FIELDS, "compact refusal"))
        claims.append(
            {
                "id": claim_id,
                "level": item.get("level"),
                "statement": item.get("statement"),
                "refusal": refusal,
            }
        )
        bindings[claim_id] = list(_strings(item["support"], "support")) if "support" in item else []
    return claims, bindings


def _expand(raw: str) -> Record:
    value = _exact_keys(_load(raw), _COMPACT_TOP, "compact worked target")
    if not isinstance(value["steps"], list) or not isinstance(value["endpoints"], dict):
        raise ValueError("compact steps must be a list and endpoints an object")
    steps = tuple(_decode_step(item) for item in value["steps"])
    by_id: dict[str, Step] = {}
    for step in steps:
        if step.id in by_id:
            raise ValueError("duplicate compact step ID")
        by_id[step.id] = step
    require_emission_order(steps)
    endpoints: dict[str, str] = {}
    for endpoint, step_id in value["endpoints"].items():
        if type(step_id) is not str or step_id not in by_id:
            raise ValueError("compact endpoint must bind an emitted step")
        endpoints[endpoint] = step_id
    claims, claim_bindings = _decode_claims(value["claims"], support=True)
    return {
        "answer": {
            "endpoints": {
                name: canonical_data(by_id[step_id].result) for name, step_id in endpoints.items()
            },
            "claims": claims,
        },
        "steps": canonical_data(steps),
        "endpoint_bindings": endpoints,
        "claim_bindings": claim_bindings,
    }


@_fail_closed
def expand_compact(raw: str) -> str:
    """Expand compact worked text into the exact C04 worked-target text.

    Only model-supplied values are moved. A missing or dangling binding is rejected; it is
    never filled from a task, reference or calculation.
    """
    return _json(_expand(raw)).decode()


@_fail_closed
def expand_compact_answer(raw: str) -> str:
    """Expand compact answer-only text into the exact C04 answer-only text."""
    value = _exact_keys(_load(raw), _COMPACT_ANSWER, "compact answer")
    if not isinstance(value["endpoints"], dict):
        raise ValueError("compact answer endpoints must be an object")
    claims, _ = _decode_claims(value["claims"], support=False)
    endpoints = {
        name: canonical_data(_decode_endpoint_value(item))
        for name, item in value["endpoints"].items()
    }
    return _json({"endpoints": endpoints, "claims": claims}).decode()


@_fail_closed
def parse_compact(task: ReasonTask, raw: str) -> WorkedSolution:
    """Expand compact text and decode it with the accepted C06 worked-target decoder."""
    # The accepted decoder is key-order insensitive but binds endpoints in emitted order. The
    # order-preserving expansion keeps the model's endpoint order; C04 bytes would sort it.
    solution = parse_response(task, InferenceArm.DIRECT, dumps_ordered(_expand(raw)))
    if not isinstance(solution, WorkedSolution):  # pragma: no cover - direct arm only
        raise ValueError("compact decoding requires a worked solution")
    return solution


# ---------------------------------------------------------------- measurement


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    category: str


def _scalar(value: object) -> str:
    return dumps_ordered(value)


def _walk(value: object, path: tuple[str, ...], out: list[str], spans: list[Span]) -> None:
    def emit(text: str, category: str) -> None:
        start = sum(len(item) for item in out)
        out.append(text)
        spans.append(Span(start, start + len(text), category))

    if isinstance(value, dict):
        if value.get("__type__") == "dynamislm.measurement.identity.UnitReference":
            emit(_scalar(value), "unit")
            return
        emit("{", "structure")
        for index, (key, item) in enumerate(value.items()):
            if index:
                emit(",", "structure")
            emit(_scalar(key) + ":", "structure")
            if key == "__type__":
                emit(_scalar(item), "type-tag")
            else:
                _walk(item, (*path, key), out, spans)
        emit("}", "structure")
        return
    if isinstance(value, list):
        emit("[", "structure")
        for index, item in enumerate(value):
            if index:
                emit(",", "structure")
            _walk(item, (*path, "[]"), out, spans)
        emit("]", "structure")
        return
    text = _scalar(value)
    category = _category(value, path)
    if category == "quantity" and text.startswith("-"):
        emit("-", "sign")
        emit(text[1:], category)
    else:
        emit(text, category)


_ID_FIELDS = {
    "id",
    "input_ids",
    "dependencies",
    "assumption_ids",
    "evidence_ids",
    "inputs",
    "after",
    "assume",
    "cite",
    "support",
    "endpoint_bindings",
    "claim_bindings",
}
_REFERENCE_FIELDS = {"operands", "left", "right", "expression", "expr"}
_DECISION_FIELDS = {"level", "status", "class", "reasons", "missing", "safe"}


def _category(value: object, path: tuple[str, ...]) -> str:
    """Descriptive measurement category; it carries no scientific authority."""
    keys = [item for item in path if item != "[]"]
    last = keys[-1] if keys else ""
    direct = bool(path) and path[-1] != "[]"
    if value is None:
        return "null"
    if isinstance(value, bool) or type(value) not in (int, float, str):
        return "structure"
    if type(value) is not str:
        return "quantity"
    if last == "statement" or (last == "result" and direct):
        return "statement"
    if last == "kind":
        return "step-kind"
    if last in _DECISION_FIELDS:
        return "claim-decision"
    if last in ("operator", "comparison"):
        return "operator"
    typed_value = not direct and ("result" in keys or "endpoints" in keys or "expr" in keys)
    if typed_value and (value in _OPERATORS or value in _COMPARISONS):
        return "operator"
    if typed_value and value in _UNIT_BY_KEY:
        return "unit"
    if typed_value or any(key in _REFERENCE_FIELDS for key in keys):
        return "operand"
    if any(key in _ID_FIELDS for key in keys) or keys[:1] == ["endpoints"]:
        return "identifier"
    return "other-text"


def segment(value: object) -> tuple[str, tuple[Span, ...]]:
    """Serialize an ordered JSON value exactly like ``dumps_ordered`` with category spans."""
    out: list[str] = []
    spans: list[Span] = []
    _walk(value, (), out, spans)
    text = "".join(out)
    if text != dumps_ordered(value):
        raise ValueError("segmented serialization differs from the exact serializer")
    return text, tuple(spans)


def representation_texts(solution: WorkedSolution) -> dict[str, tuple[str, str]]:
    """Return (answer-only, worked) texts for every registered representation."""
    answer, worked = _targets(solution)
    return {
        C04_VERSION: (_json(answer).decode(), _json(worked).decode()),
        STEPS_FIRST_VERSION: steps_first_targets(solution),
        COMPACT_VERSION: compact_targets(solution),
    }


def iter_spans(text: str) -> Iterator[Span]:
    """Category spans for any registered representation text (order taken from the text)."""
    value = json.loads(text)
    rendered, spans = segment(value)
    if rendered != text:
        raise ValueError("text is not in the exact ordered serialization")
    yield from spans
