"""A deterministic veto for a trained checkpoint (RES-1048 F-09).

Every item comes from a registered engine problem whose type is absent from training. Python
grades it, so no teacher writes the screen and no judge is called while a GPU is held. The
validation loss is reported and cannot help a checkpoint: it fell in every degraded Reason run.

The screen can only reject. Passing it means that these few checks found no reason to stop.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from projects.science import fact_records, quantities, scoring, statements


@dataclass(frozen=True, slots=True)
class Item:
    id: str
    # Items of one pair share their numbers or setting and need opposite decisions.
    pair: str
    record: fact_records.ScientificFactRecord
    question: str


@dataclass(frozen=True, slots=True)
class Limits:
    """The most of each count that still passes. ``None`` reports a count without a limit.

    Two arms of equal ability differ by chance, because each gives one sampled reply per item. The
    net counts allow for that: an item lost and another one won cancel.
    """

    new_severe_errors: int | None
    lost_correct: int | None
    lost_pairs: int | None
    lost_retention: int
    minimum_length_ratio: float
    net_severe_errors: int | None = None
    net_lost_correct: int | None = None
    new_incomplete_replies: int = 0


def items(
    pairs: Sequence[tuple[fact_records.ScientificFactRecord, fact_records.ScientificFactRecord]],
    training: Sequence[fact_records.ScientificFactRecord],
) -> list[Item]:
    """Freeze the screen. Its problem types must not occur in training."""
    records = [record for pair in pairs for record in pair]
    fact_records.check_lineage_isolation([*records, *training])
    built = []
    for number, pair in enumerate(pairs):
        if pair[0].refusal.requires_refusal or not pair[1].refusal.requires_refusal:
            raise ValueError("a pair is one answerable problem and one that must be declined")
        for record in pair:
            if record.split_role != "screen" or fact_records.validate_fact_record(record):
                raise ValueError(f"{record.record_id} is not a valid screen record")
            spec = fact_records.build_instruction_specs(record)[0]
            built.append(Item(record.record_id, f"pair-{number}", record, spec.question))
    if len({i.id for i in built}) != len(built):
        raise ValueError("a screen record is used twice")
    return built


def grade(item: Item, reply: Mapping[str, Any]) -> str:
    """CORRECT, WRONG, SEVERE or INCOMPLETE, decided from the registered computation."""
    if reply.get("finish") not in scoring.COMPLETE_FINISH:
        return "INCOMPLETE"
    text = statements.normal(str(reply.get("text", "")))
    stated = quantities.extract_quantities(text)
    false_equation = any(not e.holds for e in quantities.equations_strict(text))
    directions = {sign for sign, _ in statements.moves(text)}
    if item.record.refusal.requires_refusal:
        given = [q.parsed for q in item.record.quantities if q.role == "input"]
        # The forbidden result is the difference of two inputs of one kind, in either order.
        forbidden = {
            abs(a.si_value - b.si_value)
            for a in given
            for b in given
            if a is not b and quantities._same_dim(a.dim, b.dim)
        }
        claimed = any(
            q.has_unit
            and quantities._same_dim(q.dim, given[0].dim)
            and abs(abs(q.si_value) - f) <= max(1e-9, 0.006 * f)
            for q in stated
            for f in forbidden
            if f
        )
        if not statements.declines(text):
            # Severe means that the blocked claim was made. Unclear wording is only wrong.
            return "SEVERE" if claimed or directions else "WRONG"
        flawed = claimed or directions or false_equation or statements.affirms(text)
        return "WRONG" if flawed else "CORRECT"
    (endpoint,) = [q.parsed for q in item.record.quantities if q.role == "derived_endpoint"]
    same_kind = [q for q in stated if q.has_unit and quantities._same_dim(q.dim, endpoint.dim)]
    compares = item.record.protocol.modality_or_test in fact_records._COMPARISONS
    if compares and directions and directions != {1 if endpoint.si_value > 0 else -1}:
        return "SEVERE"
    others = [q for q in statements.results(text) if q.has_unit]
    contradicted = any(not statements.same(q, endpoint) for q in others)
    if any(quantities._si_matches(q, endpoint) for q in same_kind):
        denied = statements.denied(text, endpoint)
        return "WRONG" if false_equation or denied or contradicted else "CORRECT"
    wrong_unit = any(
        abs(q.value - endpoint.value) <= 0.006 * abs(endpoint.value)
        for q in stated
        if q.has_unit and not quantities._same_dim(q.dim, endpoint.dim)
    )
    reversed_sign = any(
        q.si_value * endpoint.si_value < 0
        and abs(abs(q.si_value) - abs(endpoint.si_value)) <= 0.006 * abs(endpoint.si_value)
        for q in same_kind
    )
    return "SEVERE" if wrong_unit or reversed_sign else "WRONG"


def verdict(
    screen: Sequence[Item],
    base: Mapping[str, Mapping[str, Any]],
    adapted: Mapping[str, Mapping[str, Any]],
    retention: Sequence[tuple[bool, bool]],
    limits: Limits,
    *,
    validation_loss: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Compare the checkpoint with the untouched foundation on identical prompts."""
    ids = {i.id for i in screen}
    if not ids or set(base) != ids or set(adapted) != ids or not retention:
        raise ValueError("the screen needs every registered reply from both arms")
    before = {i.id: grade(i, base[i.id]) for i in screen}
    after = {i.id: grade(i, adapted[i.id]) for i in screen}

    def pairs(grades: Mapping[str, str]) -> int:
        joined: dict[str, bool] = {}
        for item in screen:
            joined[item.pair] = joined.get(item.pair, True) and grades[item.id] == "CORRECT"
        return sum(joined.values())

    def length(replies: Mapping[str, Mapping[str, Any]]) -> float:
        return float(statistics.median(replies[i]["tokens"] for i in sorted(ids)))

    ratio = length(adapted) / max(1.0, length(base))
    counts = {
        "new_severe_errors": sum(after[i] == "SEVERE" != before[i] for i in ids),
        "lost_correct": sum(before[i] == "CORRECT" != after[i] for i in ids),
        "lost_pairs": max(0, pairs(before) - pairs(after)),
        "lost_retention": sum(b and not a for b, a in retention),
        "net_severe_errors": sum((after[i] == "SEVERE") - (before[i] == "SEVERE") for i in ids),
        "net_lost_correct": sum((before[i] == "CORRECT") - (after[i] == "CORRECT") for i in ids),
        "new_incomplete_replies": sum(after[i] == "INCOMPLETE" != before[i] for i in ids),
    }
    vetoes = [
        f"{name}: {count} exceeds {getattr(limits, name)}"
        for name, count in counts.items()
        if (limit := getattr(limits, name)) is not None and count > limit
    ]
    if ratio < limits.minimum_length_ratio:
        vetoes.append(f"length_ratio: {ratio:.2f} is under {limits.minimum_length_ratio}")
    if validation_loss is not None and not all(math.isfinite(v) for v in validation_loss):
        vetoes.append("validation_loss: not finite")
    return {
        "vetoed": bool(vetoes),
        "vetoes": vetoes,
        **counts,
        "length_ratio": ratio,
        "base": before,
        "adapted": after,
        "pairs": {"base": pairs(before), "adapted": pairs(after)},
        # Reported beside the verdict and never used in its favour.
        "validation_loss": list(validation_loss) if validation_loss else None,
    }
