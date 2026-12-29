"""How each registered reply ended. A model that fails is a result. A machine that fails is not.

``eos`` is a finished reply. ``length`` and ``context`` are ordinary model failures under a fixed
budget: they stay in every denominator and never stop a study by themselves. A slot that never
ran, or that ran another prompt or configuration, is an engineering failure: nothing is known
about the model, so no comparison may use it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

EOS = "eos"
LENGTH = "length"
CONTEXT = "context"
MODEL_STATES = frozenset({EOS, LENGTH, CONTEXT})


def engineering_failures(
    registered: Sequence[str], ended: Iterable[str], records: Iterable[Mapping[str, Any]]
) -> list[str]:
    """Registered slots without a complete record, unregistered ones, and unknown endings."""
    expected, done = set(registered), list(ended)
    rows = list(records)
    problems = [f"never finished: {k}" for k in registered if k not in set(done)]
    problems += [
        f"not registered: {k}" for k in sorted({*done, *(r["slot"] for r in rows)} - expected)
    ]
    if len(done) != len(set(done)):
        problems.append("a slot ended twice")
    seen: dict[str, int] = {}
    for row in rows:
        if row["stop"] not in MODEL_STATES:
            problems.append(f"unknown ending {row['stop']!r}: {row['slot']}")
        if row["turn"] != seen.get(row["slot"], 0):
            problems.append(f"turn missing or repeated: {row['slot']}")
        seen[row["slot"]] = seen.get(row["slot"], 0) + 1
    problems += [f"no reply recorded: {k}" for k in registered if k not in seen]
    return problems


def completion(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """Endings per channel, with every attempted reply counted."""
    table: dict[str, dict[str, int]] = {}
    for row in records:
        counts = table.setdefault(str(row["channel"]), dict.fromkeys(sorted(MODEL_STATES), 0))
        counts[str(row["stop"])] += 1
    return table
