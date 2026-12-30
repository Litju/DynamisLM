"""RES-1095: which lessons had a checkpoint seen? Joined from update receipts, never assumed.

The RES-1092 gate called 24 lessons taught because they were in the corpus. Sixteen of them had no
direct row in the 57 applied updates. Membership in a corpus is not exposure. Here a lesson is

* ``EXACT``: a row with the same tools, history and supervised reply was used in an update;
* ``RELATED``: only other rows of its lineage were used;
* ``NONE``: nothing of its lineage was used.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from projects.football.corpus import Row
from projects.harness.ledger import canonical, sha256
from projects.science import student_worker as sw

VERSION = "RES1095-EXPOSURE-1"
EXACT, RELATED, NONE = "EXACT", "RELATED", "NONE"


def identity(row: Mapping[str, object]) -> str:
    """The whole lesson as the model saw it. Equal text under other tools is another lesson."""
    return sha256(canonical([row.get("tools"), row["messages"]]))


@dataclass(frozen=True, slots=True)
class Exposure:
    """The rows that reached the weights, with the update that used each one."""

    updates: int
    exact: Mapping[str, tuple[int, ...]]
    lineages: Mapping[str, tuple[int, ...]]

    def of(self, row: Mapping[str, object], lineage: str) -> Row:
        direct = self.exact.get(identity(row), ())
        near = self.lineages.get(lineage, ())
        state = EXACT if direct else RELATED if near else NONE
        return dict(state=state, updates=list(direct), related=len(near) - len(direct))


def join(
    receipts: Sequence[Row], rows: Sequence[Row], meta: Sequence[Row], recipe: sw.Recipe
) -> Exposure:
    """Join applied updates to corpus rows by position, against the registered schedule."""
    if len(rows) != len(meta) or not receipts:
        raise ValueError("rows, metadata and receipts must describe one run")
    plan = sw.schedule(len(rows), recipe)
    if len(receipts) > len(plan):
        raise ValueError("more updates than the schedule holds")
    exact: dict[str, list[int]] = defaultdict(list)
    lineages: dict[str, list[int]] = defaultdict(list)
    for number, receipt in enumerate(receipts):
        epoch, positions = plan[number]
        if (
            receipt["update"] != number
            or receipt["epoch"] != epoch
            or receipt["rows"] != [str(i) for i in positions]
            or receipt["supervised_tokens"] != sum(meta[i]["supervised"] for i in positions)
        ):
            raise ValueError(f"receipt {number} does not match the registered schedule")
        for i in positions:
            exact[identity(rows[i])].append(number + 1)
            lineages[str(meta[i]["lineage"])].append(number + 1)
    return Exposure(
        len(receipts),
        {k: tuple(v) for k, v in exact.items()},
        {k: tuple(v) for k, v in lineages.items()},
    )


def taught(found: Sequence[Row]) -> Row:
    """A recall screen may use only exact lessons. The rest are reported and never counted."""
    counts = Counter(r["state"] for r in found)
    return dict(
        version=VERSION,
        exact=counts[EXACT],
        related=counts[RELATED],
        none=counts[NONE],
        recall=counts[EXACT] == len(found) > 0,
    )
