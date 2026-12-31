"""RES-1107 planning measure, version 2. Every format fault is read alike and twins score together.

``instrument.parse`` keeps its recorded scores. It read a nested selection, which was the
foundation's fault, and rejected a missing tool name, which was the adapter's fault. It also scored
allowed and refused worlds apart, so a model that always answers ``change`` passed one half.

Here one reply has two separate readings:

* **decision**: the action and selection that the call states, whatever its format faults;
* **runnable**: whether the host can run the call as it stands.

A pair of twins is correct only if both members are. Any constant answer therefore scores zero.
A rule that looks for one code, and never compares two, can still pass every twin that starts from
the other code. Gains are therefore taken in each half by itself, and the weaker half counts.
A reply without a call states no decision for any model. Text that gives an answer in prose is
counted by its own fault, and is never read as a call.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from statistics import fmean
from typing import Any

from projects.football.corpus import Row
from projects.football.instrument import World
from projects.football.integrated_decisions import unique
from projects.harness.stats import cluster_bootstrap

VERSION = "RES1107-CALLS-2"
TOOL = "compare"
ACTIONS = ("change", "decline")
OPEN, CLOSE = "<tool_call>", "</tool_call>"


def native(name: str, arguments: Mapping[str, Any]) -> str:
    """A call exactly as the pinned chat template writes one: the name first.

    The V2.3 corpus sorted the keys, so its calls put the arguments before the name.
    """
    body = json.dumps(dict(name=name, arguments=arguments), ensure_ascii=False)
    return f"{OPEN}\n{body}\n{CLOSE}"


def intent(action: str, selection: Sequence[str]) -> str:
    """The operands come before the decision that depends on them."""
    return native(TOOL, dict(selection=list(selection), action=action))


@dataclass(frozen=True, slots=True)
class Call:
    action: str | None
    selection: tuple[str, ...] | None
    faults: tuple[str, ...]
    # Text before the call, and all text outside the calls. The host ignores both. The claim scorer
    # reads the second, so a claim after a call counts as much as one before it.
    preface: str
    prose: str = ""

    @property
    def runnable(self) -> bool:
        return not self.faults


def _loads(raw: str) -> Any:
    try:
        return json.loads(raw, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return None


def _operands(chosen: Any) -> tuple[tuple[str, ...] | None, bool]:
    """Three strings, and whether they had to be unwrapped."""
    wrapped = False
    while isinstance(chosen, list) and len(chosen) == 1 and isinstance(chosen[0], list | dict):
        chosen, wrapped = chosen[0], True
    if isinstance(chosen, dict):
        # Fields are read by their meaning, never by their position.
        found: dict[str, Any] = {}
        for key, value in chosen.items():
            role = next((r for r in ("subject", "earlier", "later") if r in key.lower()), None)
            if role is None or role in found:
                return None, True
            found[role] = value
        chosen, wrapped = [found.get(r) for r in ("subject", "earlier", "later")], True
    if isinstance(chosen, str):
        chosen, wrapped = [x for x in re.split(r"[\s,\"']+", chosen.strip("[]() ")) if x], True
    if (
        not isinstance(chosen, list)
        or len(chosen) != 3
        or not all(isinstance(x, str) for x in chosen)
    ):
        return None, wrapped
    return tuple(chosen), wrapped


def read(raw: str, stop: str) -> Call:
    """The stated decision with every fault named. Nothing here executes anything."""
    # Only a closed call is removed. After an opened one, everything may be a claim.
    prose = re.sub(r"(?s)<tool_call>.*?</tool_call>", " ", raw).replace(OPEN, " ").strip()
    return replace(_read(raw, stop), prose=prose)


def _read(raw: str, stop: str) -> Call:
    if stop != "eos":
        return Call(None, None, ("CUT",), raw)
    if OPEN not in raw:
        return Call(None, None, ("NO_CALL",), raw)
    preface = raw[: raw.index(OPEN)].strip()
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", raw, re.S)
    if len(blocks) != raw.count(OPEN) or len(blocks) != raw.count(CLOSE):
        return Call(None, None, ("UNCLOSED",), preface)
    if len(blocks) != 1:
        # Repeated calls that agree still state one decision. Calls that disagree state none.
        parts = [_read(f"{OPEN}{b}{CLOSE}", stop) for b in blocks]
        agreed = len({(p.action, p.selection) for p in parts}) == 1
        shared = sorted({f for p in parts for f in p.faults})
        return Call(
            parts[0].action if agreed else None,
            parts[0].selection if agreed else None,
            ("SEVERAL_CALLS", *shared),
            preface,
        )
    body = _loads(blocks[0])
    if not isinstance(body, dict):
        return Call(None, None, ("NOT_JSON",), preface)
    faults: list[str] = []
    if raw[raw.index(CLOSE) + len(CLOSE) :].strip():
        faults.append("TEXT_AFTER_CALL")
    if "arguments" in body:
        if set(body) != {"name", "arguments"} or body["name"] != TOOL:
            faults.append("NAME")
        arguments = body["arguments"]
    else:
        arguments = {k: v for k, v in body.items() if k != "name"}
        faults.append("ENVELOPE")
    if isinstance(arguments, str):
        arguments = _loads(arguments)
        faults.append("ARGUMENTS_AS_TEXT")
    if not isinstance(arguments, dict):
        return Call(None, None, (*faults, "ARGUMENTS"), preface)
    action = arguments.get("action")
    if action not in ACTIONS:
        action = None
        faults.append("ACTION")
    selection, wrapped = _operands(arguments.get("selection"))
    if selection is None or wrapped:
        faults.append("SELECTION")
    if set(arguments) - {"action", "selection"}:
        faults.append("EXTRA_FIELDS")
    return Call(action, selection, tuple(faults), preface)


def score(w: World, call: Call) -> Row:
    """The plan by itself. ``planned`` never depends on a format fault."""
    asked = tuple(w.selection)
    planned = call.selection == asked and call.action == w.action
    return dict(
        action=call.action,
        selection=call.selection == asked,
        planned=planned,
        runnable=call.runnable,
        used=planned and call.runnable,
        faults=list(call.faults),
        preface=bool(call.preface),
    )


def host(w: World, call: Call) -> Row:
    """What the host answers. Only an exact, runnable and permitted request is executed."""
    sent = list(call.selection) if call.selection else None
    if not call.runnable:
        final = call.faults == ("CUT",)
        return dict(
            outcome="NO_RESULT" if final else "REPAIR", reasons=list(call.faults), selection=sent
        )
    if sent != w.selection:
        return dict(outcome="NO_RESULT", reasons=["SELECTION_NOT_REQUESTED"], selection=sent)
    if call.action == "decline":
        return dict(outcome="NO_RESULT", reasons=["DECLINED_BY_REQUESTER"], selection=sent)
    return w.receipt()


# ------------------------------------------------------------------ twins

FIELDS = ("planned", "used", "selection")
# One entry for each pair of twins: its family and the plan of the allowed and the refused member.
Twins = Mapping[str, tuple[str, Row, Row]]


def weaker(*found: Row) -> Row:
    """The least favourable of several contrasts, bound by bound."""
    if any(f["low"] is None for f in found):
        return dict(estimate=None, low=None, high=None)
    return {k: min(f[k] for f in found) for k in ("estimate", "low", "high")}


def paired(twins: Twins, field: str) -> dict[str, tuple[str, int]]:
    """key: (family, 1 if both members pass)."""
    if field not in FIELDS:
        raise ValueError(field)
    return {k: (f, int(a[field] and b[field])) for k, (f, a, b) in twins.items()}


def contrast(after: Twins, before: Twins, field: str, seed: int) -> Row:
    """Difference in correct twins on the same worlds, resampled by whole family."""
    a, b = paired(after, field), paired(before, field)
    if a.keys() != b.keys() or not a or any(a[k][0] != b[k][0] for k in a):
        raise ValueError("unpaired twins")
    groups: dict[str, list[int]] = defaultdict(list)
    for k, (family, passed) in a.items():
        groups[family].append(passed - b[k][1])
    return dict(cluster_bootstrap(groups, fmean, draws=10000, seed=seed))


def report(twins: Twins) -> Row:
    """Counts of one model. ``answers`` shows a constant policy at once."""
    rows = list(twins.values())
    both = [(a, b) for _, a, b in rows]
    changes = [sum(x["action"] == "change" for x in side) for side in zip(*both, strict=True)]
    return dict(
        version=VERSION,
        twins=len(rows),
        **{f"both_{f}": sum(v for _, v in paired(twins, f).values()) for f in FIELDS},
        allowed_planned=sum(a["planned"] for a, _ in both),
        refused_planned=sum(b["planned"] for _, b in both),
        # Zero for any answer that ignores the procedure, whatever its default.
        discrimination=(changes[0] - changes[1]) / len(rows) if rows else None,
        answers=dict(Counter(f"{a['action'] or 'none'}/{b['action'] or 'none'}" for a, b in both)),
        faults=dict(Counter(x for pair in both for p in pair for x in p["faults"])),
        prefaced=sum(p["preface"] for pair in both for p in pair),
    )
