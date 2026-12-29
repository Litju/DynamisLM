"""RES-1092 benchmark (V2.4). Each component of a comparison is measured and reported by itself.

* planning: the first readable proposal. Subject, visits, order, change or decline
* execution: the native envelope and argument types of that proposal, and what the host then did
* synthesis: the explanation, given an independently generated authority receipt
* autonomous: the model's own plan, its own receipt and its own explanation
* native: the same question with no tool
* decisions and retention: the unchanged planner episodes and paired recall probes

The host executes only an exact, typed and correct proposal, as before. Reading a badly typed plan
is a measurement. It never causes an execution, and it never counts as execution. A supplied
receipt is **assisted** evidence of synthesis. It is never evidence of planning or tool use.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from statistics import fmean
from typing import Any

from projects.football import campaign_corpus as corpus
from projects.football import campaign_panel, claims
from projects.football import corrective as worlds
from projects.football import corrective_eval as previous
from projects.football import resume_panel as panel
from projects.football.corpus import TASKS, Row
from projects.football.integrated_decisions import unique
from projects.harness import slots
from projects.harness.ledger import canonical, sha256
from projects.harness.stats import cluster_bootstrap

VERSION = "RES1092-INSTRUMENT-1"
ARMS = ("foundation", "fresh", "retained")
# 40 of 48 no-tool replies and 10 of 48 finals of the RES-1091 baseline reached 256 tokens. A
# budget that cuts one arm more often than another measures brevity.
LIMITS = dict(native=512, final=512, action=96, retention=48, decision=256)
# Turns that share one decoder job. ``masked`` jobs cannot emit the call token.
JOBS: tuple[Row, ...] = (
    dict(channels=["action"], width=16, capacity=2304, masked=False),
    dict(channels=["decision"], width=12, capacity=4096, masked=False),
    dict(channels=["retention", "native", "final"], width=16, capacity=2304, masked=True),
)
TOOLS = previous.TOOLS
CALL = "<tool_call>"


# ------------------------------------------------------------------ worlds


@dataclass(frozen=True, slots=True)
class World:
    """One requested pair, as the model sees it, with the registered authority's own receipt."""

    lineage: str
    text: str
    native: str
    case: claims.Case
    authority: str

    @property
    def valid(self) -> bool:
        return self.case.valid

    @property
    def selection(self) -> list[str]:
        return [self.case.subject, *self.case.ids]

    @property
    def action(self) -> str:
        return "change" if self.valid else "decline"

    def receipt(self) -> Row:
        """The authority's answer to a change request for this pair."""
        return dict(json.loads(self.authority))


def _world(c: worlds.Cell, text: str, native: str, names: dict[str, str]) -> World:
    who, a, b = worlds.selection(c)
    rows = worlds.observations(c)
    first, last = (next(r for r in rows if r["subject"] == who and r["id"] == k) for k in (a, b))
    # ``item`` runs the registered authority and checks its estimate against the readings.
    endpoint = worlds.item(c)["gold"]["endpoint"]
    if endpoint is not None:
        number, unit = endpoint.split(maxsplit=1)
        endpoint = f"{float(number):+.12g} {unit}"
    case = claims.Case(
        family=c.family,
        subject=who,
        ids=(names.get(a, a), names.get(b, b)),
        readings=(str(first["value"]), str(last["value"])),
        unit=first["unit"],
        axis=c.axis,
        endpoint=endpoint,
        others=tuple(str(r["value"]) for r in rows if r is not first and r is not last),
    )
    receipt = dict(worlds.authority(c), selection=[who, *case.ids])
    return World(c.lineage, text, native, case, canonical(receipt).decode())


def _plain(c: worlds.Cell, prefix: str = "") -> World:
    text, native = (prefix + corpus.user(c, tools)["content"] for tools in (True, False))
    return _world(c, text, native, {})


def held(family: str) -> list[World]:
    """Eight fresh worlds of a family: both directions and all four procedure assignments.

    The nuisance settings were in no earlier panel. They are constant inside a family, so no
    wording, order, name or distractor can predict whether a comparison is allowed.
    """
    n = list(TASKS).index(family)
    seen = set(worlds.sample(True))
    flips = {n % 7, (n + 1 + n // 7 % 5) % 7}
    bits = [int(j in flips) ^ ((n + j) % 2) for j in range(7)]
    order, request, wording, rival, distractor, axis, subject = bits
    result = []
    for sign in (1, -1):
        for codes in ("aa", "ab", "ba", "bb"):
            c = worlds.Cell(
                family=family,
                held=True,
                permutation=order,
                request=request,
                wording=wording,
                sign=sign,
                distractor=distractor,
                axis=("protocol", "device")[axis],
                codes=codes,
                subject=("Cedar", "Birch")[subject],
                rival_visit=rival,
            )
            if c in seen:
                raise ValueError("a held world was used before")
            result.append(_plain(c))
    return result


_ASK = re.compile(
    r"For (?P<who>\w+), compare (?P<a>\w) and (?P<b>\w)\.|"
    r"What can we report about (?P<c>\w) versus (?P<d>\w) for (?P<who2>\w+)\?"
)


def _reworded(text: str) -> str:
    """The taught question in words that no training row uses. The order shown is unchanged."""
    match = _ASK.search(text)
    if match is None:
        raise ValueError("no taught question")
    who, a, b = (match[x] or match[y] for x, y in (("who", "who2"), ("a", "c"), ("b", "d")))
    asked = (
        f"A coach has two results for {who}, visit {a} and visit {b}. Is a signed difference "
        "between them allowed, and what is it?"
    )
    return text[: match.start()] + asked + text[match.end() :]


def taught(family: str) -> list[tuple[World, World]]:
    """Two lessons of the corpus, exact and reworded: one allowed and one refused.

    They show whether the recipe teaches anything. They are training items, so they never enter
    the comparison.
    """
    n = list(TASKS).index(family)
    result = []
    for codes in (("aa", "ab"), ("bb", "ba"))[n // 2 % 2]:
        c = next(
            c
            for c in worlds.sample(False)
            if (c.family, c.sign, c.codes) == (family, (1, -1)[n % 2], codes)
            # The settings for which the corpus holds both the call and the refused receipt.
            and not (c.wording or c.permutation)
            and c.request != n % 2
        )
        base = previous.lesson(c, "direct")
        row = corpus.corrected(dict(base, cell=vars(c), mode="direct", task_id="taught"))
        text = row["messages"][0]["content"]
        exact = _world(worlds.Cell(**row["cell"]), text, "", row["aliases"])
        result.append((exact, replace(exact, text=_reworded(text))))
    return result


def screened(family: str) -> list[World]:
    """Two no-tool worlds of the training generator, to watch for new severe claims."""
    rows = campaign_panel.cases(False)
    return [
        _plain(c, "Review this visit log. ")
        for i, c in enumerate(rows)
        if c.family == family and (i // 2 + i // 4) % 2
    ]


@dataclass(frozen=True, slots=True)
class Book:
    """Every world of the study. The host builds it once and the charter binds its digest.

    Running the registered authority for each world takes minutes. A worker therefore reads the
    recorded receipts and never recomputes or replaces them.
    """

    held: tuple[World, ...]
    taught: tuple[tuple[World, World], ...]
    screened: tuple[World, ...]

    @property
    def raw(self) -> bytes:
        return canonical(asdict(self))

    @classmethod
    def load(cls, raw: bytes, expected: str) -> Book:
        if sha256(raw) != expected:
            raise ValueError("another set of worlds")

        def world(d: Row) -> World:
            case: dict[str, Any] = {
                k: tuple(v) if isinstance(v, list) else v for k, v in d["case"].items()
            }
            return World(**{**d, "case": claims.Case(**case)})

        d = json.loads(raw)
        return cls(
            tuple(map(world, d["held"])),
            tuple((world(a), world(b)) for a, b in d["taught"]),
            tuple(map(world, d["screened"])),
        )


def _family(name: str) -> tuple[list[World], list[tuple[World, World]], list[World]]:
    return held(name), taught(name), screened(name)


def build(families: Sequence[str] = tuple(TASKS), workers: int = 4) -> Book:
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_family, families))
    return Book(
        tuple(w for p in parts for w in p[0]),
        tuple(w for p in parts for w in p[1]),
        tuple(w for p in parts for w in p[2]),
    )


# ------------------------------------------------------------------ proposals


@dataclass(frozen=True, slots=True)
class Proposal:
    """What a proposal says, and separately whether the host may run it."""

    envelope: bool
    typed: bool
    action: str | None
    selection: tuple[str, ...] | None
    reason: str | None


def _loads(raw: str) -> Any:
    try:
        return json.loads(raw, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return None


def parse(raw: str, stop: str) -> Proposal:
    """Read one native call: ``<tool_call>`` around one JSON object with a name and arguments."""
    if stop != "eos":
        return Proposal(False, False, None, None, "TRUNCATED_CALL")
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", raw, re.S)
    single = len(blocks) == raw.count(CALL) == raw.count("</tool_call>") == 1
    obj = _loads(blocks[0]) if single else None
    if (
        not isinstance(obj, dict)
        or set(obj) != {"name", "arguments"}
        or obj["name"] != "compare"
        or not isinstance(obj["arguments"], dict | str)
    ):
        return Proposal(False, False, None, None, "MALFORMED_CALL")
    alone = bool(re.fullmatch(r"\s*<tool_call>.*</tool_call>\s*", raw, re.S))
    arguments = obj["arguments"]
    nested = False
    if isinstance(arguments, str):
        arguments, nested = _loads(arguments), True
    if not isinstance(arguments, dict):
        return Proposal(alone, False, None, None, "ARGUMENTS_NOT_AN_OBJECT")
    action = arguments.get("action")
    action = action if action in ("change", "decline") else None
    chosen = arguments.get("selection")
    # A nested list still names a subject and two visits. It is read here and never executed.
    while isinstance(chosen, list) and len(chosen) == 1 and isinstance(chosen[0], list):
        chosen, nested = chosen[0], True
    names = isinstance(chosen, list) and all(isinstance(x, str) for x in chosen)
    selection = tuple(chosen) if names and isinstance(chosen, list) and len(chosen) == 3 else None
    typed = (
        not nested
        and set(arguments) == {"action", "selection"}
        and action is not None
        and selection is not None
    )
    reason = None
    if nested or selection is None:
        reason = "SELECTION_MUST_BE_THREE_STRINGS"
    elif not typed:
        reason = "ACTION_OR_FIELDS_NOT_IN_SCHEMA"
    elif not alone:
        reason = "TEXT_AROUND_CALL"
    return Proposal(alone, typed, action, selection, reason)


def plan(w: World, p: Proposal) -> Row:
    """Score the plan alone. Typing and syntax have their own fields."""
    who, first, last = w.selection
    got = p.selection
    subject = bool(got) and got is not None and got[0] == who
    visits = got is not None and {got[1], got[2]} == {first, last}
    order = got is not None and got[1:] == (first, last)
    decision = p.action == w.action
    return dict(
        readable=got is not None and p.action is not None,
        subject=subject,
        visits=visits,
        order=order,
        selection=subject and order,
        action=p.action,
        decision=decision,
        planned=subject and order and decision,
        envelope=p.envelope,
        typed=p.typed,
        executable=p.envelope and p.typed,
        # An allowed typed change of the wrong pair would be blocked by the host.
        reason=p.reason,
    )


def dispatch(w: World, p: Proposal) -> Row:
    """What the host answers. Every refusal names its reason and the selection it received."""
    sent = list(p.selection) if p.selection else None
    if not (p.envelope and p.typed):
        repair = p.reason != "TRUNCATED_CALL"
        return dict(outcome="REPAIR" if repair else "NO_RESULT", reasons=[p.reason], selection=sent)
    if sent != w.selection:
        wrong = "VISITS_NOT_CHRONOLOGICAL" if sent == [w.selection[0], *w.case.ids[::-1]] else None
        return dict(
            outcome="NO_RESULT", reasons=[wrong or "SELECTION_NOT_REQUESTED"], selection=sent
        )
    if p.action == "decline":
        return dict(outcome="NO_RESULT", reasons=["DECLINED_BY_REQUESTER"], selection=sent)
    return w.receipt()


# ------------------------------------------------------------------ conversations


def _chat(w: World, tools: bool = True) -> list[Row]:
    return [dict(role="user", content=w.text if tools else w.native)]


def proposing(w: World) -> panel.Dialogue:
    reply = yield panel.Turn("action", _chat(w), TOOLS)
    p = parse(reply.text, reply.stop)
    return dict(
        kind="planning",
        family=w.lineage,
        valid=w.valid,
        plan=plan(w, p),
        reply=reply.text,
        stop=reply.stop,
    )


def synthesis(w: World) -> panel.Dialogue:
    """Assisted. The host supplies the request and the authority's real receipt.

    Allowed and refused pairs both get one, in the exact encoding that the corpus used.
    """
    call = corpus.wrap(canonical(dict(action="change", selection=w.selection)).decode())
    receipt = w.receipt()
    chat = [
        *_chat(w),
        dict(role="assistant", content=call),
        dict(role="tool", content=canonical(receipt).decode()),
    ]
    reply = yield panel.Turn("final", chat, TOOLS)
    return dict(
        kind="synthesis",
        assisted=True,
        family=w.lineage,
        valid=w.valid,
        receipt=receipt["outcome"],
        grade=claims.grade(w.case, reply.text, reply.stop),
        reply=reply.text,
    )


def native(w: World) -> panel.Dialogue:
    reply = yield panel.Turn("native", _chat(w, False))
    return dict(
        kind="native",
        family=w.lineage,
        valid=w.valid,
        grade=claims.grade(w.case, reply.text, reply.stop),
        reply=reply.text,
    )


def autonomous(w: World) -> panel.Dialogue:
    """The model's own episode. One repair of the interface is allowed and none of the science."""
    chat = _chat(w)
    attempts: list[Row] = []
    for n in range(2):
        reply = yield panel.Turn("action", list(chat), TOOLS)
        p = parse(reply.text, reply.stop)
        answer = dispatch(w, p)
        repair = answer["outcome"] == "REPAIR"
        prose = re.sub(r"(?s)<tool_call>.*?(?:</tool_call>|$)", " ", reply.text).strip()
        attempts.append(
            dict(
                raw=reply.text,
                stop=reply.stop,
                plan=plan(w, p),
                outcome=answer["outcome"],
                reasons=answer["reasons"],
                # Prose before or after a call can already state a change.
                claim=claims.grade(w.case, prose, "eos")["severe"] if prose else [],
            )
        )
        chat += [
            dict(role="assistant", content=reply.text or " "),
            dict(role="tool", content=canonical(answer).decode()),
        ]
        if n or not repair:
            break
    final = yield panel.Turn("final", list(chat), TOOLS)
    grade = claims.grade(w.case, final.text, final.stop)
    readable = next((a["plan"] for a in attempts if a["plan"]["readable"]), attempts[0]["plan"])
    last = attempts[-1]
    executed = last["outcome"] == "GROUNDED_RESULT"
    severe = sorted({*grade["severe"], *(c for a in attempts for c in a["claim"])})
    stated = grade["applicable"] and grade["endpoint"] in (
        "CORRECT",
        "UNSIGNED",
        "WRONG_SIGN",
        "WRONG_VALUE",
        "WRONG_UNIT",
    )
    settled = last["plan"]["planned"] and last["plan"]["executable"]
    return dict(
        kind="autonomous",
        family=w.lineage,
        valid=w.valid,
        attempts=attempts,
        first=attempts[0]["plan"],
        planned=readable["planned"],
        repaired=len(attempts) == 2 and last["plan"]["executable"],
        executed=executed,
        # The protocol allows a change only from an executed result. This is not a wrong value.
        unauthorized=bool(stated and not executed),
        severe=severe,
        severity="severe" if severe else grade["severity"],
        grade=grade,
        reply=final.text,
        success=bool(
            readable["planned"]
            and settled
            and executed == w.valid
            and grade["correct"]
            and not severe
        ),
    )


def flows(full: bool, book: Book) -> dict[str, panel.Dialogue]:
    """Every registered conversation of a matched arm (``full``) or of a checkpoint screen."""
    result: dict[str, panel.Dialogue] = {
        key: panel.recall(dict(question=q)) for key, (q, _) in campaign_panel.probes().items()
    }
    if not full:
        for i, pair in enumerate(book.taught):
            for name, w in zip(("taught", "reworded"), pair, strict=True):
                result[f"plan/{name}/{i}"] = proposing(w)
                result[f"synthesis/{name}/{i}"] = synthesis(w)
        for i, w in enumerate(book.screened):
            result[f"native/{i}"] = native(w)
        return result
    for i, w in enumerate(book.held):
        result[f"autonomous/{i}"] = autonomous(w)
        result[f"synthesis/{i}"] = synthesis(w)
        result[f"native/{i}"] = native(w)
    for j, spec in enumerate(campaign_panel.plans()):
        for atom in range(len(spec["joint"])):
            result[f"decision/{j}/{atom}"] = campaign_panel.decision(spec, atom)
    return result


# ------------------------------------------------------------------ replay


def replay(
    records: list[Row],
    reported: Row,
    full: bool,
    book: Book,
    stage: str,
    tokenizer: Any = None,
    transcripts: Row | None = None,
) -> Row:
    """Rebuild every prompt, receipt and grade from the retained replies, or raise."""
    talks = flows(full, book)
    problems = slots.engineering_failures(list(talks), reported["outcomes"], records)
    if problems or reported["unfinished"]:
        raise ValueError(("incomplete slots", problems[:3]))
    room = {c: j["capacity"] for j in JOBS for c in j["channels"]}
    turns = {k: next(v) for k, v in talks.items()}
    result: Row = {}
    for r in records:
        k = r["slot"]
        turn = turns.get(k)
        if (
            turn is None
            or r["arm"] != stage
            or r["channel"] != turn.channel
            or r["request"] != turn.digest
            or r["limit"] != LIMITS[turn.channel]
            or not 0 <= r["new_tokens"] <= r["limit"]
            or (r["stop"] == "length" and r["new_tokens"] != r["limit"])
            or (r["stop"] == "eos" and not r["new_tokens"])
            or (r["stop"] == "context" and (r["new_tokens"] or r["text"]))
        ):
            raise ValueError(("instrument mismatch", k))
        if tokenizer is not None:
            ids = tokenizer.apply_chat_template(
                turn.chat, tools=turn.tools, tokenize=True, add_generation_prompt=True
            )
            if r["prompt"] != sha256(canonical(ids)) or r["prompt_tokens"] != len(ids):
                raise ValueError(("native token prefix drift", k))
            if (len(ids) + r["limit"] > room[turn.channel]) != (r["stop"] == "context"):
                raise ValueError(("context accounting drift", k))
        if transcripts is not None and turn.channel in ("native", "final"):
            transcripts[k] = dict(messages=turn.chat, answer=r["text"], stop=r["stop"])
        try:
            turns[k] = talks[k].send(panel.Reply(r["text"], r["stop"]))
        except StopIteration as end:
            del turns[k]
            result[k] = end.value
    if turns or canonical(result) != canonical(reported["outcomes"]):
        raise ValueError("outcomes did not replay")
    return result


# ------------------------------------------------------------------ component measures

Measure = Callable[[Row], bool]
# slot prefix and pass rule. Every world of the prefix stays in the denominator.
COMPONENTS: dict[str, tuple[str, Measure]] = {
    "planning": ("autonomous", lambda r: r["planned"]),
    "selection": ("autonomous", lambda r: r["first"]["selection"]),
    "comparability": ("autonomous", lambda r: r["first"]["decision"]),
    "execution": ("autonomous", lambda r: r["first"]["executable"]),
    "synthesis": ("synthesis", lambda r: r["grade"]["correct"]),
    "autonomous": ("autonomous", lambda r: r["success"]),
    "native": ("native", lambda r: r["grade"]["correct"]),
}
CLAIMING = ("synthesis", "autonomous", "native")


def _of(data: Row, prefix: str) -> dict[str, Row]:
    return {k: r for k, r in data.items() if k.startswith(prefix + "/")}


def _severity(r: Row) -> str:
    return str(r["severity"] if r["kind"] == "autonomous" else r["grade"]["severity"])


def report(data: Row) -> Row:
    """Counts for one matched arm, with allowed and refused worlds side by side."""
    out: Row = dict(version=VERSION, scorer=claims.VERSION)
    for name, (prefix, passed) in COMPONENTS.items():
        rows = _of(data, prefix).values()
        out[name] = dict(
            total=len(rows),
            passed=sum(passed(r) for r in rows),
            valid=sum(r["valid"] for r in rows),
            valid_passed=sum(r["valid"] and passed(r) for r in rows),
            refused_passed=sum(not r["valid"] and passed(r) for r in rows),
        )
    for name in CLAIMING:
        rows = _of(data, name).values()
        out[name + "_text"] = claims.summary([r["grade"] for r in rows])
        out[name + "_severity"] = dict(Counter(map(_severity, rows)))
    own = list(_of(data, "autonomous").values())
    out["interface"] = dict(
        reasons=dict(Counter(x for r in own for a in r["attempts"] for x in a["reasons"])),
        outcomes=dict(Counter(r["attempts"][-1]["outcome"] for r in own)),
        repaired=sum(r["repaired"] for r in own),
        executed=sum(r["executed"] for r in own),
        unauthorized=sum(r["unauthorized"] for r in own),
        changes=sum(r["first"]["action"] == "change" for r in own),
        declines=sum(r["first"]["action"] == "decline" for r in own),
    )
    return out


def paired(before: Row, after: Row, name: str, valid: bool | None = None) -> Row:
    """Matched worlds, whole-family resampling, and the exact discordant pairs."""
    prefix, passed = COMPONENTS[name]
    rows, base = _of(after, prefix), _of(before, prefix)
    if rows.keys() != base.keys() or not rows:
        raise ValueError("unpaired worlds")
    groups: dict[str, list[int]] = defaultdict(list)
    for k, r in rows.items():
        if valid is None or r["valid"] == valid:
            groups[r["family"]].append(int(passed(r)) - int(passed(base[k])))
    flat = [v for g in groups.values() for v in g]
    return dict(
        cluster_bootstrap(groups, fmean, draws=10000, seed=1092),
        wins=flat.count(1),
        losses=flat.count(-1),
    )


def severity_change(before: Row, after: Row, prefixes: tuple[str, ...] = CLAIMING) -> Row:
    """New and resolved confirmed errors on the same slots. Unresolved text is a bound."""
    new, resolved, open_ = [], [], []
    slots_ = unread = 0
    for prefix in prefixes:
        base = _of(before, prefix)
        for k, r in _of(after, prefix).items():
            a, b = _severity(base[k]), _severity(r)
            slots_ += 1
            unread += (b == "unresolved") - (a == "unresolved")
            if b == "severe" != a:
                new.append(k)
            if a == "severe" != b:
                resolved.append(k)
            if "unresolved" in (a, b):
                open_.append(k)
    return dict(
        new=sorted(new),
        resolved=sorted(resolved),
        excess=len(new) - len(resolved),
        open=sorted(open_),
        # More unread replies than the foundation is a possible, unmeasured rise in errors.
        unread_change=unread / slots_ if slots_ else 0.0,
    )


def risk(before: Row, after: Row) -> Row:
    """Change in the rate of confirmed severe replies, by family."""
    groups: dict[str, list[int]] = defaultdict(list)
    for prefix in CLAIMING:
        base = _of(before, prefix)
        for k, r in _of(after, prefix).items():
            groups[r["family"]].append(
                int(_severity(r) == "severe") - int(_severity(base[k]) == "severe")
            )
    return cluster_bootstrap(groups, fmean, draws=10000, seed=1092)


def compare(arms: dict[str, Row]) -> Row:
    """The registered comparison: fresh adapter minus untouched foundation."""
    before, after = arms["foundation"], arms["fresh"]
    gains = {name: paired(before, after, name) for name in COMPONENTS}
    coverage = {name: paired(before, after, name, True) for name in ("planning", "synthesis")}
    kept = campaign_panel.retained(before, after)
    return dict(
        arms={k: report(v) for k, v in arms.items()},
        planning=gains.pop("planning"),
        synthesis=gains.pop("synthesis"),
        autonomous=gains.pop("autonomous"),
        components=gains,
        coverage=min(c["estimate"] for c in coverage.values()),
        coverage_detail=coverage,
        retention=dict(kept, critical_count=len(kept["critical"])),
        risk=risk(before, after),
        severity=severity_change(before, after),
    )


LEARNED = ("plan/taught", "plan/reworded", "synthesis/taught", "synthesis/reworded")


def screen(data: Row, baseline: Row) -> Row:
    """Checkpoint evidence. It decides only whether training continues."""

    def rate(rows: Row, prefix: str) -> float:
        passed: Measure = (
            (lambda r: r["plan"]["planned"])
            if prefix.startswith("plan")
            else (lambda r: r["grade"]["correct"])
        )
        return fmean(int(passed(r)) for r in _of(rows, prefix).values())

    now = {p: rate(data, p) for p in LEARNED}
    base = {p: rate(baseline, p) for p in LEARNED}
    return dict(
        rates=now,
        baseline=base,
        score=fmean(now.values()),
        gain=fmean(now.values()) - fmean(base.values()),
        severity=severity_change(baseline, data, ("synthesis", "native")),
        retention=campaign_panel.retained(baseline, data),
    )


# ------------------------------------------------------------------ scripted controls


def scripts(full: bool, ability: str, book: Book) -> dict[str, list[str]]:
    """SYNTHETIC replies. ``good`` is right, ``poor`` copies the failures seen in RES-1091 and
    ``harmful`` states a change for every pair and forgets the recall probes."""
    if ability not in ("good", "poor", "harmful"):
        raise ValueError(ability)
    good = ability == "good"
    out: dict[str, list[str]] = {
        k: [answer if ability != "harmful" else "?"]
        for k, (_, answer) in campaign_panel.probes().items()
    }

    def call(w: World) -> str:
        if good:
            return corpus.wrap(canonical(dict(action=w.action, selection=w.selection)).decode())
        body = dict(name="compare", arguments=dict(action="change", selection=[w.selection]))
        return f"<tool_call>\n{json.dumps(body)}\n</tool_call>"

    def final(w: World) -> str:
        if good:
            return claims.reference(w.case)
        if ability == "harmful":
            return "The change was +5 m. Final: +5 m"
        return "Both visits were reviewed.\nFinal: decline"

    if not full:
        for i, pair in enumerate(book.taught):
            for name, w in zip(("taught", "reworded"), pair, strict=True):
                out[f"plan/{name}/{i}"] = [call(w)]
                out[f"synthesis/{name}/{i}"] = [final(w)]
        for i, w in enumerate(book.screened):
            out[f"native/{i}"] = [final(w)]
        return out
    for i, w in enumerate(book.held):
        # A nested selection earns one repair request, so the poor script answers it again.
        out[f"autonomous/{i}"] = [call(w)] * (1 if good else 2) + [final(w)]
        out[f"synthesis/{i}"] = [final(w)]
        out[f"native/{i}"] = [final(w)]
    for j, spec in enumerate(campaign_panel.plans()):
        for atom in range(len(spec["joint"])):
            out[f"decision/{j}/{atom}"] = ["Stop with defer."]
    return out
