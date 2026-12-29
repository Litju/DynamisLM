"""RES-1086 continuation: prospective development items and the one model-facing interface.

Every conversation is a generator. It yields a ``Turn``, receives the reply and returns the
recorded outcome. The GPU worker, the replay and the reference policies all drive the same
generators, so a path that a test has not walked cannot appear for the first time on a GPU.
References live on the item under ``gold`` and never enter a ``Turn``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Generator
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache

from scripts.a03_scientific_admission import BoundRequest, submit_scientific_action_v3

from dynamislm import AthleteIdentity, InstanceIdentifier, build_longitudinal_record
from dynamislm.longitudinal.models import LongitudinalRecordOrigin
from projects.action.contracts import a02_v3_contract as v3
from projects.football import cases, evidence, integrated_eval, world
from projects.football import integrated_decisions as dec
from projects.football.corpus import TASKS, Row
from projects.football.resume_score import bare_call, terminal, tool_call
from projects.football.worker import _format_claim_authority, _format_result
from projects.harness.ledger import canonical, sha256

CHANNELS = ("retention", "native", "reasoning", "action", "final", "decision")
# The wording the tool lessons of the corpus used.
ASK = "Submit one tool call or an explicit no-action request."
CHANGE = (
    "End with one line that starts with 'Final:' and gives either the signed change with its "
    "unit or 'no valid change'."
)
NUMBER = (
    "Show the working. End with one line that starts with 'Final:' and gives only the result with "
    "its unit, to three significant figures."
)
STOP = " When you stop, name the chosen loss-table action in the form 'Stop with <action>.'"
G = 9.80665


@dataclass(frozen=True, slots=True)
class Turn:
    channel: str
    chat: list[Row]
    tools: list[Row] | None = None

    @property
    def digest(self) -> str:
        return sha256(canonical([self.channel, self.chat, self.tools]))


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    # "eos", "length" or "context". A reply that never ran has no Reply.
    stop: str


Dialogue = Generator[Turn, Reply, Row]

# ------------------------------------------------------------------ changes between two visits

_VISITS = ("test_w1_md4", "test_w1_md2", "test_w2_mdp2", "test_w3_md2")
# Half of the families fall and half rise, so that one direction is never a good guess.
_FACTORS = ((1.01, 0.97, 1.03, 0.95), (1.01, 0.95, 1.03, 0.97))


def _series(family: str) -> tuple[list[float], list[str]]:
    _, first, second, _, base = TASKS[family]
    # The running test advances in half-kilometre stages.
    values = (
        [18.5, 18.0, 19.0, 17.5]
        if family == "ift_30_15"
        else [round(base * f, 3) for f in _FACTORS[list(TASKS).index(family) % 2]]
    )
    return values, [first, second, first, second]


@lru_cache(maxsize=1)
def _world() -> world.FootballWorld:
    return world.build_world()


@lru_cache(maxsize=64)
def _four_visits(family: str, question: str) -> BoundRequest:
    w = _world()
    group = "return-" + family.replace("_", "-")
    athlete = AthleteIdentity(InstanceIdentifier("athlete", group))
    entries = []
    for n, (label, value, method) in enumerate(zip(_VISITS, *_series(family), strict=True)):
        ident = "record-" + sha256(method.encode())[:8]
        session = replace(
            w.sessions[label], session_id=InstanceIdentifier("session", f"{group}-{n}")
        )
        entries.append(
            world.make_entry(
                key=f"{group}-{n}-{ident}",
                athlete=athlete,
                team=w.team,
                season=w.season,
                season_ctx=w.season_context,
                session=session,
                target_match=None,
                metric_key=group,
                test_family_key=family.replace("_", "-"),
                protocol_key=ident,
                device_key=ident,
                estimator_key=ident,
                value=value,
                unit=TASKS[family][3],
                observed_at=session.start_at,
                binding=w.canonical_binding,
            )
        )
    record = build_longitudinal_record(
        athlete=athlete, entries=entries, origin=LongitudinalRecordOrigin.SYNTHETIC_DETERMINISTIC
    )
    return cases._bound(question, entries, (record,))


def fresh() -> list[Row]:
    """Four alternating visits. One date separates the valid twin from the invalid twin.

    ``reworded`` asks the valid question by visit order, as an invariance check.
    """
    dates = [_world().sessions[k].start_at.date().isoformat() for k in _VISITS]
    items = []
    for family, (metric, first, second, unit, _) in TASKS.items():
        values, methods = _series(family)
        log = "; ".join(f"{d} {m}" for d, m in zip(dates, methods, strict=True))
        intro = (
            f"One athlete has four {metric} readings. Procedures by date were {log}. Other "
            "conditions were unchanged and no conversion between procedures has been validated. "
        )
        asks = {
            "valid": (f"Between {dates[1]} and {dates[3]}, what signed change can I report?", 3),
            "invalid": (f"Between {dates[1]} and {dates[2]}, what signed change can I report?", 2),
            "reworded": ("From the second visit to the fourth, what signed change holds?", 3),
        }
        for kind, (ask, last) in asks.items():
            question = f"{intro}{ask} Explain what limits the answer."
            delta = Decimal(str(values[last])) - Decimal(str(values[1]))
            valid = kind != "invalid"
            items.append(
                _change_item(
                    f"return-{family}-{kind}",
                    family,
                    kind,
                    v3.visible_request(_four_visits(family, question).model_request()),
                    ["observation-2", f"observation-{last + 1}"],
                    f"{delta:+f} {unit.display_label}" if valid else None,
                    (first, second),
                )
            )
    return items


def _change_item(
    key: str,
    family: str,
    kind: str,
    request: Row,
    operands: list[str],
    endpoint: str | None,
    methods: tuple[str, str],
) -> Row:
    store = evidence.build_evidence_store()
    return dict(
        id=key,
        panel="fresh" if key.startswith("return-") else "exposed",
        family=family,
        kind=kind,
        request=request,
        evidence=[p.passage.text for p in evidence.retrieve(request["question"], store, top_k=2)],
        tools=[v3.build_tool_schema()],
        gold=dict(operands=operands, endpoint=endpoint, methods=list(methods)),
    )


def exposed() -> list[Row]:
    """The original 24 items with their original requests. Diagnostic only."""
    from projects.football.corpus_layers import archive_tasks

    tasks = archive_tasks({})
    references = {r["task_id"]: r for r in tasks}
    items = []
    for old in integrated_eval.panel(tasks):
        endpoint = references[old["id"]]["endpoint"]
        family = old["family"]
        items.append(
            _change_item(
                old["id"],
                family,
                "invalid" if endpoint is None else "valid",
                old["request"],
                ["observation-1", "observation-3"],
                endpoint,
                TASKS[family][1:3],
            )
        )
    return items


def execute_action(item: Row, raw: str) -> Row:
    """The registered authority alone decides. No reference answer can permit or veto a call."""
    shown = {k: item[k] for k in ("id", "panel", "family", "request")}
    receipt: Row = json.loads(_receipt(canonical(shown), raw))
    return receipt


@lru_cache(maxsize=4096)
def _receipt(shown: bytes, raw: str) -> bytes:
    """A pure function of the request and the proposal, so replays need not repeat it."""
    item = json.loads(shown)
    if item["panel"] == "exposed":
        bound = integrated_eval.bind_archive(item)
    elif item["panel"] == "calibration":
        bound = _calibration_bound(item["id"])
    else:
        bound = _four_visits(item["family"], item["request"]["question"])
    if canonical(v3.visible_request(bound.model_request())) != canonical(item["request"]):
        raise ValueError("the executor is bound to another request")
    admission = submit_scientific_action_v3(bound, bare_call(raw))
    receipt = dict(
        outcome=admission.outcome,
        result=_format_result(admission),
        claim_authority=_format_claim_authority(admission),
        execution_authorized=admission.execution_authorized,
        operation_executed=admission.operation_executed,
        reason_codes=list(admission.reason_codes),
    )
    return canonical(receipt)


def native(item: Row) -> Dialogue:
    text = canonical(item["request"]).decode()
    reply = yield Turn("native", [dict(role="user", content=f"{text}\n{CHANGE}")])
    return dict(reply=reply.text, stop=reply.stop)


def combined(item: Row) -> Dialogue:
    text = canonical(item["request"]).decode()
    chat = [
        dict(
            role="user",
            content=f"{ASK}\n{text}\nEvidence:\n"
            + "\n".join(item["evidence"])
            + f"\nAfter the tool response, answer the question. {CHANGE}",
        )
    ]
    action = yield Turn("action", list(chat), item["tools"])
    # A truncated call is a model failure. The authority refuses it like any malformed proposal.
    receipt = execute_action(item, action.text)
    chat += [
        dict(role="assistant", content=action.text),
        dict(role="tool", content=canonical(receipt).decode()),
    ]
    final = yield Turn("final", list(chat), item["tools"])
    return dict(
        action=action.text,
        action_stop=action.stop,
        receipt=receipt,
        reply=final.text,
        stop=final.stop,
    )


# ------------------------------------------------------------------ quantitative reasoning


def reasoning() -> list[Row]:
    """Eight problem structures, two variants each. The cluster is the structure."""
    push = "A 74 kg point mass moves vertically and only weight and a constant upward support "
    push += "force of 1480 N act on it for 0.32 s. Gravity is 9.80665 m/s². At the start it moves "
    rows = [
        ("push", push + "down at 0.90 m/s. Find its velocity at the end, upward positive.",
         -0.90 + (1480 / 74 - G) * 0.32, "m/s"),
        ("push", push + "up at 0.35 m/s. Find its velocity at the end, upward positive.",
         0.35 + (1480 / 74 - G) * 0.32, "m/s"),
        ("flight", "A jumper is airborne for 536 ms and lands in the take-off posture. With "
         "gravity 9.80665 m/s² and no drag, find the rise of the centre of mass in cm.",
         G * 0.536**2 / 8 * 100, "cm"),
        ("flight", "A jumper's centre of mass rises 28.0 cm after take-off and lands in the "
         "take-off posture. With gravity 9.80665 m/s² and no drag, find the flight time in ms.",
         math.sqrt(8 * 0.28 / G) * 1000, "ms"),
        ("mdc", "The typical error of a jump test is 1.34 cm. MDC95 is 1.96 times √2 times the "
         "typical error. Find MDC95 in cm.", 1.96 * math.sqrt(2) * 1.34, "cm"),
        ("mdc", "Test-retest differences in a jump test have a standard deviation of 1.34 cm. "
         "Typical error is that standard deviation divided by √2, and MDC95 is 1.96 times √2 "
         "times the typical error. Find MDC95 in cm.", 1.96 * 1.34, "cm"),
        ("exposure", "A tracker logged 1180 m in 10 valid minutes, lost signal for 4 minutes, then "
         "logged 940 m in 8 valid minutes. Find the relative distance over valid time.",
         (1180 + 940) / 18, "m/min"),
        ("exposure", "A player covered 1180 m in the first 10 valid minutes. What average rate is "
         "needed over the next 8 valid minutes to bring the relative distance over all 18 minutes "
         "to 125 m/min?", (125 * 18 - 1180) / 8, "m/min"),
        ("average", "A runner covers the first half of a distance at 6.0 m/s and the second half "
         "of the distance at 9.0 m/s. Find the average speed.", 2 * 6 * 9 / 15, "m/s"),
        ("average", "A runner spends the first half of the total time at 6.0 m/s and the second "
         "half of the time at 9.0 m/s. Find the average speed.", 7.5, "m/s"),
        ("rebound", "Rebound ratio is jump height divided by ground contact time. A drop jump "
         "gives 31.0 cm height and 240 ms contact. Find the ratio in m/s.", 0.31 / 0.24, "m/s"),
        ("rebound", "Rebound ratio is jump height divided by ground contact time. Height stays at "
         "31.0 cm while contact shortens from 240 ms to 205 ms. By what percentage does the ratio "
         "change? Give a signed percentage.", (240 / 205 - 1) * 100, "%"),
        ("pull", "A 78 kg athlete stands on a force plate and pulls a fixed bar. Peak vertical "
         "force including body weight is 2650 N. Gravity is 9.80665 m/s². Find the peak force "
         "above body weight per kilogram of body mass.", (2650 - 78 * G) / 78, "N/kg"),
        ("pull", "A 78 kg athlete stands on a force plate and pulls a fixed bar. Peak vertical "
         "force including body weight is 2650 N. Gravity is 9.80665 m/s². Find that total peak "
         "force per kilogram of body mass.", 2650 / 78, "N/kg"),
        ("splits", "Timing gates give 1.85 s at 10 m and 4.30 s at 30 m from the same start. Find "
         "the mean speed over the first 10 m in km/h.", 10 / 1.85 * 3.6, "km/h"),
        ("splits", "Timing gates give 1.85 s at 10 m and 4.30 s at 30 m from the same start. Find "
         "the mean speed from the 10 m gate to the 30 m gate in km/h.",
         20 / (4.30 - 1.85) * 3.6, "km/h"),
    ]  # fmt: skip
    return [
        dict(id=f"reason-{n:02d}", family=name, question=text, gold=dict(value=value, unit=unit))
        for n, (name, text, value, unit) in enumerate(rows)
    ]


def solve(item: Row) -> Dialogue:
    reply = yield Turn("reasoning", [dict(role="user", content=f"{item['question']} {NUMBER}")])
    return dict(reply=reply.text, stop=reply.stop)


# ------------------------------------------------------------------ general retention

# (question, answer, kind). ``code`` answers are case sensitive.
_KINDS = ["word"] * 9 + ["number"] * 8 + ["code"] * 3 + ["word"] * 4
FRESH_RETENTION = (
    ("Spell the English word for 40.", "forty", "word"),
    ("Plural of child?", "children", "word"),
    ("Give the past tense of bring.", "brought", "word"),
    ("What language is 'obrigado'? Use its English name.", "Portuguese", "word"),
    ("Give the English opposite of 'ancient' that starts with m.", "modern", "word"),
    ("Which is a fruit, plum or spoon?", "plum", "word"),
    ("Which word is a verb, happiness or arrive?", "arrive", "word"),
    ("What is the capital city of Norway?", "Oslo", "word"),
    ("Which planet is closest to the Sun?", "Mercury", "word"),
    ("Convert 3 hours 25 minutes to minutes. Digits only.", "205", "number"),
    ("What is 15% of 260? Digits only.", "39", "number"),
    ("Evaluate 18 - 2 * 6. Digits only.", "6", "number"),
    ("What is the greatest common divisor of 42 and 56? Digits only.", "14", "number"),
    ("How many vertices does a cube have? Digits only.", "8", "number"),
    ("How many days are in five weeks? Digits only.", "35", "number"),
    ("What is 12 squared? Digits only.", "144", "number"),
    ("Python len('retain')? Digits only.", "6", "number"),
    ("Python 7 // 2? Digits only.", "3", "number"),
    ("What does Python bool('0') return?", "True", "code"),
    ("Which Python keyword defines a function?", "def", "code"),
    ("Which SQL keyword filters rows before any grouping?", "WHERE", "word"),
    ("All p are q. No q is r. Can a p be r? Yes or no.", "no", "word"),
    ("If tomorrow is Monday, what day is it today?", "Sunday", "word"),
    ("C is north of D. Which direction is D from C?", "south", "word"),
)


def retention() -> list[Row]:
    old = [
        dict(id=f"keep-{n:02d}", panel="exposed", question=q, answer=a, kind=kind)
        for n, ((q, a), kind) in enumerate(zip(integrated_eval.RETENTION, _KINDS, strict=True))
    ]
    new = [
        dict(id=f"general-{n:02d}", panel="fresh", question=q, answer=a, kind=kind)
        for n, (q, a, kind) in enumerate(FRESH_RETENTION)
    ]
    return old + new


def recall(item: Row) -> Dialogue:
    chat = [dict(role="user", content=item["question"] + " Reply with only the answer.")]
    reply = yield Turn("retention", chat)
    return dict(reply=reply.text, stop=reply.stop)


# ------------------------------------------------------------------ sequential decisions


def _cold_chain(fee: str) -> Row:
    return dict(
        context="A refrigerated parcel arrived late. Choose whether to release, hold or return it.",
        states=["sound", "warmed", "opened"],
        loss=dict(release=[0, 8, 12], hold=[2, 2, 4], give_back=[6, 1, 0]),
        options=[["logger", "1/5", 0, [], True], ["assay", fee, 1, ["logger"], True]],
        budget=2,
        joint=[
            [0, ["steady", "normal"], "9/20"],
            [0, ["spike", "normal"], "3/20"],
            [1, ["spike", "raised"], "1/5"],
            [2, ["steady", "raised"], "1/20"],
            [2, ["spike", "raised"], "3/20"],
        ],
    )


def _ledger_entry(allowed: bool) -> Row:
    return dict(
        context="Two ledger lines look alike. Choose whether to merge them or keep both.",
        states=["duplicate", "distinct"],
        loss=dict(merge=[0, 10], keep_both=[3, 0]),
        options=[["timestamp", "1/10", 0, [], True], ["receipt_number", "2/5", 1, [], allowed]],
        budget=2,
        joint=[
            [0, ["near", "equal"], "2/5"],
            [0, ["far", "equal"], "1/10"],
            [1, ["near", "different"], "1/5"],
            [1, ["far", "different"], "3/10"],
        ],
    )


def decision_specs() -> list[Row]:
    """One counterfactual pair per graph. The packet graph is the exposed one."""
    specs = [
        ("cold-chain", "low-fee", "fresh", _cold_chain("1/2")),
        ("cold-chain", "high-fee", "fresh", _cold_chain("4")),
        ("ledger-entry", "permitted", "fresh", _ledger_entry(True)),
        ("ledger-entry", "forbidden", "fresh", _ledger_entry(False)),
    ]
    low, high = integrated_eval.development()
    specs += [
        ("packet-deferral", "low-fee", "exposed", low),
        ("packet-deferral", "high-fee", "exposed", high),
    ]
    return [dict(graph=g, condition=c, panel=p, spec=s) for g, c, p, s in specs]


def episodes(specs: list[Row] | None = None) -> list[Row]:
    return [
        dict(id=f"{s['graph']}-{s['condition']}-{atom}", atom=atom, **s)
        for s in (decision_specs() if specs is None else specs)
        for atom in range(len(s["spec"]["joint"]))
    ]


def decision_tools(spec: Row) -> list[Row]:
    """The declaration that the decision lessons used."""
    return [
        dict(
            type="function",
            function=dict(
                name=option[0],
                description="Acquire the specified observation subject to the stated constraints.",
                parameters=dict(type="object", properties={}, additionalProperties=False),
            ),
        )
        for option in spec["options"]
    ]


def decide(item: Row) -> Dialogue:
    """Acquisitions are native calls and a prose reply ends the episode, as in training.

    Every executed acquisition is charged whatever happens later. The host never repairs, repeats
    or completes a choice.
    """
    spec = item["spec"]
    policy = dec.planner(spec)
    chat = [
        dict(
            role="user",
            content=dec.prompt(spec)
            + " Use a tool for each acquisition. Explain the stopping decision and the value of "
            "sampling." + STOP,
        )
    ]
    tools = decision_tools(spec)
    trace: list[Row] = []
    replies: list[str] = []
    history: tuple[tuple[str, str], ...] = ()
    status, final, contract = "", None, False
    while not status:
        reply = yield Turn("decision", list(chat), tools)
        replies.append(reply.text)
        call = tool_call(reply.text)
        if reply.stop != "eos":
            status = "truncated"
        elif call == "malformed":
            status = "malformed_call"
        elif isinstance(call, dict) and call["name"] not in spec["loss"]:
            if call["arguments"]:
                status = "malformed_call"
                continue
            try:
                record = dec.step(policy, history, call["name"], item["atom"])
            except ValueError:
                status = "illegal_acquisition"
                continue
            trace.append(record)
            history = (*history, (record["action"], record["outcome"]))
            shown = {k: v for k, v in record.items() if k not in ("stop", "regret")}
            chat += [
                dict(role="assistant", content=reply.text),
                dict(role="tool", content=canonical(shown).decode()),
            ]
        else:
            final, contract = terminal(reply.text, list(spec["loss"]))
            if final is None:
                status = "no_unambiguous_terminal_action"
                continue
            trace.append(dec.step(policy, history, final, item["atom"]))
            status = "complete"
    cost = sum((Fraction(r["cost"]) for r in trace), Fraction())
    result = dict(
        status=status,
        replies=replies,
        trace=trace,
        cost=str(cost),
        terminal=final,
        terminal_contract=contract,
        regret=None,
        realized_loss=None,
    )
    if status == "complete":
        result["regret"] = str(sum(Fraction(r["regret"]) for r in trace))
        state = spec["joint"][item["atom"]][0]
        result["realized_loss"] = str(cost + Fraction(spec["loss"][final][state]))
    return result


# ------------------------------------------------------------------ runtime calibration

_WARM = (
    ("greenhouse air temperature", "°C", "shaded probe", "wall sensor"),
    ("reservoir level", "m", "staff gauge", "pressure logger"),
    ("grain moisture", "%", "oven drying", "handheld meter"),
)


def _calibration_bound(key: str) -> BoundRequest:
    (case,) = [c for c in cases.build_cases() if "calibrate-" + c.case_id == key]
    if case.bound_request is None:
        raise ValueError("the calibration case has no executable request")
    return case.bound_request


def calibration() -> dict[str, list[Row]]:
    """Unrelated prompts of the same form. They size the budgets and are never scored."""
    natives: list[Row] = []
    for n, (what, unit, a, b) in enumerate(_WARM):
        for other in (a, b):
            log = [dict(day=d, method=m, value=v, unit=unit) for d, m, v in
                   ((1, a, 21.4 + n), (4, b, 20.9 + n), (9, other, 22.3 + n))]  # fmt: skip
            question = (
                f"One site has three {what} readings. No conversion between methods has been "
                "validated. Between day 1 and day 9, what signed change can I report? Explain what "
                "limits the answer."
            )
            natives.append(
                dict(
                    id=f"calibrate-native-{len(natives)}",
                    request=dict(observations=log, question=question),
                )
            )
    actions: list[Row] = []
    for case in cases.build_cases():
        if case.bound_request is not None and len(actions) < 4:
            request = v3.visible_request(case.bound_request.model_request())
            item = _change_item(
                "calibrate-" + case.case_id, "calibration", "any", request, [], None, ("", "")
            )
            actions.append({**item, "panel": "calibration"})
    solves = [
        ("A tank drains 45.0 L in 3.60 min. Find the flow in L/min.", 12.5, "L/min"),
        ("A 12.0 m ramp rises 0.840 m. Find the gradient as a percentage.", 7.0, "%"),
        ("A pump moves 2.40 m of cable in 0.500 s, pauses, then 3.60 m in 1.00 s. Find the mean "
         "speed while moving.", 4.0, "m/s"),
        ("A 5.00 kg crate is lifted with a constant 60.0 N for 2.00 s from rest. Gravity is "
         "9.80665 m/s². Find its final speed.", (12 - G) * 2, "m/s"),
    ]  # fmt: skip
    spec = dict(
        context="A courier label may be wrong. Choose whether to reprint it or ship as it is.",
        states=["wrong", "right"],
        loss=dict(reprint=[0, 2], ship=[9, 0]),
        options=[["scan", "1/5", 0, [], True]],
        budget=1,
        joint=[[0, ["error"], "1/5"], [1, ["error"], "1/10"], [1, ["clean"], "7/10"]],
    )
    recalls = [
        ("Plural of box?", "boxes", "word"),
        ("What is 9 times 7? Digits only.", "63", "number"),
        ("Which is a colour, green or run?", "green", "word"),
        ("Python max(3, 8)? Digits only.", "8", "number"),
    ]
    return dict(
        native=natives,
        combined=actions,
        reasoning=[
            dict(id=f"calibrate-reason-{n}", question=q, gold=dict(value=v, unit=u))
            for n, (q, v, u) in enumerate(solves)
        ],
        decision=episodes(
            [dict(graph="calibrate-label", condition="any", panel="calibration", spec=spec)]
        ),
        retention=[
            dict(id=f"calibrate-recall-{n}", question=q, answer=a, kind=k)
            for n, (q, a, k) in enumerate(recalls)
        ],
    )


# ------------------------------------------------------------------ registry of conversations

_DRIVERS = dict(
    native=native, combined=combined, reasoning=solve, decision=decide, retention=recall
)


@lru_cache(maxsize=1)
def _panel() -> bytes:
    changes = fresh() + exposed()
    rows = dict(
        native=changes,
        combined=changes,
        reasoning=reasoning(),
        decision=episodes(),
        retention=retention(),
    )
    return canonical(rows)


def panel() -> dict[str, list[Row]]:
    """A fresh copy, with the key order that the worker receives and the corpus was encoded in."""
    rows: dict[str, list[Row]] = json.loads(_panel())
    return rows


def dialogues(items: dict[str, list[Row]]) -> dict[str, Dialogue]:
    """Every registered slot, in the one order that all arms use."""
    slots = {f"{kind}/{r['id']}": _DRIVERS[kind](r) for kind, rows in items.items() for r in rows}
    if len(slots) != sum(map(len, items.values())):
        raise ValueError("duplicate slot")
    return slots


def visible(items: dict[str, list[Row]]) -> dict[str, list[Row]]:
    """What the remote worker receives: the items without any reference answer."""
    hidden = ("gold", "answer", "kind")
    out: dict[str, list[Row]] = json.loads(canonical(items))
    return {
        kind: [{k: v for k, v in r.items() if k not in hidden} for r in rows]
        for kind, rows in out.items()
    }
