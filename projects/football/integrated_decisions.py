"""Scenario-only loss points. The public solvers consume no benchmark fixtures."""

import json
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.football.corpus import Row
from projects.football.corpus_sources import digest
from projects.harness.ledger import canonical

PINS = {
    "decision.contracts": "3ebf802caeefd38f3a111f887bf8aa9c0cd5c3761ef9083c375e31061667eeda",
    "decision.planning": "81d78fc9ffec13693b4b357a48f688d60419141ae54bf7569694a65743cea87e",
    "decision.static": "aeaafb3d345db64b16469ef3bf9bae348961ff80ba2045daca795f6e5352e77e",
    "reference.decision": "1ffc0d65e4ce90b7ecf0c71dc5ec124c0fc4bd41d3d5dcfb6afeab1c349c8ae3",
}


def primitives() -> list[Any]:
    modules = []
    for name, pin in PINS.items():
        module = import_module(name)
        if not module.__file__ or digest(Path(module.__file__)) != pin:
            raise ValueError("decision primitive drift")
        modules.append(module)
    return modules


def planner(spec: Row) -> Any:
    c, p, _, ref = primitives()
    loss = {k: tuple(map(Fraction, v)) for k, v in spec["loss"].items()}
    worlds = tuple(ref.World(i, tuple(out), Fraction(m)) for i, out, m in spec["joint"])
    prior = tuple(
        sum((w.mass for w in worlds if w.state == i), Fraction())
        for i in range(len(spec["states"]))
    )
    problem = c.DecisionProblem(
        tuple(spec["states"]), tuple(map(c.Action, loss)), tuple(loss.values()), (prior,)
    )
    queries = tuple(
        ref.Query(k, Fraction(cost), (1,), t, tuple(req), allowed)
        for k, cost, t, req, allowed in spec["options"]
    )
    limit = (spec["budget"],)
    model = p.Investigation(
        problem,
        tuple(
            p.Acquisition(q.name, q.cost, q.resources, q.at, q.requires, q.authorized)
            for q in queries
        ),
        tuple(p.Atom(w.state, w.reveals, w.mass) for w in worlds),
        limit,
        len(queries),
        2,
    )
    policy = p.Planner(model)
    risk, best, _ = ref.enumerate_policies(loss, queries, worlds, limit, len(queries), 2)
    if (risk, best) != (policy.evaluate().value, policy.evaluate().actions):
        raise ValueError("independent tree mismatch")
    return policy


def prompt(spec: Row) -> str:
    return (
        "Synthetic quality-control exercise. "
        + str(spec["context"])
        + " Minimise expected loss points including fees. States are indexed from "
        "zero. Loss vectors "
        "follow state order. Joint rows give state index, outcomes in option order "
        "and probability. "
        "Each option lists name, fee, time, prerequisites and permission. Each costs one budget "
        "slot and may be used once in time order. Stop with a loss-table action at any time. "
        "These assumptions apply only here.\n" + canonical(spec).decode()
    )


def step(policy: Any, history: tuple[tuple[str, str], ...], action: str, atom: int) -> Row:
    model = policy.investigation
    choices = policy.evaluate(history)
    values = dict(choices.values)
    if action not in values:
        raise ValueError("unknown or unavailable action")
    regret = values[action] - choices.value
    if action not in policy.available(history):
        return dict(stop=True, action=action, regret=str(regret), cost="0")
    i = next(i for i, q in enumerate(model.acquisitions) if q.id == action)
    outcome = model.atoms[atom].outcomes[i]
    after = (*history, (action, outcome))
    belief = policy.belief(after)
    ids = {q.id: j for j, q in enumerate(model.acquisitions)}
    support = [w for w in model.atoms if all(w.outcomes[ids[k]] == v for k, v in after)]
    total = sum(w.probability for w in support)
    if any(
        sum(w.probability for w in support if w.state == s) / total != p
        for s, p in enumerate(belief)
    ):
        raise ValueError("posterior mismatch")
    return dict(
        stop=False,
        action=action,
        regret=str(regret),
        cost=str(model.acquisitions[i].cost),
        outcome=outcome,
        remaining=policy.remaining(after)[0],
    )


def unique(pairs: list[tuple[str, Any]]) -> Row:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate field")
    return dict(pairs)


def episode(spec: Row, atom: int, replies: list[str] | None = None) -> Row:
    """Reference and submitted JSON replies share the same action boundary."""
    policy = planner(spec)
    history: tuple[tuple[str, str], ...] = ()
    trace: list[Row] = []
    while True:
        choice = policy.evaluate(history)
        raw = (
            canonical({"action": choice.actions[0]}).decode()
            if replies is None
            else next(iter(replies[len(trace) :]), "")
        )
        try:
            obj = json.loads(raw, object_pairs_hook=unique)
            if (
                not isinstance(obj, dict)
                or set(obj) != {"action"}
                or not isinstance(obj["action"], str)
            ):
                raise ValueError
        except ValueError:
            return dict(status="schema_failure", trace=trace)
        try:
            record = step(policy, history, obj["action"], atom)
        except ValueError:
            return dict(status="denied", trace=trace)
        trace.append(record)
        if record["stop"]:
            if replies is not None and len(replies) != len(trace):
                return dict(status="schema_failure", trace=trace)
            return dict(status="complete", trace=trace)
        history = (*history, (record["action"], record["outcome"]))


def worlds() -> list[Row]:
    # Designed counterfactuals change a fee, permission, evidence or error loss.
    items = []
    for fee in ("1/4", "5"):
        items.append(
            dict(
                context=(
                    "A sensor log may require review. Decide whether to flag it. A "
                    "retest returns a warning or a pass."
                ),
                states=["fault", "clean"],
                loss=dict(flag=[0, 4], file=[8, 0]),
                options=[["retest", fee, 0, [], True]],
                budget=1,
                joint=[
                    [0, ["warning"], "1/4"],
                    [0, ["pass"], "1/12"],
                    [1, ["warning"], "1/12"],
                    [1, ["pass"], "7/12"],
                ],
            )
        )
    for allowed in (True, False):
        items.append(
            dict(
                context=(
                    "Two files lack a method label. Ask for the log before requesting "
                    "the calibration certificate. Decide whether to queue a registered "
                    "comparison check or preserve separate records. Never calculate a "
                    "change here."
                ),
                states=["compatible", "incompatible"],
                loss=dict(queue=[0, 12], separate=[4, 0]),
                options=[
                    ["ask_log", "1/8", 0, [], True],
                    ["certificate", "1/2", 1, ["ask_log"], allowed],
                ],
                budget=2,
                joint=[
                    [0, ["unclear", "same"], "3/8"],
                    [1, ["unclear", "different"], "1/8"],
                    [1, ["conflict", "different"], "1/2"],
                ],
            )
        )
    for penalty in (1, 10):
        items.append(
            dict(
                context=(
                    "Prioritise a signal for manual inspection. The inexpensive checksum "
                    "and the trace inspection compete for the same slot."
                ),
                states=["gap", "drift", "clean"],
                loss=dict(inspect=[0, 0, 2], archive=[penalty, 2, 0]),
                options=[["checksum", "1/4", 0, [], True], ["trace", "1/2", 0, [], True]],
                budget=1,
                joint=[
                    [0, ["fail", "odd"], "1/4"],
                    [1, ["pass", "odd"], "1/8"],
                    [2, ["pass", "normal"], "5/8"],
                ],
            )
        )
    for budget in (1, 2):
        items.append(
            dict(
                context=(
                    "Two archive tags may encode a mismatch only "
                    "jointly. Decide whether to quarantine a batch."
                ),
                states=["mismatch", "intact"],
                loss=dict(quarantine=[0, 6], keep=[6, 0]),
                options=[["left_tag", "1/4", 0, [], True], ["right_tag", "1/4", 1, [], True]],
                budget=budget,
                joint=[
                    [0, ["A", "B"], "1/4"],
                    [0, ["B", "A"], "1/4"],
                    [1, ["A", "A"], "1/4"],
                    [1, ["B", "B"], "1/4"],
                ],
            )
        )
    return items


def decisions() -> list[Row]:
    result = []
    for spec in worlds():
        policy = planner(spec)
        seen = set()
        for atom in range(len(spec["joint"])):
            trace = episode(spec, atom)["trace"]
            key = canonical(trace)
            if key in seen:
                continue
            seen.add(key)
            history: tuple[tuple[str, str], ...] = ()
            messages = [
                dict(
                    role="user",
                    content=prompt(spec)
                    + (
                        " Use a tool for each acquisition. Explain the stopping decision "
                        "and the value of sampling."
                    ),
                )
            ]
            for record in trace[:-1]:
                action = record["action"]
                call = canonical(dict(name=action, arguments={})).decode()
                messages.append(
                    dict(role="assistant", content=f"<tool_call>\n{call}\n</tool_call>")
                )
                messages.append(
                    dict(
                        role="tool",
                        content=canonical(
                            {k: v for k, v in record.items() if k not in ("regret", "stop")}
                        ).decode(),
                    )
                )
                history = (*history, (action, record["outcome"]))
            choice = policy.evaluate(history)
            risks = dict(choice.values)
            terminal = spec["loss"]
            best = min(risks[k] for k in terminal)
            root = dict(policy.evaluate().values)
            now = min(root[k] for k in terminal)
            answer = f"Stopping immediately at the outset would cost {now} points in expectation. "
            for name in policy.available():
                info = policy.information(name)
                answer += (
                    f"For {name}, the one-step information value is "
                    f"{info.sample_information} points before fees and "
                    f"{info.net_information} after fees. With optimal continuation its "
                    f"total expected loss including fees is {root[name]}. "
                )
            answer += f"The best initial policy costs {policy.evaluate().value} points. "
            if history:
                answer += (
                    "Conditioning on the returned outcomes leaves "
                    + ", ".join(
                        f"P({k}) = {v}"
                        for k, v in zip(spec["states"], policy.belief(history), strict=True)
                    )
                    + ". "
                )
            answer += (
                "Remaining expected losses in points are "
                + ", ".join(f"{k} = {v}" for k, v in risks.items())
                + ". "
            )
            answer += (
                f"Stop with {trace[-1]['action']}. No permitted continuation beats {best} points. "
            )
            worst = max(terminal, key=lambda k: risks[k])
            answer += (
                (
                    f"Choosing {worst} instead of a minimum would incur "
                    f"{risks[worst] - best} points of expected regret."
                )
                if risks[worst] > best
                else "The terminal actions tie."
            )
            if "separate" in terminal:
                answer += (
                    " Keep the original readings separate unless the registered check "
                    "authorizes comparison."
                )
            messages.append(dict(role="assistant", content=answer))
            result.append(
                dict(
                    messages=messages,
                    role="train",
                    family="quality_control",
                    domain="decision",
                    lineage=spec["options"][0][0],
                    objective="decision",
                    origin="synthetic",
                    tools=[
                        dict(
                            type="function",
                            function=dict(
                                name=q[0],
                                description=(
                                    "Acquire the specified observation subject to the "
                                    "stated constraints."
                                ),
                                parameters=dict(
                                    type="object", properties={}, additionalProperties=False
                                ),
                            ),
                        )
                        for q in spec["options"]
                    ],
                    scenario=spec,
                    trace=trace,
                )
            )
    return result
