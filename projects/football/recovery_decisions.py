"""Synthetic planner controls. Each topology and all its counterfactuals have one role."""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from typing import Any

from projects.football import integrated_decisions as dec
from projects.football import resume_panel as panel
from projects.football.corpus import Row
from projects.harness.ledger import canonical

GRAPHS: dict[str, list[list[str]]] = {
    "chain": [[], ["scan"], ["log"]],
    "fork": [[], ["scan"], ["scan"]],
    "join": [[], [], ["scan", "log"]],
    "one_edge": [[], [], ["log"]],
    "parallel": [[], [], []],
    "holdout": [[], ["scan"]],
}


def scenarios() -> Iterator[Row]:
    for graph, dependencies in GRAPHS.items():
        for condition in (
            "nominal",
            "expensive",
            "rare",
            "restricted",
            "short",
            "noisy",
            "asymmetric",
        ):
            prior = Fraction(1, 100) if condition == "rare" else Fraction(1, 3)
            error = Fraction(1, 2) if condition == "noisy" else Fraction(1, 8)
            joint = []
            for state, p in enumerate((1 - prior, prior)):
                correct, wrong = ("green", "red") if not state else ("red", "green")
                # Two dependent sensors. When the log is missing only the audit resolves it.
                for obs, mass in [
                    ([correct, correct, correct], 1 - 2 * error),
                    ([wrong, "missing", correct], error),
                    ([correct, "missing", correct], error),
                ]:
                    if mass:
                        joint.append([state, obs[: len(dependencies)], str(p * mass)])
            options = [
                [
                    name,
                    "8" if condition == "expensive" else fee,
                    i,
                    dependencies[i],
                    not (condition == "restricted" and i == len(dependencies) - 1),
                ]
                for i, (name, fee) in enumerate(
                    (("scan", "1/10"), ("log", "1/5"), ("audit", "1/2"))
                )
                if i < len(dependencies)
            ]
            yield dict(
                graph=graph,
                condition=condition,
                role="validation" if graph == "holdout" else "train",
                spec=dict(
                    context="Check a synthetic shipment for a broken seal.",
                    states=["intact", "broken"],
                    loss=dict(
                        accept=[0, 18 if condition == "asymmetric" else 7],
                        return_box=[4, 0],
                        defer=[2, 2],
                    ),
                    joint=joint,
                    options=options,
                    budget=1 if condition == "short" else len(dependencies),
                ),
            )


def greedy(policy: Any, spec: Row, atom: int) -> Fraction:
    history: tuple[tuple[str, str], ...] = ()
    cost = Fraction()
    while True:
        values = dict(policy.evaluate(history).values)
        choices = {
            k: policy.information(k, history).net_information for k in policy.available(history)
        }
        if not choices or max(choices.values()) <= 0:
            action = min(spec["loss"], key=values.__getitem__)
            return cost + Fraction(spec["loss"][action][spec["joint"][atom][0]])
        step = dec.step(policy, history, max(choices, key=choices.__getitem__), atom)
        cost += Fraction(step["cost"])
        history = (*history, (step["action"], step["outcome"]))


def references(spec: Row) -> Row:
    policy = dec.planner(spec)
    root = policy.evaluate()
    return dict(
        exact=str(root.value),
        initial=list(root.actions),
        no_acquisition=str(min(dict(root.values)[k] for k in spec["loss"])),
        greedy=str(
            sum(Fraction(p) * greedy(policy, spec, i) for i, (_, _, p) in enumerate(spec["joint"]))
        ),
        evsi={k: str(policy.information(k).sample_information) for k in policy.available()},
    )


def lessons(case: Row) -> Iterator[Row]:
    spec = case["spec"]
    policy = dec.planner(spec)
    ref = references(spec)
    seen = set()
    for atom in range(len(spec["joint"])):
        flow = panel.decide(dict(spec=spec, atom=atom))
        turn = next(flow)
        history: tuple[tuple[str, str], ...] = ()
        while True:
            choice = policy.evaluate(history)
            action = choice.actions[0]
            step = dec.step(policy, history, action, atom)
            if step["stop"]:
                belief = ", ".join(
                    f"{s} {p}" for s, p in zip(spec["states"], policy.belief(history), strict=True)
                )
                risks = ", ".join(f"{k} {v}" for k, v in choice.values)
                info = ", ".join(f"{k} {v}" for k, v in ref["evsi"].items())
                text = (
                    f"Without sampling the best expected loss was {ref['no_acquisition']}. "
                    f"Initial information values before fees were {info}. "
                    f"The optimal expected cost including fees was {ref['exact']}. "
                    f"Current probabilities are {belief}. Remaining expected losses are {risks}. "
                    f"No permitted action costs less than {choice.value}. Stop with {action}."
                )
            else:
                raw = canonical(dict(name=action, arguments={})).decode()
                text = f"<tool_call>\n{raw}\n</tool_call>"
                history = (*history, (action, step["outcome"]))
            try:
                turn = flow.send(panel.Reply(text, "eos"))
            except StopIteration as end:
                if end.value["regret"] != "0" or end.value["terminal"] != action:
                    raise ValueError("planner transcript drift") from None
                if history not in seen:
                    seen.add(history)
                    yield dict(
                        messages=[*turn.chat, dict(role="assistant", content=text)],
                        tools=turn.tools,
                        role=case["role"],
                        lineage=case["graph"],
                        objective="decision",
                        domain="decision",
                        family="shipment",
                        origin="synthetic",
                        trace=end.value["trace"],
                    )
                break


def evaluate(spec: Row, paths: dict[int, list[panel.Reply]]) -> Row:
    """Nonnegative losses bound missing paths. No synthetic action fills an absent turn."""
    ref = references(spec)
    if set(paths) - set(range(len(spec["joint"]))):
        raise ValueError("unknown path")
    ceiling = max(max(v) for v in spec["loss"].values()) + sum(
        Fraction(q[1]) for q in spec["options"]
    )
    mass = cost = regret = lower = upper = Fraction()
    outcomes = []
    selected: dict[tuple[tuple[str, str], ...], str] = {}
    for atom, (_, _, p) in enumerate(spec["joint"]):
        flow = panel.decide(dict(spec=spec, atom=atom))
        next(flow)
        replies = paths.get(atom, [])
        for n in range(len(replies) + 1):
            try:
                flow.send(replies[n] if n < len(replies) else panel.Reply("", "missing"))
            except StopIteration as end:
                if n + 1 < len(replies):
                    raise ValueError("reply after stop") from None
                result = end.value
                if n == len(replies):
                    result["status"] = "missing"
                break
        outcomes.append(result)
        prob = Fraction(p)
        history: tuple[tuple[str, str], ...] = ()
        for step in result["trace"]:
            if selected.setdefault(history, step["action"]) != step["action"]:
                raise ValueError("policy depends on hidden state")
            if not step["stop"]:
                history = (*history, (step["action"], step["outcome"]))
        if result["status"] == "complete":
            mass += prob
            cost += prob * Fraction(result["realized_loss"])
            regret += prob * Fraction(result["regret"])
        else:
            lower += prob * Fraction(result["cost"])
            upper += prob * ceiling
    best = Fraction(ref["exact"])
    return dict(
        reference=ref,
        planned=len(outcomes),
        paths=outcomes,
        completed_mass=str(mass),
        conditional_regret=str(regret / mass) if mass else None,
        expected_loss=[str(cost + lower), str(cost + upper)],
        regret_bounds=[str(max(Fraction(), cost + lower - best)), str(cost + upper - best)],
    )
