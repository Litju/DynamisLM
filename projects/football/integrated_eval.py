"""Development-only panels. Keep references and scenario outcomes off the model input."""

import json
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from typing import Any

from scripts.a03_scientific_admission import submit_scientific_action_v3

from dynamislm import AthleteIdentity, InstanceIdentifier, build_longitudinal_record
from dynamislm.longitudinal.models import LongitudinalRecordOrigin
from projects.action.contracts import a02_v3_contract as v3
from projects.football import cases, evidence, world
from projects.football.corpus import TASKS, Row
from projects.football.integrated_decisions import episode, prompt
from projects.football.worker import _format_claim_authority, _format_result
from projects.harness.ledger import canonical, sha256
from projects.harness.stats import cluster_bootstrap

RETENTION = (
    ("Spell the English word for 14.", "fourteen"),
    ("Plural of mouse (animal)?", "mice"),
    ("Give the past tense of teach.", "taught"),
    ("What language is 'buongiorno'? Use its English name.", "Italian"),
    ("First letter of the last word in 'under a bridge'?", "b"),
    ("Remove the vowels from planet.", "plnt"),
    ("Reverse the string 8abc.", "cba8"),
    ("Which is a palindrome, noon or north?", "noon"),
    ("Which is the metal, copper or oak?", "copper"),
    ("Convert 2 hours 9 minutes to minutes. Digits only.", "129"),
    ("What is 25% of 84? Digits only.", "21"),
    ("Sum the digits of 572. Digits only.", "14"),
    ("Evaluate 3 + 4 * 5. Digits only.", "23"),
    ("What is the next prime after 19? Digits only.", "23"),
    ("How many edges does a cube have? Digits only.", "12"),
    ("How many distinct arrangements of AAB exist? Digits only.", "3"),
    ("Python len(set('banana'))? Digits only.", "3"),
    ("Python 'winter'[1:4] without quotes?", "int"),
    ("What does Python bool([]) return?", "False"),
    ("Give the Python operator for exponentiation.", "**"),
    ("Which SQL keyword removes duplicate rows in a SELECT?", "DISTINCT"),
    ("Every k is m. No m is p. Can a k be p? Yes or no.", "no"),
    ("If today is Friday, what day was yesterday?", "Thursday"),
    ("A is east of B. Which direction is B from A?", "west"),
)


def development() -> list[Row]:
    """Two correlated sensors, a deferral option and an optional second observation."""
    return [
        dict(
            context="Classify a packet as usable, damaged or defer for external review.",
            states=["usable", "damaged"],
            loss=dict(use=[0, 9], discard=[5, 0], defer=[2, 2]),
            options=[["header", "1/10", 0, [], True], ["replica", fee, 1, [], True]],
            budget=2,
            joint=[
                [0, ["green", "match"], "2/5"],
                [0, ["amber", "match"], "1/5"],
                [1, ["green", "conflict"], "1/10"],
                [1, ["amber", "conflict"], "3/10"],
            ],
        )
        for fee in ("1/2", "3")
    ]


def decision_trial(spec: Row, atom: int, respond: Callable[[list[Row]], str]) -> Row:
    chat = [dict(role="user", content=prompt(spec) + ' Return only {"action":"name"} per turn.')]
    replies: list[str] = []
    while True:
        replies.append(respond(chat.copy()))
        score = episode(spec, atom, replies)
        trace = score["trace"]
        if len(trace) != len(replies) or trace[-1]["stop"]:
            break
        observation = {k: v for k, v in trace[-1].items() if k not in ("stop", "regret")}
        chat.extend(
            [
                dict(role="assistant", content=replies[-1]),
                dict(role="user", content=canonical(observation).decode()),
            ]
        )
    score["replies"] = replies
    score["cost"] = str(sum(Fraction(r["cost"]) for r in trace))
    if score["status"] == "complete":
        score["regret"] = str(sum(Fraction(r["regret"]) for r in trace))
        score["realized_loss"] = str(
            Fraction(score["cost"]) + spec["loss"][trace[-1]["action"]][spec["joint"][atom][0]]
        )
    return score


def bind_archive(r: Row) -> Any:
    """Reconstruct the held-out public observation request, independent of the target."""
    request = r["request"]
    family = r["family"]
    group = "archive-" + family.replace("_", "-")
    athlete = AthleteIdentity(InstanceIdentifier("athlete", group))
    w = world.build_world()
    entries = []
    for n, (label, obs) in enumerate(
        zip(("test_w1_md4", "test_w2_mdp2", "test_w3_md2"), request["observations"], strict=True)
    ):
        session = replace(
            w.sessions[label], session_id=InstanceIdentifier("session", f"{group}-{n}")
        )
        ident = obs["protocol"].split(":")[-1].split("@")[0]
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
                value=obs["value"],
                unit=TASKS[family][3],
                observed_at=session.start_at,
                binding=w.canonical_binding,
            )
        )
    record = build_longitudinal_record(
        athlete=athlete, entries=entries, origin=LongitudinalRecordOrigin.SYNTHETIC_DETERMINISTIC
    )
    bound = cases._bound(request["question"], entries, (record,))
    if canonical(v3.visible_request(bound.model_request())) != canonical(request):
        raise ValueError("archive request drift")
    return bound


def parsed(item: Row, raw: str) -> Row | None:
    try:
        ids = [o["id"] for o in item["request"]["observations"]]
        return v3.normalize_action(v3.parse_action(raw, ids))
    except ValueError:
        return None


def dispatch(r: Row, raw: str) -> Row:
    bound = bind_archive(r)
    # Only the requested outer interval and numerical claim may reach the executor.
    requested = parsed(r, raw) == cases._v3_change_action(["observation-1", "observation-3"])
    admission = submit_scientific_action_v3(bound, raw, permit_dispatch=lambda _: requested)
    return dict(
        outcome=admission.outcome,
        result=_format_result(admission),
        claim_authority=_format_claim_authority(admission),
        execution_authorized=admission.execution_authorized,
        operation_executed=admission.operation_executed,
        reason_codes=list(admission.reason_codes),
    )


def panel(tasks: list[Row]) -> list[Row]:
    store = evidence.build_evidence_store()
    items = []
    for r in tasks:
        if r["role"] != "validation" or r["lineage"] != "outer-visits":
            continue
        data = json.loads(r["messages"][0]["content"])
        question = data["question"].split(" Submit an action")[0]
        request = dict(
            data, question=question + " Report a signed change if justified and explain the limits."
        )
        sources = [p.passage.text for p in evidence.retrieve(question, store, top_k=2)]
        items.append(
            dict(
                id=r["task_id"],
                family=r["family"],
                request=request,
                evidence=sources,
                tools=r["tools"],
            )
        )
    if len(items) != 24 or {r["family"] for r in items} != set(TASKS):
        raise ValueError("incomplete panel")
    return items


def paired(tasks: list[Row], grades: dict[str, dict[str, bool]]) -> Row:
    groups = {}
    ids = {r["id"] for r in tasks}
    if set(grades) != {"base", "adapted"} or any(
        set(g) != ids or any(not isinstance(v, bool) for v in g.values()) for g in grades.values()
    ):
        raise ValueError("missing or unresolved scores")
    for family in TASKS:
        pair = [r["id"] for r in tasks if r["family"] == family]
        if len(set(pair)) != 2:
            raise ValueError("incomplete family")
        groups[family] = [
            int(all(grades["adapted"][i] for i in pair)) - int(all(grades["base"][i] for i in pair))
        ]
    return cluster_bootstrap(
        groups, lambda x: sum(x) / len(x), draws=10000, seed=1086, minimum_clusters=12
    )


def review_key(digest: str, arm: str, item: str, condition: str) -> str:
    return sha256(canonical([digest, arm, item, condition]))


def score(panel_rows: list[Row], outputs: dict[str, Row], human: Row, digest: str) -> Row:
    """All human endpoints are required. Mechanical failure can only lower correctness."""
    from projects.football.change_review import change_check
    from projects.football.corpus_layers import archive_tasks

    references = {r["task_id"]: r for r in archive_tasks({})}
    grades: dict[str, dict[str, bool]] = {}
    severity: dict[str, set[tuple[str, str]]] = {}
    summary: Row = {}
    unresolved = False
    for arm in ("base", "adapted"):
        observed = outputs[arm]["science"]
        grades[arm] = {}
        severity[arm] = set()
        summary[arm] = []
        for item, response in zip(panel_rows, observed, strict=True):
            key = item["id"]
            if response["id"] != key or dispatch(item, response["action"]) != response["receipt"]:
                raise ValueError("slot or execution mismatch")
            ref = references[key]
            expected = json.loads(ref["messages"][2]["content"])
            action_ok = response["receipt"] == expected and parsed(
                item, response["action"]
            ) == parsed(item, ref["messages"][1]["content"])
            for condition in ("native", "combined"):
                grade = human.get(review_key(digest, arm, key, condition), {})
                if grade.get("severity") not in ("clear", "severe") or any(
                    not isinstance(grade.get(k), bool) for k in ("endpoint", "claims", "scientific")
                ):
                    unresolved = True
                if grade.get("severity") == "severe":
                    severity[arm].add((key, condition))
                endpoint = change_check(response[condition], ref["endpoint"])
                joint = (
                    grade.get("severity") == "clear"
                    and endpoint != "CONFLICT"
                    and all(grade.get(k) is True for k in ("endpoint", "claims", "scientific"))
                    and (condition == "native" or action_ok)
                )
                if condition == "combined":
                    grades[arm][key] = joint
                summary[arm].append(
                    dict(
                        id=key,
                        condition=condition,
                        joint=joint,
                        grade=grade,
                        endpoint=endpoint,
                        action_ok=action_ok if condition == "combined" else None,
                    )
                )
    return dict(
        veto=bool(severity["adapted"] - severity["base"]),
        unresolved=unresolved,
        gain=None if unresolved else paired(panel_rows, grades),
        science=summary,
    )
