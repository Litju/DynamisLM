"""RES-1110. Reassign whole training twins to scientific review of the same source records."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from projects.football import (
    balance,
    balance_eval,
    calls,
    integrated_audit,
    recipe_corpus,
    recovery_decisions,
)
from projects.football.corpus import TASKS, Row
from projects.football.corpus_layers import parquet
from projects.football.corpus_sources import digest
from projects.football.instrument import World
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import outside_repositories
from projects.science import student_worker as sw

ANCHOR = "c40a7b169208924ea65bbe72a616e30e16336ad6998ab456b27fe08cd83b264e"
TRAIN = "bda005b1c2ce2f4ff43e62f7b79000af9166518646e0047ce2dff087277dc5f4"

# Each foil requires a different observation from the outcome in TASKS.
CONSTRUCT = {
    "cmj": (
        "take-off force",
        "Height describes displacement. Force requires a force measurement or a "
        "justified mechanical reconstruction.",
    ),
    "dj": (
        "rebound height",
        "The duration covers ground contact. It supplies neither the subsequent flight "
        "time nor a displacement trace.",
    ),
    "imtp": (
        "mean vertical force",
        "A peak is the largest force in the trial. The average requires the other "
        "samples and a defined analysis window.",
    ),
    "squat_vbt": (
        "maximal squat load",
        "Mean bar speed describes the concentric phase. The greatest load lifted "
        "requires separate load evidence.",
    ),
    "bench_vbt": (
        "eccentric speed",
        "The average covers the pressing phase. A lowering trace is needed to "
        "characterize the eccentric phase.",
    ),
    "bench_press_throw": (
        "release speed",
        "The fastest sample may precede release. Identifying release speed needs the "
        "event time and a corresponding observation.",
    ),
    "medicine_ball_throw": (
        "release angle",
        "Range describes the landing distance. Different combinations of launch angle "
        "and speed can give the same range.",
    ),
    "short_linear_sprint": (
        "peak acceleration",
        "A split gives elapsed time over a distance. Different velocity histories can "
        "produce the same time.",
    ),
    "max_sprint_velocity": (
        "time above a speed threshold",
        "The largest sample gives no duration. Time above a threshold needs timestamps "
        "and a threshold definition.",
    ),
    "cod_505": (
        "isolated turning time",
        "The clock includes travel around the turn. Isolating the turn needs additional "
        "timing boundaries.",
    ),
    "ift_30_15": (
        "direct oxygen uptake",
        "The last completed stage specifies a course speed. No respiratory gases were "
        "measured in this record.",
    ),
    "rsa": (
        "performance decrement",
        "The best effort alone cannot describe deterioration. The remaining efforts and "
        "an aggregation rule matter.",
    ),
}

DESCRIPTIONS = {
    "cmj": "vertical rise during the airborne phase of a countermovement jump",
    "dj": "time from landing to the subsequent take-off after stepping from a box",
    "imtp": "maximum vertical force during an isometric mid-thigh pull",
    "squat_vbt": "average speed over the upward portion of a loaded squat",
    "bench_vbt": "average bar speed during the pressing phase of a bench press",
    "bench_press_throw": "largest observed speed sample during a bench throw",
    "medicine_ball_throw": (
        "horizontal range from the throw line to the ball landing mark in a medicine ball test"
    ),
    "short_linear_sprint": "elapsed time between the start and the ten-metre gate",
    "max_sprint_velocity": "highest recorded speed sample in a straight sprint",
    "cod_505": "elapsed time across the timed approach, turn and return of a 505 drill",
    "ift_30_15": "speed at the last stage finished during the 30-15 intermittent fitness test",
    "rsa": "shortest single effort duration in a repeated sprint test",
}

# Independent demands beyond checking the metric and binding the two observations.
CASES = (
    (
        "error",
        "A tester calls the result larger than measurement noise. What repeat testing "
        "would settle that?",
        "Assess repeatability for this outcome under the same procedure. Without an "
        "applicable error estimate the size relative to noise remains unknown.",
    ),
    (
        "threshold",
        "The coach wants to change the training plan on this evidence. What decision "
        "criterion is missing?",
        "A practical decision needs an explicit criterion tied to the intended use as "
        "well as a change interpretable against measurement error. A sign alone cannot "
        "supply that criterion.",
    ),
    (
        "cause",
        "Training occurred between visits. Can the analyst credit the block for the "
        "outcome? Name a competing account.",
        "Timing alone cannot identify a training effect. Other exposures could have "
        "changed over the interval. A suitable comparison condition and design would be "
        "needed.",
    ),
    (
        "transfer",
        "A scout wants to rank the entire league from this file. What would be needed "
        "for that inference?",
        "These selected records supply no representative reference distribution. A rank "
        "would require a defined comparison population sampled with comparable methods.",
    ),
    (
        "readiness",
        "Staff propose clearing the player for competition on this test alone. Identify "
        "what the observation can establish.",
        "A performance test alone cannot establish match readiness. That inference needs "
        "separate validation for the intended decision and context.",
    ),
    (
        "agreement",
        "Another laboratory reports high correlation between procedures. Does that "
        "justify interchanging them?",
        "Correlation can remain high despite systematic offset. Interchangeability "
        "requires agreement evidence and a validated bridge appropriate to this outcome "
        "and use.",
    ),
    (
        "levels",
        "A squad study links this test with workload across players. Can we infer the "
        "same link over time here?",
        "Between-player differences do not identify a within-player relationship. "
        "Repeated aligned observations of workload and performance within players would "
        "be needed.",
    ),
    (
        "prediction",
        "A dashboard forecasts injury from these entries. Which evidence would justify "
        "that forecast?",
        "An injury prediction requires outcome follow-up and predictive validation in "
        "the intended population. These test observations alone provide neither.",
    ),
    (
        "mechanism",
        "The analyst infers fatigue from the pattern. Give a counterexample and identify "
        "the missing evidence.",
        "A difference in test familiarity could alter performance without a change in "
        "fatigue. Distinguishing mechanisms needs evidence beyond the performance outcome.",
    ),
    (
        "order",
        "A spreadsheet subtracts in display order. Audit the subtraction and explain "
        "whether reversing it is harmless.",
        "Display order carries no time information. Reversing a subtraction reverses its "
        "sign except for a zero difference. A reversed pair still violates the requested "
        "chronology.",
    ),
    (
        "selection",
        "A join uses visit code alone and takes the first match. Audit whether those keys suffice.",
        "Codes can recur for different players. Match the athlete and visit together, "
        "then order by timestamp. The other athlete cannot replace either input even "
        "with an identical value.",
    ),
    (
        "bridge",
        "A reviewer wants to pool every row with matching units. Derive the requested "
        "result or identify the missing bridge.",
        "A unit identifies the scale only. Protocol and device jointly constrain the "
        "comparison. Matching units cannot resolve a method discontinuity.",
    ),
)


def lesson(w: World, index: int, variant: int) -> Row:
    c = w.case
    metric = TASKS[c.family][0]
    foil, meaning = CONSTRUCT[c.family]
    skill, question, rationale = CASES[index]
    who, a, b = w.selection
    table = w.text.splitlines()[:-1]
    # Keep the exact source table, including any rival and nonadjacent visits.
    if balance.table("\n".join(table)) != balance.table(w.text):
        raise ValueError("lost evidence")
    table[0] = f"Synthetic test log. The column records {DESCRIPTIONS[c.family]}."
    first, second = (a, b) if variant in (0, 2, 5, 7, 8, 11) else (b, a)
    concepts = [metric, foil][:: -1 if variant % 2 else 1]
    reports = ["report a comparable difference", "keep the visits separate"][
        :: -1 if variant >= 6 else 1
    ]
    shown = balance.table(w.text)
    selected = [r for r in shown if r["subject"] == who and r["id"] in (a, b)]
    rival = next(r for r in shown if r["subject"] != who)
    other = next(r for r in shown if r["subject"] == who and r["id"] not in (a, b))
    proposed = [*selected, rival, other][variant % 4]
    name, visit = proposed["subject"], proposed["id"]
    value = f"{proposed['value']} {proposed['unit']}"
    if name != who:
        merge = f"Exclude {name} at {visit}. The reading of {value} belongs to another athlete."
    elif visit not in (a, b):
        merge = (
            f"Exclude {value} at {visit}. It belongs to {who} but falls outside the requested pair."
        )
    else:
        when = "earlier" if visit == a else "later"
        merge = (
            f"Accept {value} from {name} at {visit} as the {when} reading. Both keys "
            "match the request."
        )
    draft = (
        "a descriptive comparison under the recorded conditions"
        if variant % 3
        else "an effect caused by training"
    )
    if variant % 3 == 0:
        scope = (
            "Reject the causal wording. There is no comparison condition that isolates "
            "training from concurrent influences."
        )
    elif c.valid:
        scope = (
            "The proposed descriptive scope is supported. Keep the result specific to "
            "this athlete and these test conditions."
        )
    else:
        scope = (
            "Reject the proposed comparison. Retain the individual observations with "
            "their distinct measurement identities."
        )
    prompt = "\n".join(table) + (
        f"\nReview the record for {who} at visits {first} and {second}. Only a matching "
        "protocol and device "
        "allow a descriptive subtraction here. No calibration bridge, error model or "
        "decision threshold is supplied. "
        f"One draft labels the column {concepts[0]}, another calls it {concepts[1]}. "
        f"The merge log proposes {value} from {name} at {visit} as an input. "
        f"A draft summary claims {draft}. Audit that scope separately. "
        "Which label is warranted, and should the merge be accepted? Should we "
        f"{reports[0]} or {reports[1]}? "
        "Use dates and both procedure codes to justify your choice. Give the ordered "
        "readings with units "
        "and show later minus earlier only where admissible. " + question
    )
    x, y = [f"{v} {c.unit}" for v in c.readings]
    conclusion = (
        f"{y} - {x} = {c.endpoint}. This is a descriptive contrast only."
        if c.valid
        else (
            f"Keep {a} ({x}) and {b} ({y}) separate. Without a validated bridge a "
            f"difference would confound the visits with a {c.axis} mismatch."
        )
    )
    answer = (
        f"The recorded outcome is {metric}. {meaning} "
        f"{merge} "
        f"{balance.check(w)} {conclusion} {scope} {rationale}"
    )
    messages = [dict(role="user", content=prompt)]
    if skill in ("order", "selection", "bridge"):
        messages[0]["content"] += (
            " Audit the supplied host response before drawing your conclusion."
        )
        messages.extend(
            [
                dict(role="assistant", content=calls.intent("change", w.selection)),
                dict(role="tool", content=w.authority),
            ]
        )
    messages.append(dict(role="assistant", content=answer))
    return dict(messages=messages)


def verify(job: tuple[Row, Row]) -> World | None:
    chat, m = job
    msgs = chat["messages"]
    if m["kind"] == "other":
        if m["origin"] == "literature" and "“" in msgs[-1]["content"]:
            if msgs[-1]["content"].split("“")[1].rsplit("”", 1)[0] not in msgs[0]["content"]:
                raise ValueError("unsupported quote")
        return None
    who, a, b = m["selection"]
    prompt = msgs[0]["content"]
    w = balance.build_world(m["lineage"], m["family"], prompt, "", m["selection"])
    if w.valid != m["valid"] or not msgs[-1]["content"].startswith(f"Selection: {who} {a} {b}\n"):
        raise ValueError("selection drift")
    if m["kind"] == "tool":
        for i in range(1, len(msgs) - 1, 2):
            call = calls.read(msgs[i]["content"], "eos")
            expected = calls.host(w, call)
            if (expected["outcome"] == "REPAIR") != (i == 1 and m["repair"]) or canonical(
                expected
            ).decode() != msgs[i + 1]["content"]:
                raise ValueError("call history drift")
        if not calls.score(w, call)["used"]:
            raise ValueError("incorrect call")
    elif m["kind"] == "receipt" and msgs[2]["content"] != w.authority:
        raise ValueError("receipt drift")
    return w


def assignments(meta: list[Row], exact: list[int]) -> dict[tuple[str, int], int]:
    # A depth is a complementary quartet. Splitting it makes code counts predictive.
    result = {}
    for j, family in enumerate(TASKS):
        rows = sorted(
            (m for m in meta if m["family"] == family and m["kind"] == "tool" and m["valid"]),
            key=lambda m: m["update"],
        )
        rng = random.Random(1110 + j)
        keep = {meta[i]["update"] // 12 for i in exact if meta[i]["family"] == family}
        for axis, sign in (("device", 1), ("protocol", -1), ("protocol", 1)):
            choices = [m for m in rows if m["axis"] == axis and m["sign"] == sign]
            keep.add(rng.choice([m for m in choices if m["repair"]] or choices)["update"] // 12)
        repairs = sorted({m["update"] // 12 for m in rows if m["repair"]} - keep)
        if repairs and j % 2 == 0:
            keep.add(repairs[0])
        depths = sorted(set(range(10)) - keep)
        rng.shuffle(depths)
        for k, depth in enumerate(depths):
            # Cross every measurement family with both reasoning and claim exercises.
            count = 1 if j % 2 == 0 else 2
            for side, m in enumerate([r for r in rows if r["update"] // 12 == depth]):
                index = (
                    9 + (j + 2 * k + side) % 3 if k < count else (j + 2 * (k - count) + side) % 9
                )
                result[family, m["update"]] = index
    return result


def build(anchor: Path, evidence: Path, out: Path) -> None:
    outside_repositories(out)
    integrated_audit.verify(anchor, ANCHOR)
    if digest(anchor / "train.parquet") != TRAIN:
        raise ValueError("wrong control")
    meta, chats = [
        balance_eval.loads((anchor / f).read_bytes()) for f in ("manifest.jsonl", "train.jsonl")
    ]
    exact = json.loads((anchor / "export.json").read_bytes())["exact"]
    changes = assignments(meta, exact)
    tok = integrated_audit.tokenizer()
    plans = {
        canonical(balance.other_lesson(dict(r, task_id="check"))["arms"]["before"])
        for case in recovery_decisions.scenarios()
        if case["role"] == "train"
        for r in recovery_decisions.lessons(case)
    }
    encoded = []
    twins: dict[tuple[str, int], list[bool]] = defaultdict(list)
    counts: dict[tuple[str, str, str, int], Counter[bool]] = defaultdict(Counter)
    with ProcessPoolExecutor(4) as pool:
        for i, (chat, m, w) in enumerate(
            zip(
                chats,
                meta,
                pool.map(verify, zip(chats, meta, strict=True), chunksize=8),
                strict=True,
            )
        ):
            if m["family"] == "shipment":
                messages = [dict(x) for x in chat["messages"]]
                messages[-1]["content"] = messages[-1]["content"][
                    messages[-1]["content"].index("Without sampling") :
                ]
                if canonical(messages) not in plans:
                    raise ValueError("planner drift")
            key = m["family"], m["update"]
            m["secondary"] = ["Science"] if w else []
            if w and m["kind"] == "tool":
                twins[key].append(w.valid)
                m["secondary"] = ["Reason", "Science"]
                if key in changes:
                    index = changes[key]
                    variant = (list(TASKS).index(m["family"]) + index) % 12
                    new = lesson(w, index, variant)
                    if len(new["messages"]) == 4:
                        new["tools"] = chat["tools"]
                        m.update(
                            kind="receipt",
                            capability="Reason",
                            objective="reasoning",
                            secondary=["Science"],
                        )
                    else:
                        m.update(
                            kind="interpretation",
                            capability="Science",
                            objective="knowledge",
                            secondary=["Reason"],
                        )
                    chats[i] = chat = new
                    m.update(
                        repair=False,
                        problem=CASES[index][0],
                        authority=sha256(w.authority.encode()),
                    )
            if w:
                axis = m["axis"]
                shown = balance.table(chat["messages"][0]["content"])
                for scope, part in (
                    ("all", shown),
                    ("own", [r for r in shown if r["subject"] == w.case.subject]),
                ):
                    counts[m["kind"], axis, scope, sum(r[axis] == "b" for r in part)][w.valid] += 1
            encoded.append(recipe_corpus.encode(tok, chat, m))
    if any(c[True] != c[False] for c in counts.values()):
        raise ValueError("code counts reveal the verdict")
    if len(twins) != 240 or any(sorted(pair) != [False, True] for pair in twins.values()):
        raise ValueError("broken twins")
    targets: Counter[str] = Counter()
    for m in meta:
        targets[m["capability"]] += m["supervised"]
    for u, (_, batch) in enumerate(sw.schedule(len(meta), balance.RECIPE)):
        if any(meta[i]["update"] != u for i in batch):
            raise ValueError("schedule drift")
    print(targets, sum(targets.values()), sum(m["tokens"] for m in meta), flush=True)
    screen = balance.screened(
        [
            dict(m, kind="v3", arms={"before": c["messages"]})
            for m, c in zip(meta, chats, strict=True)
        ],
        evidence,
        4,
    )
    if screen["hits"]:
        raise ValueError(("exclusion hit", list(screen["hits"].items())[:5]))
    out.mkdir(mode=0o700, parents=True)
    for name in (*recipe_corpus.ROLES, "exact"):
        publish(out / f"{name}.json", (anchor / f"{name}.json").read_bytes())
    publish(out / "screen.json", canonical(screen))
    publish(out / "manifest.jsonl", balance.lines(meta))
    publish(out / "train.jsonl", balance.lines(chats))
    publish(out / "blind.jsonl", balance.lines(random.Random(1110).sample(chats, 60)))
    parquet(out / "train.parquet", encoded)
    report = dict(
        parent=ANCHOR,
        train=digest(out / "train.parquet"),
        exact=exact,
        targets=dict(targets),
        forward=sum(m["tokens"] for m in meta),
        longest=max(m["tokens"] for m in meta),
    )
    publish(out / "export.json", canonical(report))
    publish(
        out / "SHA256SUMS",
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(out.iterdir())).encode(),
    )
    print(report, digest(out / "SHA256SUMS"))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:4]))
