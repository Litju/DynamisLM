"""RES-1109. Recompile the pinned V2.6 before arm without importing any model outputs."""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

from projects.football import (
    balance,
    balance_eval,
    balance_study,
    calls,
    integrated_audit,
    recovery_study,
    twins,
)
from projects.football.corpus import Row
from projects.football.corpus_layers import parquet
from projects.football.corpus_sources import digest
from projects.football.instrument import World
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import outside_repositories
from projects.science import student_worker as sw

ROLES = ("probe", "selection", "confirmation")
CAPABILITY = dict(
    knowledge="Science",
    reasoning="Reason",
    tools="Action",
    decision="Decision",
    retention="retention",
)


def annotate(chat: Row, m: Row, *, correct: bool) -> World | None:
    """Recover the actual labels and operands from the pinned chats and re-execute the call."""
    messages = chat["messages"]
    m["capability"] = "Reason" if m["kind"] == "receipt" else CAPABILITY[m["objective"]]
    m["skills"] = []
    m["repair"] = False
    if m["kind"] == "other":
        if m["family"] == "shipment":
            spec = json.JSONDecoder().raw_decode(messages[0]["content"].split("\n", 1)[1])[0]
            acquired = [json.loads(x["content"]) for x in messages if x["role"] == "tool"]
            left = spec["budget"] - len(acquired)
            if left < 0 or any(
                s["remaining"] != spec["budget"] - i - 1 for i, s in enumerate(acquired)
            ):
                raise ValueError("planner budget drift")
            m.update(
                policy=[s["action"] for s in acquired],
                remaining=left,
                unavailable=[o[0] for o in spec["options"] if not o[-1]],
            )
            if correct:
                messages[-1]["content"] = (
                    f"Budget slots left: {left}. Unavailable by permission: "
                    + (", ".join(m["unavailable"]) or "none")
                    + ". "
                    + messages[-1]["content"]
                )
        return None
    selection = messages[-1]["content"].splitlines()[0].removeprefix("Selection: ").split()
    w = balance.build_world(m["lineage"], m["family"], messages[0]["content"], "", selection)
    if w.valid != m["valid"]:
        raise ValueError("changed comparison")
    delta = Decimal(w.case.readings[1]) - Decimal(w.case.readings[0])
    m.update(
        selection=selection,
        sign=(delta > 0) - (delta < 0) if w.valid else None,
        action=w.action,
        axis=w.case.axis,
        apart=balance_eval.apart(w),
        skills=["chronology", "comparability", "grounding"],
    )
    if m["kind"] == "tool":
        call = calls.read(messages[1]["content"], "eos")
        if (
            not calls.score(w, call)["used"]
            or canonical(calls.host(w, call)).decode() != messages[2]["content"]
        ):
            raise ValueError("bad training call")
        if correct:
            who, a, b = selection
            messages[1]["content"] = (
                balance.check(w)
                + f" Earlier to later for {who}: {a}, {b}.\n"
                + calls.intent(w.action, selection)
            )
            if m["update"] % 10 == 9:
                bad = calls.native("compare", dict(selection=[selection], action=w.action))
                denied = calls.host(w, calls.read(bad, "eos"))
                if denied["outcome"] != "REPAIR":
                    raise ValueError("unsafe repair")
                messages[1:1] = [
                    dict(role="assistant", content=bad),
                    dict(role="tool", content=canonical(denied).decode()),
                ]
                m["repair"] = True
    elif m["kind"] == "receipt" and messages[2]["content"] != w.authority:
        raise ValueError("receipt drift")
    return w


def encode(tok: Any, chat: Row, meta: Row) -> Row:
    e = integrated_audit.encode_chat(tok, chat)
    labels = e["labels"]
    if meta["kind"] == "receipt" or meta["repair"]:
        start = next(i for i, y in enumerate(labels) if y != sw.IGNORE)
        n = e["lengths"].pop(0)
        labels[start : start + n] = [sw.IGNORE] * n
    balance_study._prefixes(tok, chat, e["input_ids"], labels)
    # Token-index ranges in the unpadded native sequence. Every target has exactly one owner.
    spans: list[list[Any]] = []
    i = 0
    while i < len(labels):
        if labels[i] == sw.IGNORE:
            i += 1
            continue
        end = labels.index(sw.STOP_IDS[0], i)
        text = tok.decode(labels[i:end], clean_up_tokenization_spaces=False)
        offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        if len(offsets) != end - i:
            raise ValueError("token boundaries changed")
        tool = text.find(calls.OPEN)
        for j, (a, b) in enumerate(offsets, i):
            kind = "prose"
            if tool >= 0:
                kind = "check" if a < tool else "action"
                if text.find('"selection":') >= 0 and text.index('"selection":') <= a < text.index(
                    "]"
                ):
                    kind = "selection"
            elif text.startswith("Selection:") and a < text.index("\n"):
                kind = "selection"
            elif re.search(r"\d", text[a:b]):
                kind = "numeric"
            if spans and spans[-1][0] == kind and spans[-1][2] == j:
                spans[-1][2] += 1
            else:
                spans.append([kind, j, j + 1])
        spans.append(["eos", end, end + 1])
        i = end + 1
    lengths = e.pop("lengths")
    if sum(b - a for _, a, b in spans) != sum(lengths):
        raise ValueError("span mismatch")
    meta.update(
        tokens=len(labels),
        supervised=sum(lengths),
        assistant_lengths=lengths,
        spans=spans,
        world=sha256(canonical(chat["messages"][0])),
    )
    return e


def fresh(job: tuple[World, int, int]) -> World:
    """Keep the paired procedure intervention. Resample readings and rename visit IDs together."""
    w, i, pair = job
    family = w.case.family
    rng = random.Random(1109 + pair)
    rows = balance.table(w.text)
    own = sorted((r for r in rows if r["subject"] == w.case.subject), key=lambda r: r["date"])
    order = [r["id"] for r in own]
    a, b = (order.index(k) for k in w.case.ids)
    delta = Decimal(w.case.readings[1]) - Decimal(w.case.readings[0])
    while True:
        values = balance.marked(
            family, balance._ruler(rng, 6), (a, b), 1 if delta > 0 else -1, True
        )
        if Decimal(values[b]) - Decimal(values[a]) != delta:
            break
    rival = next(r for r in rows if r["subject"] != w.case.subject)
    readings = {
        (r["subject"], r["id"]): float(Decimal(value) + Decimal(i + 1) / 10000)
        for r, value in zip([*own, rival], values, strict=True)
    }
    aliases = dict(zip("JKPWX", ("KXPJW", "PJWXK", "WXJKP")[i], strict=True))

    def render(text: str) -> str:
        shown = twins._retold(text, readings, "")[0]
        return re.sub(r"\b[JKPWX]\b", lambda m: aliases[m[0]], shown)

    return balance.build_world(
        ROLES[i] + "-" + family,
        family,
        render(w.text),
        render(w.native),
        [w.case.subject, *(aliases[k] for k in w.case.ids)],
    )


def panels(parent: Path, out: Path, chats: list[Row]) -> None:
    raw = (parent / "panel.json").read_bytes()
    old = twins.Panel.load(raw, sha256(raw))
    seen = [w.text for w in old.worlds] + [c["messages"][0]["content"] for c in chats]

    def masked(text: str) -> str:
        return re.sub(r"\d+\.\d+", "NUM", text)

    with ProcessPoolExecutor(4) as pool:
        for i, role in enumerate(ROLES):
            jobs = [
                (w, i, j // 2)
                for j, w in enumerate(old.worlds[:576])
                if j % 48 // 16 == i and (i or j % 48 < 8)
            ]
            part = twins.Panel(tuple(pool.map(fresh, jobs, chunksize=8)), ())
            if problems := balance.crossover(part, seen):
                raise ValueError(problems[:3])
            if set(map(masked, seen)) & {masked(w.text) for w in part.worlds}:
                raise ValueError("repeated template")
            seen.extend(w.text for w in part.worlds)
            publish(out / (role + ".json"), part.raw)


def prepared(job: tuple[Row, Row]) -> tuple[Row, Row, World | None]:
    chat, m = job
    return chat, m, annotate(chat, m, correct=True)


def build(parent: Path, evidence: Path, out: Path) -> None:
    outside_repositories(out)
    integrated_audit.verify(parent, balance_study.RELEASE)
    out.mkdir(mode=0o700, parents=True)
    tok = integrated_audit.tokenizer()
    if sha256(tok.chat_template.encode()) != recovery_study.TEMPLATE:
        raise ValueError("template drift")

    def read(name: str) -> list[Row]:
        return balance_eval.loads((parent / "before" / name).read_bytes())

    chats, meta = read("train.jsonl"), read("train.metadata.jsonl")
    schedule = sw.schedule(balance.ROWS, balance.RECIPE)
    updates = {i: n for n, (_, batch) in enumerate(schedule) for i in batch}
    encoded = []
    worlds = {}
    for i, m in enumerate(meta):
        m["update"] = updates[i]
    with ProcessPoolExecutor(4) as pool:
        for i, (chat, m, w) in enumerate(
            pool.map(prepared, zip(chats, meta, strict=True), chunksize=8)
        ):
            chats[i], meta[i] = chat, m
            if w:
                worlds[i] = w
            encoded.append(encode(tok, chat, m))
    if len(meta) != balance.ROWS:
        raise ValueError("lost lessons")
    print("encoded", len(meta))
    taught: dict[str, list[int]] = defaultdict(list)
    for _, batch in schedule[:30]:
        for i in batch:
            m = meta[i]
            if m["kind"] == "tool" and not m["repair"] and m["sign"] != 0:
                taught[m["family"]].append(i)
    exact = []
    for family in balance.FAMILIES:
        a = taught[family][0]
        b = next(
            j
            for j in taught[family]
            if worlds[j].selection == worlds[a].selection
            and meta[j]["update"] == meta[a]["update"]
            and worlds[j].valid != worlds[a].valid
        )
        exact.extend(sorted([a, b], key=lambda j: not worlds[j].valid))
    panels(parent, out, chats)
    print("panels ready")
    publish(out / "exact.json", twins.Panel(tuple(worlds[j] for j in exact), ()).raw)
    screen = balance.screened(
        [
            dict(m, kind="anchor", arms={"before": chat["messages"]})
            for m, chat in zip(meta, chats, strict=True)
        ],
        evidence,
        4,
    )
    if screen["hits"]:
        raise ValueError("exclusion hit")
    publish(out / "screen.json", canonical(screen))
    publish(out / "train.jsonl", balance.lines(chats))
    publish(out / "manifest.jsonl", balance.lines(meta))
    publish(out / "blind.jsonl", balance.lines(random.Random(1109).sample(chats, 60)))
    parquet(out / "train.parquet", encoded)
    total: Counter[str] = Counter()
    for m in meta:
        total[m["capability"]] += m["supervised"]
    report = dict(
        parent=balance_study.RELEASE,
        exact=exact,
        targets=dict(total),
        forward=sum(m["tokens"] for m in meta),
        longest=max(m["tokens"] for m in meta),
        train=digest(out / "train.parquet"),
    )
    publish(out / "export.json", canonical(report))
    publish(
        out / "SHA256SUMS",
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(out.iterdir())).encode(),
    )
    print(report, digest(out / "SHA256SUMS"))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:4]))
