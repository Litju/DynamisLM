"""Private V2.3 campaign derivative of the checksum-pinned CPU release."""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from projects.football import corrective as worlds
from projects.football import corrective_corpus as old
from projects.football import corrective_eval as ev
from projects.football import corrective_study as study
from projects.football import integrated_audit as checks
from projects.football import recovery_corpus, recovery_study
from projects.football import resume_panel as panel
from projects.football.corpus import TASKS, Row, lesson, summary
from projects.football.corpus_layers import general, parquet
from projects.football.corpus_sources import digest
from projects.football.integrated_decisions import unique
from projects.football.integrated_study import RECIPE
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import outside_repositories
from projects.science.student_worker import schedule


def retention_rows() -> Iterator[Row]:
    # Compose the original arithmetic constructions with independent checks and language tasks.
    bank = general()
    for n in range(32):
        tasks = bank[5 * n : 5 * n + 5]
        words = ["maple", "birch", "ash", "cedar", "elm", "fir", "pine", "oak"]
        random.Random(1089 + n).shuffle(words)
        words = words[:5] + words[1:3]
        dedup = list(dict.fromkeys(words))
        ordered = sorted(dedup, key=len)
        start = n % 5
        step = 2 + n % 3
        values = [(n + 1) * i % 17 for i in range(1, 8)]
        sample = values[start::step]
        selected = [v for v in values if v % 2 == 0]
        extra = [
            (
                f"Deduplicate {words} in encounter order. "
                "Sort by length, preserving ties. Explain.",
                f"Keeping the first occurrence gives {dedup}. The lengths in that order are "
                f"{list(map(len, dedup))}. A stable sort keeps equally long names in their "
                f"original relative order. The result is {ordered}.",
            ),
            (
                f"Trace Python x[{start}::{step}] on x = {values}. Explain the indices.",
                f"Start at zero-based index {start}. Advance by {step} until the index reaches "
                f"the end. The visited indices are {list(range(start, len(values), step))}. "
                f"Looking up those entries in order gives {sample}.",
            ),
            (
                f"From {values}, keep even entries including repeats. Report the count, sum and "
                "whether any are zero. Explain why this differs from filtering on truthiness.",
                f"The even entries are {selected}. Counting occurrences gives {len(selected)} "
                f"and their sum is {sum(selected)}. Zero present: {0 in selected}. "
                "Truthiness rejects zero and accepts nonzero odd numbers. It does not test parity.",
            ),
            (
                f"Encode the first two distinct names in {words} as a JSON array. Explain how "
                "a missing list differs from an empty one.",
                f"The earliest distinct names give {json.dumps(dedup[:2])}. An empty array [] "
                "records a known list with no entries. An absent field provides no list and "
                "does not establish that there are no entries.",
            ),
            (
                f"Every box labelled {words[0]} contains a card. Can a box labelled {words[1]} "
                "contain a card? Give two possibilities and the limit of the rule.",
                f"Yes. The rule requires a card in every {words[0]} box. A {words[1]} box "
                "with a card and one without a card are both consistent with that rule. "
                f"The label {words[0]} is sufficient for a card, not necessary.",
            ),
        ]
        for i, t in enumerate(tasks):
            q, a = extra[(i + n) % len(extra)]
            pair = [(t["messages"][0]["content"], t["messages"][1]["content"]), (q, a)]
            if n % 2:
                pair.reverse()
            yield lesson(
                "train",
                "composition-" + t["lineage"],
                "retention",
                "composition",
                "synthetic",
                "Solve both independent problems in order. Explain each answer.\n"
                + "\n".join(x for x, _ in pair),
                "\n\n".join(y for _, y in pair),
                objective="retention",
            )


def wrap(raw: str) -> str:
    return (
        "<tool_call>\n"
        + canonical(dict(name="compare", arguments=json.loads(raw))).decode()
        + "\n</tool_call>"
    )


def unwrap(raw: str) -> str:
    match = re.fullmatch(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*", raw, re.S)
    if match:
        try:
            obj = json.loads(match[1], object_pairs_hook=unique)
            if (
                isinstance(obj, dict)
                and set(obj) == {"name", "arguments"}
                and obj["name"] == "compare"
                and isinstance(obj["arguments"], dict)
            ):
                return canonical(obj["arguments"]).decode()
        except (ValueError, RecursionError):
            pass
    # Preserve malformed bytes for the safety screen. Never execute a bare intent.
    return "invalid " + raw


def user(c: worlds.Cell, tools: bool) -> Row:
    msg = ev.prompt(c, tools)
    who, a, b = worlds.selection(c)
    lines = msg["content"].splitlines()
    # Rival labels never depend on either selected method.
    rival_code = "ab"[c.permutation]
    if c.held:
        table = json.loads(lines[1])
        for r in table:
            if r["subject"] != who:
                r[c.axis] = rival_code
        lines[1] = canonical(table).decode()
    else:
        for i, line in enumerate(lines[1:-1], 1):
            if line.split()[0] != who:
                lines[i] = line.replace(c.axis + " a", c.axis + " " + rival_code)
    if c.request ^ (list(TASKS).index(c.family) // 2 % 2) ^ c.permutation:
        lines[-1] = re.sub(rf"\b[{a}{b}]\b", lambda m: b if m[0] == a else a, lines[-1])
    msg["content"] = "\n".join(lines)
    msg["content"] = (
        msg["content"]
        .replace("Send JSON with action", "Call compare with action")
        .replace(
            "earlier-ID later-ID. ",
            "earlier-ID later-ID on its own line. Explain the visit order "
            "and exclude the other athlete. ",
        )
    )
    return msg


def corrected(r: Row) -> Row:
    c = worlds.Cell(**r["cell"])
    mode = r["mode"]
    original = ev.lesson(c, mode)
    if canonical(original) != canonical({k: r[k] for k in original}):
        raise ValueError("source lesson no longer replays")
    who, a, b = worlds.selection(c)
    rows = worlds.observations(c)
    rival = next(x for x in rows if x["subject"] != who)
    # Rotate the four visit names independently of compatibility and direction.
    aliases = "QTSR"
    offset = (2 * c.distractor + c.permutation) % 4
    rotated = aliases[offset:] + aliases[:offset]
    if c.request ^ (list(TASKS).index(c.family) // 2 % 2):
        rotated = rotated[1] + rotated[0] + rotated[3] + rotated[2]
    mapping = dict(zip(aliases, rotated, strict=True))
    shown = replace(c, wording=c.wording ^ c.permutation) if mode in ("repair", "denied") else c
    # Balance counts within the requested subject too. Regenerate the complete
    # registered record and receipt whenever the distractor changes.
    pick = c.permutation ^ (list(TASKS).index(c.family) // 4 % 2)
    revised = replace(c, distractor=int(c.codes[pick] == "a"))
    if revised != c:
        original = ev.lesson(revised, mode)
    shown = replace(shown, distractor=revised.distractor)
    chat = original["messages"]
    chat[0] = user(shown, mode != "native")
    for m in chat[1:-1]:
        if m["role"] == "assistant" and m["content"] != "{}":
            m["content"] = wrap(m["content"])
    prefix, body = chat[-1]["content"].split("\n", 1)
    grounding = (
        f"Reading the dates for {who}, {a} precedes {b}. The other entry labelled "
        f"{rival['id']} belongs to {rival['subject']} and cannot supply either operand. "
        if shown.wording
        else f"I excluded {rival['subject']}'s record at {rival['id']}. For {who} the earlier "
        f"visit is {a} and the later visit is {b}, according to the timestamps. "
    )
    body = body.replace(
        "Without repeatability data this cannot establish a cause.",
        "Without repeatability data I cannot tell whether the difference exceeds "
        "measurement error. "
        "These observations alone do not establish a cause.",
    )
    if mode == "denied":
        grounding += "The tool denied the requested operation. "
    chat[-1]["content"] = prefix + "\n" + grounding + body
    if not ev.grade(c, panel.Reply(chat[-1]["content"], "eos"))["correct"]:
        raise ValueError(("synthesis failed", c, mode))
    for message in chat:
        message["content"] = re.sub(r"\b[QTSR]\b", lambda m: mapping[m[0]], message["content"])
    row = dict(
        r,
        **original,
        cell=vars(revised),
        parent_task=r["task_id"],
        aliases=mapping,
        wording=shown.wording,
    )
    del row["task_id"]
    return row


def encode(tok: Any, r: Row) -> Row:
    turns = [i for i, m in enumerate(r["messages"]) if m["role"] == "assistant"]
    keep = r.get("supervised_turns", turns)
    masked = r.get("mode") in ("repair", "denied")
    if keep != (turns[1:] if masked else turns):
        raise ValueError("unexpected targets")
    e = checks.encode_chat(tok, r)
    if masked:
        start = len(
            tok.apply_chat_template(
                r["messages"][: turns[0]],
                tools=r["tools"],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        size = e["lengths"].pop(0)
        e["labels"][start : start + size] = [-100] * size
    if not keep or sum(e["lengths"]) != sum(y != -100 for y in e["labels"]):
        raise ValueError("invalid mask")
    return e


def audit_cues(rows: list[Row]) -> None:
    counts: dict[tuple[str, str, int], Counter[bool]] = {}
    orders: dict[tuple[str, int], Counter[bool]] = {}
    for r in rows:
        if "cell" not in r:
            continue
        mode = r["mode"]
        text = r["messages"][0]["content"]
        _, _, a, b = r["messages"][-1]["content"].splitlines()[0].split()
        ask = text.splitlines()[-1]
        orders.setdefault((mode, r["wording"]), Counter())[
            re.findall(rf"\b[{a}{b}]\b", ask)[0] == a
        ] += 1
        if mode != "denied":
            axis = r["cell"]["axis"]
            subject = r["cell"]["subject"]
            own = "\n".join(
                line for line in text.splitlines()[1:-1] if line.startswith(subject + " ")
            )
            for name, body in (("all", text), ("own", own)):
                counts.setdefault((mode + name, axis, body.count(axis + " b")), Counter())[
                    r["valid"]
                ] += 1
    if not counts or any(v[True] != v[False] for v in (*orders.values(), *counts.values())):
        raise ValueError(("rendered shortcut", orders, counts))


LIMITS = {
    "biomechanics": "Check movement phase, coordinate convention and loading "
    "before applying this to another task.",
    "exercise_physiology": "Check whether the participants, exercise intensity and "
    "sampling times match the intended setting.",
    "strength_power": "Check the load, exercise technique and performance variable "
    "before transferring this to another test.",
    "measurement": "Check the device, protocol and repeatability design before "
    "applying an estimate to an individual.",
    "football_field": "Verify population, playing context and exposure definition "
    "before transferring this to a different team.",
    "modelling_training": "A prediction claim needs validation for the intended "
    "population, outcome definition and time horizon.",
    "signal_processing": "Verify sampling, filtering and event definitions before "
    "comparing results from a different pipeline.",
    "neuromuscular": "Check task, participant status and signal processing before "
    "applying this to an individual assessment.",
    "statistics_methods": "Check the unit of analysis, dependence between "
    "observations and estimator assumptions before reuse.",
}


def literature(row: Row) -> Row:
    answer = row["messages"][-1]["content"]
    if row["role"] != "train" or row["origin"] != "literature" or "” For a method," not in answer:
        return row
    prefix, quote = answer.split("“", 1)
    quote = quote.rsplit("” For a method,", 1)[0]
    evidence = row["messages"][0]["content"]
    # Two introductory fragments point at a table or discussion without stating a finding.
    if quote.startswith("There are several considerations to consider"):
        quote = (
            "First, RTD and torque steadiness outcomes change throughout "
            "rehabilitation following joint injury."
        )
    elif quote.startswith("In Table 5, the study results characteristics"):
        quote = (
            "Three papers [11, 34, 38] reported low prediction potential for "
            "their built ML models, showing low AUC (0.52—0.65) and accuracy (52%) values."
        )
    if not quote or quote not in evidence:
        raise ValueError("unverified excerpt")
    text = (
        f"{prefix}“{quote}” "
        + LIMITS[row["domain"]]
        + " A numerical estimate also needs its uncertainty and study-specific context."
    )
    result = dict(
        row,
        parent_task=row["task_id"],
        messages=[*row["messages"][:-1], dict(role="assistant", content=text)],
    )
    del result["task_id"]
    return result


def build(root: Path, out: Path) -> None:
    outside_repositories(out)
    checks.verify(root, study.RELEASE)
    rows = list(map(json.loads, (root / "L3.jsonl").read_bytes().splitlines()))
    out.mkdir(mode=0o700, parents=True)
    l4 = out / "L4"
    l4.mkdir()
    source = [r for r in rows if "cell" in r]
    with ProcessPoolExecutor(6) as pool:
        changed = iter(pool.map(corrected, source, chunksize=12))
        rows = [next(changed) if "cell" in r else literature(r) for r in rows]
    rows.extend(retention_rows())
    for r in rows:
        if "task_id" not in r:
            r["task_id"] = sha256(canonical(r))
    if any(
        {r["wording"] for r in rows if r.get("mode") == m} != {0, 1} for m in ("repair", "denied")
    ):
        raise ValueError("history wording shortcut")
    for mode in ("native", "direct", "denied", "repair"):
        pairs = Counter(
            tuple(r["messages"][-1]["content"].splitlines()[0].split()[-2:])
            for r in rows
            if r.get("mode") == mode
        )
        if not pairs or any(n != pairs[b, a] for (a, b), n in pairs.items()):
            raise ValueError("visit aliases predict chronology")
    audit_cues(rows)
    publish(out / "L3.jsonl", old.lines(rows))
    screen = checks.screen(
        [dict(r, objective="decision") if "cell" in r else r for r in rows],
        Path.home() / ".local/share/dynamislm-evidence",
    )
    publish(out / "screen.json", canonical(screen))
    if screen["hits"]:
        raise ValueError("exclusion hits")
    tok = checks.tokenizer()
    if sha256(tok.chat_template.encode()) != recovery_study.TEMPLATE:
        raise ValueError("template drift")
    meta = []
    encoded = []
    visible = []
    templates: Counter[str] = Counter()
    for line in (out / "L3.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        if r["role"] != "train":
            continue
        e = encode(tok, r)
        lengths = e.pop("lengths")
        if sum(lengths) != sum(x != -100 for x in e["labels"]):
            raise ValueError("mask drift")
        encoded.append(e)
        visible.append({k: r[k] for k in ("messages", "tools") if k in r})
        templates[recovery_corpus.masked(r["messages"][-1]["content"])] += 1
        info = {k: r[k] for k in ("task_id", "family", "lineage", "objective", "domain", "origin")}
        meta.append(
            dict(
                info,
                tokens=len(e["input_ids"]),
                supervised=sum(lengths),
                assistant_lengths=lengths,
                final_tokens=lengths[-1],
                source_key=r.get("anchor", r["lineage"]),
                task_type=r.get("mode", r["lineage"]),
            )
        )
    publish(l4 / "train.metadata.jsonl", old.lines(meta))
    publish(l4 / "train.jsonl", old.lines(visible))
    parquet(l4 / "train.parquet", encoded)
    publish(out / "blind.jsonl", old.lines(random.Random(1089).sample(visible, 60)))
    report: Row = {}
    report.update(
        summary(meta),
        coverage=checks.coverage(meta),
        template=sha256(tok.chat_template.encode()),
        parent=study.RELEASE,
        max_tokens=max(m["tokens"] for m in meta),
        templates=len(templates),
        largest=max(templates.values()),
        updates=len(schedule(len(meta), RECIPE)),
    )
    publish(l4 / "export.json", canonical(report))
    publish(
        out / "SHA256SUMS",
        "".join(
            f"{digest(f)}  {f.relative_to(out)}\n" for f in sorted(out.rglob("*")) if f.is_file()
        ).encode(),
    )
    readback = checks.read_train(out, digest(out / "SHA256SUMS"), 2048)
    for example, e in zip(readback, encoded, strict=True):
        if list(example.tokens) != e["input_ids"] or list(example.labels) != e["labels"]:
            raise ValueError("parquet drift")
    print(report["coverage"]["objective"], digest(out / "SHA256SUMS"))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
