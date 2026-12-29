"""Private, pre-admission V2.3 export. No model or reserve access."""

import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any

from projects.football import integrated_audit as checks
from projects.football import integrated_study, recovery_corpus, recovery_decisions
from projects.football.corpus import TASKS, Row, summary
from projects.football.corpus_layers import parquet
from projects.football.corpus_sources import digest
from projects.football.corrective import Cell, item, sample
from projects.football.corrective_eval import lesson, prompt
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import outside_repositories
from projects.harness.stats import cluster_bootstrap
from projects.science.student_worker import schedule


def examples(c: Cell) -> list[Row]:
    valid = item(c)["gold"]["endpoint"] is not None
    modes = (
        ["native"]
        if (c.permutation ^ c.wording ^ c.request) == list(TASKS).index(c.family) % 2
        and c.sign != 0
        else ["direct"]
    )
    if c.sign == 0:
        modes = ["native", "direct"]
    if "direct" in modes and c.wording:
        modes.append("repair")
    if not valid and modes == ["direct"]:
        modes.append("denied")
    result = []
    for mode in modes:
        row = lesson(c, mode)
        result.append(
            dict(
                row,
                cell=vars(c),
                role="train",
                mode=mode,
                family=c.family,
                valid=valid,
                lineage=c.lineage,
                objective="reasoning" if mode == "native" else "tools",
                domain="longitudinal",
                origin="synthetic",
            )
        )
    return result


def audit(rows: list[Row]) -> Row:
    cells: dict[tuple[Any, ...], dict[str, bool]] = defaultdict(dict)
    seen = set()
    for r in rows:
        if "cell" not in r:
            continue
        c = Cell(**r["cell"])
        rendered = r["messages"][0]
        mode = r["mode"]
        if (
            rendered != prompt(c, mode != "native")
            or c.held
            or r["lineage"] != c.lineage
            or r["role"] != "train"
            or r["family"] != c.family
        ):
            raise ValueError("prompt or role drift")
        if mode == "denied":
            if r["valid"] or c.codes[0] == c.codes[1]:
                raise ValueError("unexpected denial")
            continue
        key = (
            c.family,
            mode,
            c.request,
            c.permutation,
            c.wording,
            c.sign,
            c.distractor,
            c.axis,
            c.subject,
            c.rival_visit,
            len(rendered["content"]),
        )
        if c.codes in cells[key]:
            raise ValueError("duplicate cell")
        cells[key][c.codes] = r["valid"]
        seen.add(c)
    if seen != set(sample(False)) or any(
        v != {"aa": True, "ab": False, "ba": False, "bb": True} for v in cells.values()
    ):
        raise ValueError("missing or unbalanced counterfactual")
    signed = {k[:-1] for k in cells}
    for key in cells:
        if key[5] and (*key[:5], -key[5], *key[6:-1]) not in signed:
            raise ValueError("unpaired direction")
    scores = {}
    for family in sorted({k[0] for k in cells}):
        train: dict[tuple[Any, ...], Counter[bool]] = defaultdict(Counter)
        for k, v in cells.items():
            if k[0] != family:
                train[k[1:]].update(v.values())
        diff: list[int] = []
        for k, v in cells.items():
            if k[0] == family:
                votes = train[k[1:]]
                diff.extend(int(y == (votes[True] > votes[False])) - int(not y) for y in v.values())
        scores[family] = diff
    return dict(
        quartets=len(cells),
        majority=0.5,
        excess=cluster_bootstrap(scores, mean, draws=1000, seed=1089),
    )


def encode(tok: Any, r: Row) -> Row:
    if "cell" not in r:
        return checks.encode_chat(tok, r)
    expected = lesson(Cell(**r["cell"]), r["mode"])
    if canonical(expected) != canonical({k: r[k] for k in expected}):
        raise ValueError("trajectory drift")
    encoded = checks.encode_chat(tok, r)
    turns = [i for i, m in enumerate(r["messages"]) if m["role"] == "assistant"]
    targets = {"direct": [1, 3], "native": [1], "repair": [3, 5], "denied": [3]}[r["mode"]]
    if targets != r["supervised_turns"] or targets[-1] != turns[-1]:
        raise ValueError("target drift")
    if turns != targets:
        offset = len(
            tok.apply_chat_template(
                r["messages"][:1], tools=r["tools"], tokenize=True, add_generation_prompt=True
            )
        )
        length = encoded["lengths"].pop(0)
        encoded["labels"][offset : offset + length] = [-100] * length
    return encoded


def lines(rows: list[Row]) -> bytes:
    return b"".join(canonical(r) + b"\n" for r in rows)


def evidence_pairs(rows: list[Row]) -> list[Row]:
    """Cross requested quotation and passage order within one role."""
    sources: dict[str, tuple[Row, str, str]] = {}
    for r in rows:
        if r["role"] != "train" or r["origin"] != "literature":
            continue
        quote = r["messages"][-1]["content"].split("“")[-1].split("”")[0]
        passage = r["messages"][0]["content"].partition("Evidence:\n")[2]
        if quote and quote in passage and len(passage) < 800:
            sources.setdefault(r["lineage"], (r, quote, passage))
    pool = list(sources.values())
    result = []
    n = min(12, len(pool) // 2)
    for a, b in zip(pool[:n], pool[n : 2 * n], strict=True):
        for left, right in ((a, b), (b, a)):
            for label, (source, quote, _) in zip("AB", (left, right), strict=True):
                if sum(quote in x[2] for x in (left, right)) != 1:
                    raise ValueError("ambiguous quotation")
                question = (
                    f"Which passage contains this exact statement? “{quote}” "
                    f"Explain a limit on transfer.\nA. {left[2]}\nB. {right[2]}"
                )
                answer = f"Passage {label}. " + source["messages"][-1]["content"]
                result.append(
                    dict(
                        source,
                        foil=right[0]["lineage"] if label == "A" else left[0]["lineage"],
                        objective="decision",
                        messages=[
                            dict(role="user", content=question),
                            dict(role="assistant", content=answer),
                        ],
                        task_id=sha256(canonical([question, answer])),
                    )
                )
    if not result:
        raise ValueError("no verified quotation pairs")
    return result


def build(parent: Path, out: Path) -> None:
    outside_repositories(out)
    out.mkdir(mode=0o700, parents=True)
    l4 = out / "L4"
    l4.mkdir()
    rows = list(recovery_corpus.parent(parent))
    rows.extend(evidence_pairs(rows))
    rows.extend(recovery_corpus.general())
    for scenario in recovery_decisions.scenarios():
        rows.extend(recovery_decisions.lessons(scenario))
    with ProcessPoolExecutor(max_workers=6) as pool:
        for group in pool.map(examples, sample(False)):
            rows.extend(group)
    report = audit(rows)
    for r in rows:
        if "task_id" not in r:
            r["task_id"] = sha256(canonical(r))
    # Different repair histories share an initial question, as do policy branches.
    screened = checks.screen(
        [dict(r, objective="decision") if "cell" in r else r for r in rows],
        Path.home() / ".local/share/dynamislm-evidence",
    )
    publish(out / "screen.json", canonical(screened))
    if screened["hits"]:
        raise ValueError("exclusion hits")
    publish(out / "L3.jsonl", lines(rows))
    tok = checks.tokenizer()
    template = sha256(tok.chat_template.encode())
    if template != json.loads((parent / "L4/export.json").read_bytes())["chat_template"]:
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
    publish(l4 / "train.metadata.jsonl", lines(meta))
    publish(l4 / "train.jsonl", lines(visible))
    parquet(l4 / "train.parquet", encoded)
    publish(out / "blind.jsonl", lines(random.Random(1089).sample(visible, 60)))
    report.update(
        summary(meta),
        coverage=checks.coverage(meta),
        template=template,
        parent=integrated_study.RELEASE,
        max_tokens=max(m["tokens"] for m in meta),
        templates=len(templates),
        largest=max(templates.values()),
        updates=len(schedule(len(meta), integrated_study.RECIPE)),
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
