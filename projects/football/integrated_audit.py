"""Replay checks for private RES-1085 and RES-1086 artifacts."""

import json
import statistics
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.football.cases import build_cases
from projects.football.corpus import Row, audit
from projects.football.corpus_export import REVISION, encode
from projects.football.corpus_sources import digest
from projects.harness.ledger import canonical, sha256
from projects.science.b2_recovery_screen import ExclusionScreen, load_exclusions
from projects.science.student_worker import Example

PARENT = "7f2ac218cdd5431de2b91396207e6a64cb63cba84031801bdbb0e1a539437825"


def verify(root: Path, commitment: str) -> None:
    sums = (root / "SHA256SUMS").read_bytes()
    if sha256(sums) != commitment:
        raise ValueError("unrecognized release")
    for line in sums.decode().splitlines():
        expected, name = line.split(maxsplit=1)
        if digest(root / name) != expected:
            raise ValueError(f"changed artifact {name}")


def tokenizer() -> Any:
    return import_module("transformers").AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-4B-Instruct-2507", revision=REVISION, local_files_only=True
    )


def coverage(meta: list[Row]) -> Row:
    report: Row = {}
    for axis in ("family", "lineage", "task_type", "source_key", "objective", "origin"):
        report[axis] = {}
        for key in sorted({r[axis] for r in meta}):
            group = [r for r in meta if r[axis] == key]
            lengths = sorted(r["final_tokens"] for r in group)
            report[axis][key] = dict(
                rows=len(group),
                forward=sum(r["tokens"] for r in group),
                targets=sum(r["supervised"] for r in group),
                final=[
                    lengths[0],
                    statistics.median(lengths),
                    lengths[(9 * len(group) - 1) // 10],
                    lengths[-1],
                ],
            )
    return report


def screen(rows: list[Row], evidence: Path) -> Row:
    audit(
        [
            dict(r, messages=[dict(content=canonical(r["messages"][:-1]).decode())])
            if r["objective"] == "decision"
            else r
            for r in rows
        ]
    )
    bank = ExclusionScreen(
        {
            f"{i}-{j}": v
            for i, c in enumerate(build_cases())
            for j, v in enumerate((c.question, c.reference_answer))
        }
    )
    historical = load_exclusions(evidence / "RES-1028", evidence / "RES-1029")
    hits = {}
    roles: dict[str, str] = {}
    for r in rows:
        for k in ("source", "world", "fact_id", "lineage", "anchor", "pair"):
            if k in r and roles.setdefault(r[k], r["role"]) != r["role"]:
                raise ValueError("split crossover")
        if r["role"] != "train":
            continue
        text = "\n".join(m["content"] for m in r["messages"] if m["role"] != "tool")
        found = bank.substantive(text) + historical.substantive(text)
        if found:
            hits[r["task_id"]] = found
    return dict(hits=hits, historical=historical.metadata, football=bank.metadata)


def read_train(root: Path, commitment: str, limit: int) -> list[Example]:
    verify(root, commitment)
    l4 = root / "L4"
    records = import_module("pyarrow.parquet").read_table(l4 / "train.parquet").to_pylist()
    meta = list(map(json.loads, (l4 / "train.metadata.jsonl").read_bytes().splitlines()))
    examples = []
    for r, m in zip(records, meta, strict=True):
        e = Example(m["task_id"], tuple(r["input_ids"]), tuple(r["labels"]))
        if not (
            len(e.tokens) == m["tokens"] <= limit
            and e.supervised == m["supervised"]
            and r["attention_mask"] == [1] * len(e.tokens)
        ):
            raise ValueError("training export mismatch")
        examples.append(e)
    return examples


def parent_audit(root: Path, evidence: Path) -> Row:
    examples = read_train(root, PARENT, 2048)
    tasks = list(map(json.loads, (root / "L3.jsonl").read_bytes().splitlines()))
    meta = list(map(json.loads, (root / "L4/train.metadata.jsonl").read_bytes().splitlines()))
    tok = tokenizer()
    rows = sorted((r for r in tasks if r["role"] == "train"), key=lambda r: r["task_id"])
    for r, e, m in zip(rows, examples, meta, strict=True):
        encoded = encode(tok, r)
        if (
            e.id != r["task_id"]
            or list(e.tokens) != encoded["input_ids"]
            or list(e.labels) != encoded["labels"]
            or m["assistant_lengths"] != encoded["lengths"]
        ):
            raise ValueError("template mismatch")
        if "source" in r and r["origin"] == "literature":
            answer = r["messages"][-1]["content"]
            if answer.split("“")[1].rsplit("”", 1)[0] not in r["messages"][0]["content"]:
                raise ValueError("quote mismatch")
    return dict(commitment=PARENT, coverage=coverage(meta), screen=screen(tasks, evidence))


def encode_chat(tok: Any, r: Row) -> Row:
    chat = r["messages"]
    roles = [m["role"] for m in chat]
    if roles[0] == "system":
        roles = roles[1:]
    if (
        not roles
        or roles[0] != "user"
        or len(roles) % 2
        or any(
            name != "assistant" if i % 2 else name not in ("user", "tool")
            for i, name in enumerate(roles)
        )
        or ("tool" in roles and not r.get("tools"))
    ):
        raise ValueError("bad turn order")
    if any(
        not m["content"].strip() or any(x in m["content"] for x in tok.all_special_tokens)
        for m in chat
    ):
        raise ValueError("empty message or control token")

    def render(n: int, generate: bool = False) -> list[int]:
        return list(
            tok.apply_chat_template(
                chat[:n], tools=r.get("tools"), tokenize=True, add_generation_prompt=generate
            )
        )

    ids = render(len(chat))
    labels = [-100] * len(ids)
    lengths = []
    end = 0
    for i, m in enumerate(chat):
        if m["role"] != "assistant":
            continue
        prefix = render(i, True)
        content = tok.encode(m["content"], add_special_tokens=False)
        target = [*content, tok.eos_token_id]
        end = len(prefix) + len(target)
        if (
            ids[:end] != prefix + target
            or tok.decode(content, clean_up_tokenization_spaces=False) != m["content"]
        ):
            raise ValueError("serving prefix or target mismatch")
        labels[len(prefix) : end] = target
        lengths.append(len(target))
    if end > 2048:
        raise ValueError("context overflow")
    return dict(input_ids=ids[:end], attention_mask=[1] * end, labels=labels[:end], lengths=lengths)
