"""Export the private RES-1085 task stream without regenerating measurements."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.football.corpus import Row, audit, summary
from projects.football.corpus_layers import ROLES, parquet
from projects.football.corpus_sources import digest
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import outside_repositories
from projects.science import student_worker

REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def encode(tok: Any, example: Row) -> Row:
    """Mask exactly the assistant contents and their single chat-end tokens."""
    chat = example["messages"]
    names = [m["role"] for m in chat]
    if names != (
        ["user", "assistant", "tool", "assistant"] if "tools" in example else ["user", "assistant"]
    ):
        raise ValueError("turn order differs")

    def render(n: int, generate: bool = False) -> list[int]:
        return list(
            tok.apply_chat_template(
                chat[:n], tools=example.get("tools"), tokenize=True, add_generation_prompt=generate
            )
        )

    if any(
        not m["content"].strip() or any(x in m["content"] for x in tok.all_special_tokens)
        for m in chat
    ):
        raise ValueError("empty message or control token")
    tokens = render(len(chat))
    labels = [student_worker.IGNORE] * len(tokens)
    lengths = []
    for i, m in enumerate(chat):
        if m["role"] != "assistant":
            continue
        prompt = render(i, True)
        whole = render(i + 1)
        start = len(prompt)
        if tokens[: len(whole)] != whole or whole[:start] != prompt:
            raise ValueError("serve prefix differs")
        target = whole[start:]
        if target.count(tok.eos_token_id) != 1:
            raise ValueError("assistant termination differs")
        end = start + target.index(tok.eos_token_id) + 1
        if tok.decode(tokens[start : end - 1], clean_up_tokenization_spaces=False) != m["content"]:
            raise ValueError("answer changed in tokenization")
        labels[start:end] = tokens[start:end]
        lengths.append(end - start)
    tokens, labels = tokens[:end], labels[:end]
    if len(tokens) > 4096:
        raise ValueError("context overflow, no truncation allowed")
    if len(chat) == 2:
        check = student_worker.encode(tok, dict(example, id="parity"), 4096)
        if tuple(labels) != check.labels or tuple(tokens) != check.tokens:
            raise ValueError("student encoder differs")
    return dict(input_ids=tokens, labels=labels, attention_mask=[1] * len(tokens), lengths=lengths)


def export(layers: Path, output: Path) -> None:
    outside_repositories(output)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    tok = import_module("transformers").AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-4B-Instruct-2507", revision=REVISION, local_files_only=True
    )
    if (tok.eos_token_id, tok.pad_token_id) != student_worker.STOP_IDS:
        raise ValueError("unexpected stop policy")
    raw = (layers / "L3.jsonl").read_bytes()
    tasks = []
    for line in raw.splitlines():
        row = json.loads(line)
        ident = row.pop("task_id")
        if sha256(canonical(row)) != ident:
            raise ValueError("task binding differs")
        tasks.append(dict(row, task_id=ident))
    audit(tasks)
    manifest: Row = dict(
        tasks=sha256(raw),
        tokenizer=REVISION,
        chat_template=sha256(tok.chat_template.encode()),
        stop_ids=student_worker.STOP_IDS,
        admission="NOT_ADMITTED",
        splits={},
    )
    for role in ROLES:
        meta = []
        lines = []
        encoded = []
        for r in sorted((t for t in tasks if t["role"] == role), key=lambda t: t["task_id"]):
            visible = {k: r[k] for k in ("messages", "tools") if k in r}
            line = canonical(visible)
            lines.append(line + b"\n")
            example = encode(tok, visible)
            lengths = example.pop("lengths")
            encoded.append(example)
            info = {k: v for k, v in r.items() if k not in visible}
            info.update(
                tokens=len(example["input_ids"]),
                supervised=sum(lengths),
                final_tokens=lengths[-1],
                assistant_lengths=lengths,
                sha256=sha256(line),
                source_key=r.get("source", r.get("anchor", r["lineage"])),
                task_type=r.get(
                    "view", r["lineage"] if r["origin"] == "synthetic" else r["origin"]
                ),
            )
            meta.append(info)
        if len({m["sha256"] for m in meta}) != len(meta):
            raise ValueError("duplicate conversation")
        publish(output / f"{role}.jsonl", b"".join(lines))
        publish(output / f"{role}.metadata.jsonl", b"".join(canonical(m) + b"\n" for m in meta))
        parquet(output / f"{role}.parquet", encoded)
        report = summary(meta)
        for axis in ("objective", "source_key", "task_type"):
            groups: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
            for item in meta:
                g = groups[item[axis]]
                g[0] += 1
                g[1] += item["tokens"]
                g[2] += item["supervised"]
            report[axis] = groups
        report["max_tokens"] = max(r["tokens"] for r in meta)
        report["files"] = {p.name: digest(p) for p in sorted(output.glob(role + ".*"))}
        manifest["splits"][role] = report
        print(role, report["rows"], report["objective"], flush=True)
    publish(output / "export.json", canonical(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("layers", type=Path)
    parser.add_argument("output", type=Path)
    export(**vars(parser.parse_args()))
