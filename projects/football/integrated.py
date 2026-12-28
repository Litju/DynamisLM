"""Build private v1.1 over a checksum-pinned v1 release."""

import json
import random
import sys
from importlib import import_module
from pathlib import Path

from projects.football import integrated_audit as checks
from projects.football import integrated_decisions as decisions
from projects.football import integrated_lessons as lessons
from projects.football.corpus import summary
from projects.football.corpus_layers import parquet
from projects.football.corpus_sources import digest
from projects.harness.ledger import canonical, publish, sha256
from projects.harness.runner import outside_repositories

MIX = dict(knowledge=17, reasoning=34, tools=25, decision=5, retention=19)


def build(parent: Path, out: Path) -> None:
    outside_repositories(out)
    checks.verify(parent, checks.PARENT)
    out.mkdir(mode=0o700, parents=True)
    l4 = out / "L4"
    l4.mkdir(mode=0o700)
    old = parent / "L4"
    manifest = json.loads((old / "export.json").read_bytes())
    tok = checks.tokenizer()
    if sha256(tok.chat_template.encode()) != manifest["chat_template"]:
        raise ValueError("changed template")
    for p in old.iterdir():
        if p.name.startswith(("validation.", "development.")):
            publish(l4 / p.name, p.read_bytes())
    for file in ("L1.json", "L2-empirical.parquet"):
        publish(out / file, (parent / file).read_bytes())
    sources = json.loads((parent / "L0.json").read_bytes())
    sources.update(parent=checks.PARENT, primitives=decisions.PINS, version="1.1", allocation=MIX)
    publish(out / "L0.json", canonical(sources))
    worlds = json.loads((parent / "L2-worlds.json").read_bytes())
    tasks = list(map(json.loads, (parent / "L3.jsonl").read_bytes().splitlines()))
    extra = decisions.decisions()
    extra.extend(lessons.general())
    extra.append(lessons.pipeline())
    extra.extend(lessons.science(sources["anchors"], Path.home() / "projects"))
    for r in extra:
        if "scenario" in r or "simulation" in r:
            world = {k: r.pop(k) for k in ("scenario", "trace", "simulation") if k in r}
            r["world"] = sha256(canonical(world))
            worlds[r["world"]] = world
        r["task_id"] = sha256(canonical(r))
    tasks.extend(extra)
    publish(out / "L2-worlds.json", canonical(worlds))
    raw = b"".join(canonical(r) + b"\n" for r in tasks)
    publish(out / "L3.jsonl", raw)
    manifest["tasks"] = sha256(raw)
    rows = [json.loads(line) for line in (old / "train.jsonl").read_bytes().splitlines()]
    meta = [json.loads(line) for line in (old / "train.metadata.jsonl").read_bytes().splitlines()]
    encoded = import_module("pyarrow.parquet").read_table(old / "train.parquet").to_pylist()
    for r in extra:
        # Qwen renders schema keys in insertion order. Encode the serialized order.
        visible = json.loads(canonical({k: r[k] for k in ("messages", "tools") if k in r}))
        e = checks.encode_chat(tok, visible)
        lengths = e.pop("lengths")
        info = {k: v for k, v in r.items() if k not in visible}
        info.update(
            sha256=sha256(canonical(visible)),
            tokens=len(e["input_ids"]),
            supervised=sum(lengths),
            assistant_lengths=lengths,
            final_tokens=lengths[-1],
            source_key=r.get("anchor", r["lineage"]),
            task_type=r.get("view", r["lineage"]),
        )
        meta.append(info)
        rows.append(visible)
        encoded.append(e)
    for row, m, record in zip(rows, meta, encoded, strict=True):
        replay = checks.encode_chat(tok, json.loads(canonical(row)))
        if (
            replay.pop("lengths") != m["assistant_lengths"]
            or replay != record
            or sha256(canonical(row)) != m["sha256"]
        ):
            raise ValueError("target or mask drift")
    for name, items in (("train.jsonl", rows), ("train.metadata.jsonl", meta)):
        publish(l4 / name, b"".join(canonical(x) + b"\n" for x in items))
    parquet(l4 / "train.parquet", encoded)
    report = summary(meta)
    report.update(
        coverage=checks.coverage(meta),
        max_tokens=max(m["tokens"] for m in meta),
        files={p.name: digest(p) for p in sorted(l4.glob("train.*"))},
    )
    manifest["splits"]["train"] = report
    publish(l4 / "export.json", canonical(manifest))
    print(report["coverage"]["objective"], flush=True)
    sample = random.Random(1086).sample(rows, 60)
    publish(out / "blind.jsonl", b"".join(canonical(r) + b"\n" for r in sample))
    screened = checks.screen(tasks, Path.home() / ".local/share/dynamislm-evidence")
    publish(out / "screen.json", canonical(screened))
    if screened["hits"]:
        raise ValueError("review exclusion hits")
    card = f"""# Integrated 1.1 • private pre-admission
Parent SHA256SUMS {checks.PARENT}. Retain its DATASET_CARD.md for attribution,
scope and limitations. All original rows remain. No new empirical sources.
L0 binds sources and solver pins. L1 and empirical L2 are unchanged.
Additional simulated decisions use explicit hypothetical losses and finite laws.
Repeated branches share a prefix and count as one design per graph.
General tasks are original constrained exercises. No clinical or football norms.
Pass: {len(rows)} rows, {report["tokens"]} input and {report["supervised"]} supervised tokens.
L4/export.json gives counts and final lengths (minimum, median, nearest-rank p90,
maximum, including EOS). The reference allocation preserves the general share
approximately and reserves 5% for decisions without oversampling.
No protected clearance, human sign-off, redistribution or training grant.
"""
    publish(out / "DATASET_CARD.md", card.encode())
    publish(out / "parent-card.md", (parent / "DATASET_CARD.md").read_bytes())
    publish(
        out / "SHA256SUMS",
        "".join(
            f"{digest(p)}  {p.relative_to(out)}\n" for p in sorted(out.rglob("*")) if p.is_file()
        ).encode(),
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
