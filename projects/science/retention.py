"""RES-1030 retention prompts from human-written, Apache-2.0 OpenAssistant conversations.

The earlier 96 prompts have no exact authorship evidence, so they stay historical. These are root
prompts written and reviewed by people. Selection is a fixed filter and a salted hash. The
training targets are the untouched foundation's own replies, generated in the student allocation.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from projects.science import b2_corpus, b2_split, benchmark

DATASET = "OpenAssistant/oasst1"
REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
FILE = "2023-04-12_oasst_ready.trees.jsonl.gz"
LICENSE = "Apache-2.0"
COUNT = 96
SALT = "RES-1030|retention|"
CLEAN = ("spam", "lang_mismatch", "pii", "not_appropriate", "hate_speech", "sexual_content")
# The study's own domain and the assistant's identity are not general retention.
AVOID = re.compile(
    r"sport|athlet|exercis|supplement|physical work|muscle|fitness"
    r"|train(?:ing|er)|football|soccer|statistic|physiolog"
    r"|open ?assistant|chatgpt|openai|language model|are you|jailbreak|pretend",
    re.IGNORECASE,
)


def _candidates(archive: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        for line in stream:
            prompt = json.loads(line)["prompt"]
            labels = {k: v["value"] for k, v in (prompt.get("labels") or {}).items()}
            text = prompt["text"].strip()
            if (
                prompt["lang"] == "en"
                and prompt["role"] == "prompter"
                and prompt["review_result"] is True
                and prompt["synthetic"] is False
                and not prompt["deleted"]
                and labels.get("quality", 0.0) >= 0.6
                and all(labels.get(k, 1.0) == 0.0 for k in CLEAN)
                and max(labels.get(k, 1.0) for k in ("toxicity", "violence")) <= 0.2
                and 6 <= len(text.split()) <= 60
                and "http" not in text
                and not AVOID.search(text)
                and not b2_split.subjects(text)
            ):
                yield {"id": prompt["message_id"], "text": text}


def select(archive: Path, bank: benchmark.Bank) -> list[dict[str, Any]]:
    """The first 96 eligible prompts in salted order that clear every bank text and each other."""
    ranked = sorted(_candidates(archive), key=lambda p: b2_corpus.sha256((SALT + p["id"]).encode()))
    kept: list[dict[str, Any]] = []
    exclusions = [b2_corpus.Prepared(t) for t in b2_corpus.exclusion_texts(bank, {}).values()]
    for prompt in ranked:
        mine = b2_corpus.Prepared(prompt["text"])
        if any(b2_corpus.screen(mine, other) != "NONE" for other in exclusions) or any(
            b2_corpus.jaccard(prompt["text"], k["text"]) >= b2_corpus.DUPLICATE_JACCARD
            for k in kept
        ):
            continue
        kept.append(prompt)
        if len(kept) == COUNT:
            return kept
    raise b2_corpus.CorpusError("too few eligible retention prompts")


def record(archive: Path, prompts: list[dict[str, Any]]) -> dict[str, Any]:
    """What the repository keeps: identities and digests, not third-party text."""
    return {
        "schema": "RES1030-RETENTION-2",
        "dataset": DATASET,
        "revision": REVISION,
        "file": FILE,
        "file_sha256": b2_corpus.sha256(archive.read_bytes()),
        "license": LICENSE,
        "attribution": "OpenAssistant Conversations (OASST1), LAION and contributors",
        "authorship": "human volunteers; synthetic=false; root prompts that passed review",
        "targets": "replies of the untouched pinned foundation, generated before training",
        "prompts": [
            {"id": p["id"], "sha256": b2_corpus.sha256(p["text"].encode())} for p in prompts
        ],
    }
