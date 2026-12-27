"""RES-1029 release 2: the bytes offered for training, their rights and the human audit packet.

Release 1 held answers written by a model and was rejected. This release holds no written answer.
Its science rows quote the source or come from the registered engine, and only the foundation's own
replies to general prompts are taken over from the earlier run.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from projects.harness.ledger import canonical, publish, sha256
from projects.science import extractive, fact_corpus, review_page, sentence_roles

SOURCE_ID, VERSION = "science-b3-fact-records", "2"
TRANSFORMATIONS = ("render verified ScientificFactRecords as chat supervision",)
MODELS = (
    "Qwen/Qwen3-4B-GGUF (Apache-2.0): fixed phrases and problem wordings",
    "Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0): replies to general prompts",
)


def source_of(row: Mapping[str, Any]) -> str:
    return str(row["id"]).split("-")[1] if row["id"].startswith("source-") else ""


_ABSENCE = re.compile(
    r"\b(?:evidence|study|passage|authors?)\b[^.]{0,40}\b(?:does|do|did) not (?:\w+ ){0,2}(?:report"
    r"|state|mention|specify|provide|indicate|describe|address|discuss|quantify|explain)\b",
    re.IGNORECASE,
)
_CLAIMS_RESULT = re.compile(r"\b(?:findings?|conclusions?|the study found|results? show)\b", re.I)
_ONLY_PLANS = {sentence_roles.AIM, sentence_roles.HYPOTHESIS}


def salvage(rejected: bytes, rebuilt: Sequence[extractive.Row]) -> list[dict[str, Any]]:
    """What a mechanical reading finds in each rejected science row, and what became of it.

    No generated answer is kept. A passage lives on only where the rules can label a sentence of it.
    """
    passages = {_passage(r.question) for r in rebuilt if r.source}
    found = []
    for row in (json.loads(line) for line in rejected.splitlines()):
        if row["id"].startswith("retention/"):
            continue
        question, answer = (m["content"] for m in row["messages"])
        passage = _passage(question)
        flat = re.sub(r"\s+", " ", passage).lower()
        quoted = re.findall(r"[\"\u201c]([^\"\u201d]{8,}?)[\"\u201d]", answer)
        roles = {s.role for s in sentence_roles.read(passage, "") if s.role}
        flags = []
        if any(re.sub(r"\s+", " ", q).strip(" .,;").lower() not in flat for q in quoted):
            flags.append("quotation is not in the passage")
        if _ABSENCE.search(answer):
            flags.append("says what the evidence does not report")
        if roles and roles <= _ONLY_PLANS and _CLAIMS_RESULT.search(answer):
            flags.append("speaks of findings where only aims or hypotheses are marked")
        problem = row["id"].startswith("engine-")
        kept = "problem type rebuilt from the engine" if problem else ""
        found.append(
            {
                "id": row["id"],
                "flags": flags,
                "outcome": kept
                or ("passage rebuilt from its own sentences" if passage in passages else "dropped"),
            }
        )
    return found


def _passage(question: str) -> str:
    return question.partition("\n\nEvidence:\n")[2].strip()


def rights(train: bytes, sources: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Licence, identity and digest of every article that the rows quote."""
    rows = [json.loads(line) for line in train.splitlines()]
    counts = collections.Counter(source_of(r) for r in rows if source_of(r))
    articles = []
    for pmcid, number in sorted(counts.items()):
        entry = sources[pmcid]
        licence = entry.get("license_uri") or entry.get("inferred_license_uri")
        articles.append(
            {
                "pmcid": pmcid,
                "doi": entry.get("doi"),
                "license": licence,
                "license_stated_in_article": bool(entry.get("license_uri")),
                "xml_sha256": entry["xml_sha256"],
                "rows": number,
            }
        )
    return {
        "train_sha256": sha256(train),
        "rows": len(rows),
        "article_rows": sum(counts.values()),
        "general_rows": sum(r["id"].startswith("retention/") for r in rows),
        "articles": articles,
        "general_prompts": "OpenAssistant/oasst1 (Apache-2.0), written by people",
        "models": list(MODELS),
    }


def grant(train: bytes, record: Mapping[str, Any], *, not_before: str, expires: str) -> bytes:
    """The RES-416 grant text for these bytes. It has no effect until a reviewed PR pins it."""
    attribution = "; ".join(
        f"{a['pmcid']} ({a['doi']}, {a['license']})" for a in record["articles"]
    )
    return canonical(
        {
            "schema": "RES416-GRANT-1",
            "source": {
                "source_id": SOURCE_ID,
                "version": VERSION,
                "content_sha256": f"sha256:{sha256(train)}",
                "source_class": "ORIGINAL_INSTRUCTION",
            },
            "license": "CC BY 3.0, CC BY 4.0 and CC0 articles; Apache-2.0 prompts and model text",
            "model_training_use": "WEIGHT_TRAINING",
            "purposes": ["SFT"],
            "transformations": list(TRANSFORMATIONS),
            "attribution": f"{attribution}; OpenAssistant Conversations (OASST1), LAION",
            "not_before": not_before,
            "expires": expires,
            "synthetic": False,
            "excluded_material": [
                "PSE_VALIDATION",
                "PSE_HIDDEN_FINAL",
                "BENCHMARK_ANSWERS",
                "UNAPPROVED_BENCHMARK",
                "VALIDATION",
            ],
            "partition": "TRAIN",
            "upstream_digests": [f"sha256:{a['xml_sha256']}" for a in record["articles"]],
        }
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--general", type=Path, required=True, help="release 1 train.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    first = args.general.read_bytes()
    general = [
        row
        for row in (json.loads(line) for line in first.splitlines())
        if row["id"].startswith("retention/")
    ]
    rows = extractive.choose([*extractive.source_rows(args.evidence), *extractive.engine_rows()])
    if flagged := extractive.contamination(rows, args.evidence):
        raise ValueError(f"contaminated rows: {flagged[:3]}")
    train = extractive.export(rows, general)
    sources = {p: entry for p, (entry, _) in fact_corpus.load_sources(args.evidence).items()}
    record = rights(train, sources)
    sample = fact_corpus.audit_sample(train)
    page = review_page.page(
        sample,
        kind="audit",
        binding={"train_sha256": sha256(train)},
        file="audit-review.json",
    )
    dispositions = salvage(first, rows)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, raw in {
        "train.jsonl": train,
        "rights.json": canonical(record),
        "salvage.json": canonical(dispositions),
        "audit.json": canonical(sample),
        "audit.html": page.encode(),
    }.items():
        publish(args.output / name, raw)
    shown = {k: v for k, v in record.items() if k not in ("articles", "models")}
    flags = collections.Counter(f for d in dispositions for f in d["flags"] or ["no flag"])
    outcomes = collections.Counter(d["outcome"] for d in dispositions)
    print(json.dumps({**shown, "kinds": collections.Counter(r.kind for r in rows)}))
    print(json.dumps({"rejected_rows": len(dispositions), "flags": flags, "outcomes": outcomes}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
