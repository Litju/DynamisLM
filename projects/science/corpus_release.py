"""RES-1029 release 3: the bytes offered for training, their rights and the human audit packet.

Release 1 held answers written by a model and was rejected. Release 2 quoted its sources, but it
taught little beyond the kind of a statement, and 72% of its supervised tokens were general replies.
This release keeps the verified rows of release 2, adds knowledge, method, limit, uncertainty and
varied calculation rows, and keeps only general replies that state no facts to get wrong.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from projects.harness.ledger import canonical, publish, sha256
from projects.science import extractive, fact_corpus, review_page, sentence_roles, student_worker

SOURCE_ID, VERSION = "science-b3-fact-records", "3.2"
TRANSFORMATIONS = ("render verified ScientificFactRecords as chat supervision",)
MAXIMUM_TOKENS = 2560
MODELS = (
    "Qwen/Qwen3-4B-GGUF (Apache-2.0): fixed phrases and problem wordings",
    "Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0): replies to general prompts",
)


# Nobody has checked the facts in a general reply. So a reply stays only if its prompt asks for
# writing or ideas, and if names and numbers are rare in it.
_OPEN_REQUEST = re.compile(
    r"\bwrite\b|\bstory\b|\bmemoir\b|\bsentence shorter\b",
    re.I,
)
_ASKS_FACTS = re.compile(
    r"\bexplain\b|\bcode\b|\bwhy\b|\bwhat (?:is|are|do|does)\b|\bhow (?:can we|much|many)\b",
    re.I,
)
MAXIMUM_NAMES_AND_NUMBERS = 0.08


def names_and_numbers(answer: str) -> float:
    """Share of words that are a name inside a sentence or a number."""
    body = re.sub(r"(?m)^\s*(?:#+\s*)?\d+\.", "", answer)
    marked = re.findall(r"(?<=[a-z,;] )[A-Z][\w-]+|\d[\d.,]*", body)
    return len(marked) / max(1, len(answer.split()))


def general_reply_fits(row: Mapping[str, Any]) -> bool:
    prompt, answer = (m["content"] for m in row["messages"])
    return (
        _OPEN_REQUEST.search(prompt) is not None
        and not _ASKS_FACTS.search(prompt)
        and names_and_numbers(answer) < MAXIMUM_NAMES_AND_NUMBERS
    )


def kind_of(row: Mapping[str, Any]) -> str:
    name = str(row["id"])
    if name.startswith("retention/"):
        return "general"
    return "problem" if name.startswith("problem-") else name.rpartition(":")[2].split("-")[0]


def exposure(train: bytes, count: Callable[[Mapping[str, Any]], int]) -> dict[str, Any]:
    """Rows and supervised tokens by kind, where ``count`` encodes a row as the trainer does."""
    rows: collections.Counter[str] = collections.Counter()
    tokens: collections.Counter[str] = collections.Counter()
    for row in (json.loads(line) for line in train.splitlines()):
        rows[kind_of(row)] += 1
        tokens[kind_of(row)] += count(row)
    total = sum(tokens.values())
    return {
        "supervised_tokens": total,
        "kinds": {
            k: {"rows": rows[k], "tokens": tokens[k], "share": round(tokens[k] / total, 4)}
            for k in sorted(rows)
        },
    }


# The frozen cues of seven unseen benchmark groups miss these spellings and direct synonyms.
# ``b2_corpus.HELD_OUT_CUES`` stays as it is, because sealed results replay through it.
HELD_OUT_VARIANTS = {
    "B03": r"\bbodyweight was (?:\w+ )?determined\b",
    "G03": r"\bintegrating the acceleration\b|\bintegration errors?\b",
    "M05": r"\bstandard errors? of (?:the )?measurement\b|\b(?:SEM|MDC)\b",
    "N04": r"\brate of (?:torque development|force production)\b|\bRTD\b",
    "S03": r"\b1[- \u2010-\u2013]RM\b|\bload\s?[\u2010-\u2013]\s?velocity\b",
    "S04": r"\blifting velocity\b|\bencoders?\b",
    "T03": r"\binter[- \u2010-\u2013]individual\b",
}


def held_out(row: extractive.Row) -> list[str]:
    """Unseen benchmark groups that a row names in another spelling, in its passage or answer."""
    text = f"{row.question}\n{row.answer}"
    return [g for g, cue in HELD_OUT_VARIANTS.items() if re.search(cue, text, re.IGNORECASE)]


CLASSIFICATION = ("sort", "check")
MAXIMUM_CLASSIFICATION = 0.4


def balance(
    rows: Sequence[extractive.Row],
    general: Sequence[Mapping[str, Any]],
    count: Callable[[Mapping[str, Any]], int],
) -> list[extractive.Row]:
    """Leave out ``sort`` rows until classification holds at most its share of supervised tokens.

    Articles take turns, so a long article cannot fill the part that stays. The full verified set
    is published beside the training file. The order of the rows is kept.
    """
    sizes = {r.id: count(r.export()) for r in rows}
    other = sum(count(g) for g in general)
    other += sum(sizes[r.id] for r in rows if r.kind not in CLASSIFICATION)
    room = other * MAXIMUM_CLASSIFICATION / (1 - MAXIMUM_CLASSIFICATION)
    room -= sum(sizes[r.id] for r in rows if r.kind == "check")
    turns: collections.Counter[str] = collections.Counter()
    queue: list[tuple[int, int, str]] = []
    for row in (r for r in rows if r.kind == "sort"):
        queue.append((turns[row.source], len(queue), row.id))
        turns[row.source] += 1
    kept = set()
    for _, _, name in sorted(queue):
        if sizes[name] > room:
            break
        room -= sizes[name]
        kept.add(name)
    return [r for r in rows if r.kind != "sort" or r.id in kept]


def supervised_tokens(tokenizer: Path) -> Callable[[Mapping[str, Any]], int]:
    from transformers import AutoTokenizer  # type: ignore[import-not-found, unused-ignore]

    loaded = AutoTokenizer.from_pretrained(tokenizer)  # type: ignore[no-untyped-call, unused-ignore]
    return lambda row: student_worker.encode(loaded, row, MAXIMUM_TOKENS).supervised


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
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args(argv)
    first = args.general.read_bytes()
    general = [
        row
        for row in (json.loads(line) for line in first.splitlines())
        if row["id"].startswith("retention/") and general_reply_fits(row)
    ]
    rows = extractive.choose(
        [
            *extractive.source_rows(args.evidence),
            *extractive.engine_rows(),
            *extractive.computed_rows(),
        ]
    )
    if flagged := extractive.contamination(rows, args.evidence):
        raise ValueError(f"contaminated rows: {flagged[:3]}")
    count = supervised_tokens(args.tokenizer)
    verified = extractive.export([r for r in rows if r.kind in CLASSIFICATION], [])
    # After the balance, so that no other row moves into a place that becomes free.
    chosen = balance(rows, general, count)
    removed = collections.Counter(g for r in chosen for g in held_out(r))
    train = extractive.export([r for r in chosen if not held_out(r)], general)
    sources = {p: entry for p, (entry, _) in fact_corpus.load_sources(args.evidence).items()}
    record = rights(train, sources)
    sample = fact_corpus.audit_sample(train)
    page = review_page.page(
        sample,
        kind="audit",
        binding={"train_sha256": sha256(train)},
        file="audit-review.json",
    )
    measured = exposure(train, count)
    dispositions = salvage(first, rows)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, raw in {
        "train.jsonl": train,
        "extractive.jsonl": verified,
        "rights.json": canonical(record),
        "exposure.json": canonical(measured),
        "salvage.json": canonical(dispositions),
        "audit.json": canonical(sample),
        "audit.html": page.encode(),
    }.items():
        publish(args.output / name, raw)
    shown = {k: v for k, v in record.items() if k not in ("articles", "models")}
    flags = collections.Counter(f for d in dispositions for f in d["flags"] or ["no flag"])
    outcomes = collections.Counter(d["outcome"] for d in dispositions)
    print(json.dumps(shown))
    print(json.dumps(measured))
    print(json.dumps({"removed_for_unseen_groups": removed}))
    print(json.dumps({"rejected_rows": len(dispositions), "flags": flags, "outcomes": outcomes}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
