"""RES-1029: supervision built from the source's own sentences and from registered problems.

No model writes an answer here. A row is a pure function of an article's XML, the explicit rules in
``sentence_roles`` and a small file of fixed phrases, so the check of a row is to build it again.

Two kinds of row come from an article. The reader always sees the whole passage.

* ``sort`` lists the statements whose wording shows what they are: an aim, a hypothesis, a method,
  a finding, a possibility, a limit or earlier work.
* ``check`` asks whether one quoted statement is an established result of the study.

A third kind is a registered problem whose numbers come from a fresh execution of the engine.
"""

from __future__ import annotations

import collections
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from projects.harness.ledger import sha256
from projects.science import (
    b2_corpus,
    b2_raw,
    b2_split,
    fact_corpus,
    fact_records,
    sentence_roles,
    teacher_rows,
)

TEMPLATES = b2_corpus.DATA / "row-templates.json"
LABELS = {
    sentence_roles.AIM: "Aim",
    sentence_roles.HYPOTHESIS: "Hypothesis",
    sentence_roles.METHOD: "Method",
    sentence_roles.FINDING: "Finding of this study",
    sentence_roles.TENTATIVE: "Possibility",
    sentence_roles.LIMITATION: "Limit or open question",
    sentence_roles.EARLIER: "Earlier work",
}
PER_ROLE = 2
PER_SOURCE = 14
# Findings are the only "yes". Without a cap the answer would nearly always be "no".
CHECKS_PER_KIND = 10
PASSAGE_WORDS = (40, 420)
ENGINE_SEEDS = 10
# Passages whose own statements disagree. A reader cannot tell which one the authors mean.
CONTRADICTORY = {
    "source-PMC10680285-0016": "names two different groups for the lateral cone jump difference",
}


@dataclass(frozen=True, slots=True)
class Row:
    id: str
    lineage: str
    domain: str
    kind: str
    source: str
    question: str
    answer: str
    # The roles of the quoted statements, for counting and balance.
    roles: tuple[str, ...]

    def export(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "lineage": self.lineage,
            "messages": [
                {"role": "user", "content": self.question},
                {"role": "assistant", "content": self.answer},
            ],
        }


@lru_cache(maxsize=1)
def templates() -> dict[str, tuple[str, ...]]:
    """The phrases in use, word for word from the replies of an Apache-2.0 model."""
    document = json.loads(TEMPLATES.read_bytes())
    found = {}
    for name, entry in document["entries"].items():
        lines = [
            line.strip()
            for reply in entry["replies"]
            for line in (
                [reply["text"].strip()]
                if name.startswith("problem/")
                else reply["text"].split("\n")
            )
            if line.strip()
        ]
        found[name] = tuple(lines[number - 1] for number in entry["used"])
    return found


def _pick(name: str, key: str) -> str:
    choices = templates()[name]
    return choices[int(sha256(f"{name}|{key}".encode())[:8], 16) % len(choices)]


def _evidence(question: str, passage: str) -> str:
    return f"{question}\n\nEvidence:\n{passage}"


def _sign(sentence: sentence_roles.Sentence) -> str:
    """The words that show the kind. A bare statistic is no wording, so it is not named."""
    if not re.search(r"\d", sentence.cue) and sentence.text.count(sentence.cue) == 1:
        return f"Sign: \u201c{sentence.cue}\u201d."
    return ""


def sort_answer(found: Sequence[sentence_roles.Sentence]) -> str:
    # The heading says that the list is selective. Unmarked statements are left out.
    parts = ["Statements whose wording shows their kind:"]
    for role in sentence_roles.ROLES:
        quoted = [s for s in found if s.role == role][:PER_ROLE]
        if quoted:
            lines = "\n".join(
                f"- \u201c{s.text}\u201d {_pick(f'status/{role}', s.text)} {_sign(s)}".rstrip()
                for s in quoted
            )
            parts.append(f"**{LABELS[role]}**\n\n{lines}")
    return "\n\n".join(parts)


def check_answer(sentence: sentence_roles.Sentence) -> str:
    verdict = "Yes." if sentence.role == sentence_roles.FINDING else "No."
    return f"{verdict} {_pick(f'status/{sentence.role}', sentence.text)} {_sign(sentence)}".strip()


def is_primary(xml: bytes) -> bool:
    """Whether the title names neither a review nor a simulation or a tutorial."""
    title = re.search(rb"<article-title[^>]*>(.*?)</article-title>", xml, re.DOTALL)
    words = title[1].decode("utf-8", "replace") if title else "review"
    kinds = (
        r"review|meta-analy|simulation|monte carlo|current opinion|tutorial|critical|perspective"
    )
    kind = re.search(rb'article-type="([^"]*)"', xml)
    reviewed = bool(kind and b"review" in kind[1])
    return not reviewed and re.search(kinds, words, re.IGNORECASE) is None


def passage_rows(
    text: str, section: str, *, name: str, lineage: str, domain: str, primary: bool = True
) -> list[Row]:
    """The rows of one passage: at most one of each kind."""
    low, high = PASSAGE_WORDS
    if not low <= len(text.split()) <= high or re.search(r"\\\w+\s*\{|\{\{|\$", text):
        return []
    found = [s for s in sentence_roles.read(text, section, primary=primary) if s.role]
    if not found:
        return []
    source = name.split("-")[1]
    common = {"lineage": lineage, "domain": domain, "source": source}
    rows = [
        Row(
            id=f"{name}:sort",
            kind="sort",
            question=_evidence(_pick("question/sort", text), text),
            answer=sort_answer(found),
            roles=tuple(sorted({s.role for s in found})),
            **common,
        )
    ]
    # Findings are the rarer half of the yes-or-no question, so they come first.
    ranked = sorted(
        found, key=lambda s: (s.role != sentence_roles.FINDING, sha256(s.text.encode()))
    )
    chosen = ranked[0]
    question = _pick("question/check", text).replace("{quote}", f"\u201c{chosen.text}\u201d")
    rows.append(
        Row(
            id=f"{name}:check",
            kind="check",
            question=_evidence(question, text),
            answer=check_answer(chosen),
            roles=(chosen.role,),
            **common,
        )
    )
    return rows


def _source_rows(job: tuple[str, Mapping[str, Any], bytes, str]) -> list[Row]:
    pmcid, entry, raw, group = job
    if b2_corpus.sha256(raw) != entry["xml_sha256"]:
        raise b2_corpus.CorpusError(f"{pmcid}: stored XML differs from the manifest")
    licence = entry.get("license_uri") or entry.get("inferred_license_uri")
    if re.sub(r"^http://", "https://", str(licence)) not in b2_corpus.APPROVED_LICENCES:
        raise b2_corpus.CorpusError(f"{pmcid}: licence is not approved")
    rows: list[Row] = []
    primary = is_primary(raw)
    for number, passage in enumerate(
        b2_raw.passages_v2(raw, pmcid, effective_license_uri=licence)[0]
    ):
        text = str(passage["text"]).strip()
        subjects = b2_split.subjects(text)
        domains = [d for d in b2_split.DOMAINS if d in subjects]
        if not domains or passage["kind"] != "paragraph":
            continue
        built = passage_rows(
            text,
            str(passage.get("section") or ""),
            name=f"source-{pmcid}-{number:04d}",
            lineage=group,
            domain=domains[0],
            primary=primary,
        )
        if built and built[0].id.rpartition(":")[0] in CONTRADICTORY:
            continue
        if built and not fact_corpus._SCREEN.matches(text):
            rows += built
    return rows


def source_rows(evidence: Path, workers: int = 6, role: str = "train") -> list[Row]:
    split = fact_corpus.load_split()
    group = {p: g for g, members in split["groups"].items() for p in members}
    jobs = [
        (p, entry, raw, group[p])
        for p, (entry, raw) in sorted(fact_corpus.load_sources(evidence).items())
        if split["roles"][p] == role
    ]
    with get_context("spawn").Pool(workers, fact_corpus._enter, (evidence, split)) as pool:
        return [r for found in pool.imap(_source_rows, jobs) for r in found]


# ------------------------------------------------------------------ registered problems


def _problem_key(record: fact_records.ScientificFactRecord) -> str:
    kind, _, rest = record.engine_key.partition(":")
    return "rate" if kind == "rate" else rest.rpartition(":")[2] if kind == "sft" else rest


def _split(text: str) -> tuple[str, str]:
    question, _, answer = text.partition("ANSWER:")
    return question.replace("QUESTION:", "").strip(), answer.strip()


def engine_rows() -> list[Row]:
    """One row per problem type that must be declined, and several with a computed result."""
    records = [
        *fact_corpus.engine_records(),
        *(fact_records.fact_record_rate(5000 + n) for n in range(ENGINE_SEEDS)),
    ]
    rows, seen = [], set()
    for record in records:
        name = f"problem/{_problem_key(record)}"
        if not templates().get(name):
            continue
        if failures := fact_records.validate_fact_record(record):
            raise b2_corpus.CorpusError(f"{record.record_id}: {failures[0]}")
        question, answer = _split(_pick(name, record.record_id))
        inputs = [q.parsed.text for q in record.quantities if q.role == "input"]
        for number, value in enumerate(inputs):
            question = question.replace(f"{{{number}}}", value)
            answer = answer.replace(f"{{{number}}}", value)
        for endpoint in (q for q in record.quantities if q.role == "derived_endpoint"):
            answer = answer.replace("{working}", endpoint.formula_text)
            answer = answer.replace("{result}", endpoint.parsed.text)
        if re.search(r"\{\w*\}", question + answer):
            raise b2_corpus.CorpusError(f"{record.record_id}: a placeholder is left")
        if question in seen:
            continue
        seen.add(question)
        rows.append(
            Row(
                id=f"problem-{record.record_id}",
                lineage=record.lineage_group,
                domain=record.domain,
                kind="problem",
                source="",
                question=question,
                answer=answer,
                roles=(),
            )
        )
    return rows


# ------------------------------------------------------------------ the corpus


def choose(rows: Sequence[Row]) -> list[Row]:
    """Cap each article, drop near-copies and put the rows in salted order."""
    ordered = sorted(rows, key=lambda r: sha256(f"RES-1029|extractive|{r.id}".encode()))
    taken: collections.Counter[str] = collections.Counter()
    checks: collections.Counter[str] = collections.Counter()
    kept: list[Row] = []
    texts: dict[str, list[str]] = collections.defaultdict(list)
    for row in ordered:
        if row.source:
            near = any(
                b2_corpus.jaccard(row.answer, other) >= b2_corpus.DUPLICATE_JACCARD
                for other in texts[row.source + row.kind]
            )
            # A short yes-or-no answer repeats by design. Its question holds the difference.
            if taken[row.source] >= PER_SOURCE or (near and row.kind == "sort"):
                continue
            if row.kind == "check" and row.roles != (sentence_roles.FINDING,):
                if checks[row.roles[0]] >= CHECKS_PER_KIND:
                    continue
                checks[row.roles[0]] += 1
            taken[row.source] += 1
            texts[row.source + row.kind].append(row.answer)
        kept.append(row)
    return kept


def contamination(rows: Sequence[Row], evidence: Path, workers: int = 6) -> list[str]:
    """Rows whose question or answer meets a held-out concept or an excluded text."""
    texts = [f"{r.question}\n{r.answer}" for r in rows]
    flags = fact_corpus.contaminated(texts, evidence, workers)
    return [r.id for r, flag in zip(rows, flags, strict=True) if flag]


def export(rows: Sequence[Row], general: Sequence[Mapping[str, Any]]) -> bytes:
    return teacher_rows.jsonl([*(r.export() for r in rows), *general])
