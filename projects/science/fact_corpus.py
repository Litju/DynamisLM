"""RES-1029 B2: from verified fact records to the exact bytes that a grant can name.

The order is fixed. Records come from licensed sources or registered operations. A mechanical rule
drops passages that cannot carry a lesson. Fixed question wordings are attached, an open-weight
model words the answers, and ``fact_records`` verifies each row again from its own authority. An
independent open-weight model then reads every row with its evidence and can only reject it. A
person audits a random sample of what is left.

Nothing here admits training. That needs the audit and a live RES-416 grant for the exact bytes.
"""

from __future__ import annotations

import collections
import hashlib
import json
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from projects.harness import payload as archive
from projects.harness.charter import SCHEMA, bind
from projects.harness.ledger import canonical, sha256
from projects.harness.runner import Run
from projects.science import (
    b2_corpus,
    b2_raw,
    b2_split,
    benchmark,
    checkpoint_screen,
    fact_records,
    fact_worker,
    student_worker,
    teacher_prompts,
    teacher_rows,
)

WRITER, NATIVE = "projects.science.fact_worker", "projects.science.b3_worker"
CONTROLLERS = ("projects.science.fact_corpus", "projects.harness.colab")
STAGES = ("write-pilot", "review-pilot", "retention", "write", "review")
SEED = 1029
PER_DOMAIN = {"train": 36, "validation": 2}
PILOT_PER_DOMAIN = 4
AUDIT_ROWS = 48
# Registered before any reply: half of the pilot must survive every check and the reviewer.
PILOT_ACCEPTED = 18
MINIMUM_WRITTEN = 0.6
EARLIER = (
    "This is a rerun. Charter fb10425beb1b845699987544844fda1a6ec6ba19098e5347e9ef10336601b256 "
    "ended VETOED with 16 accepted pilot rows against the 18 required. A timing error left 11 of "
    "27 due reviews unsent, and the gate counted them as rejections. Its results were seen before "
    "this charter was frozen: all 16 reviewed rows were accepted, so 2 more acceptances would "
    "have passed. Rows, prompts, checks and the threshold are unchanged. Stage times changed, and "
    "an incomplete pilot now gives no verdict. The first run cost 0.40 units, 1088 s and one of "
    "three allocations."
)
Record = fact_records.ScientificFactRecord
Spec = fact_records.ValidatedInstructionSpec
Pair = tuple[Record, Spec]

# ------------------------------------------------------------------ records

_WORD_LIMITS = (60, 420)
_UNSUITABLE: dict[str, Callable[[Record], bool]] = {
    # The sentence splitter cut inside a citation or an abbreviation.
    "broken quotation": lambda r: any(
        not re.match(r"[\"\u201c\u2018'(]?[A-Z]", f.verbatim_quote) for f in r.empirical_findings
    ),
    "software or supplier": lambda r: bool(
        re.search(
            r"https?://|\b(?:SPSS|Python|M(?:ATLAB|atlab)|Keras|TensorFlow|Excel|JASP|Jamovi"
            r"|R Core Team|GraphPad|Inc|Ltd|GmbH|Corp)\b|\(v?\d+\.\d+\.\d+",
            r.source_passage,
        )
    ),
    "literature search": lambda r: bool(
        re.search(
            r"\b(?:PubMed|Pubmed|Scopus|MEDLINE|Web of Science|SPORTDiscus|PRISMA"
            r"|(?:in|ex)clusion criteria)\b",
            r.source_passage,
        )
    ),
    "unreadable formula": lambda r: bool(re.search(r"\\\w+\s*\{|\{\{", r.source_passage)),
    "length": lambda r: not _WORD_LIMITS[0] <= len(r.source_passage.split()) <= _WORD_LIMITS[1],
    "depends on figures": lambda r: (
        len(re.findall(r"\b(?:Fig(?:ure|s)?|Table|Eq(?:uation|s)?)\b", r.source_passage)) >= 3
    ),
    "states only an aim": lambda r: all(
        re.search(r"\b(?:aim|purpose|objective|goal)s?\b", f.verbatim_quote, re.IGNORECASE)
        for f in r.empirical_findings
    ),
}


def unsuitable(record: Record) -> str:
    """Why a verified passage cannot carry a lesson, or nothing."""
    return next((name for name, test in _UNSUITABLE.items() if test(record)), "")


def _source_records(job: tuple[str, Mapping[str, Any], bytes, str, str]) -> list[Record]:
    pmcid, entry, raw, role, group = job
    if b2_corpus.sha256(raw) != entry["xml_sha256"]:
        raise b2_corpus.CorpusError(f"{pmcid}: stored XML differs from the manifest")
    licence = entry.get("license_uri") or entry.get("inferred_license_uri")
    records, ordinal = [], 0
    for passage in b2_raw.passages_v2(raw, pmcid, effective_license_uri=licence)[0]:
        found = b2_split.subjects(passage["text"])
        domains = [d for d in b2_split.DOMAINS if d in found]
        if _SCREEN.matches(passage["text"]) or not domains:
            continue
        ordinal += 1
        record = fact_records.fact_record_from_jats_passage(
            passage,
            xml_sha256=entry["xml_sha256"],
            split_role=role,
            lineage_group=group,
            domain=domains[0],
            record_ordinal=ordinal,
        )
        if record is not None and not fact_records.validate_fact_record(
            record, split_manifest=_SPLIT, screen=_SCREEN, sources={pmcid: raw}
        ):
            records.append(record)
    return records


_SCREEN: Any = None
_SPLIT: Mapping[str, Any] = {}


def _enter(evidence: Path, split: Mapping[str, Any]) -> None:
    from projects.science.b2_recovery_screen import load_exclusions

    global _SCREEN, _SPLIT
    _SCREEN = load_exclusions(evidence / "RES-1028", evidence / "RES-1029")
    _SPLIT = split


def load_split() -> dict[str, Any]:
    split: dict[str, Any] = json.loads((b2_corpus.DATA / "split-v3.json").read_bytes())
    return split


def load_sources(evidence: Path) -> dict[str, tuple[Mapping[str, Any], bytes]]:
    design, base = (
        json.loads((b2_corpus.DATA / name).read_bytes())
        for name in ("split-v2-inputs.json", "recovery-sources.json")
    )
    store = evidence / "RES-1029/split-v2/store"
    return {
        e["pmcid"]: (e, (store / f"{e['pmcid']}.xml").read_bytes())
        for e in b2_split.combined(design, base)["eligible_sources"]
    }


def supply(evidence: Path, workers: int = 6) -> list[Record]:
    """Every record that its source, the frozen split and the exclusion screen support."""
    split = load_split()
    group = {p: g for g, members in split["groups"].items() for p in members}
    jobs = [
        (p, entry, raw, split["roles"][p], group[p])
        for p, (entry, raw) in sorted(load_sources(evidence).items())
    ]
    with get_context("spawn").Pool(workers, _enter, (evidence, split)) as pool:
        return [r for found in pool.imap(_source_records, jobs) for r in found]


# ------------------------------------------------------------------ registered problems

# Problem types kept for the checkpoint screen: an answerable one and one to decline.
SCREEN_TYPES = ((2, 7), (4, 6))
# The same jumps and the same subtraction as a screen problem, under another name.
_TOO_CLOSE_TO_SCREEN = frozenset({3})
_ANSWERABLE_SEEDS = 8


def screen_items() -> list[checkpoint_screen.Item]:
    pairs = [
        tuple(
            fact_records.fact_record_from_scientific_sft(1048 + seed, index, split_role="screen")
            for index in pair
        )
        for pair in SCREEN_TYPES
        for seed in range(3)
    ]
    return checkpoint_screen.items([(a, b) for a, b in pairs], engine_records())


def engine_records() -> list[Record]:
    """Training problems. Only the problem types with a computed answer are repeated."""
    held = {index for pair in SCREEN_TYPES for index in pair} | _TOO_CLOSE_TO_SCREEN
    categories = [c for c in fact_records._CATEGORY]
    records = []
    for index, category in enumerate(categories):
        if index in held or category not in fact_records._PROBLEMS:
            continue
        first = fact_records.fact_record_from_scientific_sft(SEED, index)
        repeats = 1 if first.refusal.requires_refusal else _ANSWERABLE_SEEDS
        records += [
            fact_records.fact_record_from_scientific_sft(SEED + n, index) for n in range(repeats)
        ]
    records += [fact_records.fact_record_rate(SEED + n) for n in range(_ANSWERABLE_SEEDS)]
    records += fact_records.build_field_testing_refusal_records()
    distinct = {r.engine_setup + r.engine_question: r for r in records}
    return list(distinct.values())


# ------------------------------------------------------------------ rows to write


def _rank(label: str, record: Record) -> str:
    return sha256(f"RES-1029|{label}|{record.record_id}|{record.source_sha256}".encode())


def select(records: Sequence[Record]) -> tuple[list[Pair], dict[str, Any]]:
    """One question per suitable record, capped per domain, in a salted order."""
    dropped: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    kept: dict[str, dict[str, list[Record]]] = {role: {} for role in PER_DOMAIN}
    for record in sorted(records, key=lambda r: _rank("select", r)):
        if record.split_role not in PER_DOMAIN:
            continue
        reason = unsuitable(record)
        dropped[record.split_role][reason or "suitable"] += 1
        if not reason:
            kept[record.split_role].setdefault(record.domain, []).append(record)
    chosen: list[Pair] = []
    for role, limit in PER_DOMAIN.items():
        for domain in sorted(kept[role]):
            # Take turns between lineage groups, so one long review cannot fill a domain.
            queues: dict[str, list[Record]] = {}
            for record in kept[role][domain]:
                queues.setdefault(record.lineage_group, []).append(record)
            picked: list[Record] = []
            while queues and len(picked) < limit:
                for group in sorted(queues):
                    if len(picked) < limit:
                        picked.append(queues[group].pop(0))
                    if not queues[group]:
                        del queues[group]
            for record in picked:
                specs = fact_records.build_instruction_specs(record)
                # About one lesson in three asks how far the evidence can be transferred.
                position = 1 if int(_rank("view", record)[:4], 16) % 3 == 0 else 0
                chosen.append((record, specs[min(position, len(specs) - 1)]))
    chosen += [(r, fact_records.build_instruction_specs(r)[0]) for r in engine_records()]
    return chosen, {role: dict(sorted(c.items())) for role, c in sorted(dropped.items())}


def pilot_rows(pairs: Sequence[Pair]) -> list[Pair]:
    """Four rows from each domain, drawn in salted order from the training rows."""
    taken: collections.Counter[str] = collections.Counter()
    pilot = []
    for pair in sorted(pairs, key=lambda p: _rank("pilot", p[0])):
        if pair[0].split_role == "train" and taken[pair[0].domain] < PILOT_PER_DOMAIN:
            taken[pair[0].domain] += 1
            pilot.append(pair)
    return pilot


_EVIDENCE_PROMPT = """You write the answer to one question in a sport-science course. The student \
sees the question and the evidence below. Everything you state as a fact must be stated in the \
evidence.

EVIDENCE:
{evidence}

QUESTION:
{question}

Write a complete answer that teaches the student how to read this evidence.
1. Begin with the direct answer. Then explain the reasoning, the conditions and the limits. Use \
as much space as the question needs. Headings and lists are allowed where they help.
2. Do not add any result, number, cause, mechanism, study or recommendation that the evidence \
does not state. If the evidence does not say something that matters, say that it is not reported.
3. Copy every number with its unit, sign and comparison exactly, and keep it attached to the same \
group, test and condition. Do not calculate new values.{values}
4. Keep the strength of each statement. "May", "suggests" and "was associated with" stay as they \
are. Do not write that one thing caused another.
5. Write about the science and the measurements, not about the text. Let the wording show what was \
found, what the authors infer and what belongs to the method, without a section for each.
6. Leave out reference numbers in brackets, figure and table numbers, and names of authors.

Write only the answer."""

_SOLUTION_PROMPT = """You write the worked answer to one question in a sport-science course. A \
registered calculation or rule has already settled the answer. The student sees only the question.

QUESTION:
{question}

VERIFIED SOLUTION:
{solution}

Write a complete and clear answer that a student can follow on their own.
1. Begin with the direct answer. Then explain each step and why it is valid. Headings and lists \
are allowed where they help.
2. Keep every number, unit, sign, equation and conclusion of the verified solution. Add no other \
number and no other calculation.
3. Explain what the result supports and what it does not support, using only the points in the \
verified solution.
4. Do not mention a verified solution, a rule or a system.

Write only the answer."""


def write_prompt(record: Record, spec: Spec) -> str:
    if not spec.evidence_visible:
        return _SOLUTION_PROMPT.format(
            question=spec.question,
            solution=fact_records._default_native_answer(record, spec),
        )
    values = ", ".join(q.parsed.text for q in spec.expected_endpoints)
    return _EVIDENCE_PROMPT.format(
        evidence=spec.visible_evidence,
        question=spec.question,
        values=f" The answer must state: {values}." if values else "",
    )


def review_prompt(record: Record, spec: Spec, answer: str) -> str:
    evidence = (
        spec.visible_evidence
        if spec.evidence_visible
        else fact_records._default_native_answer(record, spec)
    )
    return teacher_prompts.review_prompt(evidence, spec.question, answer, spec.evidence_visible)


def _jobs(prompts: Mapping[str, str]) -> bytes:
    return teacher_rows.jsonl(
        [{"id": i, "messages": [{"role": "user", "content": p}]} for i, p in prompts.items()]
    )


# ------------------------------------------------------------------ verification


def _row(record: Record, spec: Spec, text: str) -> fact_records.RenderedSupervisionRow:
    return fact_records.render_native_instruction(record, spec, verbalizer=lambda _r, _s: text)


def _verify(job: tuple[Pair, str, bytes | None]) -> tuple[str, tuple[str, ...]]:
    (record, spec), text, xml = job
    row = _row(record, spec, text)
    _, rejected = teacher_rows.admit_verified_supervision(
        [row],
        {record.record_id: record},
        {spec.spec_id: spec},
        split_manifest=_SPLIT if xml is not None else None,
        screen=_SCREEN,
        sources={record.source_id: xml} if xml is not None else None,
    )
    reasons = [r for found in rejected.values() for r in found]
    if re.search(r"\b(?:Fig(?:ure|s)?\.?|Table)\s*\d|\bPMC\d+|\bet al\b|\[\d+", text):
        reasons.append("format: refers to a figure, a table or a reference")
    if re.search(r"\bverified solution\b|\bas an AI\b", text, re.IGNORECASE):
        reasons.append("format: mentions the writing process")
    return spec.spec_id, tuple(reasons)


def _overlaps(text: str) -> bool:
    held = any(re.search(c, text, re.IGNORECASE) for c in b2_corpus.HELD_OUT_CUES.values())
    return held or bool(_SCREEN.substantive(text))


def contaminated(texts: Sequence[str], evidence: Path, workers: int) -> list[bool]:
    """Whether a general reply reproduces an excluded text or names a held-out concept."""
    with get_context("spawn").Pool(workers, _enter, (evidence, load_split())) as pool:
        return pool.map(_overlaps, texts, chunksize=4)


def clean(reply: Mapping[str, Any]) -> str:
    return re.sub(r"^\s*(?:\**ANSWER:?\**:?)\s*", "", str(reply["text"])).strip()


def verify(
    pairs: Sequence[Pair], replies: Mapping[str, Mapping[str, Any]], evidence: Path, workers: int
) -> dict[str, tuple[str, ...]]:
    """Reasons to reject each row. An empty tuple means that every mechanical check passed."""
    sources = load_sources(evidence)
    jobs: list[tuple[Pair, str, bytes | None]] = []
    out: dict[str, tuple[str, ...]] = {}
    for record, spec in pairs:
        reply = replies.get(spec.spec_id)
        if reply is None or reply["finish"] != "eos" or not clean(reply):
            out[spec.spec_id] = ("incomplete reply",)
            continue
        xml = sources[record.source_id][1] if record.study_specific else None
        jobs.append(((record, spec), clean(reply), xml))
    with get_context("spawn").Pool(workers, _enter, (evidence, load_split())) as pool:
        out |= dict(pool.imap(_verify, jobs, chunksize=4))
    return out


# ------------------------------------------------------------------ the study


def retention_slots(prompts: Sequence[Mapping[str, Any]]) -> list[student_worker.Slot]:
    return [
        student_worker.Slot(f"retention/{p['id']}", n, str(p["text"]))
        for n, p in enumerate(prompts)
    ]


class Study:
    """The frozen inputs and every step that is computed from the retained replies."""

    def __init__(
        self,
        records: Sequence[Record],
        retention: Sequence[Mapping[str, Any]],
        evidence: Path,
        *,
        workers: int = 6,
        script: Callable[[str, Record, Spec], str] | None = None,
    ) -> None:
        self.pairs, self.dropped = select(records)
        self.pilot = pilot_rows(self.pairs)
        self.retention = retention_slots(retention)
        self.evidence, self.workers, self.script = evidence, workers, script
        self._overlap: dict[str, list[bool]] = {}
        self._checked: dict[str, dict[str, tuple[str, ...]]] = {}

    def digest(self) -> str:
        return sha256(
            canonical(
                {
                    "rows": {s.spec_id: sha256(write_prompt(r, s).encode()) for r, s in self.pairs},
                    "pilot": [s.spec_id for _, s in self.pilot],
                    "retention": [asdict(s) for s in self.retention],
                }
            )
        )

    def rows(self, stage: str) -> list[Pair]:
        """The pilot rows are written once and keep their replies."""
        if stage.endswith("-pilot"):
            return self.pilot
        early = {s.spec_id for _, s in self.pilot}
        rest = [p for p in self.pairs if p[1].spec_id not in early]
        # A stage that ends early then loses a random part, and not one domain or view.
        return sorted(rest, key=lambda p: _rank("queue", p[0]))

    def written(self, run: Run, stage: str) -> dict[str, dict[str, Any]]:
        return teacher_rows.by_id(run.artifact(stage, "replies.jsonl"))

    def mechanical(self, run: Run, stage: str) -> dict[str, tuple[str, ...]]:
        """Checks of one writing stage, recomputed from its retained replies."""
        raw = run.artifact(stage, "replies.jsonl")
        key = sha256(raw)
        if key not in self._checked:
            self._checked[key] = verify(
                self.rows(stage), teacher_rows.by_id(raw), self.evidence, self.workers
            )
        return self._checked[key]

    def review_jobs(self, run: Run, stage: str) -> dict[str, str]:
        write = stage.replace("review", "write")
        replies, reasons = self.written(run, write), self.mechanical(run, write)
        return {
            s.spec_id: review_prompt(r, s, clean(replies[s.spec_id]))
            for r, s in self.rows(write)
            if not reasons[s.spec_id]
        }

    def payload(self, run: Run, stage: str) -> bytes:
        if run.charter["data"][0]["sha256"] != self.digest():
            raise ValueError("the rows differ from the ones in the charter")
        generation = run.charter["generation"]
        if stage == "retention":
            request = {
                **generation["retention"],
                "backend": generation["backend"],
                "task": "generate",
                "arm": "base",
                "foundation": run.charter["foundation"],
            }
            files = {"slots.json": canonical([asdict(s) for s in self.retention])}
            if generation["backend"] == "fixture":
                files["script.json"] = canonical(
                    {s.key: {"base": "Hello."} for s in self.retention}
                )
            return archive.build(NATIVE, request, files)
        role = "writer" if stage.startswith("write") else "reviewer"
        prompts = (
            {s.spec_id: write_prompt(r, s) for r, s in self.rows(stage)}
            if role == "writer"
            else self.review_jobs(run, stage)
        )
        if not prompts:
            raise ValueError(f"{stage}: no row is left to send")
        files = {"rows.jsonl": _jobs(prompts)}
        if generation["backend"] == "fixture":
            assert self.script is not None
            by_id = {s.spec_id: (r, s) for r, s in self.pairs}
            files["script.json"] = canonical({i: self.script(role, *by_id[i]) for i in prompts})
        request = {
            "role": role,
            "backend": generation["backend"],
            "base": 1000 * (STAGES.index(stage) + 1),
            "seconds": run.charter.stage(stage)["seconds"],
        }
        return archive.build(WRITER, request, files)

    def validators(self) -> dict[str, Callable[[Mapping[str, bytes]], None]]:
        def complete(stage: str) -> Callable[[Mapping[str, bytes]], None]:
            rows = self.rows(stage)
            wanted = {s.spec_id for _, s in rows}
            sent = {s.spec_id: sha256(write_prompt(r, s).encode()) for r, s in rows}

            def check(files: Mapping[str, bytes]) -> None:
                found = teacher_rows.by_id(files["replies.jsonl"])
                if not found or set(found) - wanted:
                    raise ValueError(f"{stage}: no reply, or a reply to an unknown row")
                failed = sum(r["finish"] == "error" for r in found.values())
                if failed > fact_worker.MAXIMUM_ERRORS * len(found):
                    raise ValueError(f"{stage}: {failed} requests failed")
                if not stage.startswith("write"):
                    return
                # The pilot decides for the whole study, so it must be whole itself.
                if stage == "write-pilot" and set(found) != wanted:
                    raise ValueError(f"{stage}: {len(wanted) - len(found)} rows were not written")
                # A slow stage may end early. A row without a reply is rejected, not repeated.
                if len(found) < MINIMUM_WRITTEN * len(wanted):
                    raise ValueError(f"{stage}: only {len(found)} of {len(wanted)} rows written")
                if any(r["prompt_sha256"] != sent[i] for i, r in found.items()):
                    raise ValueError(f"{stage}: a reply answers another prompt")

            return check

        def retained(files: Mapping[str, bytes]) -> None:
            student_worker.read_replies(files["replies.jsonl"], self.retention, seed=SEED)

        return {**{s: complete(s) for s in STAGES if s != "retention"}, "retention": retained}

    def verdicts(self, run: Run, stage: str) -> dict[str, tuple[str, ...]]:
        """Mechanical reasons first, then the reviewer's. No verdict means rejection."""
        reasons = dict(self.mechanical(run, stage))
        reviews = self.written(run, stage.replace("write", "review"))
        for name, found in reasons.items():
            if found:
                continue
            reply = reviews.get(name)
            verdict = (
                teacher_prompts.parse_review(reply["text"])
                if reply and reply["finish"] == "eos"
                else None
            )
            if reply is None:
                reasons[name] = ("reviewer: not reviewed in time",)
            elif verdict is None:
                reasons[name] = ("reviewer: no usable verdict",)
            elif not verdict["admits"]:
                reasons[name] = (f"reviewer: {'SEVERE' if verdict['severe'] else 'rejected'}",)
        return reasons

    def gate(self, run: Run, stage: str) -> bool:
        due = self.review_jobs(run, stage)
        if missing := set(due) - set(self.written(run, stage)):
            # A verdict on part of the pilot would confuse a slow stage with poor rows.
            raise ValueError(f"{stage}: {len(missing)} of {len(due)} rows were not reviewed")
        accepted = sum(not r for r in self.verdicts(run, "write-pilot").values())
        return accepted >= PILOT_ACCEPTED

    def admitted(self, run: Run) -> list[Any]:
        """Rows that survive everything, in salted order, with near-duplicates removed."""
        rows = []
        for stage in ("write-pilot", "write"):
            replies, reasons = self.written(run, stage), self.verdicts(run, stage)
            for record, spec in self.rows(stage):
                if not reasons[spec.spec_id]:
                    rows.append(_row(record, spec, clean(replies[spec.spec_id])))
        rows.sort(key=lambda r: sha256(f"RES-1029|order|{r.id}".encode()))
        kept: list[Any] = []
        for row in rows:
            answer = row.messages[1]["content"]
            if row.origin_kind == fact_records.OriginKind.ENGINE_REGISTERED.value or all(
                b2_corpus.jaccard(answer, k.messages[1]["content"]) < b2_corpus.DUPLICATE_JACCARD
                for k in kept
            ):
                kept.append(row)
        return kept

    def retention_rows(self, run: Run) -> list[dict[str, Any]]:
        """The foundation's own finished replies to general prompts written by people."""
        replies = student_worker.read_replies(
            run.artifact("retention", "replies.jsonl"), self.retention, seed=SEED
        )
        texts = [replies[s.key]["text"].strip() for s in self.retention]
        key = sha256(canonical(texts))
        if key not in self._overlap:
            self._overlap[key] = contaminated(texts, self.evidence, self.workers)
        return [
            {
                "id": slot.key,
                "lineage": f"oasst1:{slot.key.partition('/')[2]}",
                "messages": [
                    {"role": "user", "content": slot.prompt},
                    {"role": "assistant", "content": text},
                ],
            }
            for slot, text, excluded in zip(self.retention, texts, self._overlap[key], strict=True)
            if replies[slot.key]["finish"] == "eos" and text and not excluded
        ]

    def train_bytes(self, run: Run) -> bytes:
        """The exact bytes that the audit samples and the grant names."""
        science = [r for r in self.admitted(run) if r.split_role == "train"]
        return teacher_rows.training_export(science) + teacher_rows.jsonl(self.retention_rows(run))

    def analyse(self, run: Run) -> dict[str, Any]:
        verdicts = {s: self.verdicts(run, s) for s in ("write-pilot",)}
        metrics: dict[str, Any] = {
            "pilot_accepted": sum(not r for r in verdicts["write-pilot"].values()),
        }
        if not run.completed("review"):
            return metrics
        verdicts["write"] = self.verdicts(run, "write")
        reasons = collections.Counter(
            r.partition(":")[0] if not r.startswith("reviewer") else r
            for found in verdicts.values()
            for why in found.values()
            for r in sorted({w.partition(":")[0] if "reviewer" not in w else w for w in why})
        )
        rows = self.admitted(run)
        train = [r for r in rows if r.split_role == "train"]
        domains = collections.Counter(r.domain for r in train)
        words = sorted(len(r.messages[1]["content"].split()) for r in train)
        return {
            **metrics,
            "candidates": len(self.pairs),
            "train_rows": len(train),
            "validation_rows": len(rows) - len(train),
            "train_lineages": len({r.lineage_group for r in train}),
            "smallest_domain": min(domains.get(d, 0) for d in benchmark.DOMAINS),
            "by_domain": dict(sorted(domains.items())),
            "by_origin": dict(sorted(collections.Counter(r.origin_kind for r in train).items())),
            "by_view": dict(sorted(collections.Counter(r.view_kind for r in train).items())),
            "median_words": words[len(words) // 2],
            "retention_rows": len(self.retention_rows(run)),
            "rejections": dict(sorted(reasons.items())),
            "unsuitable": self.dropped,
            "train_sha256": sha256(self.train_bytes(run)),
        }


def charter(
    study: Study,
    *,
    backend: str,
    budget: Mapping[str, Any],
    stage_seconds: Mapping[str, float],
    authorization: Mapping[str, Any],
    minimum_rows: int,
    minimum_per_domain: int,
) -> bytes:
    return canonical(
        {
            "schema": SCHEMA,
            "id": "RES-1029-FACT-CORPUS-2",
            "mission": "RES-1029",
            "track": "science",
            "purpose": "ENGINEERING_QUALIFICATION",
            "hypothesis": (
                "An open-weight writer that only words verified facts yields enough rows in every "
                "domain that pass the mechanical checks and an independent open-weight reviewer."
            ),
            "if_unfavourable": (
                "The writer or the checks cannot supply a corpus from these records. Nothing is "
                "trained, and nothing follows about adaptation."
            ),
            "arms": ["mechanical checks", "mechanical checks and reviewer"],
            "conditions": ["evidence shown", "self-contained problem"],
            "controls": ["a gated pilot of four rows per domain before the full set", EARLIER],
            "foundation": {
                "model": "Qwen/Qwen3-4B-Instruct-2507",
                "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
            },
            "data": [
                {
                    "name": "rows" if role == "train" else role,
                    "sha256": study.digest(),
                    "role": role,
                    "rights": rights,
                    "lineages": lineages,
                }
                for role, rights in (
                    ("train", "CC BY or CC0 articles, registered problems, Apache-2.0 prompts"),
                    ("validation", "CC BY or CC0 articles"),
                )
                if (
                    lineages := sorted(
                        {r.lineage_group for r, _ in study.pairs if r.split_role == role}
                    )
                )
            ],
            "generation": {
                "backend": backend,
                "writer": "Qwen/Qwen3-14B-GGUF",
                "reviewer": "ggml-org/gpt-oss-20b-GGUF",
                "retention": {
                    "seed": SEED,
                    "budget": 1536,
                    "sampling": {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20},
                    "concurrency": 16,
                },
            },
            "training": None,
            "analysis": {
                "cluster": "source lineage group",
                "metrics": [
                    "pilot_accepted",
                    "candidates",
                    "train_rows",
                    "validation_rows",
                    "train_lineages",
                    "smallest_domain",
                    "by_domain",
                    "by_origin",
                    "by_view",
                    "median_words",
                    "retention_rows",
                    "rejections",
                    "unsuitable",
                    "train_sha256",
                ],
                "primary": "train_rows",
                "draws": 1000,
                "seed": SEED,
                "minimum_clusters": 5,
                "margin": 0,
            },
            "budget": dict(budget),
            "stages": [
                {
                    "name": name,
                    "module": NATIVE if name == "retention" else WRITER,
                    "outputs": ["replies.jsonl"],
                    "seconds": stage_seconds[name],
                    "attempts": 2,
                    "gated": name == "review-pilot",
                    "uses": ["gpu"] if backend == "native" else [],
                }
                for name in STAGES
            ],
            "decisions": [
                {"decision": "VETOED", "when": [["pilot_accepted", "<", PILOT_ACCEPTED]]},
                {
                    "decision": "ENGINEERING_READY",
                    "when": [
                        ["train_rows", ">=", minimum_rows],
                        ["smallest_domain", ">=", minimum_per_domain],
                    ],
                },
            ],
            "controllers": list(CONTROLLERS),
            "bindings": bind(
                [WRITER, NATIVE, *CONTROLLERS],
                [
                    f"projects/science/b2/{name}"
                    for name in (
                        "split-v3.json",
                        "split-v2-inputs.json",
                        "recovery-sources.json",
                        "corpus-report.json",
                        "question-wordings.json",
                    )
                ],
            ),
            "authorization": dict(authorization),
        }
    )


# ------------------------------------------------------------------ the human audit


def audit_sample(train: bytes) -> list[dict[str, Any]]:
    """A simple random sample of the science rows, drawn from the digest of the exact bytes.

    Retention rows are the foundation's own replies to general prompts. They are screened by the
    machine and are outside this sample.
    """
    rows = [json.loads(line) for line in train.splitlines()]
    science = sorted((r for r in rows if not r["id"].startswith("retention/")), key=_row_id)
    rng = random.Random(f"RES1029-audit|{sha256(train)}")
    drawn = rng.sample(science, min(AUDIT_ROWS, len(science)))
    return [
        {
            "id": hashlib.sha256(f"{sha256(train)}|{r['id']}".encode()).hexdigest()[:12],
            "question": r["messages"][0]["content"],
            "answer": r["messages"][1]["content"],
        }
        for r in drawn
    ]


def _row_id(row: Mapping[str, Any]) -> str:
    return str(row["id"])


AUDIT_MINIMUM_ACCURATE = 46


def audit_result(train: bytes, review: Mapping[str, Any]) -> dict[str, Any]:
    """The registered gate: at least 46 of 48 accurate, and no severe error."""
    wanted = {r["id"] for r in audit_sample(train)}
    grades = {str(g["id"]): g for g in review["grades"]}
    if (
        review.get("kind") != "human"
        or not str(review.get("reviewer") or "").strip()
        or review.get("train_sha256") != sha256(train)
        or len(grades) != len(review["grades"])
        or set(grades) != wanted
        or any(
            type(g.get("accurate")) is not bool or type(g.get("severe")) is not bool
            for g in grades.values()
        )
    ):
        raise ValueError("the audit needs one named person and a definite grade for every row")
    accurate = sum(g["accurate"] and not g["severe"] for g in grades.values())
    severe = sum(g["severe"] for g in grades.values())
    needed = AUDIT_MINIMUM_ACCURATE if len(wanted) == AUDIT_ROWS else len(wanted)
    return {
        "rows": len(wanted),
        "accurate": accurate,
        "severe": severe,
        "passed": len(wanted) == AUDIT_ROWS and accurate >= needed and severe == 0,
    }


# ------------------------------------------------------------------ command line

STAGE_SECONDS = {
    "write-pilot": 1200,
    "review-pilot": 1000,
    "retention": 1300,
    "write": 2500,
    "review": 2600,
}


def native_study(evidence: Path) -> Study:
    from projects.science import retention

    prompts = retention.select(
        evidence / "RES-1029/retention-v2/oasst1-ready.trees.jsonl.gz", benchmark.load()
    )
    return Study(supply(evidence), prompts, evidence)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "dispatch", "conclude", "replay", "audit"))
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--charter", help="the reviewed SHA-256")
    parser.add_argument("--authorization", type=Path, help="JSON: quote, units, seconds, ...")
    args = parser.parse_args(argv)
    study = native_study(args.evidence)
    if args.action == "prepare":
        gpu = json.loads(args.authorization.read_bytes())
        raw = charter(
            study,
            backend="native",
            budget={k: gpu[k] for k in ("units", "seconds", "allocations")}
            | {"max_rate": 1.5, "purchase": False},
            stage_seconds=STAGE_SECONDS,
            authorization={"gpu": gpu, "training_grant": None},
            minimum_rows=150,
            minimum_per_domain=5,
        )
        run = Run.create(args.run, raw, sha256(raw))
        counts = collections.Counter((r.split_role, r.domain) for r, _ in study.pairs)
        shown = {f"{role}/{domain}": n for (role, domain), n in sorted(counts.items())}
        print(json.dumps({"charter": run.charter.digest, "rows": shown, "dropped": study.dropped}))
        return 0
    run = Run.open(args.run, args.charter)
    if args.action == "dispatch":
        from projects.harness.colab import ColabRuntime

        status = run.execute(
            ColabRuntime(args.run), study.payload, validators=study.validators(), gate=study.gate
        )
        print(json.dumps(status))
    elif args.action == "conclude":
        print(json.dumps(run.conclude(study.analyse)))
    elif args.action == "replay":
        print(json.dumps(run.replay(study.analyse)))
    else:
        train = study.train_bytes(run)
        folder = args.run / "corpus"
        folder.mkdir(mode=0o700, exist_ok=True)
        (folder / "train.jsonl").write_bytes(train)
        (folder / "audit.json").write_bytes(canonical(audit_sample(train)))
        print(json.dumps({"train_sha256": sha256(train), "rows": len(train.splitlines())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
