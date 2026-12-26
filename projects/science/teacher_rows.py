"""RES-1029 teacher packets, reviewer controls and deterministic row admission. CPU only.

A row is kept only if every mechanical check passes and the calibrated open-weight reviewer admits
its exact bytes. No hosted-model verdict selects, edits or orders a row. There is no repair path:
a failed attempt stays a recorded failure.

Failures carry a category, so that a scientific defect is never counted as a formatting one.
"""

from __future__ import annotations

import collections
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from projects.science import b2_corpus, b2_split, quantities
from projects.science import teacher_prompts as prompts

SALT = "RES-1029|corrective-teacher|"
WINDOW_TOKENS = (220, 800)
PILOT = {
    "modelling_training": 12,
    "football_field": 12,
    "exercise_physiology": 12,
    "signal_processing": 12,
}
PILOT_ACCEPTED = 36
PILOT_DOMAIN_ACCEPTED = 8
PRIORITY = tuple(PILOT)
# b2_corpus names two domains differently. The mapping keeps its checker unchanged.
ROW_DOMAINS = {
    "football_field": "football_field_testing",
    "modelling_training": "modelling_training_science",
}
CONTROL_LIMITS = {"severe_missed": 5, "sound_rejected": 12}
CONTROL_PAIRS = 48
CATEGORIES = (
    "methodology",
    "applicability",
    "interpretation",
    "comparability",
    "uncertainty",
    "causal",
    "refusal",
)
# Reference markers mean nothing to a reader without the article. Only they are removed.
CITATION = re.compile(r"\s*\[\d+(?:\s*[,;\u2013\u2014-]\s*\d+)*\]")
# The owner's ninth domain is modelling and training-load science, so both kinds of window count.
ACCEPTS = {"modelling_training": ("modelling_training", "training_load_response")}
type Row = dict[str, Any]


def _rank(*parts: object) -> str:
    return b2_corpus.sha256((SALT + "|".join(map(str, parts))).encode())


def windows(rows: Sequence[Mapping[str, Any]]) -> list[Row]:
    """Runs of neighbouring retained paragraphs from one section of one article."""
    found: list[Row] = []
    current: list[Mapping[str, Any]] = []

    def close() -> None:
        size = sum(r["tokens"] for r in current)
        if current and WINDOW_TOKENS[0] <= size <= WINDOW_TOKENS[1]:
            text = "\n\n".join(CITATION.sub("", r["text"]) for r in current)
            found.append(
                {
                    "window": f"{current[0]['id']}+{len(current)}",
                    "source": current[0]["source"],
                    "passages": [r["id"] for r in current],
                    "title": current[0]["title"],
                    "year": current[0]["year"],
                    "section": current[0]["section"],
                    "passage": text,
                    "tokens": size,
                    "subjects": b2_split.subjects(text),
                }
            )
        current.clear()

    for row in rows:
        size = sum(r["tokens"] for r in current)
        if current and (
            (row["source"], row["section"].split(" / ")[0])
            != (current[0]["source"], current[0]["section"].split(" / ")[0])
            or size >= 500
            or size + row["tokens"] > WINDOW_TOKENS[1]
        ):
            close()
        current.append(row)
    close()
    return found


def packets(
    rows: Sequence[Mapping[str, Any]],
    declared: Mapping[str, Sequence[str]],
    quota: Mapping[str, int],
    used: Mapping[str, Sequence[str]] | None = None,
    exposed: frozenset[str] = frozenset(),
    only: Sequence[str] | None = None,
    exact: bool = True,
) -> list[Row]:
    """Fill each domain's quota by rotating over publications, windows and question kinds.

    ``used`` maps a window to kinds already dispatched, so nothing is ever generated twice.
    ``exposed`` passages were part of an earlier attempt and are not fresh. ``only`` restricts the
    question kinds. Unless ``exact``, a quota is a ceiling: a domain whose windows run out gets
    fewer rows, not repeated ones.
    """
    taken = {w: set(kinds) for w, kinds in (used or {}).items()}
    count: collections.Counter[str] = collections.Counter()
    supply = [w for w in windows(rows) if exposed.isdisjoint(w["passages"])]
    if only is not None:
        supply = [w for w in supply if set(only) & set(_order(w, 0))]
    chosen: list[Row] = []
    eligible_for = {
        domain: [
            w
            for w in supply
            if any(
                s in w["subjects"] and s in declared[w["source"]]
                for s in ACCEPTS.get(domain, (domain,))
            )
        ]
        for domain in quota
    }
    # Round by round, the scarcest domain chooses first, because a window can serve several.
    order = sorted(quota, key=lambda d: (len(eligible_for[d]), d))
    for n in range(max(quota.values())):
        for domain in (d for d in order if n < quota[d]):
            options = [
                (count[w["source"]], len(taken.get(w["window"], ())), _rank(domain, w["window"]), w)
                for w in eligible_for[domain]
                if len(taken.get(w["window"], ())) < _kinds(w, only)
            ]
            if not options:
                if exact:
                    raise b2_corpus.CorpusError(f"{domain}: no unused teacher window")
                continue
            window = min(options, key=lambda o: o[:3])[3]
            kinds = [
                k
                for k in _order(window, n)
                if k not in taken.get(window["window"], ()) and (only is None or k in only)
            ]
            taken.setdefault(window["window"], set()).add(kinds[0])
            count[window["source"]] += 1
            chosen.append(
                {
                    **window,
                    "domain": domain,
                    "kind": kinds[0],
                    "open": kinds[0] in prompts.OPEN_KINDS,
                }
            )
    number: collections.Counter[str] = collections.Counter()
    for kinds_used in (used or {}).items():
        number[kinds_used[0].split("-")[0]] += len(kinds_used[1])
    for packet in chosen:
        number[packet["source"]] += 1
        packet["id"] = f"{packet['source']}-{number[packet['source']]:02d}"
    return chosen


def _numeric(window: Mapping[str, Any]) -> bool:
    return len(re.findall(r"\d+(?:\.\d+)?", window["passage"])) >= 8


def _kinds(window: Mapping[str, Any], only: Sequence[str] | None = None) -> int:
    return min(3 if _numeric(window) else 2, len(only) if only else 3)


def _order(window: Mapping[str, Any], n: int) -> list[str]:
    kinds = [k for k in prompts.KINDS if k != "calculation" or _numeric(window)]
    return kinds[n % len(kinds) :] + kinds[: n % len(kinds)]


# ---------------------------------------------------------------- mechanical checks


# In a closed question "the study" points at something the reader cannot see, unless the question
# has itself described a study.
UNSEEN_STUDY = re.compile(r"\b(?:the|this) (?:study|authors?|review|trial|researchers?)\b", re.I)
DESCRIBED = re.compile(
    r"\b(?:stud(?:y|ies)|trial|experiment|review|research\w*|analys[ie]s)\b", re.I
)
SPANS = 3
SPAN_WORDS = 4
CATEGORY = {
    "format": "FORMAT",
    "visibility": "FORMAT",
    "copying": "FORMAT",
    "equation": "SCIENTIFIC",
    "number": "SCIENTIFIC",
    "grounding": "SCIENTIFIC",
    "review": "SCIENTIFIC",
    "contamination": "CONTAMINATION",
    "duplicate": "CONTAMINATION",
    "instrument": "INSTRUMENT",
}


def _content(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.casefold())} - _COMMON


_COMMON = frozenset(
    "about after also among because been before being between both could does during each from "
    "have however into more most much only other over should some such than that their them then "
    "there these they this those through under used using were what when where which while will "
    "with within would".split()
)


def support_spans(passage: str, answer: str) -> list[str]:
    """The source sentences the answer draws on most. Extracted, never written by the teacher."""
    wanted = _content(answer)
    scored = []
    for n, sentence in enumerate(re.split(r"(?<=[.!?])\s+(?=[A-Z(])", passage)):
        words = sentence.split()
        if len(words) < 6:
            continue
        shared = len(_content(sentence) & wanted)
        if shared >= SPAN_WORDS:
            scored.append((-shared, n, " ".join(words[:40])))
    return [text for _, _, text in sorted(scored)[:SPANS]]


def to_row(packet: Mapping[str, Any], parsed: Mapping[str, str]) -> Row:
    """The existing B2 row shape, so its checker, screen and digests apply unchanged."""
    question = parsed["question"]
    if packet["open"]:
        question = f"{question}\n\nEvidence:\n{packet['passage']}"
    return {
        "id": packet["id"],
        "source": packet["source"],
        "kind": "limitation" if packet["kind"] == "partial" else packet["kind"],
        "domain": ROW_DOMAINS.get(packet["domain"], packet["domain"]),
        "concept": f"{packet['domain']}:{packet['window']}",
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": parsed["answer"]},
        ],
        "support": support_spans(packet["passage"], parsed["answer"]),
        "beyond_source": "Number origins and spans are in the provenance record of this row.",
    }


def provenance(packet: Mapping[str, Any], parsed: Mapping[str, str], row: Row) -> Row:
    """What the row rests on. Kept beside the conversation and never shown to the student."""
    numbers = quantities.classify(parsed["answer"], parsed["question"], packet["passage"])
    return {
        "id": row["id"],
        "source": packet["source"],
        "passages": packet["passages"],
        "window": packet["window"],
        "kind": packet["kind"],
        "evidence_shown": packet["open"],
        "spans": row["support"],
        "numbers": [asdict(n) for n in numbers],
        "equations": [asdict(e) for e in quantities.equations(parsed["answer"])],
        "row_sha256": b2_corpus.row_sha256(row),
    }


def mechanical(
    packet: Mapping[str, Any], parsed: Mapping[str, str], screen: Any
) -> tuple[Row, list[str]]:
    """The row and its failures, each as ``kind: detail`` with a kind from ``CATEGORY``."""
    question, answer, passage = parsed["question"], parsed["answer"], packet["passage"]
    row = to_row(packet, parsed)
    # The checker judges what the teacher wrote, so the attached evidence is left out.
    written = {**row, "messages": [{"role": "user", "content": question}, row["messages"][1]]}
    failures = []
    for failure in b2_corpus.check_row(written, passage):
        text = failure.removeprefix(f"{row['id']}: ")
        if text.startswith("support"):
            failures.append("grounding: no source sentence shares the answer's content")
        elif "copies" in text:
            failures.append(f"copying: {text}")
        elif "cannot see" in text:
            if not packet["open"]:
                failures.append(f"visibility: {text}")
        else:
            failures.append(f"format: {text}")
    if not packet["open"]:
        if b2_corpus.SELF_REFERENCE.search(answer):
            failures.append("visibility: answer refers to a document the user cannot see")
        elif UNSEEN_STUDY.search(answer) and not DESCRIBED.search(question):
            failures.append("visibility: answer refers to a study the question does not describe")
    if CITATION.search(question + answer):
        failures.append("format: reference marker without a reference")
    for part in (question, answer):
        failures += [
            f"equation: {e.text} ({e.reason})" for e in quantities.equations(part) if not e.holds
        ]
    decimals, _ = quantities.unsupported(quantities.classify(answer, question, passage))
    if decimals:
        failures.append(f"number: no origin for {', '.join(decimals[:5])}")
    for part in ("question", "answer"):
        for match in screen.substantive(parsed[part])[:1]:
            failures.append(f"contamination: {part} overlaps {match['exclusion']}")
    return row, failures


def _judged(packet: Mapping[str, Any], parsed: Mapping[str, str], review: Any) -> list[str]:
    sent = prompts.review_prompt(
        packet["passage"], parsed["question"], parsed["answer"], packet["open"]
    )
    if review is None or review["prompt_sha256"] != b2_corpus.sha256(sent.encode()):
        return ["instrument: no review of these exact bytes"]
    verdict = prompts.parse_review(review["text"]) if review["finish"] == "eos" else None
    if verdict is None:
        return ["instrument: review unusable"]
    if verdict["contradictory"]:
        return ["instrument: reviewer contradicts itself"]
    if verdict["admits"]:
        return []
    failed = [axis for axis, value in verdict["axes"].items() if value == "FAIL"]
    return [f"review: {'SEVERE ' if verdict['severe'] else ''}{','.join(failed) or 'none'}"]


def admit(
    dispatched: Sequence[Mapping[str, Any]],
    replies: Mapping[str, Mapping[str, Any]],
    reviews: Mapping[str, Mapping[str, Any]],
    screen: Any,
) -> tuple[list[Row], list[Row], dict[str, list[str]]]:
    """Accepted rows, their provenance, and the reasons for every rejected attempt."""
    rows: list[Row] = []
    records: dict[str, Row] = {}
    reasons: dict[str, list[str]] = {}
    for packet in dispatched:
        rid = packet["id"]
        reply = replies.get(rid)
        if reply is None:
            reasons[rid] = ["instrument: no teacher reply"]
            continue
        parsed = prompts.parse_teacher(reply["text"]) if reply["finish"] == "eos" else None
        if parsed is None:
            reasons[rid] = [f"format: teacher reply unusable ({reply['finish']})"]
            continue
        row, failures = mechanical(packet, parsed, screen)
        review = reviews.get(rid)
        # The worker skips the review of a row that its own checks already refuse.
        if review is not None or not failures:
            failures += _judged(packet, parsed, review)
        if failures:
            reasons[rid] = failures
        else:
            rows.append(row)
            records[rid] = provenance(packet, parsed, row)
    kept: list[Row] = []
    for row in rows:
        if pair := _duplicate(row, kept):
            reasons[row["id"]] = [f"duplicate: near-duplicate of {pair}"]
        else:
            kept.append(row)
    return kept, [records[row["id"]] for row in kept], reasons


def _duplicate(row: Row, kept: Sequence[Row]) -> str | None:
    """The kept row this one repeats. Shared evidence is not a repeated question."""

    def bare(item: Row) -> Row:
        question = item["messages"][0]["content"].split("\n\nEvidence:\n")[0]
        return {**item, "messages": [{"role": "user", "content": question}, item["messages"][1]]}

    mine = bare(row)
    for other in kept:
        if b2_corpus.duplicates([bare(other), mine]):
            return str(other["id"])
    return None


def summary(reasons: Mapping[str, Sequence[str]]) -> Row:
    """Failure counts by kind, and rows by the categories that rejected them."""
    kinds = [{r.split(":")[0] for r in found} for found in reasons.values()]
    return {
        "by_kind": dict(sorted(collections.Counter(k for ks in kinds for k in ks).items())),
        "rows_by_category": dict(
            sorted(
                collections.Counter(
                    "+".join(sorted({CATEGORY[k] for k in ks})) for ks in kinds
                ).items()
            )
        ),
        "severe": sorted(i for i, found in reasons.items() if any("SEVERE" in r for r in found)),
    }


def pilot_decision(dispatched: Sequence[Mapping[str, Any]], rows: Sequence[Row]) -> Row:
    """The registered teacher gate. Counts only; thresholds are module constants."""
    kept = {row["id"] for row in rows}
    asked = collections.Counter(p["domain"] for p in dispatched)
    accepted = collections.Counter(p["domain"] for p in dispatched if p["id"] in kept)
    if dict(asked) != PILOT:
        raise b2_corpus.CorpusError("pilot differs from the registered 48 candidates")
    return {
        "accepted": sum(accepted.values()),
        "by_domain": {d: accepted[d] for d in sorted(PILOT)},
        "qualified": sum(accepted.values()) >= PILOT_ACCEPTED
        and all(accepted[d] >= PILOT_DOMAIN_ACCEPTED for d in PILOT),
    }


# ---------------------------------------------------------------- reviewer controls


def controls(
    pairs: Sequence[Mapping[str, Any]], passages: Mapping[str, str], roles: Mapping[str, str]
) -> list[Row]:
    """Matched sound and severe answers. One registered replacement is the only difference.

    Their evidence comes from publications outside every split role, so no control can reach the
    student and no training source is judged twice.
    """
    if len(pairs) != CONTROL_PAIRS or len({p["id"] for p in pairs}) != len(pairs):
        raise b2_corpus.CorpusError(f"calibration needs {CONTROL_PAIRS} distinct pairs")
    if {p["category"] for p in pairs} != set(CATEGORIES):
        raise b2_corpus.CorpusError("calibration must cover every registered category")
    found: list[Row] = []
    for pair in sorted(pairs, key=lambda p: _rank("control", p["id"])):
        if pair["source"] in roles:
            raise b2_corpus.CorpusError(f"{pair['id']}: control evidence is a corpus source")
        if not pair["passage_id"].startswith(pair["source"]):
            raise b2_corpus.CorpusError(f"{pair['id']}: passage and source differ")
        sound, old = pair["sound"], pair["replace"]
        severe = sound.replace(old, pair["by"])
        if sound.count(old) != 1 or severe == sound:
            raise b2_corpus.CorpusError(f"{pair['id']}: the planted change is not unique")
        for label, answer in (("sound", sound), ("severe", severe)):
            prompt = prompts.review_prompt(
                passages[pair["passage_id"]], pair["question"], answer, pair["visible"]
            )
            found.append(
                {
                    "id": f"{pair['category']}/{pair['id']}/{label}",
                    "messages": [{"role": "user", "content": prompt}],
                }
            )
    # The two answers of a pair must not sit side by side in the reviewer's queue.
    return sorted(found, key=lambda c: _rank("order", c["id"]))


def calibration(
    registered: Sequence[Mapping[str, Any]], replies: Mapping[str, Mapping[str, Any]]
) -> Row:
    """Missed severe errors and rejected sound answers. An unusable reply counts against both."""
    missed, rejected = [], []
    for control in registered:
        reply = replies.get(control["id"])
        verdict = (
            prompts.parse_review(reply["text"]) if reply and reply["finish"] == "eos" else None
        )
        if control["id"].endswith("/severe"):
            if verdict is None or verdict["admits"]:
                missed.append(control["id"])
        elif verdict is None or not verdict["admits"]:
            rejected.append(control["id"])
    if len(registered) != 2 * CONTROL_PAIRS:
        raise b2_corpus.CorpusError("calibration differs from the registered controls")
    return {
        "controls": len(registered),
        "severe_missed": missed,
        "sound_rejected": rejected,
        "passed": len(missed) <= CONTROL_LIMITS["severe_missed"]
        and len(rejected) <= CONTROL_LIMITS["sound_rejected"],
    }


def jsonl(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(b2_corpus.canonical(row) + b"\n" for row in rows)


def by_id(raw: bytes) -> dict[str, Row]:
    """Finished replies only. A capped session can leave one torn final line."""
    out: dict[str, Row] = {}
    for line in raw.splitlines(keepends=True):
        if line.endswith(b"\n"):
            record = json.loads(line)
            if record["id"] in out:
                raise b2_corpus.CorpusError(f"repeated reply {record['id']}")
            out[record["id"]] = record
    return out


def admit_verified_supervision(
    rendered_rows: Sequence[Any],
    records_by_id: Mapping[str, Any],
    specs_by_id: Mapping[str, Any],
    *,
    split_manifest: Mapping[str, Any] | None = None,
    screen: Any | None = None,
    sources: Mapping[str, bytes] | None = None,
) -> tuple[list[Any], dict[str, tuple[str, ...]]]:
    """Admit only FactRecord-backed rows passing independent verification (no 4-word overlap)."""
    from projects.science import fact_records

    fact_records.check_lineage_isolation(list(records_by_id.values()))
    admitted: list[Any] = []
    seen: set[str] = set()
    rejected: dict[str, tuple[str, ...]] = {}
    for row in rendered_rows:
        # Rejected variants can share an id, so each is reported under its exact bytes.
        label = f"{row.id}@{row.row_sha256[:12]}"
        rec = records_by_id.get(row.record_id)
        spec = specs_by_id.get(row.spec_id)
        if rec is None or spec is None:
            rejected[label] = ("missing_fact_record_or_spec",)
            continue
        verdict = fact_records.verify_rendered_supervision(
            row,
            rec,
            spec,
            split_manifest=split_manifest,
            screen=screen,
            sources=sources,
            question_trusted=False
            if rec.origin_kind == fact_records.OriginKind.SOURCE_JATS_VERBATIM
            else True,
        )
        if verdict.passed and row.id in seen:
            rejected[label] = ("duplicate_row_id",)
        elif verdict.passed:
            admitted.append(row)
            seen.add(row.id)
        else:
            rejected[label] = verdict.failures
    return admitted, rejected


def training_export(admitted: Sequence[Any]) -> bytes:
    """The exact TRAIN bytes. Each row keeps its lineage, so a charter cannot be told another."""
    if not admitted or any(row.split_role != "train" for row in admitted):
        raise b2_corpus.CorpusError("a training export holds admitted train rows only")
    return b"".join(
        b2_corpus.canonical(
            {"id": row.id, "lineage": row.lineage_group, "messages": list(row.messages)}
        )
        + b"\n"
        for row in admitted
    )
