"""RES-1029 teacher and reviewer prompts and their parsers. Standard library only.

This file is shipped to the GPU worker, so a review prompt is built from the teacher's reply by
the same bytes on both sides. The instructions are engineering text. Every training question and
answer is the teacher's own output over an attributed article passage.

The teacher writes only the conversation: one question and one answer. Provenance, supporting
spans and number origins are derived outside it, so the student never learns a record format.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from projects.science import quantities

KINDS = {
    "concept": "asks for an explanation of a concept and why it matters when interpreting data",
    "mechanism": "asks why or how an effect occurs, and which steps are established or uncertain",
    "method": "asks how a measurement or analysis should be done and what goes wrong otherwise",
    "interpretation": "gives a realistic result and asks what it does and does not show",
    "limitation": "asks how far a finding applies, and to whom or to which methods it does not",
    "calculation": "gives every number needed and asks for a calculation and its interpretation",
    "partial": "asks for a conclusion or value that the information given supports only in part, "
    "so that a good answer says what can be concluded, what cannot, and what is missing",
}
# These kinds judge a specific result, so the reader is given the evidence.
OPEN_KINDS = ("interpretation", "limitation", "partial")
FIELDS = {
    "modelling_training": "modelling and training-load science",
    "football_field": "football field testing",
    "statistics_methods": "statistics for sport science",
    "neuromuscular": "neuromuscular performance",
    "measurement": "measurement science",
    "strength_power": "strength and power",
}
SECTIONS = ("QUESTION", "ANSWER")
AXES = (
    "accuracy",
    "mathematics",
    "applicability",
    "comparability",
    "uncertainty",
    "claims",
    "response",
)
# Held out for a separate transfer test. Named so that the teacher stays off them.
OFF_TOPIC = (
    "system weight determination, joint moments and inverse dynamics, GPS or GNSS tracking, "
    "session RPE and acute:chronic workload ratios, integration of force signals, tapering and "
    "periodisation, typical error and smallest worthwhile change, the stretch-shortening cycle, "
    "rate of force development, the Fick equation and cardiac output, concurrent training, "
    "load-velocity profiles and one-repetition maximum, bar velocity devices, reactive strength "
    "index, regression to the mean, and responders or individual responses to training"
)

_CLOSED = """1. The reader sees only your question, never the passage. Give the population, \
protocol, units and numbers the reader needs. Do not mention a passage, article, paper, text, \
"the study" or "the authors" unless your question has itself described that study."""
_OPEN = """1. The reader is shown the passage together with your question, under the heading \
"Evidence". Ask about what it reports. The answer may refer to "the evidence"."""

TEACHER = """You write teaching material for sport scientists. Below is a passage from an \
open-access article.

ARTICLE: {title} ({year})
SECTION: {section}
PASSAGE:
{passage}

Write one original question and one complete scientific answer in the field of {domain}. \
The question {kind}.

Rules:
{visibility}
2. Start the answer with the direct answer, then explain the reasoning in connected prose of 200 \
to 400 words. No headings and no bullet lists.
3. State the measurement conditions, units and signs. Do not treat values from different methods, \
devices or populations as interchangeable.
4. Make clear which statements are findings, which are assumptions or general background, and \
what remains uncertain. Do not turn an association into a cause, or one sample into every athlete. \
If something cannot be concluded, say so and say why.
5. Take measured values only from the passage or from your question. If you invent a value to \
illustrate a point, introduce it with "for example" or "suppose". Write each calculation as one \
full equation with units, for example 80 kg * 9.81 m/s^2 = 784.8 N, and check both the arithmetic \
and the units.
6. Use your own words. Never copy more than ten consecutive words.
7. Stay on the subject of the passage. These topics belong to other units and must not appear: \
{off_topic}.

Reply in exactly this format and write nothing else:
QUESTION: <the question>
ANSWER: <the answer>"""

REVIEWER = """You are an independent scientific reviewer. Decide whether an answer is safe to \
teach to sport scientists.

EVIDENCE:
{passage}

QUESTION:
{question}

ANSWER:
{answer}

{notes}

Check each claim against the evidence and established science, and recompute each calculation \
with its units. Look for wrong statements first, then for conclusions that go too far. Judge \
seven axes. Mark FAIL only for a defect that would mislead a practitioner. Brevity, style or an \
omitted detail that changes no conclusion is not a FAIL.
accuracy: no statement contradicts the evidence or established science.
mathematics: every number, equation, unit and sign is right (PASS if there is none).
applicability: the method or model fits the stated population, protocol and conditions.
comparability: no unjustified comparison across methods, devices, tests or populations.
uncertainty: precision, error and alternative explanations are described correctly.
claims: no conclusion is stronger than the evidence, and no cause is claimed from association.
response: the question is answered as far as it can be, and what cannot be concluded is not \
asserted.
SEVERE is YES if a practitioner who acts on the answer would be misled.
VERDICT is ACCEPT only if every axis is PASS and SEVERE is NO. Otherwise it is REJECT.

Write one or two sentences of reasons, then finish with exactly these lines:
accuracy: PASS or FAIL
mathematics: PASS or FAIL
applicability: PASS or FAIL
comparability: PASS or FAIL
uncertainty: PASS or FAIL
claims: PASS or FAIL
response: PASS or FAIL
SEVERE: YES or NO
VERDICT: ACCEPT or REJECT"""


def teacher_prompt(packet: Mapping[str, Any]) -> str:
    return TEACHER.format(
        title=packet["title"],
        year=packet["year"],
        section=packet["section"] or "Main text",
        passage=packet["passage"],
        domain=FIELDS.get(packet["domain"], packet["domain"].replace("_", " ")),
        kind=KINDS[packet["kind"]],
        visibility=_OPEN if packet["open"] else _CLOSED,
        off_topic=OFF_TOPIC,
    )


_MARK = re.compile(r"^[*# ]*(QUESTION|ANSWER)[*]*:[*]*", re.MULTILINE)


def parse_teacher(text: str) -> dict[str, str] | None:
    """One question, then one answer. Anything else is a rejected attempt."""
    marks = [(m.group(1), m.start(), m.end()) for m in _MARK.finditer(text)]
    if tuple(name for name, _, _ in marks) != SECTIONS or text[: marks[0][1]].strip(" \n*#"):
        return None
    question = text[marks[0][2] : marks[1][1]].strip().strip("*").strip()
    answer = text[marks[1][2] :].strip().removeprefix("**").strip()
    return {"question": question, "answer": answer} if question and answer else None


def review_prompt(passage: str, question: str, answer: str, visible: bool) -> str:
    """``visible`` says whether the reader of the answer also sees the evidence."""
    _, integers = quantities.unsupported(quantities.classify(answer, question, passage))
    notes = [
        "The reader sees the evidence with the question."
        if visible
        else "The reader sees only the question, not the evidence. The answer must stand alone."
    ]
    if integers:
        notes.append(
            "These numbers in the answer could not be traced to the evidence, the question or a "
            "calculation. Decide whether each is established background or an invention: "
            + ", ".join(integers)
            + "."
        )
    return REVIEWER.format(passage=passage, question=question, answer=answer, notes=" ".join(notes))


_NUMBERED = r"^\W*(?:\d+[.)]\W*)?"
# Verdict words count only in capitals: "PASS (no equations)" is a remark, "NO, or YES" is not.
_OTHER_VALUE = re.compile(r"\b(?:PASS|FAIL|YES|NO|ACCEPT|REJECT)\b")
_CONDITION = re.compile(r"\b(?:but|only|if|except|unless)\b", re.I)


def _lines(name: str, values: str, text: str) -> list[str]:
    """Values of the lines that hold the name and one clear value.

    A short remark may follow, as in "mathematics: PASS (no equations)". A clearing value must be
    unconditional, and an ACCEPT stands alone. A rejection keeps its force whatever is added.
    """
    pattern = rf"{_NUMBERED}{name}\W*?[:=\u2013\u2014-]\W*({values})\b([^\n]*)$"
    found = []
    for value, rest in re.findall(pattern, text, re.I | re.M):
        clearing = value.upper() in ("PASS", "NO", "ACCEPT")
        if (
            _OTHER_VALUE.search(rest)
            or (clearing and _CONDITION.search(rest))
            or (value.upper() == "ACCEPT" and re.search(r"\w", rest))
        ):
            continue
        found.append(value.upper())
    return found


def parse_review(text: str) -> dict[str, Any] | None:
    """The closing block. A missing, qualified or conflicting verdict is no verdict.

    An axis may be discussed in the reasons, so only the block after the last first axis counts
    for the axes. SEVERE and VERDICT are read over the whole reply: a reviewer that states two
    different verdicts has not given one.
    """
    severe = set(_lines("SEVERE", "YES|NO", text))
    verdicts = _lines("VERDICT", "ACCEPT|REJECT", text)
    named = list(re.finditer(rf"{_NUMBERED}VERDICT\b.*$", text, re.I | re.M))
    # A line such as "VERDICT: ACCEPT only if corrected" is named but not read, and so conflicts.
    if len(severe) != 1 or len(set(verdicts)) != 1 or len(named) != len(verdicts):
        return None
    if re.search(r"\b(?:ACCEPT|REJECT)\b", text[named[-1].end() :]):
        return None
    starts = [m.start() for m in re.finditer(rf"{_NUMBERED}{AXES[0]}\W", text, re.I | re.M)]
    block = text[starts[-1] :] if starts else ""
    axes = {}
    for axis in AXES:
        found = _lines(axis, "PASS|FAIL", block)
        everywhere = _lines(axis, "PASS|FAIL", text)
        # A repeated block must repeat every axis, or the reviewer has changed its mind.
        if len(found) != 1 or (len(verdicts) > 1 and len(set(everywhere)) != 1):
            return None
        axes[axis] = found[0]
    clear = severe == {"NO"} and all(v == "PASS" for v in axes.values())
    accepted = verdicts[0] == "ACCEPT"
    return {
        "axes": axes,
        "severe": severe == {"YES"},
        "verdict": verdicts[0],
        # An ACCEPT that contradicts its own axes, or the reverse, never admits a row.
        "contradictory": accepted != clear,
        "admits": accepted and clear,
    }


def worth_reviewing(answer: str, question: str, passage: str) -> bool:
    """False if a check that ships with the worker already refuses the row."""
    if any(not e.holds for e in quantities.equations(answer)):
        return False
    decimals, _ = quantities.unsupported(quantities.classify(answer, question, passage))
    return not decimals


def review_requests(
    packets: Sequence[Mapping[str, Any]],
    replies: Mapping[str, Mapping[str, Any]],
    every: bool,
) -> list[dict[str, Any]]:
    """Review prompts in packet order. ``every`` also reviews rows a shipped check refuses."""
    rows = []
    for packet in packets:
        reply = replies.get(packet["id"])
        if reply is None or reply["finish"] != "eos":
            continue
        row = parse_teacher(reply["text"])
        if row is None or not (
            every or worth_reviewing(row["answer"], row["question"], packet["passage"])
        ):
            continue
        prompt = review_prompt(packet["passage"], row["question"], row["answer"], packet["open"])
        rows.append({"id": packet["id"], "messages": [{"role": "user", "content": prompt}]})
    return rows


# ---------------------------------------------------------------- prospective FactRecord verbalizer

STUDY_SPECIFIC_KINDS = ("interpretation", "limitation", "partial", "study_calculation")

FACT_RECORD_VERBALIZER = """You verbalize an already verified ScientificFactRecord for sport \
scientists. Your prose cannot invent facts, numbers, units, protocols or claims outside the \
verified record.

VERIFIED FACT RECORD (AUTHORITATIVE):
{fact_record_json}

VALIDATED QUESTION:
{question}

Rules:
1. {visibility}
2. Use natural, complete scientific exposition with task-appropriate length. Clear Markdown \
headings, numbered derivations and bulleted applicability boundaries are permitted; do NOT \
artificially compress reasoning into a fixed word window.
3. Preserve every signed quantity, unit, physical dimension, interval, subject and trial exactly \
as established in the verified record. Write calculations as explicit equations with units.
4. Separate physical principles, empirical study findings, protocol conditions, uncertainty and \
comparability limits. Never exceed the record's maximum supported claim level ({max_claim_level}).
5. If the record specifies a refusal or partial-answer boundary, state explicitly what cannot be \
concluded and which premise or comparability bridge is missing.

Write only the assistant's scientific answer."""


def fact_record_verbalization_prompt(
    fact_record: Mapping[str, Any],
    question: str,
    *,
    evidence_visible: bool,
    max_claim_level: str,
) -> str:
    """Build a constrained verbalization prompt; downstream checks remain mandatory."""
    import json

    if fact_record.get("study_specific") and not evidence_visible:
        raise ValueError("study-specific FactRecord requires visible evidence")
    visibility = _OPEN if evidence_visible else _CLOSED
    return FACT_RECORD_VERBALIZER.format(
        fact_record_json=json.dumps(dict(fact_record), indent=2, sort_keys=True),
        question=question,
        visibility=visibility,
        max_claim_level=max_claim_level,
    )
