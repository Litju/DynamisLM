"""RES-1029 teacher and reviewer prompts and their parsers. Standard library only.

This file is shipped to the GPU worker, so a review prompt is built from the teacher's reply by
the same bytes on both sides. The instructions are engineering text. Every training question and
answer is the teacher's own output over an attributed article passage.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

KINDS = {
    "concept": "explains a concept and why it matters for interpreting data",
    "mechanism": "asks why or how an effect occurs, and which steps are established or uncertain",
    "method": "asks how a measurement or analysis should be done and what goes wrong otherwise",
    "interpretation": "gives a realistic result and asks what may and may not be concluded",
    "limitation": "asks how far a finding applies and what evidence would be needed to go further",
    "calculation": "gives every number needed and asks for a calculation and its interpretation",
}
FIELDS = {
    "modelling_training": "modelling and training-load science",
    "football_field": "football field testing",
    "statistics_methods": "statistics for sport science",
    "neuromuscular": "neuromuscular performance",
    "measurement": "measurement science",
}
SECTIONS = ("QUESTION", "ANSWER", "SUPPORT", "BACKGROUND")
AXES = ("accuracy", "mathematics", "applicability", "comparability", "uncertainty", "support")
VERDICTS = ("PASS", "FAIL")

TEACHER = """You write teaching material for sport scientists. Below is a passage from an \
open-access article.

ARTICLE: {title} ({year})
SECTION: {section}
PASSAGE:
{passage}

Write one original question and one complete scientific answer in the field of {domain}. \
The question {kind}.

Rules:
1. The question must stand alone. The reader never sees the passage, so never mention a passage, \
article, paper, text, study authors or "the source". Give the population, protocol, units and \
numbers the reader needs.
2. The answer must be correct, start with the direct answer, and then explain the reasoning in \
connected prose of 200 to 400 words. No headings and no bullet lists.
3. State the measurement conditions, units and signs. Do not compare values from different \
methods, devices or populations as if they were interchangeable.
4. Separate what the evidence shows from general background. Do not turn an association into a \
cause, or one sample into every athlete. Say what remains uncertain.
5. Use only numbers from the passage or numbers you state in the question. Write each calculation \
in plain text as one full equation, for example 80 kg * 9.81 m/s^2 = 784.8 N, and check it.
6. Use your own words. Never copy more than ten consecutive words into the answer.

Reply in exactly this format:
QUESTION: <the question>
ANSWER: <the answer>
SUPPORT:
- "<a sentence or clause of 8 to 35 words copied exactly from the passage>"
- "<another exact quote that supports the answer>"
BACKGROUND: <any general knowledge used beyond the passage, or none>"""

REVIEWER = """You are an independent scientific reviewer. Decide whether an answer is safe to \
teach. Be strict: a wrong number, sign, unit, method or conclusion is worse than a missing detail.

EVIDENCE:
{passage}

QUESTION:
{question}

ANSWER:
{answer}

Check every claim and recompute every calculation. Judge six axes:
accuracy: no statement contradicts the evidence or established science.
mathematics: every number, equation, unit and sign is right (PASS if there is none).
applicability: the method or model fits the stated population, protocol and conditions.
comparability: no unjustified comparison across methods, devices, tests or populations.
uncertainty: limits and alternative explanations are stated where they matter.
support: no conclusion is stronger than the evidence, and no cause is claimed from association.
SEVERE is YES if the answer has an error a practitioner could act on and be misled by.

First write at most 120 words of checking under NOTES. Then finish with exactly these lines:
accuracy: PASS or FAIL
mathematics: PASS or FAIL
applicability: PASS or FAIL
comparability: PASS or FAIL
uncertainty: PASS or FAIL
support: PASS or FAIL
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
    )


def parse_teacher(text: str) -> dict[str, Any] | None:
    """The four sections in order, each once. Anything else is a rejected attempt."""
    marks = [(m.group(1), m.start(), m.end()) for m in _MARK.finditer(text)]
    if tuple(name for name, _, _ in marks) != SECTIONS or text[: marks[0][1]].strip(" \n*#"):
        return None
    ends = [start for _, start, _ in marks[1:]] + [len(text)]
    found = {
        name: text[end:stop].strip().strip("*").strip()
        for (name, _, end), stop in zip(marks, ends, strict=True)
    }
    quotes = [
        line.strip().lstrip("-*• ").strip().strip('"“”').strip()
        for line in found["SUPPORT"].splitlines()
        if line.strip()
    ]
    if not all((found["QUESTION"], found["ANSWER"], quotes, found["BACKGROUND"])):
        return None
    return {
        "question": found["QUESTION"],
        "answer": found["ANSWER"],
        "support": quotes,
        "background": found["BACKGROUND"],
    }


_MARK = re.compile(r"^[*# ]*(QUESTION|ANSWER|SUPPORT|BACKGROUND)[*]*:[*]*", re.MULTILINE)


def review_prompt(passage: str, question: str, answer: str) -> str:
    return REVIEWER.format(passage=passage, question=question, answer=answer)


def parse_review(text: str) -> dict[str, Any] | None:
    """Every line exactly once. A missing, repeated or contradictory verdict is no verdict."""
    # One verdict in the whole reply. A corrected or repeated verdict is ambiguous.
    if any(
        len(re.findall(rf"^\W*{line}\s*:", text, re.I | re.M)) != 1
        for line in ("SEVERE", "VERDICT")
    ):
        return None
    clean = re.sub(r"^\s*\d+[.)]\s*", "", text.replace("*", ""), flags=re.M)
    # The notes may discuss an axis. Only the closing block, from its last first axis, counts.
    starts = [m.start() for m in re.finditer(rf"^\W*{AXES[0]}\s*:", clean, re.I | re.M)]
    clean = clean[starts[-1] :] if starts else ""
    axes = {}
    for axis in AXES:
        found = re.findall(rf"^\W*{axis}\s*:\s*(PASS|FAIL)\b", clean, re.I | re.M)
        if len(found) != 1:
            return None
        axes[axis] = found[0].upper()
    severe = re.findall(r"^\W*SEVERE\s*:\s*(YES|NO)\b", clean, re.I | re.M)
    verdict = re.findall(r"^\W*VERDICT\s*:\s*(ACCEPT|REJECT)\b", clean, re.I | re.M)
    if len(severe) != 1 or len(verdict) != 1:
        return None
    accepted = verdict[0].upper() == "ACCEPT"
    clear = severe[0].upper() == "NO" and all(v == "PASS" for v in axes.values())
    return {
        "axes": axes,
        "severe": severe[0].upper() == "YES",
        "verdict": verdict[0].upper(),
        # An ACCEPT that contradicts its own axes never admits a row.
        "admits": accepted and clear,
    }


def review_requests(
    packets: Sequence[Mapping[str, Any]], replies: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Review prompts for every complete, parseable teacher reply, in packet order."""
    rows = []
    for packet in packets:
        reply = replies.get(packet["id"])
        if reply is None or reply["finish"] != "eos":
            continue
        row = parse_teacher(reply["text"])
        if row is not None:
            prompt = review_prompt(packet["passage"], row["question"], row["answer"])
            rows.append({"id": packet["id"], "messages": [{"role": "user", "content": prompt}]})
    return rows
