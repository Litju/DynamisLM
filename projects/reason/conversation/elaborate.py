# ruff: noqa: RUF001 - scientific text uses the typographic multiplication sign
"""Full-length TRAIN targets: the foundation elaborates verified solutions, then we screen them."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from projects.reason.conversation.core import (
    Case,
    FalseEquationError,
    check_equations,
    number_present,
)

_REQUEST = """{question}

---
A checked solution outline is given below. It is correct.

{solution}

---
Write the full solution to the question for a reader who has not seen the outline. Work step by \
step: state the principle, show every calculation with units, and explain why each assumption \
does or does not hold. Keep every value and the conclusion of the outline. Use 200 to 450 words \
and end with a short final answer. Do not mention the outline."""
_LEAK = re.compile(r"outline|checked solution|provided solution|given solution|the reader", re.I)


def plain(text: str) -> str:
    """Rewrite the simple LaTeX the foundation uses so that its arithmetic can be recomputed."""
    text = re.sub(r"\\(?:text|mathrm|mathbf|boxed)\{([^{}]*)\}", r"\1", text)
    for _ in range(3):
        text = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", text)
        text = re.sub(r"\\sqrt\{([^{}]*)\}", r"√(\1)", text)
    for old, new in (("\\times", "×"), ("\\cdot", "·"), ("\\approx", "≈"), ("^2", "²")):
        text = text.replace(old, new)
    text = re.sub(r"\\(?:left|right|quad|[,;:! ()\[\]])", " ", text)
    text = re.sub(r"(?<=[\d)])\s*·\s*(?=[\d(])", " × ", text)
    return re.sub(r"[ \t]+", " ", re.sub(r"[$*✅]", " ", text))


def request(case: Case) -> dict[str, Any]:
    text = _REQUEST.format(question=case.item.prompt, solution=case.item.solution)
    return {"id": case.id, "messages": [{"role": "user", "content": text}]}


def problem(case: Case, reply: dict[str, Any]) -> str | None:
    """Why a candidate cannot be a target, or None when it passes the mechanical screen."""
    text = reply["text"]
    if not reply["complete"]:
        return "unfinished"
    if _LEAK.search(text):
        return "mentions the outline"
    if not 120 <= len(text.split()) <= 700:
        return "length"
    if not all(number_present(text, wanted) for wanted in case.item.numbers):
        return "missing value"
    try:
        check_equations(plain(text))
    except FalseEquationError as error:
        return str(error)
    return None


def candidates(cases: Sequence[Case], replies: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    """Mechanically acceptable texts per case, in generation order. Science review comes next."""
    by_id = {case.id: case for case in cases}
    passed: dict[str, list[str]] = defaultdict(list)
    for reply in replies:
        if problem(by_id[reply["id"]], reply) is None:
            passed[reply["id"]].append(reply["text"])
    return dict(passed)


def training_row(case: Case, text: str) -> dict[str, Any]:
    return {
        "id": case.id,
        "messages": [
            {"role": "user", "content": case.item.prompt},
            {"role": "assistant", "content": text},
        ],
    }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def admit(cases: Sequence[Case], targets: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bind reviewed targets to the frozen questions, screen them and return native TRAIN rows."""
    by_id = {target["id"]: target for target in targets}
    if len(by_id) != len(targets) or set(by_id) != {case.id for case in cases}:
        raise ValueError("targets must cover every TRAIN case exactly once")
    rows = []
    for case in cases:
        target = by_id[case.id]
        question, answer, source = target["question"], target["answer"], target["provenance"]
        if question != case.item.prompt or _sha256(question) != source["question_sha256"]:
            raise ValueError(f"{case.id}: question differs from the frozen case")
        if _sha256(answer) != source["answer_sha256"]:
            raise ValueError(f"{case.id}: answer digest mismatch")
        fault = problem(case, {"id": case.id, "text": answer, "complete": True})
        if fault is not None:
            raise ValueError(f"{case.id}: {fault}")
        rows.append(training_row(case, answer))
    return rows
