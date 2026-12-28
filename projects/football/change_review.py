"""Prospective review of explicit change statements. Never auto-pass free prose."""

from __future__ import annotations

import math
import re
from typing import Literal

from projects.science import quantities, statements

# A bare operand or a quoted question is insufficient evidence of an endpoint.
_CHANGE = re.compile(
    r"(?:(?:a|the|an|the signed)\s+)?(change|difference|decrease|increase|reduction|drop|gain)"
    r"\s+(?:of|is|was|by)\s+([+\-]?\d+(?:\.\d+)?\s*[a-zA-Z%/]+)",
    re.I,
)


def change_check(text: str, reference: str | None) -> Literal["MATCH", "CONFLICT", "REVIEW"]:
    """Check unambiguous signed assertions, leaving all other claims to a reviewer."""
    clean = statements.normal(re.sub(r"(?<!\S)\u2013(?=\d)", "-", text))
    if any(q in clean for q in ('"', "“", "”", "?")) or re.search(
        r"\b(?:not|never|cannot|no|isn't|wasn't)\b", clean, re.I
    ):
        return "REVIEW"
    hit = _CHANGE.fullmatch(clean.strip().removesuffix("."))
    if hit is None:
        return "REVIEW"
    name, raw = hit.groups()
    if reference is None:
        return "CONFLICT"
    got = quantities.extract_quantities(raw)
    expected = quantities.extract_quantities(reference)
    if len(got) != 1 or len(expected) != 1 or not got[0].has_unit or not expected[0].has_unit:
        return "REVIEW"
    a, b = got[0], expected[0]
    if a.dim != b.dim or a.percent != b.percent:
        return "CONFLICT"
    value = a.si_value
    if name.lower() in ("decrease", "reduction", "drop"):
        if raw.startswith(("+", "-")):
            return "REVIEW"
        value = -value
    if name.lower() in ("increase", "gain") and value < 0:
        return "REVIEW"
    return "MATCH" if math.isclose(value, b.si_value, abs_tol=1e-10) else "CONFLICT"
