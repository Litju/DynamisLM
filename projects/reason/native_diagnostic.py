"""Offline scientific diagnostic. A correct number alone cannot clear a response."""

from __future__ import annotations

import re
from fractions import Fraction
from itertools import pairwise
from typing import Any

from projects.reason.conversation import verified_evaluation as archived
from projects.reason.conversation.core import Number
from projects.reason.native_response import arithmetic

VERSION = "reason-conversation-evaluator/3.0.0"
_NAMES = {
    "watt": "W",
    "kilowatt": "kW",
    "joule": "J",
    "newton": "N",
    "kilogram": "kg",
    "meter": "m",
    "metre": "m",
    "centimeter": "cm",
    "centimetre": "cm",
    "millimeter": "mm",
    "millimetre": "mm",
    "second": "s",
    "millisecond": "ms",
}
_WORDS = re.compile(
    r"(?<![a-zA-Z])(" + "|".join(_NAMES) + r")s?(?=\.?$| (?:upward|downward|forward|backward)\.?$)",
    re.I,
)


def _visible(quote: str) -> str:
    return _WORDS.sub(lambda m: _NAMES[m[1].lower()], archived._normalized(quote))


def _unit_errors(text: str) -> list[dict[str, Any]]:
    errors = []
    offset = 0
    for raw in text.splitlines(keepends=True):
        if "=" in raw and len(raw) <= 256:
            parts = (archived._quantity(_visible(part), None) for part in raw.split("="))
            for left, right in pairwise(parts):
                if left and right and left[1] and right[1]:
                    x, a, _ = left
                    y, b, _ = right
                    if (
                        not archived._compatible(a, b)
                        or x * archived._UNITS[a][1] != y * archived._UNITS[b][1]
                    ):
                        errors.append(dict(quote=raw.rstrip(), start=offset))
        offset += len(raw)
    return errors


_PANEL_UNITS = {"N m", "events per 100 athlete-hours"}


def _reading(text: str, unit: str, bound: int | None) -> tuple[Fraction, str, str] | None:
    if unit not in _PANEL_UNITS:
        return archived._quantity(text, bound)
    match = re.fullmatch(r"([+-]?\d{1,8}(?:\.\d{1,6})?) " + re.escape(unit) + r"\.?", text)
    if match and bound is None:
        return Fraction(match[1]), unit, match[1]
    return None


def check_number(
    quote: str, wanted: Number, bound: int | None = None, positive_direction: str = ""
) -> bool | None:
    if len(quote) > 256:
        return None
    text = _visible(quote)
    if re.search(r"\d\s*[-+]\s*\d", text) or re.search(r"\s[-+]\s+\d", text):
        return None
    if wanted.unit in _PANEL_UNITS:
        parsed = _reading(text, wanted.unit, bound)
        return None if parsed is None else parsed[0] == Fraction(str(wanted.value))
    return archived.check_number(text, wanted, bound, positive_direction)


def reviewed_quantity(text: str, ev: dict[str, Any]) -> str:
    quote = archived._numeric_quote(text, ev)
    end = ev["start"] + len(quote)
    prefix = text[: ev["start"]].rpartition("\n")[2]
    if archived._normalized(prefix).endswith(("+", "-")):
        raise ValueError("quote clips a formatted sign")
    suffix = text[end:].lstrip().partition("\n")[0].removeprefix("**")
    if re.match(r"\s*\*", suffix) or re.match(
        r"(?:[/·²⁻^\u00d7]|per\b|(?:up|down|for|back)wards?\b|\\(?:cdot|times))",
        archived._normalized(suffix),
        re.I,
    ):
        raise ValueError("quote clips a direction or compound unit")
    return quote


def score(
    rubric: archived.Rubric, output: dict[str, Any], review: dict[str, Any], audit: dict[str, Any]
) -> dict[str, Any]:
    """Require a bound full-answer review plus independent reread. Preserve adverse axes."""
    archived.score(rubric, output, review)  # validates all axes, roles, locations and binding
    text = output["text"]
    if (
        audit["binding"] != review["binding"]
        or not audit["reviewer"].strip()
        or not audit["note"].strip()
        or not audit["spans"]
        or audit["verdict"] not in {"pass", "fail", "unknown"}
        or audit["severe"] not in {"yes", "no", "unknown"}
        or audit["repair"] not in {"none", "exact", "flag", "nonarith", "unknown"}
        or not audit["tags"]
        or (audit["tags"] == ["ok"]) != (audit["verdict"] == "pass")
    ):
        raise ValueError("missing or inconsistent blinded scientific evidence")
    for span in audit["spans"]:
        archived._quote(text, span["start"], span["quote"])
    quantities = {}
    readings = {}
    option = review["alternative"]
    if option is not None:
        for number in rubric.alternatives[option]:
            ev = review["endpoints"][number.label]
            quote = reviewed_quantity(text, ev)
            parsed = _reading(_visible(quote), number.unit, ev.get("bound"))
            readings[number.label] = dict(value=str(parsed[0]), unit=parsed[1]) if parsed else None
            quantities[number.label] = check_number(
                quote, number, ev.get("bound"), rubric.positive_direction
            )
    axes = {k: axis["status"] for k, axis in review["axes"].items()}
    numeric = (
        False
        if False in quantities.values()
        else (
            True
            if option is not None
            and None not in quantities.values()
            and axes["operand_grounding"] == axes["endpoint_identity"] == "pass"
            else None
        )
    )
    severe = review["severe"] or {"yes": True, "no": False, "unknown": None}[audit["severe"]]
    tags = [] if audit["tags"] == ["ok"] else list(audit["tags"])
    repair = audit["repair"]
    checks = arithmetic(text)
    errors = _unit_errors(text)
    inconsistent = bool(errors) or any(not c["consistent"] for c in checks)
    if inconsistent and "arithmetic" not in tags:
        tags.append("arithmetic")
        if audit["tags"] == ["ok"]:
            tags.append("notation")
        repair = "flag"
    if not output["complete"] and "delivery" not in tags:
        tags.append("delivery")
    if numeric is False and "endpoint" not in tags:
        tags.append("endpoint")
    joint: bool | None = None
    if (
        not output["complete"]
        or "fail" in axes.values()
        or severe
        or numeric is False
        or audit["verdict"] == "fail"
        or inconsistent
    ):
        joint = False
    elif (
        "unknown" not in axes.values()
        and severe is False
        and numeric is True
        and audit["verdict"] == "pass"
    ):
        joint = True
    if joint is not True and not tags:
        tags = ["insufficient"]
        repair = "unknown"
    return dict(
        version=VERSION,
        joint=joint,
        quantities=quantities,
        readings=readings,
        unit_errors=errors,
        numeric=numeric,
        severe=severe,
        tags=tags,
        repair=repair,
        primary=tags[0] if tags else "ok",
        reviewer_agrees=(audit["verdict"] == {True: "pass", False: "fail", None: "unknown"}[joint]),
    )
