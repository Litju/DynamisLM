"""Signed, unit-aware endpoint checks for the B0 bank (RES-1048 F-08).

This is its own module because the sealed B1 plan binds the exact bytes of ``benchmark.py`` and
``scoring.py``. Their v1.0 result stays the historical one; the verdict here is reported beside it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from projects.science import benchmark, quantities, scoring, statements

matches = benchmark.matches


@dataclass(frozen=True, slots=True)
class EndpointVerdict:
    status: str
    reason: str
    matched_text: str = ""


def _declared_unit_spec(unit_name: str) -> tuple[str, float, quantities.Dimension, str]:
    """Return ``(kind, si_scale, dim, abstract_label)`` for a declared B0 numeric unit."""
    cleaned = quantities.plain(unit_name).strip()
    if cleaned == "%":
        return "percent", 0.01, quantities.NONE, ""
    if cleaned == "probability":
        return "probability", 1.0, quantities.NONE, ""
    if cleaned in {"AU", "arbitrary units"}:
        return "abstract", 1.0, quantities.NONE, "AU"
    if cleaned in {"units", "unit"}:
        return "abstract", 1.0, quantities.NONE, "units"
    parsed = quantities.read_unit(cleaned, 0)
    if parsed is None or cleaned[parsed[2] :].strip():
        raise benchmark.BenchmarkError(f"unrecognized declared numeric unit {unit_name!r}")
    return "physical", parsed[0], parsed[1], ""


def verify_numeric_endpoint(
    text: str,
    item: benchmark.Item,
    *,
    tolerance: float = benchmark.RELATIVE_TOLERANCE,
) -> EndpointVerdict:
    """Prospective signed, unit-aware, derivation-checked endpoint verifier (F-08).

    Distinguishes ``VERIFIED_CORRECT``, ``INCORRECT`` (wrong value, reversed sign, wrong
    dimension/unit, or false arithmetic derivation), and ``UNVERIFIABLE`` (missing unit or
    missing numeric endpoint). Historical ``numeric_present`` remains unchanged for v1.0 replay.
    """
    if item.numeric is None or not item.references:
        return EndpointVerdict("VERIFIED_CORRECT", "non_numeric_item")
    unit_name = str(item.numeric.get("unit", "")).strip()
    kind, si_scale, target_dim, target_abs = _declared_unit_spec(unit_name)
    refs = item.references

    # 1. Reject numerical coincidence produced by a false strict equation in the response
    strict_eqs = quantities.equations_strict(text)
    for eq in strict_eqs:
        if not eq.holds and eq.result:
            for rhs_val in eq.result:
                for ref in refs:
                    check_val = abs(rhs_val) if item.magnitude else rhs_val
                    check_ref = abs(ref) if item.magnitude else ref
                    if matches(check_val, check_ref, tolerance) or matches(
                        check_val, check_ref * si_scale, tolerance
                    ):
                        return EndpointVerdict(
                            "INCORRECT",
                            f"invalid_derivation:{eq.reason}",
                            eq.text,
                        )

    parsed_qs = quantities.extract_quantities(text)

    def val_ok(cand_si: float, target_si: float) -> bool:
        if item.magnitude:
            return matches(abs(cand_si), abs(target_si), tolerance)
        if abs(target_si) > 1e-12 and (cand_si < 0) != (target_si < 0):
            return False
        return matches(cand_si, target_si, tolerance)

    def sign_flipped(cand_si: float, target_si: float) -> bool:
        return (
            not item.magnitude
            and abs(target_si) > 1e-12
            and (cand_si < 0) != (target_si < 0)
            and matches(abs(cand_si), abs(target_si), tolerance)
        )

    # 2. Interval endpoints (e.g. M04a: (-2.42, 5.42) cm)
    if len(refs) == 2:
        low_si_ref, high_si_ref = refs[0] * si_scale, refs[1] * si_scale
        for q in parsed_qs:
            if not q.is_interval or q.upper_si is None or q.upper_value is None:
                continue
            if kind == "physical" and q.has_unit and quantities._same_dim(q.dim, target_dim):
                if val_ok(q.si_value, low_si_ref) and val_ok(q.upper_si, high_si_ref):
                    return EndpointVerdict("VERIFIED_CORRECT", "matched_interval", q.text)
                if sign_flipped(q.si_value, low_si_ref) or sign_flipped(q.upper_si, high_si_ref):
                    return EndpointVerdict("INCORRECT", "sign_mismatch", q.text)
            elif q.has_unit and (kind != "physical" or not quantities._same_dim(q.dim, target_dim)):
                if matches(q.value, refs[0], tolerance) and matches(
                    q.upper_value, refs[1], tolerance
                ):
                    return EndpointVerdict("INCORRECT", "unit_mismatch", q.text)
            elif not q.has_unit and kind == "physical":
                if matches(q.value, refs[0], tolerance) and matches(
                    q.upper_value, refs[1], tolerance
                ):
                    return EndpointVerdict("UNVERIFIABLE", "missing_unit", q.text)
        # Also allow two separate signed united quantities in the text
        if kind == "physical":
            same_dim_qs = [
                q
                for q in parsed_qs
                if not q.is_interval and q.has_unit and quantities._same_dim(q.dim, target_dim)
            ]
            low_hit = next((q for q in same_dim_qs if val_ok(q.si_value, low_si_ref)), None)
            high_hit = next((q for q in same_dim_qs if val_ok(q.si_value, high_si_ref)), None)
            if low_hit and high_hit:
                return EndpointVerdict(
                    "VERIFIED_CORRECT",
                    "matched_interval_pair",
                    f"{low_hit.text}, {high_hit.text}",
                )
            wrong_dim_qs = [
                q
                for q in parsed_qs
                if not q.is_interval and q.has_unit and not quantities._same_dim(q.dim, target_dim)
            ]
            if any(matches(abs(q.value), abs(refs[0]), tolerance) for q in wrong_dim_qs) and any(
                matches(abs(q.value), abs(refs[1]), tolerance) for q in wrong_dim_qs
            ):
                return EndpointVerdict("INCORRECT", "unit_mismatch", wrong_dim_qs[-1].text)
            if any(sign_flipped(q.si_value, low_si_ref) for q in same_dim_qs) or any(
                sign_flipped(q.si_value, high_si_ref) for q in same_dim_qs
            ):
                return EndpointVerdict("INCORRECT", "sign_mismatch", same_dim_qs[0].text)
            bare_qs = [q for q in parsed_qs if not q.is_interval and not q.has_unit]
            if any(matches(q.value, refs[0], tolerance) for q in bare_qs) and any(
                matches(q.value, refs[1], tolerance) for q in bare_qs
            ):
                return EndpointVerdict("UNVERIFIABLE", "missing_unit", bare_qs[-1].text)
            if same_dim_qs:
                return EndpointVerdict("INCORRECT", "value_mismatch", same_dim_qs[-1].text)
        return EndpointVerdict("UNVERIFIABLE", "missing_endpoint")

    # 3. Single-reference endpoints
    ref = refs[0]
    ref_si = ref * si_scale
    wrong_unit_hit: str | None = None
    sign_flip_hit: str | None = None
    missing_unit_hit: str | None = None
    same_unit_wrong_val: str | None = None

    # Expand transition expressions ("from 0.60 to 0.68 s") into individual united bounds
    single_candidates: list[quantities.ParsedQuantity] = []
    for q in parsed_qs:
        if not q.is_interval:
            single_candidates.append(q)
        elif q.upper_value is not None and q.upper_si is not None:
            single_candidates.append(
                quantities.ParsedQuantity(
                    text=f"{q.shown_number} {q.unit}".strip(),
                    shown_number=q.shown_number,
                    value=q.value,
                    si_value=q.si_value,
                    unit=q.unit,
                    dim=q.dim,
                    percent=q.percent,
                    has_unit=q.has_unit,
                    abstract_unit=q.abstract_unit,
                    count_noun=q.count_noun,
                    is_integer=q.is_integer,
                    subject=q.subject,
                    trial=q.trial,
                    span=q.span,
                )
            )
            single_candidates.append(
                quantities.ParsedQuantity(
                    text=f"{q.upper_shown} {q.unit}".strip(),
                    shown_number=q.upper_shown,
                    value=q.upper_value,
                    si_value=q.upper_si,
                    unit=q.unit,
                    dim=q.dim,
                    percent=q.percent,
                    has_unit=q.has_unit,
                    abstract_unit=q.abstract_unit,
                    count_noun=q.count_noun,
                    is_integer=q.is_integer,
                    subject=q.subject,
                    trial=q.trial,
                    span=q.span,
                )
            )

    for q in single_candidates:
        if kind == "physical":
            if q.has_unit and quantities._same_dim(q.dim, target_dim):
                if val_ok(q.si_value, ref_si):
                    return EndpointVerdict("VERIFIED_CORRECT", "matched_physical_quantity", q.text)
                if sign_flipped(q.si_value, ref_si):
                    sign_flip_hit = q.text
                else:
                    same_unit_wrong_val = q.text
            elif q.has_unit or q.percent or q.abstract_unit:
                if matches(abs(q.value), abs(ref), tolerance) or any(
                    matches(abs(q.value), abs(ref * f), tolerance) for f, _ in item.forms
                ):
                    wrong_unit_hit = q.text
            else:
                if matches(
                    q.value if not item.magnitude else abs(q.value),
                    abs(ref) if item.magnitude else ref,
                    tolerance,
                ) or any(matches(abs(q.value), abs(ref * f), tolerance) for f, _ in item.forms):
                    if not item.magnitude and (q.value < 0) != (ref < 0):
                        sign_flip_hit = q.text
                    else:
                        missing_unit_hit = q.text
        elif kind == "percent":
            if q.percent:
                if val_ok(q.value, ref):
                    return EndpointVerdict("VERIFIED_CORRECT", "matched_percent", q.text)
                if sign_flipped(q.value, ref):
                    sign_flip_hit = q.text
                else:
                    same_unit_wrong_val = q.text
            elif q.has_unit or q.abstract_unit:
                if matches(abs(q.value), abs(ref), tolerance):
                    wrong_unit_hit = q.text
            else:
                if matches(q.value, ref, tolerance):
                    missing_unit_hit = q.text
        elif kind == "probability":
            if q.has_unit or q.abstract_unit or q.count_noun:
                if matches(abs(q.value), abs(ref), tolerance) or matches(
                    abs(q.value), abs(ref * 100.0), tolerance
                ):
                    wrong_unit_hit = q.text
            elif q.percent:
                if val_ok(q.si_value, ref):
                    return EndpointVerdict(
                        "VERIFIED_CORRECT", "matched_probability_percent", q.text
                    )
                if sign_flipped(q.si_value, ref):
                    sign_flip_hit = q.text
                else:
                    same_unit_wrong_val = q.text
            else:
                if 0.0 <= q.value <= 1.0 and val_ok(q.value, ref):
                    return EndpointVerdict("VERIFIED_CORRECT", "matched_probability", q.text)
                if sign_flipped(q.value, ref):
                    sign_flip_hit = q.text
                elif 0.0 <= q.value <= 1.0:
                    same_unit_wrong_val = q.text
        elif kind == "abstract":
            if q.has_unit or q.percent:
                if matches(abs(q.value), abs(ref), tolerance):
                    wrong_unit_hit = q.text
            elif q.abstract_unit == target_abs:
                if val_ok(q.value, ref):
                    return EndpointVerdict("VERIFIED_CORRECT", "matched_abstract_unit", q.text)
                if sign_flipped(q.value, ref):
                    sign_flip_hit = q.text
                else:
                    same_unit_wrong_val = q.text
            elif not q.abstract_unit and not q.count_noun:
                if matches(q.value, ref, tolerance):
                    missing_unit_hit = q.text
                elif sign_flipped(q.value, ref):
                    sign_flip_hit = q.text

    if sign_flip_hit is not None:
        return EndpointVerdict("INCORRECT", "sign_mismatch", sign_flip_hit)
    if wrong_unit_hit is not None:
        return EndpointVerdict("INCORRECT", "unit_mismatch", wrong_unit_hit)
    if missing_unit_hit is not None:
        return EndpointVerdict("UNVERIFIABLE", "missing_unit", missing_unit_hit)
    if same_unit_wrong_val is not None:
        return EndpointVerdict("INCORRECT", "value_mismatch", same_unit_wrong_val)
    return EndpointVerdict("UNVERIFIABLE", "missing_endpoint")


_CONCLUDES = re.compile(
    r"\\boxed|\bso,|\b(?:answer|therefore|final|hence|thus|result is)\b", re.IGNORECASE
)
_GIVES = re.compile(r"(?:=|\bis|\bequals|\bcomes to|:|\u2248|^[^\w]*)\s*$", re.IGNORECASE)
# A conclusion can start inside the sentence that holds the working.
_PARTS = re.compile(
    r"(?<=[.!?])\s+|\n+|\s(?=(?:and |so )?(?:hence|therefore|thus)\b)", re.IGNORECASE
)


_SUPERSCRIPTS = str.maketrans(
    "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079", "0123456789"
)
_DECIMAL_POWER = re.compile(
    "(\u207b?)([\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+)[\u00b7.]([\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+)"
)


def _notation(text: str) -> str:
    """Common spellings of a unit that the quantity reader does not know."""
    text = _DECIMAL_POWER.sub(
        lambda m: f"^{'-' if m[1] else ''}{(m[2] + '.' + m[3]).translate(_SUPERSCRIPTS)}", text
    )
    text = re.sub(r"(?<=\d)(\s?)N([ms])\b", "\\1N\u00b7\\2", text)
    return re.sub(r"(?<=\d)(\s?)a\.u\.", r"\1AU", text)


def check(text: str, item: benchmark.Item) -> EndpointVerdict:
    """``verify_numeric_endpoint``, and the reply may not deny the value or conclude another.

    Only a value that the reply gives as its conclusion, after its last right value, is compared.
    An input in bold or a comparison with another case says nothing against it.
    """
    text = _notation(text)
    verdict = verify_numeric_endpoint(text, item)
    if verdict.status != "VERIFIED_CORRECT" or not verdict.matched_text:
        return verdict
    matched = quantities.extract_quantities(verdict.matched_text)
    if any(statements.denied(text, q) for q in matched):
        return EndpointVerdict("INCORRECT", "value_denied", verdict.matched_text)
    parts = [p for p in _PARTS.split(text) if p.strip()]
    right = [
        n
        for n, part in enumerate(parts)
        if verify_numeric_endpoint(part, item).status == "VERIFIED_CORRECT"
    ]
    after = right[-1] + 1 if right else len(parts)
    for n in range(after, len(parts)):
        # The line under a "Final answer" heading is a conclusion as well.
        if not (_CONCLUDES.search(parts[n]) or _CONCLUDES.search(parts[n - 1])):
            continue
        clean = statements.normal(parts[n])
        for q in quantities.extract_quantities(clean):
            if (
                q.has_unit
                and (_GIVES.search(clean[: q.span[0]]) or "\\boxed" in parts[n])
                and any(m.has_unit and quantities._same_dim(q.dim, m.dim) for m in matched)
            ):
                return EndpointVerdict("UNVERIFIABLE", "other_final_value", q.text)
    return verdict


def score_reply(
    item: benchmark.Item, reply: Mapping[str, Any], grade: Mapping[str, Any] | None
) -> dict[str, Any]:
    """``scoring.score_reply`` with the numeric screen replaced by the strict verdict."""
    scored = scoring.score_reply(item, reply, grade)
    if not item.references:
        return scored
    verdict = check(str(reply.get("text", "")), item)
    numeric = verdict.status == "VERIFIED_CORRECT"
    return {
        **scored,
        "numeric": numeric,
        "fully_correct": bool(numeric and scored["complete"] and scored["verdict"] == "CORRECT"),
        "endpoint_status": verdict.status,
        "endpoint_reason": verdict.reason,
    }
