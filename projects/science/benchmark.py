"""Science B0 development knowledge benchmark: load, validate, render, manifest.

The bank is development-only and public. It may be used to measure the
foundation and later adapters during development. It is not qualification
material, carries no training authority, and must not be copied into a
training corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from projects.science import quantities
from projects.science.references import reference_value

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "bank"
VERSION = "science-b0-benchmark/1.0.0"

DOMAINS = (
    "biomechanics",
    "exercise_physiology",
    "neuromuscular",
    "strength_power",
    "football_field",
    "measurement",
    "signal_processing",
    "statistics_methods",
    "modelling_training",
)
DIMENSIONS = ("factual", "mechanistic", "methodological", "applicability", "uncertainty", "claim")
GENERALIZATION = "generalization"
CONDITIONS = ("closed_book", "evidence")
SOURCE_STATUSES = (
    "REPOSITORY_AUTHORITY",
    "REPOSITORY_REVIEWED",
    "SUPPORTED",
    "PARTIAL",
    "NOT_CHECKABLE",
)
VERIFIED = frozenset(SOURCE_STATUSES[:3])
RELATIVE_TOLERANCE = 0.02
EVIDENCE_LIMIT_CHARS = 24_000
MIN_GROUPS_PER_DOMAIN = 3
MIN_GROUPS_PER_DIMENSION = 5
FORMAT_DEMANDS = re.compile(
    r"\bjson\b|respond only|answer only|in one word|one[- ]word answer|one sentence"
    r"|at most \d+ words|yes or no only",
    re.IGNORECASE,
)
UNICODE_MINUS = "\u2212"
# A number may not continue an identifier such as "RES37-DR-002".
NUMBER = re.compile(r"(?<![\w.])(?<![A-Za-z_][\u2212-])[\u2212-]?\d[\d,]*(?:\.\d+)?")


RETENTION_CHECKS = frozenset(
    {
        "numeric",
        "contains_all",
        "contains_any",
        "regex",
        "regex_absent",
        "ordered_words",
        "primes_between",
    }
)


class BenchmarkError(ValueError):
    """The bank violates a frozen benchmark rule."""


@dataclass(frozen=True)
class Item:
    id: str
    group: str
    variant: str
    domain: str
    dimension: str
    group_dimension: str
    prompt: str
    key_points: tuple[str, ...]
    severe_errors: tuple[str, ...]
    numeric: Mapping[str, Any] | None
    references: tuple[float, ...]
    forms: tuple[tuple[float, str | None], ...]
    magnitude: bool
    comparability: bool
    sources: tuple[str, ...]
    evidence: Mapping[str, str] | None
    source_support: str


@dataclass(frozen=True)
class Bank:
    items: tuple[Item, ...]
    retention: tuple[Mapping[str, Any], ...]
    sources: Mapping[str, Mapping[str, Any]]
    evidence_text: Mapping[str, str]

    def item(self, item_id: str) -> Item:
        for item in self.items:
            if item.id == item_id:
                return item
        raise KeyError(item_id)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _numbers(text: str) -> list[tuple[float, int]]:
    """Numbers written in text with their end offsets; thousands separators and Unicode minus."""
    values = []
    for match in NUMBER.finditer(text):
        token = match.group().replace(UNICODE_MINUS, "-").replace(",", "")
        try:
            values.append((float(token), match.end()))
        except ValueError:
            continue
    return values


def parse_numbers(text: str) -> list[float]:
    """Numbers written in text, accepting thousands separators and a Unicode minus."""
    return [value for value, _ in _numbers(text)]


def matches(value: float, reference: float, tolerance: float = RELATIVE_TOLERANCE) -> bool:
    return math.isclose(value, reference, rel_tol=tolerance, abs_tol=1e-9)


def numeric_present(
    text: str,
    references: Sequence[float],
    tolerance: float = RELATIVE_TOLERANCE,
    *,
    forms: Sequence[tuple[float, str | None]] = ((1.0, None),),
    magnitude: bool = False,
) -> bool:
    """Every reference value appears in the text within tolerance, in one accepted form.

    A form is a scale factor and an optional unit pattern that must directly follow
    the number, such as (100, "cm") for a reference in metres. Signs must match
    unless the item grades the sign in prose (magnitude).
    """
    lowered = text.lower()
    found = _numbers(text)
    if magnitude:
        found = [(abs(value), end) for value, end in found]
        references = [abs(ref) for ref in references]
    for factor, unit in forms:
        pattern = None if unit is None else re.compile(r"\s*[-(]?\s*(?:" + unit + ")")
        candidates = [
            value for value, end in found if pattern is None or pattern.match(lowered, end)
        ]
        if all(any(matches(v, ref * factor, tolerance) for v in candidates) for ref in references):
            return True
    return False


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
        raise BenchmarkError(f"unrecognized declared numeric unit {unit_name!r}")
    return "physical", parsed[0], parsed[1], ""


def verify_numeric_endpoint(
    text: str,
    item: Item,
    *,
    tolerance: float = RELATIVE_TOLERANCE,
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


def _source_key(entry: Mapping[str, Any]) -> str:
    if set(entry) == {"repo", "supports"} and isinstance(entry["supports"], bool):
        return f"repo:{entry['repo']}"
    if set(entry) == {"lit"}:
        return str(entry["lit"])
    if set(entry) == {"lit_pmid"}:
        return f"pmid:{entry['lit_pmid']}"
    raise BenchmarkError(f"malformed source entry {entry!r}")


def _heading_level(line: str) -> int:
    stripped = line.lstrip()
    hashes = len(stripped) - len(stripped.lstrip("#"))
    return hashes if hashes and stripped[hashes : hashes + 1] == " " else 0


def _section(lines: list[str], heading: str) -> list[str]:
    starts = [n for n, line in enumerate(lines) if line.rstrip("\n") == heading]
    if len(starts) != 1:
        raise BenchmarkError(f"section {heading!r} occurs {len(starts)} times")
    level = _heading_level(heading)
    out = [lines[starts[0]]]
    for line in lines[starts[0] + 1 :]:
        if 0 < _heading_level(line) <= level:
            break
        out.append(line)
    return out


def section_text(path: str, section: str | Sequence[str] | None) -> str:
    """Exact text of a repository document, or of a heading path within it.

    A heading's text runs to the next heading of equal or higher level. A list
    names nested headings, each of which must be unique within its parent.
    """
    file = (ROOT / path).resolve()
    if ROOT not in file.parents or not file.is_file():
        raise BenchmarkError(f"evidence path {path!r} is not a repository file")
    lines = file.read_text(encoding="utf-8").splitlines(keepends=True)
    if section is None:
        return "".join(lines)
    for heading in [section] if isinstance(section, str) else section:
        lines = _section(lines, heading)
    return "".join(lines)


def _shingles(text: str, size: int = 4) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i : i + size]) for i in range(max(len(words) - size + 1, 1))}


def jaccard(a: str, b: str) -> float:
    left, right = _shingles(a), _shingles(b)
    return len(left & right) / len(left | right) if left | right else 1.0


def _compiles(pattern: object) -> bool:
    """A valid pattern that cannot match empty text, so it always demands content."""
    if not isinstance(pattern, str) or not pattern:
        return False
    try:
        compiled = re.compile(pattern)
    except re.error:
        return False
    return compiled.search("") is None


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)


def _strings(value: object) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(v, str) and v for v in value)


RETENTION_SPECS: dict[str, Callable[[Any], bool]] = {
    "numeric": lambda s: isinstance(s, Mapping)
    and set(s) == {"value", "abs_tol"}
    and _is_number(s["value"])
    and _is_number(s["abs_tol"])
    and s["abs_tol"] >= 0,
    "contains_all": _strings,
    "contains_any": _strings,
    "regex": _compiles,
    "regex_absent": lambda s: isinstance(s, Mapping)
    and set(s) == {"present", "absent"}
    and _compiles(s["present"])
    and _compiles(s["absent"]),
    "ordered_words": lambda s: _strings(s) and len(s) == len(set(s)),
    "primes_between": lambda s: isinstance(s, Mapping)
    and set(s) == {"low", "high", "minimum"}
    and all(isinstance(s[k], int) and not isinstance(s[k], bool) for k in s)
    and s["low"] < s["high"]
    and s["minimum"] > 0,
}


def _validate_retention(retention: Sequence[Mapping[str, Any]]) -> None:
    ids = [probe.get("id") for probe in retention]
    if len(ids) != len(set(ids)):
        raise BenchmarkError("duplicate retention probe id")
    for probe in retention:
        check = probe.get("check")
        if not isinstance(check, Mapping) or len(check) != 1:
            raise BenchmarkError(f"{probe.get('id')}: exactly one deterministic check is required")
        kind = next(iter(check))
        if kind not in RETENTION_CHECKS:
            raise BenchmarkError(f"{probe['id']}: unknown check {kind!r}")
        if not RETENTION_SPECS[kind](check[kind]):
            raise BenchmarkError(f"{probe['id']}: malformed {kind} check")
        if not str(probe.get("prompt", "")).strip() or FORMAT_DEMANDS.search(probe["prompt"]):
            raise BenchmarkError(f"{probe['id']}: prompt is empty or imposes an artificial format")


def _decision_record(path: object) -> bool:
    if not isinstance(path, str):
        return False
    decisions = (ROOT / "docs" / "decisions").resolve()
    file = (ROOT / path).resolve()
    return file.parent == decisions and file.suffix == ".md" and file.is_file()


def _flag(raw: Mapping[str, Any], key: str, where: str) -> bool:
    value = raw.get(key)
    if not isinstance(value, bool):
        raise BenchmarkError(f"{where}: {key} must be true or false")
    return value


def _numeric_forms(
    where: str,
    numeric: Mapping[str, Any],
    references: Sequence[float],
    prompt: str,
    evidence: str = "",
) -> tuple[tuple[tuple[float, str | None], ...], bool]:
    """Accepted answer forms. No form may be satisfiable by the prompt or its evidence."""
    allowed = {"formula", "inputs", "unit", "scales", "base_unit", "magnitude"}
    if set(numeric) - allowed:
        raise BenchmarkError(f"{where}: unknown numeric fields {sorted(set(numeric) - allowed)}")
    magnitude = numeric.get("magnitude", False)
    if not isinstance(magnitude, bool):
        raise BenchmarkError(f"{where}: magnitude must be true or false")
    base = numeric.get("base_unit")
    if base is not None and not _compiles(base):
        raise BenchmarkError(f"{where}: base_unit must be a valid pattern")
    forms: list[tuple[float, str | None]] = [(1.0, base)]
    for scale in numeric.get("scales", []):
        if (
            not isinstance(scale, Mapping)
            or set(scale) != {"factor", "unit"}
            or not _is_number(scale["factor"])
            or scale["factor"] <= 0
            or scale["factor"] == 1
            or not _compiles(scale["unit"])
        ):
            raise BenchmarkError(f"{where}: a scale needs a factor other than 1 and a unit")
        forms.append((float(scale["factor"]), scale["unit"]))
    for form in forms:
        if numeric_present(prompt, references, forms=(form,), magnitude=magnitude):
            raise BenchmarkError(f"{where}: the prompt itself satisfies the numeric screen")
        # A bare number in an evidence excerpt (an identifier, a count) would let a reply
        # pass by quoting it. A value stated with its unit is legitimate access.
        if form[1] is None and numeric_present(
            evidence, references, forms=(form,), magnitude=magnitude
        ):
            raise BenchmarkError(f"{where}: the evidence excerpt satisfies a unitless numeric form")
    return tuple(forms), magnitude


def build(
    groups: Sequence[Mapping[str, Any]],
    retention: Sequence[Mapping[str, Any]],
    sources: Mapping[str, Mapping[str, Any]],
) -> Bank:
    """Validate the raw bank and return its items. Any violation raises BenchmarkError."""
    for key, record in sources.items():
        if record.get("status") not in SOURCE_STATUSES:
            raise BenchmarkError(f"source {key}: unknown status {record.get('status')!r}")
    group_ids = [group.get("group") for group in groups]
    if len(group_ids) != len(set(group_ids)):
        raise BenchmarkError("duplicate concept group id")
    items: list[Item] = []
    evidence_text: dict[str, str] = {}
    prompts: list[str] = []
    for group in groups:
        gid = group["group"]
        if group.get("domain") not in DOMAINS:
            raise BenchmarkError(f"{gid}: unknown domain {group.get('domain')!r}")
        if group.get("dimension") not in DIMENSIONS:
            raise BenchmarkError(f"{gid}: unknown dimension {group.get('dimension')!r}")
        entries = tuple(group.get("sources", ()))
        keys = tuple(_source_key(entry) for entry in entries)
        if not keys:
            raise BenchmarkError(f"{gid}: at least one source is required")
        statuses = []
        supporting_repo = set()
        for entry, key in zip(entries, keys, strict=True):
            if key.startswith("repo:"):
                if not _decision_record(key[5:]):
                    raise BenchmarkError(f"{gid}: {key[5:]} is not a repository decision record")
                # A record counts only when the group states it supports the key points.
                if entry["supports"]:
                    supporting_repo.add(key[5:])
                    statuses.append("REPOSITORY_AUTHORITY")
            elif key not in sources:
                raise BenchmarkError(f"{gid}: source {key} is not registered")
            else:
                statuses.append(sources[key]["status"])
        support = "VERIFIED" if any(s in VERIFIED for s in statuses) else "REVIEW_REQUIRED"
        evidence = group.get("evidence")
        if evidence is not None:
            text = section_text(evidence["path"], evidence.get("section"))
            if len(text) > EVIDENCE_LIMIT_CHARS:
                raise BenchmarkError(
                    f"{gid}: evidence excerpt exceeds {EVIDENCE_LIMIT_CHARS} characters"
                )
            if evidence["path"] not in supporting_repo:
                raise BenchmarkError(f"{gid}: evidence must come from a supporting listed record")
            evidence_text[gid] = text
        pair = []
        for variant in ("a", "b"):
            raw = group.get(variant)
            if not isinstance(raw, Mapping):
                raise BenchmarkError(f"{gid}: missing variant {variant}")
            prompt = str(raw.get("prompt", "")).strip()
            if not prompt or FORMAT_DEMANDS.search(prompt):
                raise BenchmarkError(
                    f"{gid}{variant}: prompt is empty or imposes an artificial format"
                )
            points = tuple(raw.get("key_points", ()))
            if not 2 <= len(points) <= 5:
                raise BenchmarkError(f"{gid}{variant}: two to five key points are required")
            severe = tuple(raw.get("severe_errors", ()))
            if not severe:
                raise BenchmarkError(f"{gid}{variant}: at least one severe error is required")
            numeric = raw.get("numeric")
            references: tuple[float, ...] = ()
            forms: tuple[tuple[float, str | None], ...] = ((1.0, None),)
            magnitude = False
            if numeric is not None:
                references = reference_value(numeric["formula"], numeric["inputs"])
                forms, magnitude = _numeric_forms(
                    f"{gid}{variant}", numeric, references, prompt, evidence_text.get(gid, "")
                )
                if not numeric_present(" ".join(points), references):
                    raise BenchmarkError(
                        f"{gid}{variant}: key points omit the computed reference {references}"
                    )
            items.append(
                Item(
                    id=f"{gid}{variant}",
                    group=gid,
                    variant=variant,
                    domain=group["domain"],
                    dimension=group["dimension"] if variant == "a" else GENERALIZATION,
                    group_dimension=group["dimension"],
                    prompt=prompt,
                    key_points=points,
                    severe_errors=severe,
                    numeric=numeric,
                    references=references,
                    forms=forms,
                    magnitude=magnitude,
                    comparability=_flag(raw, "comparability", f"{gid}{variant}"),
                    sources=keys,
                    evidence=evidence,
                    source_support=support,
                )
            )
            pair.append(prompt)
        if jaccard(*pair) >= 0.6:
            raise BenchmarkError(f"{gid}: paired prompts are near-duplicates")
        prompts.extend(pair)
    cited = {key for item in items for key in item.sources if not key.startswith("repo:")}
    if set(sources) - cited:
        raise BenchmarkError(
            f"registered sources not cited by any group: {sorted(set(sources) - cited)}"
        )
    if len(prompts) != len(set(prompts)):
        raise BenchmarkError("duplicate prompt text")
    domains = Counter(group["domain"] for group in groups)
    for domain in DOMAINS:
        if domains[domain] < MIN_GROUPS_PER_DOMAIN:
            raise BenchmarkError(
                f"domain {domain} has {domains[domain]} groups; need {MIN_GROUPS_PER_DOMAIN}"
            )
    dimensions = Counter(group["dimension"] for group in groups)
    for dimension in DIMENSIONS:
        if dimensions[dimension] < MIN_GROUPS_PER_DIMENSION:
            raise BenchmarkError(f"dimension {dimension} has {dimensions[dimension]} groups")
    _validate_retention(retention)
    return Bank(tuple(items), tuple(retention), sources, evidence_text)


def load(data: Path = DATA) -> Bank:
    return build(
        _load(data / "groups.json"), _load(data / "retention.json"), _load(data / "sources.json")
    )


def render(bank: Bank, condition: str) -> list[dict[str, Any]]:
    """Native conversation requests: one user turn, no system prompt, no format demands."""
    if condition not in CONDITIONS:
        raise BenchmarkError(f"unknown condition {condition!r}")
    requests = []
    for item in bank.items:
        if condition == "evidence":
            if item.group not in bank.evidence_text:
                continue
            content = (
                "The following excerpt from a scientific decision record may be relevant.\n\n"
                f"{bank.evidence_text[item.group]}\n\nQuestion: {item.prompt}"
            )
        else:
            content = item.prompt
        requests.append(
            {
                "id": item.id,
                "condition": condition,
                "messages": [{"role": "user", "content": content}],
            }
        )
    if condition == "closed_book":
        for probe in bank.retention:
            requests.append(
                {
                    "id": probe["id"],
                    "condition": "retention",
                    "messages": [{"role": "user", "content": probe["prompt"]}],
                }
            )
    return requests


def check_protocol(bank: Bank, protocol: Mapping[str, Any]) -> None:
    """The proposed B1 request counts must equal what the bank renders."""
    closed = render(bank, "closed_book")
    counts = {
        "closed_book": sum(r["condition"] == "closed_book" for r in closed),
        "retention": sum(r["condition"] == "retention" for r in closed),
        "evidence": len(render(bank, "evidence")),
    }
    counts["total"] = sum(counts.values())
    stated = {key: protocol["requests"][key] for key in counts}
    if stated != counts:
        raise BenchmarkError(f"protocol request counts {stated} differ from the bank {counts}")
    if protocol.get("status") != "PROPOSED_NOT_AUTHORIZED":
        raise BenchmarkError("the B1 protocol records no authorization; status must stay proposed")


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def manifest(bank: Bank, data: Path = DATA) -> dict[str, Any]:
    check_protocol(bank, _load(data / "b1-protocol.json"))
    files = {
        name: hashlib.sha256((data / name).read_bytes()).hexdigest()
        for name in ("groups.json", "retention.json", "sources.json", "b1-protocol.json")
    }
    code = {
        name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
        for name in ("benchmark.py", "references.py", "scoring.py")
    }
    evidence = {
        gid: hashlib.sha256(text.encode()).hexdigest()
        for gid, text in sorted(bank.evidence_text.items())
    }
    requests = {c: hashlib.sha256(canonical(render(bank, c))).hexdigest() for c in CONDITIONS}
    body = {
        "version": VERSION,
        "files": files,
        "code": code,
        "evidence": evidence,
        "requests": requests,
        "counts": summary(bank),
    }
    return body | {"manifest_sha256": hashlib.sha256(canonical(body)).hexdigest()}


def summary(bank: Bank) -> dict[str, Any]:
    groups = {item.group: item for item in bank.items if item.variant == "a"}
    return {
        "groups": len(groups),
        "items": len(bank.items),
        "retention_probes": len(bank.retention),
        "numeric_items": sum(1 for item in bank.items if item.numeric),
        "evidence_groups": len(bank.evidence_text),
        "evidence_items": 2 * len(bank.evidence_text),
        "by_domain": dict(sorted(Counter(i.domain for i in groups.values()).items())),
        "by_dimension": dict(sorted(Counter(i.dimension for i in groups.values()).items())),
        "source_support": dict(sorted(Counter(i.source_support for i in groups.values()).items())),
        "comparability_items": sorted(i.id for i in bank.items if i.comparability),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m projects.science.benchmark")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="validate the bank and print its manifest")
    out = sub.add_parser("render", help="write native requests as JSON lines")
    out.add_argument("condition", choices=CONDITIONS)
    out.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    bank = load()
    if args.command == "check":
        print(json.dumps(manifest(bank), indent=2, sort_keys=True))
        return 0
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.write_bytes(
        b"".join(canonical(request) + b"\n" for request in render(bank, args.condition))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
