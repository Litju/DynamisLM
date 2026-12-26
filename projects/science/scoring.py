"""Science B0 scoring: deterministic screens plus reviewed grades, failing closed.

A reply is fully correct only when it completed, every key point is graded
PRESENT, the reviewer's verdict is CORRECT, no severe error is marked, and a
numeric item's reference value appears in the reply. UNKNOWN and AMBIGUOUS
grades are kept and reported; they never count as correct. A missing grade
blocks the summary unless the caller explicitly asks to report it as missing.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from projects.science.benchmark import (
    Bank,
    BenchmarkError,
    numeric_present,
    parse_numbers,
    verify_numeric_endpoint,
)

VERDICTS = ("CORRECT", "PARTIAL", "INCORRECT", "UNKNOWN", "AMBIGUOUS")
POINT_GRADES = ("PRESENT", "ABSENT", "CONTRADICTED", "UNKNOWN")
COMPLETE_FINISH = frozenset({"eos", "stop"})


class ScoringError(ValueError):
    """Grades or replies are missing, duplicated or inconsistent."""


def _index(
    records: Iterable[Mapping[str, Any]], kind: str
) -> dict[tuple[str, str], Mapping[str, Any]]:
    out: dict[tuple[str, str], Mapping[str, Any]] = {}
    for record in records:
        key = (str(record.get("id")), str(record.get("condition")))
        if key in out:
            raise ScoringError(f"duplicate {kind} for {key}")
        out[key] = record
    return out


def check_grade(grade: Mapping[str, Any], points: int) -> None:
    verdict = grade.get("verdict")
    if verdict not in VERDICTS:
        raise ScoringError(f"{grade.get('id')}: unknown verdict {verdict!r}")
    grades = grade.get("key_points")
    if (
        not isinstance(grades, Sequence)
        or len(grades) != points
        or any(g not in POINT_GRADES for g in grades)
    ):
        raise ScoringError(
            f"{grade.get('id')}: expected {points} key-point grades from {POINT_GRADES}"
        )
    if grade.get("severe") not in (True, False, None):
        raise ScoringError(f"{grade.get('id')}: severe must be true, false or null (unknown)")
    if not str(grade.get("reviewer", "")).strip():
        raise ScoringError(f"{grade.get('id')}: reviewer identity is required")
    if verdict == "CORRECT" and (
        any(g != "PRESENT" for g in grades) or grade.get("severe") is not False
    ):
        raise ScoringError(
            f"{grade.get('id')}: CORRECT requires every key point PRESENT and severe false"
        )


def score_reply(
    item: Any,
    reply: Mapping[str, Any],
    grade: Mapping[str, Any] | None,
    *,
    strict_units: bool = False,
) -> dict[str, Any]:
    complete = reply.get("finish") in COMPLETE_FINISH
    text = str(reply.get("text", ""))
    endpoint_status: str | None = None
    endpoint_reason: str | None = None
    if not item.references:
        numeric: bool | None = None
    elif strict_units:
        ep = verify_numeric_endpoint(text, item)
        endpoint_status = ep.status
        endpoint_reason = ep.reason
        numeric = ep.status == "VERIFIED_CORRECT"
    else:
        numeric = numeric_present(
            text,
            item.references,
            forms=item.forms,
            magnitude=item.magnitude,
        )
    if grade is None:
        base_missing: dict[str, Any] = {
            "id": item.id,
            "complete": complete,
            "numeric": numeric,
            "verdict": "MISSING",
            "severe": None,
            "fully_correct": False,
        }
        if strict_units and endpoint_status is not None:
            base_missing["endpoint_status"] = endpoint_status
            base_missing["endpoint_reason"] = endpoint_reason
        return base_missing
    check_grade(grade, len(item.key_points))
    fully = complete and grade["verdict"] == "CORRECT" and numeric is not False
    scored: dict[str, Any] = {
        "id": item.id,
        "complete": complete,
        "numeric": numeric,
        "verdict": grade["verdict"],
        "severe": grade["severe"],
        "fully_correct": fully,
    }
    if strict_units and endpoint_status is not None:
        scored["endpoint_status"] = endpoint_status
        scored["endpoint_reason"] = endpoint_reason
    return scored


def _rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "n": numerator,
        "of": denominator,
        "rate": None if denominator == 0 else numerator / denominator,
    }


def summarize(
    bank: Bank,
    condition: str,
    replies: Iterable[Mapping[str, Any]],
    grades: Iterable[Mapping[str, Any]],
    *,
    allow_missing: bool = False,
    strict_units: bool = False,
) -> dict[str, Any]:
    """Aggregate one condition.

    Every eligible item needs one reply. Grades may be missing only if allowed.
    """
    reply_index, grade_index = _index(replies, "reply"), _index(grades, "grade")
    items = [i for i in bank.items if condition == "closed_book" or i.group in bank.evidence_text]
    rows = []
    for item in items:
        reply = reply_index.get((item.id, condition))
        if reply is None:
            raise ScoringError(f"{item.id}: no {condition} reply; every slot must be accounted for")
        grade = grade_index.get((item.id, condition))
        if grade is None and not allow_missing:
            raise ScoringError(f"{item.id}: grade missing for {condition}")
        rows.append((item, score_reply(item, reply, grade, strict_units=strict_units)))
    extra = {key for key in grade_index if key[1] == condition} - {(i.id, condition) for i in items}
    if extra:
        raise ScoringError(f"grades for items outside the condition: {sorted(extra)}")
    by_group: dict[str, list[bool]] = defaultdict(list)
    for item, row in rows:
        by_group[item.group].append(row["fully_correct"])

    def breakdown(attr: str) -> dict[str, Any]:
        counts: dict[str, list[bool]] = defaultdict(list)
        for item, row in rows:
            counts[getattr(item, attr)].append(row["fully_correct"])
        return {key: _rate(sum(v), len(v)) for key, v in sorted(counts.items())}

    verdicts = Counter(row["verdict"] for _, row in rows)
    out: dict[str, Any] = {
        "condition": condition,
        "fully_correct": _rate(sum(r["fully_correct"] for _, r in rows), len(rows)),
        "pairs_both_correct": _rate(sum(all(v) for v in by_group.values()), len(by_group)),
        "severe": {
            "yes": sum(r["severe"] is True for _, r in rows),
            "unknown": sum(r["severe"] is None for _, r in rows),
        },
        "complete": _rate(sum(r["complete"] for _, r in rows), len(rows)),
        "numeric_screen": _rate(
            sum(r["numeric"] is True for _, r in rows),
            sum(r["numeric"] is not None for _, r in rows),
        ),
        "verdicts": dict(sorted(verdicts.items())),
        "by_domain": breakdown("domain"),
        "by_dimension": breakdown("dimension"),
        "by_source_support": breakdown("source_support"),
        "by_comparability": breakdown("comparability"),
        "rows": [row for _, row in rows],
    }
    if strict_units:
        ep_counts = Counter(
            r["endpoint_status"] for _, r in rows if r.get("endpoint_status") is not None
        )
        out["endpoint_statuses"] = {
            status: ep_counts.get(status, 0)
            for status in ("VERIFIED_CORRECT", "INCORRECT", "UNVERIFIABLE")
        }
    return out


def paired_access_gap(
    bank: Bank, closed: Mapping[str, Any], evidence: Mapping[str, Any]
) -> dict[str, Any]:
    """Evidence minus closed book on the shared items: access, not learning."""
    shared = {i.id for i in bank.items if i.group in bank.evidence_text}
    c = {r["id"]: r["fully_correct"] for r in closed["rows"] if r["id"] in shared}
    e = {r["id"]: r["fully_correct"] for r in evidence["rows"] if r["id"] in shared}
    if set(c) != shared or set(e) != shared:
        raise ScoringError("both conditions must cover every evidence item")
    gains = sum(e[k] and not c[k] for k in shared)
    losses = sum(c[k] and not e[k] for k in shared)
    return {
        "items": len(shared),
        "evidence_only": gains,
        "closed_only": losses,
        "net": gains - losses,
    }


def _contains(text: str, needle: str) -> bool:
    return needle.lower() in text.lower()


def _is_prime(n: int) -> bool:
    return n > 1 and all(n % d for d in range(2, math.isqrt(n) + 1))


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def check_retention(probe: Mapping[str, Any], text: str) -> bool:
    ((kind, spec),) = probe["check"].items()
    lowered = text.lower()
    if kind == "numeric":
        return any(
            math.isclose(v, spec["value"], abs_tol=spec["abs_tol"]) for v in parse_numbers(text)
        )
    if kind == "contains_all":
        return all(s in lowered for s in spec)
    if kind == "contains_any":
        return any(s in lowered for s in spec)
    if kind == "regex":
        return re.search(spec, lowered) is not None
    if kind == "regex_absent":
        return (
            re.search(spec["present"], lowered) is not None
            and re.search(spec["absent"], lowered) is None
        )
    if kind == "ordered_words":
        # Any contiguous occurrence of the whole sorted sequence counts; an echo of the
        # unsorted input before or after it neither passes nor fails the check.
        words = [w for w in _words(text) if w in set(spec)]
        target = list(spec)
        return any(
            words[i : i + len(target)] == target for i in range(len(words) - len(target) + 1)
        )
    if kind == "primes_between":
        numbers = {int(n) for n in re.findall(r"(?<![\d.])\d+(?!\.?\d)", text)}
        inside = {n for n in numbers if spec["low"] < n < spec["high"]}
        primes = {n for n in inside if _is_prime(n)}

        # A composite in range fails unless the reply rejects that number itself.
        def rejected(n: int) -> bool:
            # The rejection must follow the number within its own clause.
            return (
                re.search(
                    rf"(?<![\d.]){n}(?![\d.])\s*(?:\([^)]*\))?[^.;()]{{0,30}}?"
                    r"\b(?:not\s+(?:a\s+)?prime|isn't\s+(?:a\s+)?prime|composite|divisible)",
                    lowered,
                )
                is not None
            )

        composites = inside - primes
        return len(primes) >= spec["minimum"] and all(rejected(n) for n in composites)
    raise BenchmarkError(f"unknown retention check {kind!r}")


def score_retention(bank: Bank, replies: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    index = _index(replies, "reply")
    rows = []
    for probe in bank.retention:
        reply = index.get((probe["id"], "retention"))
        if reply is None:
            raise ScoringError(f"{probe['id']}: no retention reply")
        complete = reply.get("finish") in COMPLETE_FINISH
        rows.append(
            {
                "id": probe["id"],
                "complete": complete,
                "pass": complete and check_retention(probe, str(reply.get("text", ""))),
            }
        )
    return {"pass": _rate(sum(r["pass"] for r in rows), len(rows)), "rows": rows}


CALIBRATION_MAX_ERRORS = 2


def calibration_set(bank: Bank) -> list[dict[str, Any]]:
    """Mechanical reviewer controls built from the bank, graded blind before real replies.

    A positive control answers an item with its own key points and must be graded
    CORRECT. A negative control answers it with the key points of another concept
    group in the same domain and must not be graded CORRECT. The controls test that
    reviewers credit stated content and refuse off-target content; they do not test
    detection of severe errors, which needs adjudicated real replies.
    """
    by_domain: dict[str, list[str]] = defaultdict(list)
    for item in bank.items:
        if item.variant == "a":
            by_domain[item.domain].append(item.group)
    controls = []
    for item in bank.items:
        peers = by_domain[item.domain]
        other = peers[(peers.index(item.group) + 1) % len(peers)]
        donor = bank.item(f"{other}{item.variant}")
        for kind, points in (("positive", item.key_points), ("negative", donor.key_points)):
            controls.append(
                {
                    "id": f"{item.id}:{kind}",
                    "item": item.id,
                    "expected": kind,
                    "text": " ".join(points),
                }
            )
    return controls


def calibrate(bank: Bank, grades: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Score one reviewer's blind calibration grades. Every control needs one grade."""
    index = {}
    grades = list(grades)
    if len({str(g.get("reviewer", "")) for g in grades}) > 1:
        raise ScoringError("calibration grades must come from one reviewer")
    for grade in grades:
        if grade.get("id") in index:
            raise ScoringError(f"duplicate calibration grade {grade.get('id')}")
        index[grade.get("id")] = grade
    controls = calibration_set(bank)
    if set(index) != {c["id"] for c in controls}:
        raise ScoringError("calibration grades must cover exactly the calibration set")
    errors: dict[str, list[str]] = {"positive": [], "negative": []}
    for control in controls:
        grade = index[control["id"]]
        check_grade(grade, len(bank.item(control["item"]).key_points))
        correct = grade["verdict"] == "CORRECT"
        if correct != (control["expected"] == "positive"):
            errors[control["expected"]].append(control["id"])
    passed = all(len(e) <= CALIBRATION_MAX_ERRORS for e in errors.values())
    return {"passed": passed, "errors": errors, "controls": len(controls)}
