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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    r"\bjson\b|respond only|answer only|in one word|one sentence|at most \d+ words|yes or no only",
    re.IGNORECASE,
)
UNICODE_MINUS = "\u2212"
NUMBER = re.compile(r"(?<![\w.])[\u2212-]?\d[\d,]*(?:\.\d+)?")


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
    scales: tuple[float, ...]
    magnitude: bool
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


def parse_numbers(text: str) -> list[float]:
    """Numbers written in text, accepting thousands separators and a Unicode minus."""
    values = []
    for match in NUMBER.finditer(text):
        token = match.group().replace(UNICODE_MINUS, "-").replace(",", "")
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def matches(value: float, reference: float, tolerance: float = RELATIVE_TOLERANCE) -> bool:
    return math.isclose(value, reference, rel_tol=tolerance, abs_tol=1e-9)


def numeric_present(
    text: str,
    references: Sequence[float],
    tolerance: float = RELATIVE_TOLERANCE,
    *,
    scales: Sequence[float] = (1.0,),
    magnitude: bool = False,
) -> bool:
    """Every reference value appears in the text within tolerance, in one accepted unit scale.

    Signs must match unless the item grades the sign in prose (magnitude). A scale
    is a declared unit alternative, such as 100 for centimetres or percent.
    """
    found = parse_numbers(text)
    if magnitude:
        found = [abs(value) for value in found]
        references = [abs(ref) for ref in references]
    return any(
        all(any(matches(value, ref * scale, tolerance) for value in found) for ref in references)
        for scale in scales
    )


def _source_key(entry: Mapping[str, str]) -> str:
    if set(entry) == {"repo"}:
        return f"repo:{entry['repo']}"
    if set(entry) == {"lit"}:
        return entry["lit"]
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
        if not str(probe.get("prompt", "")).strip() or FORMAT_DEMANDS.search(probe["prompt"]):
            raise BenchmarkError(f"{probe['id']}: prompt is empty or imposes an artificial format")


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
        keys = tuple(_source_key(entry) for entry in group.get("sources", ()))
        if not keys:
            raise BenchmarkError(f"{gid}: at least one source is required")
        statuses = []
        for key in keys:
            if key.startswith("repo:"):
                if not (ROOT / key[5:]).is_file():
                    raise BenchmarkError(f"{gid}: repository source {key[5:]} does not exist")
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
            if not any(key == f"repo:{evidence['path']}" for key in keys):
                raise BenchmarkError(f"{gid}: evidence must come from a listed repository source")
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
            scales: tuple[float, ...] = (1.0,)
            magnitude = False
            if numeric is not None:
                references = reference_value(numeric["formula"], numeric["inputs"])
                extra = numeric.get("scales", [])
                if not isinstance(extra, list) or any(
                    isinstance(x, bool) or not isinstance(x, int | float) or x <= 0 or x == 1
                    for x in extra
                ):
                    raise BenchmarkError(
                        f"{gid}{variant}: scales must be positive alternatives to 1"
                    )
                scales = (1.0, *map(float, extra))
                magnitude = numeric.get("magnitude", False) is True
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
                    scales=scales,
                    magnitude=magnitude,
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
