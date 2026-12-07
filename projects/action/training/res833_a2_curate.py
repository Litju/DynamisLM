"""Apply the final scientific review dispositions to frozen V4 candidate rows."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.operations.res833_a2_build import FULL_COUNTS, PILOT_COUNTS, source_digests


def exclusions(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    """Disqualify whole clusters when wording or a visible comparison gate is unresolved."""
    clusters: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        action = row["gold_action"]
        analysis = action["analysis_class"]
        intervention = row["intervention"] or {}
        reason: str | None = None
        if analysis == "SCALAR_RELATIVE_CHANGE" and re.search(
            r"\bpercent(?:age)? difference\b", row["request"]["question"], flags=re.IGNORECASE
        ):
            reason = "AMBIGUOUS_PERCENT_DIFFERENCE"
        elif analysis == "SCALAR_ABSOLUTE_CHANGE" and intervention.get("kind") == "evidence":
            selected = set(action["observation_ids"])
            if any(
                observation["id"] in selected and observation["protocol"] is None
                for observation in row["visible_request"]["observations"]
            ):
                reason = "UNESTABLISHED_CONDITIONAL_COMPARABILITY"
        if reason:
            clusters[row["scenario_id"]].append({"example_id": row["example_id"], "reason": reason})
    return dict(clusters)


def _read(path: Path, expected: dict[str, Any]) -> list[bytes]:
    data = path.read_bytes()
    if v3.sha256(data) != expected["sha256"] or len(data) != expected["bytes"]:
        raise ValueError(f"Unsealed candidate file {path.name}")
    lines = data.splitlines(keepends=True)
    if len(lines) != expected["rows"] or not all(line.endswith(b"\n") for line in lines):
        raise ValueError(f"Candidate row count or framing differs in {path.name}")
    return lines


def curate(source: Path, destination: Path) -> dict[str, Any]:
    if destination.exists():
        raise FileExistsError(destination)
    manifest_bytes = (source / "manifest.json").read_bytes()
    manifest = v3.json_object(manifest_bytes.decode())
    stage = manifest.get("stage")
    counts = (
        {"pilot": PILOT_COUNTS, "full": FULL_COUNTS}.get(stage) if isinstance(stage, str) else None
    )
    if counts is None or manifest.get("sources") != source_digests():
        raise ValueError("Curation requires candidates from the frozen V4 sources")
    files: dict[str, Any] = {}
    ledger: list[dict[str, Any]] = []
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".res833-curation-", dir=destination.parent
    ) as directory:
        staged = Path(directory) / "corpus"
        staged.mkdir()
        for split, count in counts.items():
            prefix = split.lower()
            audit_name = f"{prefix}.audit.jsonl"
            audit_lines = _read(source / audit_name, manifest["files"][audit_name])
            rows = [v3.json_object(line.decode()) for line in audit_lines]
            if len(rows) != count or any(row["split"] != split for row in rows):
                raise ValueError(f"Candidate split inventory differs for {split}")
            dropped = exclusions(rows)
            keep = [row["scenario_id"] not in dropped for row in rows]
            for row, admitted in zip(rows, keep, strict=True):
                if not admitted:
                    ledger.append(
                        {
                            "split": split,
                            "example_id": row["example_id"],
                            "scenario_id": row["scenario_id"],
                            "evidence": dropped[row["scenario_id"]],
                        }
                    )
            for variant in ("audit", "s-hist", "s-min"):
                name = f"{prefix}.{variant}.jsonl"
                lines = (
                    audit_lines
                    if variant == "audit"
                    else _read(source / name, manifest["files"][name])
                )
                if variant != "audit" and any(
                    v3.json_object(line.decode())["id"] != row["example_id"]
                    for row, line in zip(rows, lines, strict=True)
                ):
                    raise ValueError(f"Unpaired candidate target in {name}")
                data = b"".join(line for line, admit in zip(lines, keep, strict=True) if admit)
                (staged / name).write_bytes(data)
                files[name] = {"sha256": v3.sha256(data), "bytes": len(data), "rows": sum(keep)}
        ledger_bytes = (json.dumps(ledger, ensure_ascii=True, indent=2) + "\n").encode()
        (staged / "exclusion-ledger.json").write_bytes(ledger_bytes)
        result = {
            **manifest,
            "stage": f"{manifest['stage']}-curated",
            "files": files,
            "candidates_manifest_sha256": v3.sha256(manifest_bytes),
            "curation_sha256": v3.sha256(Path(__file__).read_bytes()),
            "exclusion_ledger": {"sha256": v3.sha256(ledger_bytes), "excluded_rows": len(ledger)},
        }
        (staged / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        staged.rename(destination)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(v3.canonical(curate(args.candidate, args.output)))


if __name__ == "__main__":
    main()
