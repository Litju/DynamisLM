"""Development exclusion screening for original-source B2 recovery."""

from __future__ import annotations

import json
import re
from pathlib import Path

from projects.science import b2_corpus as b2
from projects.science import benchmark

HISTORICAL_INPUT_INVENTORY = "da094ce48dd6294b142b1217812274af2718ff83bbffc52183bf7ba70c4eb05b"
B1_REPLIES = ("closed_book", "evidence", "retention")
B1_GRADES = ("calibration", "replies-12", "replies-34")
HELD_OUT_CUES = {group: re.compile(cue, re.IGNORECASE) for group, cue in b2.HELD_OUT_CUES.items()}


class ExclusionScreen:
    """Apply B2/RES-417 partial matching to original and casefolded text."""

    def __init__(self, exclusions: dict[str, str]) -> None:
        self.metadata = {
            "count": len(exclusions),
            "sha256": b2.sha256(b2.canonical(sorted(exclusions.items()))),
            "method": (
                "B2 RES-417 exact and partial lexical; supplementary casefolded partial lexical"
            ),
            "held_out_cues": sorted(HELD_OUT_CUES),
            "semantic_screen": "NOT_VERIFIED",
            "protected_reserve": "OUT_OF_SCOPE",
            "reason_evaluation": "OUT_OF_SCOPE; separate source provenance",
            "production_admission": "NOT_AUTHORIZED",
        }
        self._prepared = {key: b2.Prepared(text) for key, text in sorted(exclusions.items())}
        self._folded = {
            key: candidate
            if candidate.text == candidate.text.casefold()
            else b2.Prepared(candidate.text.casefold())
            for key, candidate in self._prepared.items()
        }

    def matches(self, text: str) -> list[dict[str, str]]:
        candidate = b2.Prepared(text)
        folded_text = text.casefold()
        folded = candidate if text == folded_text else b2.Prepared(folded_text)
        results = []
        for key, exclusion in self._prepared.items():
            verdict = b2.screen(candidate, exclusion)
            other = self._folded[key]
            if (
                verdict == "NONE"
                and (folded is not candidate or other is not exclusion)
                and b2.screen(folded, other) != "NONE"
            ):
                verdict = "MANUAL_REVIEW"
            if verdict != "NONE":
                results.append({"exclusion": key, "verdict": verdict})
        results.extend(
            {"exclusion": f"held-out-cue:{group}", "verdict": "MANUAL_REVIEW"}
            for group, cue in HELD_OUT_CUES.items()
            if cue.search(text)
        )
        return results


def load_exclusions(b1_root: Path, b2_root: Path) -> ExclusionScreen:
    """Read only the fixed development inputs, verifying frozen commitments."""
    b1_paths = [b1_root / "b1" / f"{name}.jsonl" for name in B1_REPLIES]
    b1_paths += [
        b1_root / "grading" / f"reviewer-{reviewer}-{name}.jsonl"
        for reviewer in "AB"
        for name in B1_GRADES
    ]
    exclusions = b2.exclusion_texts(
        benchmark.load(),
        {**b2._decision_records(benchmark.ROOT), **b2._sealed_records(b1_paths)},
    )
    baseline = json.loads((b2.DATA / "corpus-report.json").read_bytes())["exclusions"]
    if (
        len(exclusions) != baseline["count"]
        or b2.sha256(b2.canonical(sorted(exclusions.items()))) != baseline["sha256"]
    ):
        raise b2.CorpusError("B0/B1 and decision exclusions differ from the historical commitment")

    inputs = b2_root / "build-v1-inputs"
    inventory = (inputs / "SHA256SUMS").read_bytes()
    if b2.sha256(inventory) != HISTORICAL_INPUT_INVENTORY:
        raise b2.CorpusError("historical B2 input inventory differs from its commitment")
    checksums = {
        name: digest for digest, name in (line.split() for line in inventory.decode().splitlines())
    }
    for name in [*(f"named-A{n}" for n in range(1, 5)), *(f"cand-C{n}" for n in range(1, 12))]:
        filename = f"{name}.jsonl"
        raw = (inputs / filename).read_bytes()
        if b2.sha256(raw) != checksums[f"./{filename}"]:
            raise b2.CorpusError(
                f"historical B2 exclusion file differs from commitment: {filename}"
            )
        for n, line in enumerate(raw.splitlines()):
            for m, message in enumerate(json.loads(line)["messages"]):
                exclusions[f"historical:{name}:{n}:{m}"] = message["content"]
    return ExclusionScreen(exclusions)
