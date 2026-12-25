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


# A closed class of words that carry no scientific content, frozen before the corrective pilot.
FUNCTION_WORDS = frozenset(
    (
        "a about after all also an and any are as at be been before being between both but by can "
        "could did do does during each evidence for from had has have how if in into is it its "
        "many may might more most much must need needed no not of on one only or other our should "
        "so some such than that the their them then there these they this those through to under "
        "until was we were what when where which while who why will with within would you your "
    ).split()
)
_UNIT_WORDS = frozenset(
    "ml l kg g mg m cm mm km s ms min h n kn w kw j kj hz mmol mol bpm au".split()
)
RUN_WORDS = 8
RUN_CONTENT_WORDS = 4


def shared_run(left: str, right: str) -> list[str]:
    """The longest run of words both texts share. Punctuation, digits and units are not words."""

    def words(text: str) -> list[str]:
        found = re.findall(r"[a-z]+", text.casefold())
        return [w for w in found if w not in _UNIT_WORDS]

    a, b = words(left), words(right)
    best: list[str] = []
    row = [0] * (len(b) + 1)
    for i, word in enumerate(a):
        above = 0
        for j, other in enumerate(b, 1):
            above, row[j] = row[j], above + 1 if word == other else 0
            if row[j] > len(best):
                best = a[i + 1 - row[j] : i + 1]
    return best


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

    def substantive(self, text: str) -> list[dict[str, str]]:
        """Matches that reproduce content, not a unit, an expanded abbreviation or a stock phrase.

        RES-417 counts eight shared tokens, so "ml . kg -1 . min -1" is a match. A finding stays
        if the texts are identical, if half of them is shared in order, if they share a run of
        eight words with four that carry content, or if a held-out concept is named.
        """
        kept = []
        for match in self.matches(text):
            key = match["exclusion"]
            if key.startswith("held-out-cue:") or match["verdict"] == "EXACT":
                kept.append(match)
                continue
            other = self._prepared[key].text
            run = shared_run(text, other)
            content = [w for w in run if w not in FUNCTION_WORDS]
            if (len(run) >= RUN_WORDS and len(content) >= RUN_CONTENT_WORDS) or _half_shared(
                text, other
            ):
                kept.append(match)
        return kept


def _half_shared(left: str, right: str) -> bool:
    """RES-417's second rule on words: the ordered overlap covers half the combined length."""
    a, b = b2._words(left), b2._words(right)
    if not a or not b:
        return True
    if 4 * min(len(a), len(b)) < len(a) + len(b):
        return False
    row = [0] * (len(b) + 1)
    for word in a:
        diagonal = 0
        for j, other in enumerate(b, 1):
            above = row[j]
            row[j] = diagonal + 1 if word == other else max(above, row[j - 1])
            diagonal = above
    return 4 * row[-1] >= len(a) + len(b)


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
