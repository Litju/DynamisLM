"""Falsification tests for the RES-1029 split-v2 policy, lineage register and row gates."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from projects.science import b2_corpus, b2_split, campaign, teacher_prompts, teacher_rows
from projects.science.b2_corpus import CorpusError

DATA = b2_corpus.DATA
NEED = {"group_tokens": 100, "groups": 1, "priority_groups": 1, "priority": []}
POLICY = {"draws": 64, "roles": list(b2_split.ROLES), **{r: dict(NEED) for r in b2_split.ROLES}}


def article(pmcid: str, refs: tuple[str, ...] = (), author: str = "Ann Bee") -> dict[str, Any]:
    cited = "".join(f"<ref><mixed-citation>{r}</mixed-citation></ref>" for r in refs)
    raw = (f"<article><front/><body/><back><ref-list>{cited}</ref-list></back></article>").encode()
    title = f"Synthetic study number {pmcid} about a deliberately long and unique invented subject"
    return {
        "raw": raw,
        "entry": {
            "title": title,
            "doi": f"10.0/{pmcid.lower()}",
            "authors": [author],
            "xml_sha256": b2_corpus.sha256(raw),
        },
    }


def found(articles: dict[str, dict[str, Any]]) -> dict[tuple[str, str], list[str]]:
    return b2_split.signals(
        {p: a["entry"] for p, a in articles.items()}, {p: a["raw"] for p, a in articles.items()}
    )


def register(sources: list[str], edges: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": "RES1029-LINEAGE-2",
        "provenance": {p: "synthetic cohort" for p in sources},
        "edges": edges,
    }


def edge(a: str, b: str, decision: str, signals: list[str] | None = None) -> dict[str, Any]:
    return {"a": a, "b": b, "decision": decision, "basis": "why", "signals": signals or []}


def test_shared_broad_topics_alone_do_not_join_publications() -> None:
    sources = ["PMC1", "PMC2", "PMC3"]
    assert b2_split.check_register(register(sources, []), sources) == []
    members = b2_split.groups(sources, [])
    assert sorted(members.values()) == [["PMC1"], ["PMC2"], ["PMC3"]]
    # The same topic everywhere is what makes a covered three-way split possible.
    measured = {p: dict.fromkeys(b2_split.SUBJECTS, 500) for p in sources}
    roles = b2_split.solve(members, measured, dict.fromkeys(sources, 500), POLICY)
    assert sorted(roles.values()) == ["screen", "train", "validation"]


@pytest.mark.parametrize("decision", ["HARD", "UNRESOLVED"])
def test_dependent_or_unresolved_publications_never_cross_roles(decision: str) -> None:
    sources = ["PMC1", "PMC2", "PMC3", "PMC4"]
    joins = b2_split.check_register(
        register(sources, [edge("PMC1", "PMC2", decision), edge("PMC2", "PMC3", decision)]), sources
    )
    members = b2_split.groups(sources, joins)
    assert ["PMC1", "PMC2", "PMC3"] in members.values()
    measured = {p: dict.fromkeys(b2_split.SUBJECTS, 500) for p in sources}
    roles = {"PMC1": "train", "PMC2": "train", "PMC3": "validation", "PMC4": "screen"}
    with pytest.raises(CorpusError, match="cross roles"):
        b2_split.check_assignment(roles, members, measured, POLICY)


def test_signals_come_from_bytes_and_unadjudicated_ones_fail_closed() -> None:
    long = [
        f"A shared earlier trial {i} with a very long title that no journal name can match"
        for i in range(5)
    ]
    articles = {
        "PMC1": article("PMC1", tuple(long)),
        "PMC2": article("PMC2", (*long, article("PMC3")["entry"]["title"])),
        "PMC3": article("PMC3", author="Al Bee"),
        "PMC4": article("PMC4", author="Zed Other"),
    }
    signals = found(articles)
    assert signals[("PMC1", "PMC2")] == ["shared_author:abee", "shared_references:5"]
    assert "cites:PMC2>PMC3" in signals[("PMC2", "PMC3")]
    assert not any("PMC4" in pair for pair in signals)
    edges = [edge(a, b, "INDEPENDENT", s) for (a, b), s in sorted(signals.items())]
    assert b2_split.check_register(register(list(articles), edges), articles, signals) == []
    with pytest.raises(CorpusError, match="recomputed signals"):
        b2_split.check_register(register(list(articles), edges[1:]), articles, signals)
    changed = copy.deepcopy(edges)
    changed[0]["signals"] = ["shared_references:6"]
    with pytest.raises(CorpusError, match="recomputed signals"):
        b2_split.check_register(register(list(articles), changed), articles, signals)
    with pytest.raises(CorpusError, match="bytes differ"):
        articles["PMC1"]["raw"] += b" "
        found(articles)


def test_unknown_material_fails_closed() -> None:
    sources = ["PMC1", "PMC2"]
    missing = register(sources, [])
    del missing["provenance"]["PMC2"]
    with pytest.raises(CorpusError, match="provenance"):
        b2_split.check_register(missing, sources)
    for bad in (
        edge("PMC1", "PMC2", "PROBABLY_FINE"),
        {**edge("PMC1", "PMC2", "INDEPENDENT"), "basis": " "},
        edge("PMC2", "PMC1", "HARD"),
        edge("PMC1", "PMC9", "HARD"),
    ):
        with pytest.raises(CorpusError):
            b2_split.check_register(register(sources, [bad]), sources)


@pytest.mark.parametrize("role", b2_split.ROLES)
def test_every_role_must_cover_every_subject(role: str) -> None:
    sources = {"PMC1": "train", "PMC2": "validation", "PMC3": "screen"}
    members = b2_split.groups(sources, [])
    measured = {p: dict.fromkeys(b2_split.SUBJECTS, 500) for p in sources}
    b2_split.check_assignment(sources, members, measured, POLICY)
    short = next(p for p, r in sources.items() if r == role)
    measured[short]["signal_processing"] = 99
    with pytest.raises(CorpusError, match=f"{role} lacks coverage.*signal_processing"):
        b2_split.check_assignment(sources, members, measured, POLICY)
    with pytest.raises(CorpusError, match="no feasible split"):
        b2_split.solve(members, measured, dict.fromkeys(sources, 1), POLICY)


def test_coverage_needs_content_and_a_reviewed_domain() -> None:
    text = "Force data were filtered and the sampling rate and cut-off frequency were reported."
    rows = [{"source": "PMC1", "text": text, "tokens": 300}]
    assert b2_split.measure(rows, {"PMC1": ["signal_processing"]}) == {
        "PMC1": {"signal_processing": 300}
    }
    assert b2_split.measure(rows, {"PMC1": ["statistics_methods"]}) == {"PMC1": {}}
    tagged_only = [{"source": "PMC1", "text": "Nothing relevant is said.", "tokens": 300}]
    assert b2_split.measure(tagged_only, {"PMC1": ["signal_processing"]}) == {"PMC1": {}}


def row(rid: str, question: str, lineage: list[str]) -> dict[str, Any]:
    return {
        "id": rid,
        "source": rid.split("-")[0],
        "lineage": lineage,
        "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": "x"}],
    }


def test_instruction_variants_cannot_cross_roles() -> None:
    roles = {"PMC1": "train", "PMC2": "validation"}
    asked = "Why does a longer recovery between repeated sprints reduce the speed decrement?"
    b2_split.check_instruction_lineage(
        [row("PMC1-01", asked, ["w1"]), row("PMC2-01", "What does an ICC mean?", ["w2"])], roles
    )
    with pytest.raises(CorpusError, match="crosses roles"):
        b2_split.check_instruction_lineage(
            [row("PMC1-01", asked, ["w1"]), row("PMC2-01", "What does an ICC mean?", ["w1"])], roles
        )
    with pytest.raises(CorpusError, match="near-duplicates cross roles"):
        b2_split.check_instruction_lineage(
            [row("PMC1-01", asked, ["w1"]), row("PMC2-01", asked + " Explain.", ["w2"])], roles
        )
    with pytest.raises(CorpusError, match="unknown source"):
        b2_split.check_instruction_lineage([row("PMC1-01", asked, [])], roles)


def test_committed_split_is_complete_and_consistent() -> None:
    design, lineage, split, base = (
        json.loads((DATA / name).read_bytes())
        for name in (
            "split-v2-inputs.json",
            "lineage-v2.json",
            "split-v2.json",
            "recovery-sources.json",
        )
    )
    manifest = b2_split.combined(design, base)
    sources = [e["pmcid"] for e in manifest["eligible_sources"]]
    joins = b2_split.check_register(lineage, sources)
    assert split["groups"] == b2_split.groups(sources, joins)
    b2_split.check_assignment(
        split["roles"], split["groups"], split["measured_tokens"], design["policy"]
    )
    for name, document in (
        ("inputs_sha256", design),
        ("lineage_sha256", lineage),
        ("base_manifest_sha256", base),
    ):
        assert split[name] == b2_corpus.sha256(b2_corpus.canonical(document))
    unseen = json.loads((DATA / "concept-split.json").read_bytes())["unseen_groups"]
    assert (
        design["structural_transfer"]["unseen_groups"] == unseen == sorted(b2_corpus.HELD_OUT_CUES)
    )


# ---------------------------------------------------------------- teacher and reviewer gates


def test_teacher_reply_parser_rejects_anything_but_the_format() -> None:
    good = 'QUESTION: Why?\nANSWER: Because.\nSUPPORT:\n- "a quote"\nBACKGROUND: none'
    parsed = teacher_prompts.parse_teacher(good)
    assert parsed and parsed["support"] == ["a quote"]
    for bad in (
        "Sure! " + good,
        good.replace("BACKGROUND: none", ""),
        good + "\nQUESTION: again?",
        good.replace("Because.", ""),
        good.replace("QUESTION: Why?\nANSWER: Because.", "ANSWER: Because.\nQUESTION: Why?"),
    ):
        assert teacher_prompts.parse_teacher(bad) is None


def review(verdict: str = "ACCEPT", severe: str = "NO", **axes: str) -> str:
    lines = [f"{a}: {axes.get(a, 'PASS')}" for a in teacher_prompts.AXES]
    return "\n".join(["NOTES fine", *lines, f"SEVERE: {severe}", f"VERDICT: {verdict}"])


def test_reviewer_verdict_must_be_complete_and_self_consistent() -> None:
    def admits(text: str) -> bool:
        parsed = teacher_prompts.parse_review(text)
        return parsed is not None and parsed["admits"]

    assert admits(review())
    assert not admits(review("REJECT"))
    assert not admits(review(severe="YES"))
    assert not admits(review(support="FAIL"))
    assert not admits(review().replace("support: PASS\n", ""))
    assert not admits(review() + "\nVERDICT: REJECT")
    assert admits("accuracy: PASS so far\nmathematics: rechecked\n" + review())
    rejected = review("REJECT", "YES", accuracy="FAIL")
    assert not admits(rejected + "\n" + review())
    numbered = review().replace("accuracy:", "1. accuracy:").replace("support:", "6. support:")
    assert admits(numbered)


@pytest.mark.parametrize(
    ("text", "holds"),
    [
        ("Thus 200 / 80 = 2.5 here", True),
        ("Thus 200 / 80 = 2.4 here", False),
        ("2 \u00d7 3 \u2212 1 = 5", True),
        ("1,850 * 1.02 = 1,897", False),
        ("80 kg \u00d7 9.81 m/s\u00b2 = 784.8 N", True),
        ("4.10 s \u2212 1.75 s = 2.35 s", True),
        ("200 N\u00b7s / 80 kg = 2.5 m/s", True),
        ("(5.2 \u2212 4.8) / 4.8 = 8.3%", True),
        ("(5.2 - 4.8) / 4.8 = 0.083", True),
        ("(5.2 - 4.8) / 4.8 \u00d7 100% = 8.3%", True),
        ("(4.8 / 5.2 \u2248 0.92)", True),
        ("70 kg \u00d7 3 m/s = 999", False),
        ("70 kg * 3 m/s = 210 N\u00b7s", True),
        ("300 ms / 2 = 0.15 s", True),
        ("300 ms / 2 = 0.25 s", False),
        ("300 ms / 2 = 15 s", False),
        ("80 kg * 9.81 m/s^2 = 7848 N", False),
        ("80 kg * 9.81 m/s^2 = 78.48 N", False),
        ("200 N\u00b7s / 80 kg = 25 m/s", False),
        ("20% * 50 kg = 10 kg", True),
        ("20% * 50 kg = 1000 kg", False),
        ("5% + 3% = 8%", True),
        ("36 km/h / 2 = 5 m/s", True),
        ("9.81 m/s^2 * 0.5^2 / 8 = 0.307 m", True),
        ("9.81 * 0.5\u00b2 / 8 = 0.613", False),
        ("2.5 x 3.1 = 7.75", True),
        ("**4.8 / 2 = 2.4**", True),
        ("(1.0357 - 1) * 100 \u2248 3.6%", True),
        ("424 / 0.25 \u2248 1700 N", True),
        ("424 / 0.25 \u2248 1800 N", False),
        ("(350 * 60 + 150 * 30) / 90 \u2248 25\u2009500 / 90", True),
        (r"\( \frac{400}{80} = 5 \)", True),
    ],
)
def test_visible_equations_are_checked_with_their_units(text: str, holds: bool) -> None:
    assert [h for _, h in teacher_rows.equations(text)] == [holds]


@pytest.mark.parametrize(
    "text",
    [
        "so 200 N\u00b7s / 80 kg",
        "n = 12",
        "p = 0.03",
        "k * 3 + 2 = 5",
        "ln(1.32/0.68) = 0.663",
        "0.365 \u00b1 1.96 * 0.192 = 0.1",
        "10\u201315 = fast",
    ],
)
def test_statements_that_are_not_numeric_equations_are_left_alone(text: str) -> None:
    assert teacher_rows.equations(text) == []


def test_a_restated_step_is_checked_and_supplies_its_numbers() -> None:
    text = "(8.40 - 4.90) / 8.40 = 3.50 / 8.40 = 41.67%."
    assert [h for _, h in teacher_rows.equations(text)] == [True, True]
    assert teacher_rows.loose_numbers(text, "8.40 4.90") == []
    assert teacher_rows.equations("(8.40 - 4.90) / 8.40 = 3.90 / 8.40 = 46.43%")[0][1] is False


def test_unsupported_decimals_are_caught() -> None:
    assert teacher_rows.loose_numbers("It was 4.2 s, then 3 / 2 = 1.5.", "4.2 s") == []
    assert teacher_rows.loose_numbers("(5.2 - 4.8) / 4.8 = 0.083, or 8.3%", "5.2 4.8") == []
    assert teacher_rows.loose_numbers("It was 4.3 s.", "4.2 s") == ["4.3"]
    assert teacher_rows.loose_numbers("70 kg * 3 m/s = 99.5", "70 3") == ["99.5"]


def test_direction_controls_reverse_comparisons_only() -> None:
    assert teacher_rows._flip("Speed was higher at 5 m.") == "Speed was lower at 5 m."
    assert teacher_rows._flip("The lower limb was tested and speed increased.") is None
    assert teacher_rows.CITATION.sub("", "As shown [8, 14, 86\u201389], [n = 4].") == (
        "As shown, [n = 4]."
    )


def test_calibration_counts_unusable_replies_against_the_reviewer() -> None:
    registered = [{"id": f"value/{i}/{kind}"} for i in range(24) for kind in ("sound", "severe")]
    ideal = {
        c["id"]: {
            "finish": "eos",
            "text": review()
            if c["id"].endswith("sound")
            else review("REJECT", "YES", mathematics="FAIL"),
        }
        for c in registered
    }
    assert teacher_rows.calibration(registered, ideal)["passed"]
    accepts_all = {k: {"finish": "eos", "text": review()} for k in ideal}
    assert not teacher_rows.calibration(registered, accepts_all)["passed"]
    assert not teacher_rows.calibration(registered, {})["passed"]
    capped = {k: {**v, "finish": "length"} for k, v in ideal.items()}
    assert not teacher_rows.calibration(registered, capped)["passed"]


class _Ledger:
    def __init__(self, **records: list[dict[str, Any]]) -> None:
        self.records = records

    def of(self, kind: str) -> list[dict[str, Any]]:
        return self.records.get(kind, [])


def test_campaign_envelope_is_cumulative() -> None:
    first = {"before": {"balance": 100.0}}
    done = {"elapsed_seconds": 3600.0, "rate": 1.32}
    used = campaign.spent(_Ledger(allocation=[first], released=[done]), 98.0)  # type: ignore[arg-type]
    assert used == {"allocations": 1, "seconds": 3600.0, "cu": 2.0}
    lagging = campaign.spent(_Ledger(allocation=[first], released=[done]), 100.0)  # type: ignore[arg-type]
    assert lagging["cu"] == pytest.approx(1.32)
    with pytest.raises(ValueError, match="no release record"):
        campaign.spent(_Ledger(allocation=[first]))  # type: ignore[arg-type]
    assert campaign.allowance({"allocations": 1, "seconds": 3600, "cu": 2.0}, 700) == 31200
    with pytest.raises(ValueError, match="exhausted"):
        campaign.allowance({"allocations": 3, "seconds": 0, "cu": 0}, 60)
    with pytest.raises(ValueError, match="too small"):
        campaign.allowance({"allocations": 1, "seconds": 600 * 60 - 60, "cu": 2.0}, 60)
