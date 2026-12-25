"""Falsification tests for the RES-1029 split-v2 policy, lineage register and row gates."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from projects.science import b2_corpus, b2_split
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


def test_two_articles_that_report_one_primary_study_share_a_role() -> None:
    """RES-1029 corrective: Balsom et al. 1992 underlies both articles, so v3 joins them."""
    old, new = (json.loads((DATA / f"split-v{n}.json").read_bytes())["roles"] for n in (2, 3))
    assert old["PMC10356687"] != old["PMC8950744"]
    assert new["PMC10356687"] == new["PMC8950744"] == "train"


@pytest.mark.parametrize("version", [2, 3])
def test_committed_split_is_complete_and_consistent(version: int) -> None:
    design, lineage, split, base = (
        json.loads((DATA / name).read_bytes())
        for name in (
            "split-v2-inputs.json",
            f"lineage-v{version}.json",
            f"split-v{version}.json",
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
