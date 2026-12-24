"""Synthetic falsification checks for private B2 raw passage extraction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from projects.science import b2_corpus, b2_raw
from projects.science.b2_corpus import CorpusError


def test_raw_extraction_keeps_body_structure_and_omits_restricted_structures() -> None:
    xml = b"""<article><front><article-meta>
      <abstract><p>Abstract evidence.</p></abstract></article-meta></front>
    <body>
      <sec><title>Methods</title><p>Methods text <italic>with markup</italic>.</p>
      <p>Before<table-wrap><caption>Table content must be omitted.</caption></table-wrap>after.</p>
      <fig><caption>Figure caption must be omitted.</caption></fig>
      <disp-formula>Formula must be omitted.</disp-formula>
      <list><list-item><p>List must be omitted.</p></list-item></list>
      <boxed-text><p>Box must be omitted.</p></boxed-text></sec>
      <sec><title>Funding</title><p>Funding text must be omitted.</p></sec>
    </body></article>"""
    found = b2_raw.passages(xml, "PMC999")
    assert [item[0] for item in found] == ["abstract/p1", "body/sec1/p1"]
    assert found[1][2] == "Methods text with markup."
    assert all("omitted" not in text and "must be omitted" not in text for _, _, text in found)


def test_declared_split_must_cover_sources_and_keep_families_together() -> None:
    sources = {"PMC1": {"families": ["a"]}, "PMC2": {"families": ["a"]}}
    with pytest.raises(CorpusError, match="cover exactly"):
        b2_raw.validate_split_assignments(
            sources, {"PMC1": {"split": "train", "split_group": "x"}}, {}
        )
    component_id = b2_corpus.sha256(b"RES-1029-RECOVERY-SPLIT-1|PMC1\nPMC2")
    assignments = {
        p: {"split": split, "split_group": component_id}
        for p, split in (("PMC1", "train"), ("PMC2", "validation"))
    }
    components = {
        component_id: {"split": "train", "sources": ["PMC1"]},
        "f" * 64: {"split": "validation", "sources": ["PMC2"]},
    }
    with pytest.raises(CorpusError):
        b2_raw.validate_split_assignments(sources, assignments, components)


def test_component_id_membership_and_family_closure_are_rederived() -> None:
    sources = {
        "PMC1": {"families": ["a"]},
        "PMC2": {"families": ["a"]},
        "PMC3": {"families": ["b"]},
    }
    digest_1 = b2_corpus.sha256(b"RES-1029-RECOVERY-SPLIT-1|PMC1\nPMC2")
    digest_2 = b2_corpus.sha256(b"RES-1029-RECOVERY-SPLIT-1|PMC3")
    assignments = {
        "PMC1": {"split": "train", "split_group": digest_1},
        "PMC2": {"split": "train", "split_group": digest_1},
        "PMC3": {"split": "validation", "split_group": digest_2},
    }
    components = {
        digest_1: {"split": "train", "sources": ["PMC1", "PMC2"]},
        digest_2: {"split": "validation", "sources": ["PMC3"]},
    }
    assert b2_raw.validate_split_assignments(sources, assignments, components)[0] == {
        "PMC1": "train",
        "PMC2": "train",
        "PMC3": "validation",
    }
    components[digest_2]["sources"] = ["PMC1"]
    with pytest.raises(CorpusError, match="not reproducible"):
        b2_raw.validate_split_assignments(sources, assignments, components)


def test_abstract_nested_unsupported_wrapper_is_not_flattened() -> None:
    xml = b"""<article><front><article-meta>
      <abstract><boxed-text><p>Restricted text.</p></boxed-text>
      <p>Allowed abstract.</p></abstract>
      </article-meta></front></article>"""
    assert b2_raw.passages(xml, "PMC999") == [("abstract/p1", "Abstract", "Allowed abstract.")]


def test_titleless_section_is_kept_and_embedded_unknown_block_is_quarantined() -> None:
    xml = b"""<article><front><article-meta/></front><body><sec>
      <p>Safe text.</p><p>Before <supplementary-material>caption</supplementary-material> after.</p>
      </sec></body></article>"""
    assert b2_raw.passages(xml, "PMC999") == [("body/sec1/p1", "", "Safe text.")]


def test_manifest_quarantine_ledger_fails_closed() -> None:
    manifest = {
        "schema": "RES1029-RECOVERY-SOURCES-1",
        "eligible_count": 1,
        "inventory_count": 2,
        "eligible_sources": [{"pmcid": "PMC1"}],
        "excluded_sources": [{"pmcid": "PMC2", "decision": "pending"}],
    }
    with pytest.raises(CorpusError, match="quarantine ledger"):
        b2_raw.validate_manifest(manifest)


def test_wrong_tokenizer_digest_fails_before_source_reads(tmp_path: Path) -> None:
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}")
    manifest = json.loads((b2_corpus.DATA / "recovery-sources.json").read_text())
    with pytest.raises(ValueError, match="pinned Qwen3 tokenizer"):
        b2_raw.build(manifest, tmp_path / "missing-store", tokenizer, screen=None)


def test_cli_refuses_git_output_before_reading_evidence() -> None:
    with pytest.raises(ValueError, match="outside repository"):
        b2_raw.main(
            [
                "--manifest",
                "/missing/manifest.json",
                "--store",
                "/missing/store",
                "--tokenizer",
                "/missing/tokenizer.json",
                "--b1-evidence-root",
                "/missing/b1",
                "--b2-evidence-root",
                "/missing/b2",
                "--output",
                str(Path(__file__).resolve().parents[1] / "private-output"),
            ]
        )


def test_split_tiebreak_and_duplicate_component_membership() -> None:
    sources = {"PMC1": {"families": ["a"]}, "PMC2": {"families": ["b"]}}
    group_for = {p: b2_corpus.sha256(f"RES-1029-RECOVERY-SPLIT-1|{p}".encode()) for p in sources}
    split_for = {
        p: ("validation" if group == min(group_for.values()) else "train")
        for p, group in group_for.items()
    }
    assignments = {
        p: {"split": split_for[p], "split_group": group} for p, group in group_for.items()
    }
    components = {group: {"split": split_for[p], "sources": [p]} for p, group in group_for.items()}
    assert b2_raw.validate_split_assignments(sources, assignments, components)[0] == split_for
    components[group_for["PMC1"]]["sources"] = ["PMC1", "PMC1"]
    with pytest.raises(CorpusError, match="not reproducible"):
        b2_raw.validate_split_assignments(sources, assignments, components)
