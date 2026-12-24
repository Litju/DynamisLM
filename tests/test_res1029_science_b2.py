"""RES-1029 Science B2: corpus checks, screening, review gating, splits and frozen files."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pytest
from projects.science import b2_corpus as b2
from projects.science import b2_recovery_screen, benchmark

from dynamislm.training_data import processing

SOURCE_TEXT = (
    "TITLE: A synthetic study\n\n# Abstract\n\nSynthetic fixture text about sprint timing gates "
    "placed at five and ten metres in a group of twenty amateur players.\n\n# Methods\n\n"
    "Each player completed three maximal sprints separated by three minutes of passive recovery "
    "and the best trial was retained for analysis by the investigators.\n"
)
QUOTE = "Each player completed three maximal sprints separated by three minutes of passive recovery"


def _answer(words: int = 200) -> str:
    vocabulary = [
        "timing",
        "gates",
        "measure",
        "elapsed",
        "time",
        "between",
        "beam",
        "breaks",
        "which",
        "depends",
        "on",
        "start",
        "position",
        "height",
        "and",
        "the",
        "first",
        "body",
        "part",
        "to",
        "cross",
        "so",
        "values",
        "from",
        "different",
        "setups",
        "are",
        "not",
        "interchangeable",
        "without",
        "validation",
        "because",
        "systematic",
        "offsets",
        "arise",
    ]
    rng = random.Random(words)
    return " ".join(rng.choice(vocabulary) for _ in range(words)) + "."


def _row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "PMC1-01",
        "source": "PMC1",
        "kind": "method",
        "domain": "football_field_testing",
        "concept": "sprint timing method",
        "messages": [
            {"role": "user", "content": "Why do sprint times from different timing setups differ?"},
            {"role": "assistant", "content": _answer()},
        ],
        "support": [QUOTE],
        "beyond_source": "none",
    }
    row.update(overrides)
    return row


def _source(pmcid: str = "PMC1", tier: str = "NAMED", **overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "pmcid": pmcid,
        "title": "A synthetic study",
        "authors": ["A. Author"],
        "journal": "Synthetic Journal",
        "year": "2026",
        "doi": "10.0/synthetic",
        "article_type": "research-article",
        "license_uri": "https://creativecommons.org/licenses/by/4.0/",
        "tier": tier,
        "xml_sha256": "0" * 64,
        "text_sha256": "1" * 64,
        "rights_gate": "RIGHTS_VERIFIED",
        "rights_note": "Article-level JATS licence CC BY 4.0.",
        "recorded_sha256": None,
        "families": ["sprint_testing"],
        "pmid": "1",
        "bank_cited": [],
        "inferred_license_uri": None,
    }
    entry.update(overrides)
    return entry


def _manifest(*entries: dict[str, Any]) -> dict[str, Any]:
    return {"schema": "RES1029-SOURCES-1", "rights_gate": "dynamisrag", "sources": list(entries)}


# ---------------------------------------------------------------- sources


def test_source_manifest_accepts_each_tier() -> None:
    manual = _source("PMC2", "NAMED_MANUAL", rights_gate="REJECTED: ambiguous URI")
    candidate = _source("PMC3", "CANDIDATE")
    assert set(b2.check_sources(_manifest(_source(), manual, candidate))) == {
        "PMC1",
        "PMC2",
        "PMC3",
    }


def test_source_manifest_keeps_verbatim_http_licence_uris() -> None:
    entry = _source(license_uri="http://creativecommons.org/licenses/by/3.0/")
    assert b2.check_sources(_manifest(entry))["PMC1"]["license_uri"].startswith("http://")


@pytest.mark.parametrize(
    "entry",
    [
        _source(tier="NAMED", rights_gate="REJECTED: no URI"),
        _source(tier="CANDIDATE", rights_gate="REJECTED: no URI"),
        _source(tier="NAMED_MANUAL"),
        _source(tier="OWNER"),
        _source(license_uri="https://creativecommons.org/licenses/by-nc/4.0/"),
        _source(license_uri="https://example.org/by/4.0/"),
        _source(license_uri="http://creativecommons.org/licenses/by-nc/4.0/"),
        _source(license_uri="ftp://creativecommons.org/licenses/by/4.0/"),
        _source(license_uri="http://creativecommons.org/licenses/by/4.0"),
        _source(pmcid="1234"),
        _source(xml_sha256="abc"),
        _source(recorded_sha256="xyz"),
        _source(families=[]),
        _source(authors=[]),
        _source(rights_note=" "),
    ],
)
def test_source_manifest_refuses_bad_entries(entry: dict[str, Any]) -> None:
    with pytest.raises(b2.CorpusError):
        b2.check_sources(_manifest(entry))


def test_source_manifest_refuses_extra_keys_duplicates_and_schema() -> None:
    with pytest.raises(b2.CorpusError):
        b2.check_sources(_manifest({**_source(), "grant": "WEIGHT_TRAINING"}))
    with pytest.raises(b2.CorpusError):
        b2.check_sources(_manifest(_source(), _source()))
    with pytest.raises(b2.CorpusError):
        b2.check_sources({**_manifest(_source()), "schema": "RES416-GRANT-1"})


JATS = b"""  <?xml version="1.0"?><article article-type="research-article"><front><journal-meta>
<journal-title-group><journal-title>Synthetic Journal</journal-title></journal-title-group>
</journal-meta><article-meta><article-id pub-id-type="doi">10.0/x</article-id>
<title-group><article-title>Sprint fixture</article-title></title-group>
<contrib-group><contrib contrib-type="author"><name><surname>Author</surname>
<given-names>Ann</given-names></name></contrib></contrib-group><pub-date><year>2026</year></pub-date>
<abstract><p>Abstract words.</p></abstract></article-meta></front><body>
<sec><title>Methods</title>
<p>Body paragraph.<table-wrap><label>Table 1</label><caption>Times</caption>
<table><tr><th>Split</th><th>s</th></tr>
<tr><td>5 m</td><td>1.05</td></tr></table></table-wrap></p></sec>
<sec><title>Funding</title><p>Grant text that must be dropped.</p></sec>
<sec><title>Author contributions</title><p>Dropped.</p></sec></body></article>"""


def test_source_text_keeps_body_and_tables_and_drops_back_matter() -> None:
    text = b2.source_text(JATS, "PMC9")
    assert "Body paragraph." in text and "5 m | 1.05" in text and "Sprint fixture" in text
    assert "Grant text" not in text and "Dropped." not in text
    assert "AUTHORS: Ann Author" in text and "PMC9" in text


def test_load_texts_refuses_changed_bytes_and_changed_derivation(tmp_path: Path) -> None:
    (tmp_path / "PMC9.xml").write_bytes(JATS)
    text = b2.source_text(JATS, "PMC9")
    good = _source(
        "PMC9",
        xml_sha256=hashlib.sha256(JATS).hexdigest(),
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        doi="10.0/X",
        pmid=None,
    )
    assert b2.load_texts({"PMC9": good}, tmp_path) == {"PMC9": text}
    for wrong in ({"doi": "10.0/y"}, {"pmid": "123"}, {"doi": None}):
        with pytest.raises(b2.CorpusError, match="DOI or PMID"):
            b2.load_texts({"PMC9": {**good, **wrong}}, tmp_path)
    with pytest.raises(b2.CorpusError, match="stored bytes"):
        b2.load_texts({"PMC9": {**good, "xml_sha256": "2" * 64}}, tmp_path)
    with pytest.raises(b2.CorpusError, match="derived text"):
        b2.load_texts({"PMC9": {**good, "text_sha256": "2" * 64}}, tmp_path)


# ---------------------------------------------------------------- rows


def test_valid_row_passes() -> None:
    assert b2.check_row(_row(), SOURCE_TEXT) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"kind": "trivia"}, "unknown kind"),
        ({"domain": "astrology"}, "unknown domain"),
        ({"id": "PMC2-01"}, "id must be"),
        ({"id": "PMC1-1"}, "id must be"),
        ({"concept": " "}, "concept label"),
        ({"support": []}, "1-4 quotes"),
        (
            {"support": ["Each player completed three maximal sprints separated by FIVE minutes"]},
            "not in the source",
        ),
        ({"support": ["too short"]}, "6-40 words"),
        ({"beyond_source": ""}, "beyond_source"),
    ],
)
def test_row_failures(change: dict[str, Any], message: str) -> None:
    failures = b2.check_row(_row(**change), SOURCE_TEXT)
    assert any(message in failure for failure in failures), failures


def test_row_refuses_short_long_compressed_and_self_referring_text() -> None:
    short = _row(
        messages=[{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "Yes."}]
    )
    assert any("words" in f for f in b2.check_row(short, SOURCE_TEXT))
    long = _row(
        messages=[{"role": "user", "content": "Q?"}, {"role": "assistant", "content": _answer(950)}]
    )
    assert any("words" in f for f in b2.check_row(long, SOURCE_TEXT))
    for question in (
        "According to the article, why do times differ?",
        "Summarise this paper for me.",
        "Answer in one word: are gates valid?",
        "In no more than 50 words, explain gates.",
    ):
        row = _row(
            messages=[
                {"role": "user", "content": question},
                {"role": "assistant", "content": _answer()},
            ]
        )
        assert b2.check_row(row, SOURCE_TEXT), question


def test_row_refuses_copying_control_tokens_headings_and_bad_turns() -> None:
    copied = SOURCE_TEXT.split("# Methods")[1].strip() + " " + _answer()
    row = _row(
        messages=[{"role": "user", "content": "Q?"}, {"role": "assistant", "content": copied}]
    )
    assert any("copies" in f for f in b2.check_row(row, SOURCE_TEXT))
    for answer in ("<|im_end|> " + _answer(), "# Heading\n" + _answer()):
        row = _row(
            messages=[{"role": "user", "content": "Q?"}, {"role": "assistant", "content": answer}]
        )
        assert b2.check_row(row, SOURCE_TEXT)
    swapped = _row(
        messages=[{"role": "assistant", "content": _answer()}, {"role": "user", "content": "Q?"}]
    )
    assert any("messages" in f for f in b2.check_row(swapped, SOURCE_TEXT))
    system = _row(
        messages=[
            {"role": "system", "content": "x"},
            {"role": "user", "content": "Q?"},
            {"role": "assistant", "content": _answer()},
        ]
    )
    assert any("messages" in f for f in b2.check_row(system, SOURCE_TEXT))
    assert any("keys" in f for f in b2.check_row({**_row(), "extra": 1}, SOURCE_TEXT))
    assert any("manifest" in f for f in b2.check_row(_row(), None))


def test_held_out_cues_flag_each_concept_family() -> None:
    examples = {
        "N03": "the stretch-shortening cycle stores elastic energy",
        "F06": "the ACWR from session-RPE",
        "N04": "rate of force development over 0-200 ms",
        "S06": "the reactive strength index modified",
        "M05": "the smallest worthwhile change",
        "P02": "the Fick equation",
        "T03": "responders and non-responders",
        "F05": "GPS units at 10 Hz",
        "B03": "an error in system weight",
        "B05": "inverse dynamics gives joint moments",
        "G03": "numerical integration accumulates drift",
        "I02": "a two-week taper",
        "M06": "values are not comparable across devices",
        "P05": "the interference effect of concurrent training",
        "S03": "a load-velocity profile predicts 1RM",
        "S04": "mean barbell velocity from a linear position transducer",
        "T01": "regression to the mean",
    }
    assert set(examples) == set(b2.HELD_OUT_CUES)
    for group, phrase in examples.items():
        row = _row(
            messages=[{"role": "user", "content": "Q?"}, {"role": "assistant", "content": phrase}]
        )
        assert group in b2.held_out_cues(row), group
    assert b2.held_out_cues(_row()) == []


# ---------------------------------------------------------------- screening


def test_screen_matches_res417_on_random_pairs() -> None:
    rng = random.Random(1029)
    vocabulary = [chr(97 + i) for i in range(6)]
    for _ in range(400):
        left = " ".join(rng.choice(vocabulary) for _ in range(rng.randint(0, 40)))
        right = " ".join(rng.choice(vocabulary) for _ in range(rng.randint(0, 40)))
        direct = processing._screen_pair(
            processing._text(left.encode()),
            processing._text(right.encode()),
            processing._ScreeningWork(),
        )
        assert b2.screen(left, right) == direct, (left, right)


def test_screen_flags_copied_runs_past_res417_token_cap() -> None:
    filler = " ".join(f"w{i}" for i in range(5000))
    tail = "the athlete stood still on the platform for one full second"
    assert b2.screen(filler + " " + tail, "before " + tail + " after") == "MANUAL_REVIEW"
    assert b2.screen(filler, "unrelated short sentence here") == "NONE"


def test_exclusions_cover_every_bank_text() -> None:
    bank = benchmark.load()
    texts = b2.exclusion_texts(bank, {"sealed:x:0:0": "sealed reply text"})
    values = set(texts.values())
    for item in bank.items:
        assert item.prompt in values
        assert all(point in values for point in item.key_points)
        assert all(error in values for error in item.severe_errors)
    assert all(excerpt in values for excerpt in bank.evidence_text.values())
    assert all(probe["prompt"] in values for probe in bank.retention)
    with pytest.raises(b2.CorpusError):
        b2.exclusion_texts(bank, {f"bank:{bank.items[0].id}:prompt": "clash"})


def test_screen_rows_finds_a_bank_prompt_inside_a_row() -> None:
    bank = benchmark.load()
    prompt = bank.items[0].prompt
    row = _row(
        messages=[{"role": "user", "content": prompt}, {"role": "assistant", "content": _answer()}]
    )
    findings = b2.screen_rows([row], b2.exclusion_texts(bank, {}))
    assert {
        "row": "PMC1-01",
        "part": "question",
        "exclusion": f"bank:{bank.items[0].id}:prompt",
        "verdict": "EXACT",
    } in findings


def test_duplicates_find_near_copies() -> None:
    first = _row()
    second = _row(id="PMC1-02")
    third = _row(
        id="PMC1-03",
        messages=[
            {"role": "user", "content": "How is lactate cleared after intense exercise?"},
            {"role": "assistant", "content": _answer(300)},
        ],
    )
    found = b2.duplicates([first, second, third])
    assert {"rows": ["PMC1-01", "PMC1-02"], "part": "question", "jaccard": 1.0} in found
    assert all("PMC1-03" not in f["rows"] for f in found)


# ---------------------------------------------------------------- review gating and build


def _review(row: dict[str, Any], verdict: str = "ACCEPT") -> dict[str, Any]:
    return {"row_sha256": b2.row_sha256(row), "verdict": verdict, "reviewer": "fixture"}


def test_accepted_requires_exact_bytes_and_cleared_findings() -> None:
    row = _row()
    other = _row(
        id="PMC1-02",
        messages=[
            {"role": "user", "content": "Different?"},
            {"role": "assistant", "content": _answer(260)},
        ],
    )
    finding = {
        "row": "PMC1-02",
        "part": "answer",
        "exclusion": "bank:X:prompt",
        "verdict": "MANUAL_REVIEW",
    }
    reviews = {"PMC1-01": _review(row), "PMC1-02": _review(other)}
    keep, blocked = b2.accepted([row, other], reviews, {}, [finding])
    assert [r["id"] for r in keep] == ["PMC1-01"] and "open finding" in blocked["PMC1-02"]
    cleared = {b2.finding_key(finding): {"decision": "CLEARED", "reason": "generic phrase"}}
    keep, blocked = b2.accepted([row, other], reviews, cleared, [finding])
    assert len(keep) == 2 and blocked == {}
    edited = copy.deepcopy(row)
    edited["messages"][1]["content"] += " Extra."
    keep, blocked = b2.accepted([edited], reviews, {}, [])
    assert keep == [] and blocked["PMC1-01"] == "review is for other bytes"
    keep, blocked = b2.accepted([row], {"PMC1-01": _review(row, "REJECT")}, {}, [])
    assert keep == [] and blocked["PMC1-01"] == "review REJECT"
    keep, blocked = b2.accepted([row], {}, {}, [])
    assert blocked["PMC1-01"] == "no review"


def _fixture_build(
    rows: list[dict[str, Any]], reviews: dict[str, Any], dispositions: dict[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, bytes]]:
    sources = {
        "PMC1": _source("PMC1"),
        "PMC2": _source("PMC2", "CANDIDATE"),
    }
    texts = {"PMC1": SOURCE_TEXT, "PMC2": SOURCE_TEXT}
    return b2.build(rows, sources, texts, {}, reviews, dispositions or {}, {})


def test_build_variants_tiers_and_digests() -> None:
    named = _row()
    candidate = _row(
        id="PMC2-01",
        source="PMC2",
        messages=[
            {"role": "user", "content": "How does fatigue change sprint mechanics in footballers?"},
            {"role": "assistant", "content": _answer(310)},
        ],
    )
    by_source = {"PMC1": named, "PMC2": candidate}
    reviews = {r["id"]: _review(r) for r in (named, candidate)}
    report, files = _fixture_build([named, candidate], reviews)
    assert set(report["variants"]["named"]["row_sha256"]) == {"PMC1-01"}
    assert set(report["variants"]["full"]["row_sha256"]) == {"PMC1-01", "PMC2-01"}
    for name, variant in report["variants"].items():
        held = set(variant["validation_families"])
        members = {r["source"] for r in by_source.values() if r["id"] in variant["row_sha256"]}
        # every variant holds out at least one whole source family of its own
        assert held and held <= members
        for part, expect in (("train", members - held), ("validation", held)):
            raw = files[f"{name}-{part}.jsonl"]
            assert variant[f"{part}_sha256"] == hashlib.sha256(raw).hexdigest()
            lines = [json.loads(x) for x in raw.decode().splitlines()]
            assert all(set(line) == {"messages"} for line in lines)
            assert lines == [{"messages": by_source[s]["messages"]} for s in sorted(expect)]
    again, again_files = _fixture_build([candidate, named], reviews)
    assert again_files == files and again == report


def test_build_refuses_structural_failures_duplicate_ids_and_stray_dispositions() -> None:
    row = _row()
    with pytest.raises(b2.CorpusError, match="duplicate row ids"):
        _fixture_build([row, row], {})
    with pytest.raises(b2.CorpusError):
        _fixture_build([_row(kind="trivia")], {})
    with pytest.raises(b2.CorpusError, match="dispositions"):
        _fixture_build(
            [row],
            {"PMC1-01": _review(row)},
            {"overlap:PMC1-01:answer:bank:Z": {"decision": "CLEARED"}},
        )


def test_training_file_is_sorted_canonical_and_messages_only() -> None:
    rows = [_row(id="PMC1-02"), _row(id="PMC1-01")]
    raw = b2.training_file(rows)
    lines = raw.decode().splitlines()
    assert len(lines) == 2 and raw.endswith(b"\n")
    assert all(json.loads(line) == {"messages": rows[0]["messages"]} for line in lines)
    assert b2.training_file([]) == b""


def test_validation_families_are_salted_whole_families() -> None:
    sources = {f"PMC{i}": _source(f"PMC{i}") for i in range(1, 41)}
    held = b2.validation_families(sources)
    assert len(held) == 4 and held == b2.validation_families(dict(reversed(list(sources.items()))))
    assert b2.validation_families({"PMC1": _source()}) == ["PMC1"]
    assert b2.validation_families({}) == []


# ---------------------------------------------------------------- committed files


def test_committed_source_manifest_is_valid() -> None:
    manifest = json.loads((b2.DATA / "sources.json").read_text(encoding="utf-8"))
    sources = b2.check_sources(manifest)
    tiers = {entry["tier"] for entry in sources.values()}
    assert tiers <= set(b2.TIERS)
    named = {p for p, e in sources.items() if e["tier"] != "CANDIDATE"}
    assert named == {
        "PMC10680285",
        "PMC10780924",
        "PMC5263151",
        "PMC10117840",
        "PMC12640931",
        "PMC12791081",
        "PMC12819620",
        "PMC13042950",
        "PMC13364619",
        "PMC13375495",
        "PMC13416682",
        "PMC13707224",
        "PMC9691012",
    }


def test_concept_split_is_the_frozen_seeded_draw() -> None:
    raw = (b2.DATA / "concept-split.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "e82d19325ac2f118ff3b97cc2eb93d41aa31412098d041a547c8a9e86a5507ad"
    )
    split = json.loads(raw)
    groups = json.loads((benchmark.DATA / "groups.json").read_bytes())
    assert (
        split["bank_groups_sha256"]
        == hashlib.sha256((benchmark.DATA / "groups.json").read_bytes()).hexdigest()
    )
    by_domain: dict[str, list[str]] = {}
    for group in groups:
        by_domain.setdefault(group["domain"], []).append(group["group"])
    rng = random.Random(1029)
    expected = sorted(
        g
        for d in sorted(by_domain)
        for g in rng.sample(sorted(by_domain[d]), max(1, round(len(by_domain[d]) / 3)))
    )
    assert split["unseen_groups"] == expected and len(expected) == 17
    assert sorted(split["unseen_groups"] + split["exposed_groups"]) == sorted(
        g["group"] for g in groups
    )
    assert set(b2.HELD_OUT_CUES) == set(split["unseen_groups"])


def test_b3_protocol_is_proposed_and_matches_the_split() -> None:
    protocol = json.loads((b2.DATA / "b3-protocol.json").read_text(encoding="utf-8"))
    assert protocol["status"] == "PROPOSED_NOT_AUTHORIZED"
    split = json.loads((b2.DATA / "concept-split.json").read_text(encoding="utf-8"))
    assert protocol["reporting"]["unseen_groups"] == split["unseen_groups"]
    criteria = protocol["criteria"]["gain"]
    assert criteria["fully_correct_net_min"] == 8 and criteria["retention_loss_max"] == 2
    assert criteria["severe_excess_max"] == 1 and criteria["median_length_ratio_min"] == 0.7
    assert protocol["training"]["epochs"] == 1 and protocol["training"]["runs"] == 1


# ---------------------------------------------------------------- retention prompts


def test_committed_retention_prompts_are_clear_of_the_bank() -> None:
    document = json.loads((b2.DATA / "retention-prompts.json").read_text(encoding="utf-8"))
    prompts = b2.retention_prompts(document, benchmark.load())
    assert len(prompts) == 96


@pytest.mark.parametrize(
    "mutate", ["bank_probe", "duplicate", "near_duplicate", "schema", "not_strings"]
)
def test_retention_prompts_refuse_contamination_and_bad_documents(mutate: str) -> None:
    bank = benchmark.load()
    good = json.loads((b2.DATA / "retention-prompts.json").read_text(encoding="utf-8"))
    prompts = list(good["prompts"])
    if mutate == "bank_probe":
        prompts.append(bank.retention[0]["prompt"])
    elif mutate == "duplicate":
        prompts.append(prompts[0].upper())
    elif mutate == "near_duplicate":
        prompts.append(prompts[0] + " Please keep it brief.")
    elif mutate == "not_strings":
        prompts.append(3)
    document = {**good, "prompts": prompts}
    if mutate == "schema":
        document["schema"] = "OTHER"
    with pytest.raises(b2.CorpusError):
        b2.retention_prompts(document, bank)


def test_b3_protocol_pins_the_committed_corpus_report() -> None:
    protocol = json.loads((b2.DATA / "b3-protocol.json").read_text(encoding="utf-8"))
    report = json.loads((b2.DATA / "corpus-report.json").read_text(encoding="utf-8"))
    assert report["schema"] == "RES1029-CORPUS-1"
    assert (
        report["source_manifest_sha256"]
        == hashlib.sha256((b2.DATA / "sources.json").read_bytes()).hexdigest()
    )
    assert (
        report["concept_split_sha256"]
        == hashlib.sha256((b2.DATA / "concept-split.json").read_bytes()).hexdigest()
    )
    retention = hashlib.sha256((b2.DATA / "retention-prompts.json").read_bytes()).hexdigest()
    assert protocol["corpus"]["retention_mixture"]["prompts_sha256"] == retention
    assert set(protocol["corpus"]["digests"]) == set(b2.VARIANTS) == set(report["variants"])
    sources = b2.check_sources(json.loads((b2.DATA / "sources.json").read_text(encoding="utf-8")))
    for name, pinned in protocol["corpus"]["digests"].items():
        variant = report["variants"][name]
        for key in (
            "train_sha256",
            "validation_sha256",
            "train_rows",
            "validation_rows",
            "validation_families",
        ):
            assert pinned[key] == variant[key]
        assert variant["train_rows"] + variant["validation_rows"] == len(variant["row_sha256"])
        # admitted rows come from the variant's tiers; validation is whole families
        assert {sources[i.rsplit("-", 1)[0]]["tier"] for i in variant["row_sha256"]} <= set(
            b2.VARIANTS[name]
        )
        assert variant["validation_families"] == b2.validation_families(
            {i.rsplit("-", 1)[0]: sources[i.rsplit("-", 1)[0]] for i in variant["row_sha256"]}
        )
    # no row is both admitted and blocked, and nothing blocked carries an ACCEPT-only reason
    admitted = set(report["variants"]["full"]["row_sha256"])
    assert admitted.isdisjoint(report["blocked"]) and report["rows_accepted"] == len(admitted)


# ---------------------------------------------------------------- review fixes (ecbe8d0)


def test_empty_side_goes_to_review_like_res417() -> None:
    for left, right in (("", "some words here"), ("   ", "x"), ("a b c", "")):
        direct = processing._screen_pair(
            processing._text(left.encode()),
            processing._text(right.encode()),
            processing._ScreeningWork(),
        )
        assert b2.screen(left, right) == direct == "MANUAL_REVIEW"


@pytest.mark.parametrize("question", ["", "   ", "Why?", "Why that?"])
def test_row_refuses_an_empty_or_unscreenable_question(question: str) -> None:
    row = _row(
        messages=[
            {"role": "user", "content": question},
            {"role": "assistant", "content": _answer()},
        ]
    )
    assert any("question is empty" in f for f in b2.check_row(row, SOURCE_TEXT))


def test_licence_inference_is_kept_apart_and_only_for_manual_sources() -> None:
    uri = "https://creativecommons.org/licenses/by/4.0/"
    manual = _source(
        "PMC2", "NAMED_MANUAL", rights_gate="REJECTED", license_uri=None, inferred_license_uri=uri
    )
    assert "PMC2" in b2.check_sources(_manifest(manual))
    for bad in (
        _source(license_uri=None, inferred_license_uri=uri),  # automatic tier cannot infer
        _source("PMC2", "NAMED_MANUAL", rights_gate="REJECTED", license_uri=None),
        _source(inferred_license_uri=uri),  # inference must not shadow a verbatim URI
        _source(
            "PMC2",
            "NAMED_MANUAL",
            rights_gate="REJECTED",
            license_uri=None,
            inferred_license_uri="https://creativecommons.org/licenses/by-nc/4.0/",
        ),
        _source(pmid="PMID12"),
        _source(bank_cited=["b", "a"]),
    ):
        with pytest.raises(b2.CorpusError):
            b2.check_sources(_manifest(bad))


def test_bank_citations_must_be_declared_and_not_stale() -> None:
    bank: dict[str, dict[str, Any]] = {
        "smith2020": {"doi": "10.1/ABC", "pmid": None},
        "pmid:42": {"doi": None, "pmid": "42"},
        "other": {"doi": "10.9/zzz", "pmid": "7"},
    }
    sources = b2.check_sources(
        _manifest(_source(doi="10.1/abc", pmid="5"), _source("PMC2", doi="10.2/x", pmid="42"))
    )
    assert b2.bank_citations(sources, bank) == {"PMC1": ["smith2020"], "PMC2": ["pmid:42"]}
    with pytest.raises(b2.CorpusError, match="bank_cited"):
        b2.check_bank_citations(sources, bank)  # silent match
    declared = {
        "PMC1": dict(sources["PMC1"], bank_cited=["smith2020"]),
        "PMC2": dict(sources["PMC2"], bank_cited=["pmid:42"]),
    }
    assert b2.check_bank_citations(declared, bank) == {"PMC1": ["smith2020"], "PMC2": ["pmid:42"]}
    stale = dict(declared, PMC2=dict(declared["PMC2"], bank_cited=["pmid:42", "other"]))
    with pytest.raises(b2.CorpusError, match="bank_cited"):
        b2.check_bank_citations(stale, bank)


def test_cited_groups_reads_both_citation_forms_and_fails_on_others() -> None:
    groups: list[dict[str, Any]] = [
        {"group": "A1", "sources": [{"repo": "x", "supports": True}, {"lit": "k"}]},
        {"group": "B1", "sources": [{"lit_pmid": "42"}, {"lit": "k"}]},
    ]
    assert b2.cited_groups(groups) == {"k": ["A1", "B1"], "pmid:42": ["B1"]}
    with pytest.raises(b2.CorpusError, match="citation form"):
        b2.cited_groups([{"group": "C1", "sources": [{"doi": "10.1/x"}]}])


def test_committed_manifest_declares_exactly_the_bank_cited_sources() -> None:
    sources = b2.check_sources(json.loads((b2.DATA / "sources.json").read_text(encoding="utf-8")))
    cited = b2.check_bank_citations(sources, benchmark.load().sources)
    assert cited == {"PMC10115716": ["pmid:36940054"], "PMC5112263": ["covic2016"]}
    groups = json.loads((benchmark.DATA / "groups.json").read_text(encoding="utf-8"))
    seen = b2.cited_groups(groups)
    assert sorted({g for keys in cited.values() for k in keys for g in seen[k]}) == ["F02", "S07"]
    protocol = json.loads((b2.DATA / "b3-protocol.json").read_text(encoding="utf-8"))
    assert protocol["corpus"]["digests"]["full"]["source_seen_groups"] == ["F02", "S07"]
    assert protocol["corpus"]["digests"]["named"]["source_seen_groups"] == []
    assert "source_seen_rule" in protocol["criteria"]["gain"]


def test_cli_refuses_repository_output_existing_output_and_missing_sealed(tmp_path: Path) -> None:
    args = ["--store", str(tmp_path), "--rows", str(tmp_path / "r.jsonl")]
    args += ["--reviews", str(tmp_path / "v.json"), "--dispositions", str(tmp_path / "d.json")]
    with pytest.raises(SystemExit):
        b2.main([*args, "--output", str(tmp_path / "out")])  # --sealed is required
    sealed = ["--sealed", str(tmp_path / "s.jsonl")]
    with pytest.raises(Exception, match="(?i)repositor|outside"):
        b2.main([*args, *sealed, "--output", str(benchmark.ROOT / "b2-output-test")])
    assert not (benchmark.ROOT / "b2-output-test").exists()
    (tmp_path / "exists").mkdir()
    with pytest.raises(b2.CorpusError, match="overwrite"):
        b2.main([*args, *sealed, "--output", str(tmp_path / "exists")])


def test_build_requires_every_declared_bank_citation_to_name_groups() -> None:
    row = _row()
    with pytest.raises(b2.CorpusError, match="no bank group cites"):
        b2.build(
            [row],
            {"PMC1": _source(bank_cited=["ghost"])},
            {"PMC1": SOURCE_TEXT},
            {},
            {"PMC1-01": _review(row)},
            {},
            {},
        )


def test_cited_groups_refuses_an_empty_citation() -> None:
    for source in ({}, {"supports": True}):
        with pytest.raises(b2.CorpusError, match="citation form"):
            b2.cited_groups([{"group": "Z1", "sources": [source]}])


def test_sealed_files_must_have_distinct_names(tmp_path: Path) -> None:
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "same.jsonl").write_text(
            '{"x": "one two three four five six seven eight"}\n'
        )
    with pytest.raises(b2.CorpusError, match="distinct"):
        b2._sealed_records([tmp_path / "a" / "same.jsonl", tmp_path / "b" / "same.jsonl"])


def test_recovery_screen_reports_exact_partial_and_casefold_overlaps() -> None:
    passage = "One two three four five six seven eight nine."
    screen = b2_recovery_screen.ExclusionScreen({"synthetic:exclusion": passage})
    assert screen.matches(passage) == [{"exclusion": "synthetic:exclusion", "verdict": "EXACT"}]
    assert screen.matches("Preface. " + passage.upper()) == [
        {"exclusion": "synthetic:exclusion", "verdict": "MANUAL_REVIEW"}
    ]
    assert screen.matches("A wholly unrelated synthetic phrase.") == []
    assert screen.metadata["semantic_screen"] == "NOT_VERIFIED"


def test_recovery_refuses_unbound_development_exclusions(tmp_path: Path) -> None:
    for name in b2_recovery_screen.B1_REPLIES:
        path = tmp_path / "b1" / f"{name}.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text("{}\n")
    for reviewer in "AB":
        for name in b2_recovery_screen.B1_GRADES:
            path = tmp_path / "grading" / f"reviewer-{reviewer}-{name}.jsonl"
            path.parent.mkdir(exist_ok=True)
            path.write_text("{}\n")
    with pytest.raises(b2.CorpusError, match="exclusions differ"):
        b2_recovery_screen.load_exclusions(tmp_path, tmp_path)


def test_recovery_flags_frozen_held_out_concept_cues() -> None:
    screen = b2_recovery_screen.ExclusionScreen({})
    assert screen.matches("The protocol used a GNSS receiver.") == [
        {"exclusion": "held-out-cue:F05", "verdict": "MANUAL_REVIEW"}
    ]


def test_recovery_casefolds_noncontiguous_partial_matches() -> None:
    held = "A one B two C three D four E five F six"
    candidate = "a first b second c third d fourth e fifth f sixth"
    assert b2.screen(held, candidate) == "NONE"
    assert b2_recovery_screen.ExclusionScreen({"synthetic": held}).matches(candidate) == [
        {"exclusion": "synthetic", "verdict": "MANUAL_REVIEW"}
    ]


def test_recovery_protocol_binds_preparation_without_training_admission() -> None:
    report = (b2.DATA / "recovery-corpus-report.json").read_bytes()
    protocol = json.loads((b2.DATA / "b3-recovery-protocol.json").read_bytes())
    preparation = protocol["recovered_preparation_evidence"]
    manifest = (b2.DATA / "recovery-sources.json").read_bytes()
    assert preparation["source_manifest_sha256"] == b2.sha256(manifest)
    assert preparation["recovery_report_sha256"] == b2.sha256(report)
    assert preparation["raw_files"] == json.loads(report)["files"]
    assert protocol["status"].startswith("NO_GO_")
    assert preparation["instruction_train_sha256"] is None
    assert preparation["instruction_validation_sha256"] is None
