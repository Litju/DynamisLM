"""RES-1029 Science B2: a source-grounded instruction corpus, checked, screened, split and digested.

Nothing here trains, calls a model or grants a right. Source bytes, rows, reviews and the
training files stay outside Git; the repository keeps only the source manifest, the frozen
concept split, the B3 protocol and the digests this module derives.

Every check is deterministic. Reviewer verdicts are inputs, never computed here: a row
enters a training file only with an ACCEPT bound to its exact bytes, no open screening
finding, and a source whose tier the requested variant admits.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dynamislm.training_data import processing
from projects.science import benchmark

MISSION = "RES-1029"
VERSION = "science-b2-corpus/1.0.0"
DATA = Path(__file__).resolve().parent / "b2"

KINDS = ("concept", "mechanism", "method", "interpretation", "limitation", "calculation")
DOMAINS = (
    "biomechanics",
    "exercise_physiology",
    "neuromuscular",
    "strength_power",
    "football_field_testing",
    "measurement",
    "signal_processing",
    "statistics_methods",
    "modelling_training_science",
    "nutrition_health",
    "other",
)
ROW_KEYS = frozenset(
    {"id", "source", "kind", "domain", "concept", "messages", "support", "beyond_source"}
)
# NAMED: owner-named and passed DynamisRAG's unchanged rights gate. NAMED_MANUAL: owner-named,
# refused by the automatic gate, licence shown by recorded manual evidence; needs review.
# CANDIDATE: found in B2, passed the gate, waits for the owner's consolidated admission.
TIERS = ("NAMED", "NAMED_MANUAL", "CANDIDATE")
VARIANTS = {"named": ("NAMED", "NAMED_MANUAL"), "full": TIERS}
SOURCE_KEYS = frozenset(
    {
        "pmcid",
        "title",
        "authors",
        "journal",
        "year",
        "doi",
        "article_type",
        "license_uri",
        "tier",
        "xml_sha256",
        "text_sha256",
        "rights_gate",
        "rights_note",
        "recorded_sha256",
        "families",
        "pmid",
        "bank_cited",
        "inferred_license_uri",
    }
)
APPROVED_LICENCES = frozenset(
    {
        "https://creativecommons.org/licenses/by/4.0/",
        "https://creativecommons.org/licenses/by/3.0/",
        "https://creativecommons.org/licenses/by/2.0/",
        "https://creativecommons.org/publicdomain/zero/1.0/",
    }
)
MIN_ANSWER_WORDS = 150
MAX_ANSWER_WORDS = 900
COPY_RUN_WORDS = 20
DUPLICATE_JACCARD = 0.5
VALIDATION_FRACTION = 0.1
SPLIT_SALT = "RES-1029|validation|"
SELF_REFERENCE = re.compile(
    r"\b(the|this) (article|paper|text|passage|excerpt|document)\b|\babove text\b|\bthe source\b",
    re.IGNORECASE,
)
# Brevity demands reproduce the Reason short-target compression failure; B2 refuses them.
BREVITY = re.compile(
    r"\b(no more than|at most|under|fewer than|less than|maximum of|max\.?|up to|within) \d+ "
    r"(words|sentences|lines|characters)\b|\bbriefly\b|\bin brief\b|\bshort answer\b|\bone line\b"
    r"|\btl;?dr\b|\bkeep it short\b|\bin a nutshell\b",
    re.IGNORECASE,
)
# Lexical cues for the held-out concepts. A hit is not a verdict: it opens a finding that a
# reviewer must clear as a passing mention or that removes the row.
HELD_OUT_CUES = {
    "B03": r"system (mass|weight)|body[- ]weight (determination|estimate|error)|weighing phase",
    "B05": r"inverse dynamics|joint moments?|joint torques?",
    "F05": r"\bGNSS\b|\bGPS\b|global (navigation|positioning)",
    "F06": r"session[- ]RPE|\bsRPE\b|acute[: ]+chronic|\bACWR\b|internal (training )?load",
    "G03": r"numerical integration|integration drift|integrat\w* (the )?force",
    "I02": r"\btaper\w*|periodi[sz]\w*",
    "M05": r"typical error|smallest worthwhile|\bSWC\b",
    "M06": r"comparab\w+ (across|between) (sources|devices|vendors|methods)",
    "N03": r"stretch[- ]shortening|\bSSC\b|elastic energy|countermovement (benefit|advantage)",
    "N04": r"rate of force development|\bRFD\b",
    "P02": r"\bFick\b|determinants? of (maximal oxygen|V\.?O2)|cardiac output",
    "P05": r"concurrent training|interference effect",
    "S03": r"load[- ]velocity|one[- ]repetition maximum|\b1RM\b",
    "S04": r"(bar|barbell) velocity|linear position transducer|velocity[- ]based",
    "S06": r"reactive strength index|\bRSI(mod)?\b",
    "T01": r"regression to the mean|correlation (is not|versus|vs\.?) agreement",
    "T03": r"non[- ]?responders?|individual (response|responses)|inter-individual variability",
}
JATS_SKIP = re.compile(
    r"acknowledg|funding|author contribution|conflict|competing|ethic|institutional review|"
    r"informed consent|data availab|publisher|generative ai|footnote|abbreviation|"
    r"supplementary|correction|references|associated data|declaration",
    re.IGNORECASE,
)


class CorpusError(ValueError):
    """The corpus, its sources or its evidence violate a frozen B2 rule."""


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: Any) -> bytes:
    return benchmark.canonical(value)


# ---------------------------------------------------------------- source text


def _flat(element: ET.Element | None) -> str:
    return re.sub(r"\s+", " ", "".join(element.itertext())).strip() if element is not None else ""


def _table(wrap: ET.Element) -> str:
    lines = [_flat(wrap.find("label")) + " " + _flat(wrap.find("caption"))]
    for row in wrap.iter("tr"):
        lines.append(" | ".join(_flat(c) for c in row if c.tag in ("td", "th")))
    lines.extend(_flat(foot) for foot in wrap.iter("table-wrap-foot"))
    return "\n".join(line for line in lines if line.strip())


def _figure(fig: ET.Element) -> str:
    return "[Figure] " + _flat(fig.find("label")) + " " + _flat(fig.find("caption"))


def _section(section: ET.Element, depth: int, out: list[str]) -> None:
    title = _flat(section.find("title"))
    if JATS_SKIP.search(title):
        return
    if title:
        out.append("#" * depth + " " + title)
    for child in section:
        if child.tag == "p":
            for inner in list(child):
                if inner.tag in ("table-wrap", "fig"):
                    child.remove(inner)
                    out.append(_table(inner) if inner.tag == "table-wrap" else _figure(inner))
            out.append(_flat(child))
        elif child.tag == "sec":
            _section(child, depth + 1, out)
        elif child.tag == "table-wrap":
            out.append(_table(child))
        elif child.tag == "fig":
            out.append(_figure(child))
        elif child.tag in ("list", "disp-formula", "boxed-text"):
            out.append(_flat(child))


def source_text(xml: bytes, pmcid: str) -> str:
    """Title, authors, abstract and body sections of original JATS; back matter is dropped."""
    root = ET.fromstring(xml.lstrip())
    meta = root.find(".//article-meta")
    if meta is None:
        raise CorpusError(f"{pmcid}: no article metadata")
    authors = [
        _flat(name.find("given-names")) + " " + _flat(name.find("surname"))
        for name in meta.findall(".//contrib[@contrib-type='author']/name")
    ]
    out = [
        "TITLE: " + _flat(meta.find(".//article-title")),
        "AUTHORS: " + ", ".join(authors),
        "JOURNAL: "
        + _flat(root.find(".//journal-title"))
        + " ("
        + _flat(meta.find(".//pub-date/year"))
        + ")  DOI: "
        + _flat(meta.find(".//article-id[@pub-id-type='doi']"))
        + "  "
        + pmcid,
        "# Abstract",
        _flat(meta.find("abstract")),
    ]
    body = root.find(".//body")
    if body is not None:
        for child in body:
            if child.tag == "sec":
                _section(child, 1, out)
            elif child.tag == "p":
                out.append(_flat(child))
    return "\n\n".join(part for part in out if part.strip()) + "\n"


# ---------------------------------------------------------------- sources


def check_sources(manifest: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The committed source manifest: identity, licence, tier and rights evidence per article."""
    if manifest.get("schema") != "RES1029-SOURCES-1" or set(manifest) != {
        "schema",
        "rights_gate",
        "sources",
    }:
        raise CorpusError("unknown source manifest")
    sources: dict[str, Mapping[str, Any]] = {}
    for entry in manifest["sources"]:
        if set(entry) != SOURCE_KEYS:
            raise CorpusError(f"source keys must be exactly {sorted(SOURCE_KEYS)}")
        pmcid = entry["pmcid"]
        if not re.fullmatch(r"PMC\d+", pmcid) or pmcid in sources:
            raise CorpusError(f"{pmcid}: bad or duplicate PMCID")
        if entry["tier"] not in TIERS:
            raise CorpusError(f"{pmcid}: unknown tier")
        # license_uri is verbatim from the JATS (null when the JATS carries none); only its
        # scheme is normalised for the check. A URI inferred from outside the article is kept
        # apart, and only a manually reviewed source may rest on one.
        verbatim, inferred = entry["license_uri"], entry["inferred_license_uri"]
        if verbatim is None:
            if entry["tier"] != "NAMED_MANUAL" or inferred is None:
                raise CorpusError(f"{pmcid}: no verbatim licence URI and no manual review")
            licence = inferred
        elif inferred is not None:
            raise CorpusError(f"{pmcid}: an inferred URI must not shadow a verbatim one")
        else:
            licence = verbatim
        if not isinstance(licence, str) or (
            re.sub(r"^http://", "https://", licence) not in APPROVED_LICENCES
        ):
            raise CorpusError(f"{pmcid}: licence outside the CC BY / CC0 policy")
        if entry["pmid"] is not None and not re.fullmatch(r"\d+", str(entry["pmid"])):
            raise CorpusError(f"{pmcid}: pmid must be digits or null")
        if not isinstance(entry["bank_cited"], list) or entry["bank_cited"] != sorted(
            set(entry["bank_cited"])
        ):
            raise CorpusError(f"{pmcid}: bank_cited must be a sorted list of bank source keys")
        for key in ("xml_sha256", "text_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", entry[key]):
                raise CorpusError(f"{pmcid}: {key} must be a SHA-256")
        if entry["recorded_sha256"] is not None and not re.fullmatch(
            r"[0-9a-f]{64}", entry["recorded_sha256"]
        ):
            raise CorpusError(f"{pmcid}: recorded_sha256 must be a SHA-256 or null")
        if not entry["title"].strip() or not entry["authors"] or not entry["rights_note"].strip():
            raise CorpusError(f"{pmcid}: attribution and rights note are required")
        gate = entry["rights_gate"]
        if entry["tier"] == "NAMED_MANUAL":
            if gate == "RIGHTS_VERIFIED":
                raise CorpusError(f"{pmcid}: a gate-verified source is not a manual tier")
        elif gate != "RIGHTS_VERIFIED":
            raise CorpusError(f"{pmcid}: {entry['tier']} needs the automatic rights gate")
        if not entry["families"] or not all(isinstance(f, str) for f in entry["families"]):
            raise CorpusError(f"{pmcid}: at least one concept family is required")
        sources[pmcid] = entry
    return sources


def bank_citations(
    sources: Mapping[str, Mapping[str, Any]], bank_sources: Mapping[str, Mapping[str, Any]]
) -> dict[str, list[str]]:
    """Bank citation keys that are the same article as each source, by DOI, PMID or PMCID."""

    def ids(doi: Any, pmid: Any, pmcid: Any) -> set[str]:
        found = set()
        if doi:
            found.add("doi:" + str(doi).strip().lower())
        if pmid:
            found.add("pmid:" + str(pmid).strip())
        if pmcid:
            found.add("pmcid:" + str(pmcid).strip().upper())
        return found

    cited = {
        key: ids(entry.get("doi"), entry.get("pmid"), entry.get("pmcid"))
        | ({"pmid:" + key.split(":", 1)[1]} if key.startswith("pmid:") else set())
        for key, entry in bank_sources.items()
    }
    return {
        pmcid: sorted(k for k, v in cited.items() if v & ids(e["doi"], e["pmid"], pmcid))
        for pmcid, e in sources.items()
    }


def check_bank_citations(
    sources: Mapping[str, Mapping[str, Any]], bank_sources: Mapping[str, Mapping[str, Any]]
) -> dict[str, list[str]]:
    """A source the bank itself cites must say so; a silent match or a stale claim fails."""
    found = bank_citations(sources, bank_sources)
    wrong = sorted(p for p, keys in found.items() if list(sources[p]["bank_cited"]) != keys)
    if wrong:
        raise CorpusError(f"bank_cited disagrees with the bank's citations for {wrong}")
    return {p: keys for p, keys in found.items() if keys}


def cited_groups(groups: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Bank citation key -> the concept groups whose sources cite it."""
    out: dict[str, set[str]] = {}
    for group in groups:
        for source in group["sources"]:
            if "lit" in source:
                key = source["lit"]
            elif "lit_pmid" in source:
                key = f"pmid:{source['lit_pmid']}"
            elif set(source) in ({"repo"}, {"repo", "supports"}):
                continue
            else:
                raise CorpusError(f"{group['group']}: unknown citation form {sorted(source)}")
            out.setdefault(key, set()).add(group["group"])
    return {key: sorted(found) for key, found in sorted(out.items())}


def article_ids(xml: bytes) -> tuple[str | None, str | None]:
    """The article's own DOI (lowercased) and PMID from its JATS article-meta."""
    meta = ET.fromstring(xml.lstrip()).find("front/article-meta")
    found: dict[str, list[str]] = {"doi": [], "pmid": []}
    for node in [] if meta is None else meta.findall("article-id"):
        kind = node.get("pub-id-type")
        if kind in found and (node.text or "").strip():
            found[kind].append((node.text or "").strip())
    if any(len(v) > 1 for v in found.values()):
        raise CorpusError("article carries more than one DOI or PMID")
    doi = found["doi"][0].lower() if found["doi"] else None
    return doi, found["pmid"][0] if found["pmid"] else None


def load_texts(sources: Mapping[str, Mapping[str, Any]], store: Path) -> dict[str, str]:
    """Re-derive every source text from its exact stored bytes; any changed byte fails."""
    texts = {}
    for pmcid, entry in sorted(sources.items()):
        raw = (store / f"{pmcid}.xml").read_bytes()
        if sha256(raw) != entry["xml_sha256"]:
            raise CorpusError(f"{pmcid}: stored bytes differ from the manifest")
        # The identifiers the bank-citation check relies on come from the article's own bytes.
        if article_ids(raw) != (
            str(entry["doi"]).lower() if entry["doi"] else None,
            str(entry["pmid"]) if entry["pmid"] else None,
        ):
            raise CorpusError(f"{pmcid}: manifest DOI or PMID differs from the article's own")
        text = source_text(raw, pmcid)
        if sha256(text.encode()) != entry["text_sha256"]:
            raise CorpusError(f"{pmcid}: derived text differs from the manifest")
        texts[pmcid] = text
    return texts


# ---------------------------------------------------------------- rows


def _normal(text: str) -> str:
    for old, new in (
        ("\u2019", "'"),
        ("\u2018", "'"),
        ("\u201c", '"'),
        ("\u201d", '"'),
        ("\u2013", "-"),
        ("\u2014", "-"),
        ("\u2212", "-"),
        ("\u00a0", " "),
    ):
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip().lower()


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", _normal(text))


def _grams(words: Sequence[str], size: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def jaccard(a: str, b: str) -> float:
    return benchmark.jaccard(a, b)


def row_sha256(row: Mapping[str, Any]) -> str:
    return sha256(canonical(row))


def check_row(row: Mapping[str, Any], text: str | None) -> list[str]:
    """Structural and grounding failures of one row. An empty list means it may be reviewed."""
    rid = str(row.get("id", "?"))
    if set(row) != ROW_KEYS:
        return [f"{rid}: keys must be exactly {sorted(ROW_KEYS)}"]
    failures = []
    if not re.fullmatch(r"PMC\d+-\d{2}", rid) or not rid.startswith(f"{row['source']}-"):
        failures.append(f"{rid}: id must be <PMCID>-<nn> of its source")
    if row["kind"] not in KINDS:
        failures.append(f"{rid}: unknown kind")
    if row["domain"] not in DOMAINS:
        failures.append(f"{rid}: unknown domain")
    if not isinstance(row["concept"], str) or not row["concept"].strip():
        failures.append(f"{rid}: concept label required")
    messages = row["messages"]
    if (
        not isinstance(messages, list)
        or len(messages) != 2
        or any(not isinstance(m, dict) or set(m) != {"role", "content"} for m in messages)
        or [m["role"] for m in messages] != ["user", "assistant"]
        or any(not isinstance(m["content"], str) for m in messages)
    ):
        return [*failures, f"{rid}: messages must be one user turn then one assistant turn"]
    question, answer = messages[0]["content"], messages[1]["content"]
    if len(question.split()) < 3:
        failures.append(f"{rid}: question is empty or too short to screen")
    if SELF_REFERENCE.search(question):
        failures.append(f"{rid}: question refers to a document the user cannot see")
    if benchmark.FORMAT_DEMANDS.search(question) or BREVITY.search(question):
        failures.append(f"{rid}: question demands a compressed format")
    if "<|" in question + answer or "|>" in question + answer:
        failures.append(f"{rid}: control-token text")
    count = len(answer.split())
    if not MIN_ANSWER_WORDS <= count <= MAX_ANSWER_WORDS:
        failures.append(
            f"{rid}: answer has {count} words, outside {MIN_ANSWER_WORDS}-{MAX_ANSWER_WORDS}"
        )
    if re.search(r"^#", answer, re.MULTILINE):
        failures.append(f"{rid}: heading in answer")
    if not isinstance(row["beyond_source"], str) or not row["beyond_source"].strip():
        failures.append(f"{rid}: beyond_source required")
    support = row["support"]
    if text is None:
        failures.append(f"{rid}: source {row['source']!r} is not in the manifest")
        return failures
    normal = _normal(text)
    if not isinstance(support, list) or not 1 <= len(support) <= 4:
        failures.append(f"{rid}: support must list 1-4 quotes")
    else:
        for quote in support:
            if not isinstance(quote, str) or not 6 <= len(quote.split()) <= 40:
                failures.append(f"{rid}: support quotes must be 6-40 words")
            elif _normal(quote) not in normal:
                failures.append(f"{rid}: support quote not in the source: {quote[:50]!r}")
    if _grams(_words(answer), COPY_RUN_WORDS) & _grams(_words(text), COPY_RUN_WORDS):
        failures.append(f"{rid}: answer copies {COPY_RUN_WORDS}+ consecutive source words")
    return failures


def held_out_cues(row: Mapping[str, Any]) -> list[str]:
    text = row["messages"][0]["content"] + "\n" + row["messages"][1]["content"]
    return sorted(g for g, cue in HELD_OUT_CUES.items() if re.search(cue, text, re.IGNORECASE))


MIN_ANSWER_WORDS_V2 = 30
MAX_ANSWER_WORDS_V2 = 1600


def check_row_v2(
    row: Mapping[str, Any],
    text: str | None,
    *,
    evidence_shown: bool = True,
    study_specific: bool = True,
) -> list[str]:
    """Prospective RES-1048 row validator (F-04, F-05).

    * Removes arbitrary 200-400 word prose compression and the Markdown heading/list ban.
    * Requires ``evidence_shown=True`` whenever answering depends on study-specific evidence.
    * Requires exact verbatim substring anchors (when study-specific) plus signed/dimensional
      numerical provenance via ``quantities.verify_numerical_provenance`` (no 4-word lexical
      overlap substitute).
    """
    from projects.science import quantities

    rid = str(row.get("id", "?"))
    failures: list[str] = []
    if row.get("domain") not in DOMAINS and row.get("domain") not in benchmark.DOMAINS:
        failures.append(f"{rid}: unknown domain")
    messages = row.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) != 2
        or any(not isinstance(m, dict) or set(m) != {"role", "content"} for m in messages)
        or [m["role"] for m in messages] != ["user", "assistant"]
        or any(not isinstance(m["content"], str) for m in messages)
    ):
        return [*failures, f"{rid}: messages must be one user turn then one assistant turn"]
    question, answer = messages[0]["content"], messages[1]["content"]
    if len(question.split()) < 3:
        failures.append(f"{rid}: question is empty or too short to screen")
    if study_specific and not evidence_shown:
        failures.append(f"{rid}: study-specific item requires visible evidence")
    if not evidence_shown and (SELF_REFERENCE.search(question) or SELF_REFERENCE.search(answer)):
        failures.append(f"{rid}: closed-book item refers to unseen document")
    if benchmark.FORMAT_DEMANDS.search(question) or BREVITY.search(question):
        failures.append(f"{rid}: question demands a compressed format")
    if "<|" in question + answer or "|>" in question + answer:
        failures.append(f"{rid}: control-token text")
    count = len(answer.split())
    if not MIN_ANSWER_WORDS_V2 <= count <= MAX_ANSWER_WORDS_V2:
        failures.append(
            f"{rid}: answer has {count} words, outside {MIN_ANSWER_WORDS_V2}-{MAX_ANSWER_WORDS_V2}"
        )
    if study_specific:
        if text is None or not text.strip():
            failures.append(f"{rid}: missing source text for study-specific row")
            return failures
        support = row.get("support")
        if not isinstance(support, list) or not support:
            failures.append(f"{rid}: exact verbatim support quotes required")
        else:
            norm_src = _normal(text)
            for quote in support:
                if (
                    not isinstance(quote, str)
                    or len(quote.split()) < 4
                    or _normal(quote) not in norm_src
                ):
                    failures.append(f"{rid}: support quote is not verbatim in source")
        prov = quantities.verify_numerical_provenance(
            answer,
            question=question.split("\n\nEvidence:\n", 1)[0],
            evidence=text,
            question_trusted=False,
        )
        if prov.status != "VERIFIED_CORRECT":
            details = "; ".join((*prov.errors, *prov.unverifiable)[:3])
            failures.append(f"{rid}: numerical provenance {prov.status} ({details})")
    return failures


# ---------------------------------------------------------------- screening


TOKEN = re.compile(r"\w+|[^\w\s]")


class Prepared:
    """One text tokenized as RES-417 does, but without RES-417's 4,096-token read cap."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.digest = processing.sha256(text.encode())
        self.tokens = [match.group() for match in TOKEN.finditer(text)]
        self.grams = _grams(self.tokens, 8)
        self.counter = collections.Counter(self.tokens)


def screen(left: str | Prepared, right: str | Prepared) -> str:
    """RES-417's verdict for one pair, computed with exact pruning.

    RES-417 flags a pair whose longest contiguous common run reaches 8 tokens, or whose
    longest common subsequence covers half the combined length. A shared 8-gram decides the
    first rule. The LCS is bounded by the shorter text and by the multiset intersection, so a
    pair below either bound cannot meet the second rule. Pairs the bounds cannot clear go to
    RES-417's own DP, which defers texts longer than its cap to MANUAL_REVIEW.
    """
    a = left if isinstance(left, Prepared) else Prepared(left)
    b = right if isinstance(right, Prepared) else Prepared(right)
    if a.digest == b.digest:
        return "EXACT"
    if not a.tokens or not b.tokens:
        # RES-417 defers a pair with an empty side to a person, and so does B2.
        return "MANUAL_REVIEW"
    if a.grams & b.grams:
        return "MANUAL_REVIEW"
    total = len(a.tokens) + len(b.tokens)
    if 4 * min(len(a.tokens), len(b.tokens)) < total:
        return "NONE"
    if 4 * sum((a.counter & b.counter).values()) < total:
        return "NONE"
    if max(len(a.tokens), len(b.tokens)) > processing.MAX_TOKENS:
        return "MANUAL_REVIEW"
    return processing._screen_pair(
        processing._text(a.text.encode()),
        processing._text(b.text.encode()),
        processing._ScreeningWork(),
    )


def exclusion_texts(bank: benchmark.Bank, extra: Mapping[str, str]) -> dict[str, str]:
    """Every benchmark text a training row must not reproduce, plus sealed B1 records."""
    texts: dict[str, str] = {}
    for item in bank.items:
        texts[f"bank:{item.id}:prompt"] = item.prompt
        for n, point in enumerate(item.key_points):
            texts[f"bank:{item.id}:key{n}"] = point
        for n, error in enumerate(item.severe_errors):
            texts[f"bank:{item.id}:severe{n}"] = error
    for group, excerpt in bank.evidence_text.items():
        texts[f"bank:{group}:evidence"] = excerpt
    for probe in bank.retention:
        texts[f"bank:{probe['id']}:prompt"] = probe["prompt"]
    for key, value in extra.items():
        if key in texts:
            raise CorpusError(f"duplicate exclusion {key}")
        texts[key] = value
    return texts


def retention_prompts(document: Mapping[str, Any], bank: benchmark.Bank) -> list[str]:
    """The frozen B3 retention prompts: unique, general, and clear of every bank text."""
    if document.get("schema") != "RES1029-RETENTION-1":
        raise CorpusError("retention prompts: unknown schema")
    prompts = document.get("prompts")
    if not isinstance(prompts, list) or not all(isinstance(p, str) and p.strip() for p in prompts):
        raise CorpusError("retention prompts: a list of non-empty strings is required")
    if len({_normal(p) for p in prompts}) != len(prompts):
        raise CorpusError("retention prompts: duplicates")
    bank_texts = [Prepared(t) for t in exclusion_texts(bank, {}).values()]
    for prompt in prompts:
        mine = Prepared(prompt)
        if any(screen(mine, other) != "NONE" for other in bank_texts):
            raise CorpusError(f"retention prompt overlaps the bank: {prompt[:60]}")
    for i, a in enumerate(prompts):
        for b in prompts[i + 1 :]:
            if jaccard(a, b) >= DUPLICATE_JACCARD:
                raise CorpusError(f"retention prompts near-duplicate: {a[:60]}")
    return list(prompts)


def screen_rows(
    rows: Sequence[Mapping[str, Any]], exclusions: Mapping[str, str]
) -> list[dict[str, str]]:
    prepared = {key: Prepared(text) for key, text in sorted(exclusions.items())}
    findings = []
    for row in rows:
        for part, text in (
            ("question", row["messages"][0]["content"]),
            ("answer", row["messages"][1]["content"]),
        ):
            mine = Prepared(text)
            for key, other in prepared.items():
                verdict = screen(mine, other)
                if verdict != "NONE":
                    findings.append(
                        {"row": row["id"], "part": part, "exclusion": key, "verdict": verdict}
                    )
    return findings


def duplicates(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Near-duplicate questions or answers anywhere in the corpus (4-word shingle Jaccard)."""
    found = []
    for i, left in enumerate(rows):
        for right in rows[:i]:
            for n, part in enumerate(("question", "answer")):
                score = jaccard(left["messages"][n]["content"], right["messages"][n]["content"])
                if score >= DUPLICATE_JACCARD:
                    found.append(
                        {
                            "rows": [right["id"], left["id"]],
                            "part": part,
                            "jaccard": round(score, 3),
                        }
                    )
    return found


# ---------------------------------------------------------------- split, review, digests


def validation_families(sources: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Whole source families held out of training, chosen by salted hash, never by content."""
    if not sources:
        return []
    ranked = sorted(sources, key=lambda p: sha256((SPLIT_SALT + p).encode()))
    return sorted(ranked[: max(1, round(VALIDATION_FRACTION * len(ranked)))])


def accepted(
    rows: Sequence[Mapping[str, Any]],
    reviews: Mapping[str, Mapping[str, Any]],
    dispositions: Mapping[str, Mapping[str, Any]],
    findings: Iterable[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], dict[str, str]]:
    """Rows with an ACCEPT on their exact bytes and every finding cleared; reasons for the rest."""
    blocked: dict[str, str] = {}
    for finding in findings:
        key = finding_key(finding)
        disposition = dispositions.get(key)
        if disposition is None or disposition.get("decision") != "CLEARED":
            for rid in finding.get("rows") or [finding["row"]]:
                blocked.setdefault(rid, f"open finding {key}")
    keep = []
    for row in rows:
        review = reviews.get(row["id"])
        if review is None:
            blocked.setdefault(row["id"], "no review")
        elif review.get("row_sha256") != row_sha256(row):
            blocked.setdefault(row["id"], "review is for other bytes")
        elif review.get("verdict") != "ACCEPT":
            blocked.setdefault(row["id"], f"review {review.get('verdict')}")
        if row["id"] not in blocked:
            keep.append(row)
    return keep, blocked


def finding_key(finding: Mapping[str, Any]) -> str:
    if "rows" in finding:
        return f"duplicate:{finding['part']}:{'|'.join(finding['rows'])}"
    if "cue" in finding:
        return f"held_out:{finding['row']}:{finding['cue']}"
    return f"overlap:{finding['row']}:{finding['part']}:{finding['exclusion']}"


def training_file(rows: Iterable[Mapping[str, Any]]) -> bytes:
    """The exact bytes B3 trains on: one native conversation per line, sorted by row id."""
    lines = [
        canonical({"messages": row["messages"]}) for row in sorted(rows, key=lambda r: r["id"])
    ]
    return b"\n".join(lines) + b"\n" if lines else b""


def build(
    rows: Sequence[Mapping[str, Any]],
    sources: Mapping[str, Mapping[str, Any]],
    texts: Mapping[str, str],
    exclusions: Mapping[str, str],
    reviews: Mapping[str, Mapping[str, Any]],
    dispositions: Mapping[str, Mapping[str, Any]],
    citations: Mapping[str, Sequence[str]],
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Report and training files.

    citations maps a bank citation key to the concept groups that cite it; each variant
    records the groups whose cited articles it trains on (source-seen groups). Structural
    failures stop the build; findings block rows.
    """
    ids = [row.get("id") for row in rows]
    if len(ids) != len(set(ids)):
        raise CorpusError("duplicate row ids")
    failures = [f for row in rows for f in check_row(row, texts.get(str(row.get("source"))))]
    if failures:
        raise CorpusError("; ".join(failures[:20]) + (" ..." if len(failures) > 20 else ""))
    overlap = screen_rows(rows, exclusions)
    near = duplicates(rows)
    cues = [{"row": r["id"], "cue": c} for r in rows for c in held_out_cues(r)]
    findings: list[Mapping[str, Any]] = [*overlap, *near, *cues]
    unknown = set(dispositions) - {finding_key(f) for f in findings}
    if unknown:
        raise CorpusError(f"dispositions for findings that do not exist: {sorted(unknown)[:5]}")
    uncited = {k for e in sources.values() for k in e["bank_cited"]} - set(citations)
    if uncited:
        raise CorpusError(f"bank_cited keys that no bank group cites: {sorted(uncited)}")
    keep, blocked = accepted(rows, reviews, dispositions, findings)
    files: dict[str, bytes] = {}
    variants: dict[str, Any] = {}
    for name, tiers in VARIANTS.items():
        admitted = [r for r in keep if sources[r["source"]]["tier"] in tiers]
        # Validation families are drawn within each variant, so every variant has its own
        # held-out whole sources; the draw depends only on the variant's PMCIDs.
        held = set(validation_families({r["source"]: sources[r["source"]] for r in admitted}))
        train = [r for r in admitted if r["source"] not in held]
        validation = [r for r in admitted if r["source"] in held]
        files[f"{name}-train.jsonl"] = training_file(train)
        files[f"{name}-validation.jsonl"] = training_file(validation)
        variants[name] = {
            "tiers": list(tiers),
            "validation_families": sorted(held),
            "train_rows": len(train),
            "validation_rows": len(validation),
            "train_sha256": sha256(files[f"{name}-train.jsonl"]),
            "validation_sha256": sha256(files[f"{name}-validation.jsonl"]),
            "row_sha256": {r["id"]: row_sha256(r) for r in sorted(admitted, key=lambda r: r["id"])},
            "statistics": statistics_of(train, sources),
            "bank_cited_sources": sorted(
                {r["source"] for r in train + validation if sources[r["source"]]["bank_cited"]}
            ),
            "source_seen_groups": sorted(
                {
                    group
                    for r in train + validation
                    for key in sources[r["source"]]["bank_cited"]
                    for group in citations[key]
                }
            ),
        }
    report = {
        "schema": "RES1029-CORPUS-1",
        "version": VERSION,
        "rows_authored": len(rows),
        "rows_accepted": len(keep),
        "blocked": dict(sorted(blocked.items())),
        "findings": {
            "overlap": len(overlap),
            "overlap_exact": sum(f["verdict"] == "EXACT" for f in overlap),
            "duplicates": len(near),
            "held_out_cues": len(cues),
            "cleared": sum(d.get("decision") == "CLEARED" for d in dispositions.values()),
        },
        "finding_list": [dict(f, key=finding_key(f)) for f in findings],
        "exclusions": {
            "count": len(exclusions),
            "sha256": sha256(canonical(sorted(exclusions.items()))),
        },
        "variants": variants,
    }
    return report, files


def statistics_of(
    rows: Sequence[Mapping[str, Any]], sources: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    words = [len(r["messages"][1]["content"].split()) for r in rows]
    families: collections.Counter[str] = collections.Counter()
    for r in rows:
        families.update(sources[r["source"]]["families"])
    return {
        "rows": len(rows),
        "sources": len({r["source"] for r in rows}),
        "by_domain": dict(sorted(collections.Counter(r["domain"] for r in rows).items())),
        "by_kind": dict(sorted(collections.Counter(r["kind"] for r in rows).items())),
        "by_tier": dict(
            sorted(collections.Counter(sources[r["source"]]["tier"] for r in rows).items())
        ),
        "by_family": dict(sorted(families.items())),
        "rows_per_source": dict(sorted(collections.Counter(r["source"] for r in rows).items())),
        "answer_words": {
            "median": statistics.median(words) if words else 0,
            "min": min(words, default=0),
            "max": max(words, default=0),
            "total": sum(words),
        },
    }


# ---------------------------------------------------------------- CLI


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _long_strings(value: Any) -> list[str]:
    """Every string of eight or more words in a JSON value, in document order."""
    if isinstance(value, str):
        return [value] if len(value.split()) >= 8 else []
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return [text for item in value for text in _long_strings(item)]
    return []


def _sealed_records(paths: Sequence[Path]) -> dict[str, str]:
    """Text of sealed B1 replies and reviewer judgments, keyed by file and position."""
    texts: dict[str, str] = {}
    if len({path.name for path in paths}) != len(paths):
        raise CorpusError("sealed files must have distinct names")
    for path in paths:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            for m, text in enumerate(_long_strings(json.loads(line))):
                texts[f"sealed:{path.name}:{n}:{m}"] = text
    return texts


def _decision_records(root: Path) -> dict[str, str]:
    return {
        f"decision:{p.name}": p.read_text(encoding="utf-8")
        for p in sorted((root / "docs" / "decisions").glob("*.md"))
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m projects.science.b2_corpus")
    parser.add_argument("--store", type=Path, required=True, help="directory of source JATS bytes")
    parser.add_argument("--rows", type=Path, nargs="+", required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--dispositions", type=Path, required=True)
    parser.add_argument(
        "--sealed", type=Path, nargs="+", required=True, help="B1 reply and grade JSONL"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = processing.require_external(args.output)
    if output.exists():
        raise CorpusError("output exists; builds never overwrite")
    sources = check_sources(json.loads((DATA / "sources.json").read_text(encoding="utf-8")))
    bank = benchmark.load()
    check_bank_citations(sources, bank.sources)
    citations = cited_groups(json.loads((benchmark.DATA / "groups.json").read_text("utf-8")))
    texts = load_texts(sources, args.store)
    rows = [row for path in args.rows for row in _jsonl(path)]
    decisions, sealed = _decision_records(benchmark.ROOT), _sealed_records(args.sealed)
    if not sealed:
        raise CorpusError("the sealed B1 files gave no text to screen against")
    exclusions = exclusion_texts(bank, {**decisions, **sealed})
    reviews = json.loads(args.reviews.read_text(encoding="utf-8"))
    dispositions = json.loads(args.dispositions.read_text(encoding="utf-8"))
    report, files = build(rows, sources, texts, exclusions, reviews, dispositions, citations)
    report["exclusions"]["by_kind"] = {
        "bank": len(exclusions) - len(decisions) - len(sealed),
        "decision": len(decisions),
        "sealed": len(sealed),
    }
    report["source_manifest_sha256"] = sha256((DATA / "sources.json").read_bytes())
    report["concept_split_sha256"] = sha256((DATA / "concept-split.json").read_bytes())
    output.mkdir(parents=True, mode=0o700)
    for name, raw in files.items():
        (output / name).write_bytes(raw)
    (output / "report.json").write_bytes(canonical(report))
    summary = {
        name: {k: v for k, v in variant.items() if k not in ("row_sha256", "statistics")}
        for name, variant in report["variants"].items()
    }
    print(json.dumps({"rows_accepted": report["rows_accepted"], "variants": summary}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
