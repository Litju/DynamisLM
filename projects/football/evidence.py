"""Rights-cleared evidence store and deterministic lexical retriever (RES-1084).

Uses ONLY:
1. Citation metadata and verified methodological notes already tracked in
   ``projects/science/bank/sources.json`` (preserving exact rights tags).
2. Repository-authored V2 Constitution and RES-64..71 specification summaries.

Actual retrieval (``retrieve``) is strictly separated from the diagnostic ``oracle_passages``
control. Oracle passages must never be scored as retrieved or learned model performance.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from projects.harness.ledger import sha256

ROOT = Path(__file__).resolve().parents[2]
SOURCES_JSON = ROOT / "projects/science/bank/sources.json"
_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)


@dataclass(frozen=True, slots=True)
class EvidencePassage:
    passage_id: str
    source_id: str
    citation: str
    rights: str
    evidence_class: str
    domain: str
    text: str

    @property
    def digest(self) -> str:
        return sha256(self.text.encode("utf-8"))


@dataclass(frozen=True, slots=True)
class RetrievedPassage:
    passage: EvidencePassage
    score: float
    rank: int
    source_mode: str  # "RETRIEVED" or "ORACLE_CONTROL"


@dataclass(frozen=True, slots=True)
class EvidenceStore:
    version: str
    passages: tuple[EvidencePassage, ...]

    def by_id(self, passage_id: str) -> EvidencePassage:
        for passage in self.passages:
            if passage.passage_id == passage_id:
                return passage
        raise KeyError(f"unknown evidence passage {passage_id!r}")

    @property
    def digest(self) -> str:
        payload = "|".join(f"{p.passage_id}:{p.digest}" for p in self.passages)
        return sha256(payload.encode("utf-8"))


def _repo_spec_passages() -> tuple[EvidencePassage, ...]:
    """Curated summaries of sealed repo-authored V2 Constitution and RES-64..71 specs."""
    specs = (
        (
            "EV-CONST-POP",
            "constitution-v2",
            "DynamisLM Scientific Constitution V2 (RES-59), canonical population",
            "INDIRECT_METHOD_SPEC",
            "population_scope",
            "Canonical empirical target population requires ALL six clauses from source "
            "evidence: SEX=MALE, AGE_CLASS=SENIOR, SPORT=ASSOCIATION_FOOTBALL, "
            "PROFESSIONAL_STATUS=PROFESSIONAL, SQUAD_LEVEL=FIRST_TEAM, "
            "COMPETITION_LEVEL=TOP_DOMESTIC_DIVISION. Women, academy/U19/U23, university, "
            "amateur, lower-division, futsal, rugby, and other sports cannot establish "
            "canonical football priors or norms. Vague labels like 'elite' or 'professional' "
            "without squad/division/age evidence remain POPULATION_SCOPE_UNRESOLVED.",
        ),
        (
            "EV-CONST-LADDER",
            "constitution-v2",
            "DynamisLM Scientific Constitution V2 (RES-59), longitudinal claim ladder",
            "INDIRECT_METHOD_SPEC",
            "claim_authority",
            "The longitudinal claim ladder forbids skipping levels: OBSERVED_VALUE -> "
            "NUMERICAL_CHANGE -> COMPARABLE_CHANGE -> CHANGE_RELATIVE_TO_MEASUREMENT_ERROR -> "
            "PRACTICAL_OR_DECISION_MEANINGFULNESS. A change exceeding measurement error "
            "(typical error / MDC95) is NOT automatically practically meaningful, and never "
            "establishes fatigue, readiness, injury risk, or a coaching prescription.",
        ),
        (
            "EV-CONST-WITHIN-BETWEEN",
            "constitution-v2",
            "DynamisLM Scientific Constitution V2 (RES-59), within vs between and causality",
            "INDIRECT_METHOD_SPEC",
            "causal_and_estimand",
            "BETWEEN_ATHLETE_ASSOCIATION does not establish "
            "WITHIN_ATHLETE_LONGITUDINAL_ASSOCIATION. "
            "WITHIN_ATHLETE_ASSOCIATION does not establish CAUSAL_EFFECT. Routine observational "
            "monitoring sits at LEVEL_0 (observation) to LEVEL_3 (temporal association), never "
            "LEVEL_5 (causal evidence). Squad cross-sectional correlations cannot be applied "
            "directly as an individual longitudinal response rule.",
        ),
        (
            "EV-CONST-COMP",
            "constitution-v2",
            "DynamisLM Scientific Constitution V2 (RES-59), measurement identity & comparability",
            "INDIRECT_METHOD_SPEC",
            "comparability",
            "SAME_LABEL != SAME_MEASUREMENT_IDENTITY. Values from different devices, "
            "protocols, phases, estimators (e.g., force-plate impulse-momentum vs optical "
            "jump-mat flight-time), filtering, or threshold definitions cannot be pooled or "
            "subtracted directly without a registered comparability rule or validated bridge. "
            "When comparability is unestablished, refuse the direct change claim while "
            "preserving each individual observation description safely.",
        ),
        (
            "EV-RES64-EXTLOAD",
            "res64-spec",
            "RES-64 external-load scientific identity specification",
            "INDIRECT_METHOD_SPEC",
            "external_load",
            "External-load identity includes modality (GNSS/GPS vs optical tracking), provider, "
            "threshold basis, dwell rules, sampling, and segmentation. GNSS HSR (>5.5 m/s) and "
            "optical HSR (>21.0 km/h) are NOT directly comparable without a registered bridge. "
            "Relative distance (m/min) requires explicit total distance and valid duration. "
            "Proprietary vendor metrics such as PlayerLoad, IMA, and RHIE are PROVIDER_DERIVED "
            "or MODEL_ESTIMATE outputs: DynamisLM must NOT fabricate hidden vendor equations.",
        ),
        (
            "EV-RES65-DEFERRED",
            "res65-res71-spec",
            "RES-65 & RES-71 CMJ completion and unresolved capability inventory",
            "INDIRECT_METHOD_SPEC",
            "computational_authority",
            "CMJ rate of force development (RFD) is explicitly DEFERRED / unregistered in "
            "RES-65 and RES-71; requesting RFD must return COMPUTATION_NOT_REGISTERED rather "
            "than an LM-invented estimate. Missing trials or cancelled sessions must be "
            "preserved as missingness and never silently imputed or substituted with another date.",
        ),
        (
            "EV-RES69-MDC",
            "res69-spec",
            "RES-69 longitudinal reliability, measurement error and absolute change",
            "INDIRECT_METHOD_SPEC",
            "longitudinal_statistics",
            "RES-69 implements SCALAR_ABSOLUTE_CHANGE (follow-up minus baseline) only on "
            "comparable entries with identical semantic identity and exact common unit. "
            "Minimal detectable change at ~95% confidence from typical error (TE) is "
            "MDC95 = 1.96 * sqrt(2) * TE (~2.77 * TE). A difference smaller than MDC95 is "
            "within measurement error (UNCERTAINTY_LIMITS_CLAIM).",
        ),
        (
            "EV-RES70-REFUSAL",
            "res70-spec",
            "RES-70 claim authority and granular refusal architecture",
            "INDIRECT_METHOD_SPEC",
            "claim_authority",
            "Refusal is claim-specific, never a blanket discard of valid observations. "
            "Standard refusal classes include IDENTITY_UNRESOLVED, POPULATION_SCOPE_UNRESOLVED, "
            "CANONICAL_ELIGIBILITY_FAILED, COMPARABILITY_UNESTABLISHED, "
            "EVIDENCE_SCOPE_UNSUPPORTED, DATA_ADEQUACY_INSUFFICIENT, ANALYSIS_DESIGN_MISMATCH, "
            "UNCERTAINTY_LIMITS_CLAIM, CAUSAL_IDENTIFICATION_UNSUPPORTED, and "
            "COMPUTATION_NOT_REGISTERED.",
        ),
    )
    return tuple(
        EvidencePassage(
            passage_id=pid,
            source_id=src,
            citation=cit,
            rights="Repo-authored AGPL-3.0-only specification summary.",
            evidence_class=ev_cls,
            domain=dom,
            text=txt,
        )
        for pid, src, cit, ev_cls, dom, txt in specs
    )


def _source_bank_passages() -> tuple[EvidencePassage, ...]:
    """Load verified citation notes from ``projects/science/bank/sources.json``."""
    raw = json.loads(SOURCES_JSON.read_text(encoding="utf-8"))
    selected = (
        ("atkinson1998", "EV-SRC-ATKINSON1998", "INDIRECT_MEASUREMENT_EVIDENCE", "reliability"),
        (
            "blandaltman1986",
            "EV-SRC-BLANDALTMAN1986",
            "INDIRECT_MEASUREMENT_EVIDENCE",
            "agreement",
        ),
        ("barnett2005", "EV-SRC-BARNETT2005", "INDIRECT_MEASUREMENT_EVIDENCE", "statistics"),
        ("atkinson2015", "EV-SRC-ATKINSON2015", "INDIRECT_MEASUREMENT_EVIDENCE", "statistics"),
        ("bobbert1996", "EV-SRC-BOBBERT1996", "INDIRECT_MEASUREMENT_EVIDENCE", "biomechanics"),
        ("bangsbo2008", "EV-SRC-BANGSBO2008", "INDIRECT_MEASUREMENT_EVIDENCE", "field_testing"),
        ("buchheit2008", "EV-SRC-BUCHHEIT2008", "INDIRECT_MEASUREMENT_EVIDENCE", "field_testing"),
        ("bosquet2007", "EV-SRC-BOSQUET2007", "INDIRECT_MEASUREMENT_EVIDENCE", "physiology"),
    )
    out: list[EvidencePassage] = []
    for key, pid, ev_cls, domain in selected:
        if key not in raw:
            continue
        entry = raw[key]
        out.append(
            EvidencePassage(
                passage_id=pid,
                source_id=key,
                citation=str(entry["citation"]),
                rights=str(entry["rights"]),
                evidence_class=ev_cls,
                domain=domain,
                text=str(entry["note"]),
            )
        )
    return tuple(out)


def build_evidence_store() -> EvidenceStore:
    """Build the versioned, rights-cleared evidence store for RES-1084."""
    passages = (*_repo_spec_passages(), *_source_bank_passages())
    return EvidenceStore(version="RES1084-EVIDENCE-1.0.0", passages=passages)


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN.findall(text.lower()) if tok not in _STOPWORDS]


def retrieve(
    query: str,
    store: EvidenceStore,
    *,
    top_k: int = 3,
) -> tuple[RetrievedPassage, ...]:
    """Deterministic BM25 lexical retrieval over the evidence store."""
    query_terms = _tokenize(query)
    if not query_terms or top_k <= 0:
        return ()

    doc_tokens = [_tokenize(f"{p.domain} {p.citation} {p.text}") for p in store.passages]
    n_docs = len(doc_tokens)
    avg_len = sum(len(t) for t in doc_tokens) / max(1, n_docs)
    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        for tok in set(tokens):
            df[tok] += 1

    k1, b = 1.2, 0.75
    scored: list[tuple[float, str, EvidencePassage]] = []
    for passage, tokens in zip(store.passages, doc_tokens, strict=True):
        counts = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for term in query_terms:
            freq = counts.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avg_len)))
            score += idf * (freq * (k1 + 1.0)) / denom
        if score > 0.0:
            scored.append((score, passage.passage_id, passage))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return tuple(
        RetrievedPassage(passage=p, score=round(s, 6), rank=i + 1, source_mode="RETRIEVED")
        for i, (s, _, p) in enumerate(scored[:top_k])
    )


def oracle_passages(
    passage_ids: Sequence[str],
    store: EvidenceStore,
) -> tuple[RetrievedPassage, ...]:
    """Diagnostic ceiling control only. Never report as retrieved or learned performance."""
    return tuple(
        RetrievedPassage(
            passage=store.by_id(pid),
            score=1.0,
            rank=idx + 1,
            source_mode="ORACLE_CONTROL",
        )
        for idx, pid in enumerate(passage_ids)
    )
