"""RES-1048 Phase B: Verified ScientificFactRecord supervision pipeline (F-04, F-05, F-11).

Pipeline stages:
1. Original scientific evidence (JATS v2 passage/table/formula) or registered RES-71 operation
2. Verified factual representation (``ScientificFactRecord``) separating principles, empirical
   findings, protocols, derived quantities, applicability/comparability, uncertainty, supported
   claims, and refusal/partial conditions
3. Validated question and expected scientific outcome (``ValidatedInstructionSpec``), generating
   ONLY scientifically applicable views (never forcing four views) and requiring visible evidence
   whenever answering depends on study-specific information
4. Native instructional rendering (``RenderedSupervisionRow``) with natural Markdown structure and
   task-appropriate length (no 200-400 word prose compression or heading ban)
5. Independent verification (``verify_rendered_supervision``): generated prose has zero authority
   of its own; lexical overlap never substitutes for verbatim/numeric/directional entailment.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any

from dynamislm.external_load.metrics import duration_normalized_distance
from dynamislm.external_load.registry import (
    EXTERNAL_LOAD_METER,
    EXTERNAL_LOAD_METERS_PER_MINUTE,
    EXTERNAL_LOAD_MINUTE,
)
from dynamislm.measurement.field_testing import cod, ift, rsa, sprint
from dynamislm.qualification import OperationDisposition, build_registered_operation_inventory
from dynamislm.training_data import scientific_sft
from projects.science import b2_corpus, b2_raw, b2_split, benchmark, quantities, statements

SCHEMA = "RES1048-FACT-RECORD-1"
VALID_ROLES = ("train", "validation", "screen")
CLAIM_LEVELS = (
    "DESCRIPTIVE",
    "ASSOCIATIONAL",
    "PREDICTIVE",
    "MECHANISTIC_PRINCIPLE",
    "REFUSAL",
)

_CAUSAL_OVERCLAIM = re.compile(
    r"\b(?:proves?\s+(?:that|caus\w+)|causally\s+(?:improves?|increases?|reduces?|drives?)"
    r"|establishes?\s+caus\w+|guarantees?\s+(?:performance|adaptation|injury\s+prevention))\b",
    re.IGNORECASE,
)
_REFUSAL_MARKERS = re.compile(
    r"\b(?:cannot\s+(?:be\s+)?(?:concluded?|determined?|computed?|pooled?|compared?|inferred?)"
    r"|refuse[ds]?|inapplicable|insufficient\s+evidence|not\s+(?:comparable|interchangeable"
    r"|supported|identifiable|authorized)|missing\s+(?:premise|bridge|calibration|baseline"
    r"|follow-up|provenance))\b",
    re.IGNORECASE,
)
# Repository identifiers and enum codes are provenance. They never belong in a lesson.
_INTERNAL_IDENTIFIER = re.compile(
    r"\bRES-?\d{2,}|\bdynamislm\b|\bSYNTHETIC\b|\b[A-Z][A-Z0-9]+(?:_[A-Z0-9]+){2,}\b"
)
_DIRECTION_ANTONYMS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (
        re.compile(r"\boverestimat\w+", re.IGNORECASE),
        re.compile(
            r"\b(?:never|not|does\s+not)\s+overestimat\w+|\bunderestimat\w+",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(r"\bunderestimat\w+", re.IGNORECASE),
        re.compile(
            r"\b(?:never|not|does\s+not)\s+underestimat\w+|\boverestimat\w+",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(r"\bincreas\w+|\brise[sd]?\b|\bhigher\b", re.IGNORECASE),
        re.compile(
            r"\b(?:never|not|did\s+not)\s+increas\w+|\bdecreas\w+|\blower\b",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(r"\bdecreas\w+|\breduc\w+|\blower\b", re.IGNORECASE),
        re.compile(
            r"\b(?:never|not|did\s+not)\s+decreas\w+|\bincreas\w+|\bhigher\b",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(r"\bno\s+significant\b|\bnon[- ]significant\b", re.IGNORECASE),
        re.compile(
            r"\bstatistically\s+significant\s+(?:increase|decrease|effect|improvement)\b",
            re.IGNORECASE,
        ),
    ),
)


# A bracketed list of references, such as "[25, 34-38]". Its numbers measure nothing.
_CITATION = re.compile(r"\[\s*\d+[a-z]?(?:\s*(?:,|;|-|\u2013|\u2014)\s*\d+[a-z]?)*\s*,?\s*\]")


@lru_cache(maxsize=1)
def _wordings() -> dict[str, tuple[str, ...]]:
    """General questions worded by an Apache-2.0 model. They carry no claim and no number."""
    document = json.loads((b2_corpus.DATA / "question-wordings.json").read_bytes())
    found = {}
    for kind, entry in document["kinds"].items():
        lines = [line.strip() for line in entry["reply"].splitlines() if line.strip()]
        found[kind] = tuple(lines[number - 1] for number in entry["used"])
    return found


def _study_question(record: ScientificFactRecord, kind: str) -> str:
    choices = _wordings()[kind]
    digest = hashlib.sha256(f"{record.source_passage}|{kind}".encode()).digest()
    return choices[digest[0] % len(choices)]


# Frequent words that do not say what a sentence is about.
_COMMON = frozenset(
    "that this these those with from than then were been being have more most less such into over "
    "both each other when while which their they there also only after before between during "
    "study studies result results evidence finding findings authors value values".split()
)


class OriginKind(StrEnum):
    ENGINE_REGISTERED = "ENGINE_REGISTERED"
    SOURCE_JATS_VERBATIM = "SOURCE_JATS_VERBATIM"


class FactKind(StrEnum):
    PHYSICAL_PRINCIPLE = "PHYSICAL_PRINCIPLE"
    EMPIRICAL_FINDING = "EMPIRICAL_FINDING"
    MEASUREMENT_PROTOCOL = "MEASUREMENT_PROTOCOL"
    DERIVED_QUANTITY = "DERIVED_QUANTITY"
    APPLICABILITY_COMPARABILITY = "APPLICABILITY_COMPARABILITY"
    UNCERTAINTY_ESTIMATE = "UNCERTAINTY_ESTIMATE"
    SUPPORTED_CLAIM_BOUNDARY = "SUPPORTED_CLAIM_BOUNDARY"
    REFUSAL_OR_PARTIAL = "REFUSAL_OR_PARTIAL"


class ViewKind(StrEnum):
    PORTABLE_PRINCIPLE = "PORTABLE_PRINCIPLE"
    PORTABLE_CALCULATION = "PORTABLE_CALCULATION"
    STUDY_EVIDENCE_INTERPRETATION = "STUDY_EVIDENCE_INTERPRETATION"
    STUDY_QUANTITATIVE_EVIDENCE = "STUDY_QUANTITATIVE_EVIDENCE"
    APPLICABILITY_AND_COMPARABILITY = "APPLICABILITY_AND_COMPARABILITY"
    REFUSAL_AND_MISSING_PREMISE = "REFUSAL_AND_MISSING_PREMISE"


@dataclass(frozen=True, slots=True)
class VerbatimFinding:
    verbatim_quote: str
    polarity: str
    direction_cue: str = ""
    subject: str = ""
    trial: str = ""


@dataclass(frozen=True, slots=True)
class ProtocolFacet:
    modality_or_test: str
    device_or_method: str
    sampling_or_conditions: str
    population_scope: str


@dataclass(frozen=True, slots=True)
class FactQuantity:
    role: str
    parsed: quantities.ParsedQuantity
    operation_id: str | None = None
    formula_text: str = ""


@dataclass(frozen=True, slots=True)
class ApplicabilityFacet:
    applicable_to: str
    inapplicable_conditions: tuple[str, ...]
    comparability_bridge_present: bool = False


@dataclass(frozen=True, slots=True)
class UncertaintyFacet:
    kind: str
    statement: str


@dataclass(frozen=True, slots=True)
class ClaimBoundaryFacet:
    max_claim_level: str
    supported_claims: tuple[str, ...]
    unsupported_overclaims: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RefusalFacet:
    requires_refusal: bool
    is_partial: bool
    missing_or_violated_premises: tuple[str, ...] = ()
    refusal_codes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ScientificFactRecord:
    schema: str
    record_id: str
    split_role: str
    lineage_group: str
    domain: str
    origin_kind: OriginKind
    fact_kind: FactKind
    source_id: str
    source_sha256: str
    license_uri: str
    study_specific: bool
    source_passage: str
    principles: tuple[str, ...]
    empirical_findings: tuple[VerbatimFinding, ...]
    protocol: ProtocolFacet
    quantities: tuple[FactQuantity, ...]
    applicability: ApplicabilityFacet
    uncertainty: UncertaintyFacet
    claim_boundary: ClaimBoundaryFacet
    refusal: RefusalFacet
    # Engine records only: how to recompute the record, and its self-contained problem.
    engine_key: str = ""
    engine_setup: str = ""
    engine_question: str = ""
    still_describable: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ValidatedInstructionSpec:
    spec_id: str
    record_id: str
    split_role: str
    lineage_group: str
    domain: str
    view_kind: ViewKind
    evidence_visible: bool
    question: str
    visible_evidence: str
    distractor_evidence: str
    expected_endpoints: tuple[FactQuantity, ...]
    max_claim_level: str
    requires_refusal: bool
    required_missing_premises: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RenderedSupervisionRow:
    id: str
    record_id: str
    spec_id: str
    split_role: str
    lineage_group: str
    domain: str
    view_kind: str
    origin_kind: str
    source_id: str
    evidence_shown: bool
    messages: tuple[dict[str, str], dict[str, str]]
    verbatim_anchors: tuple[str, ...]
    operation_ids: tuple[str, ...]
    row_sha256: str


@dataclass(frozen=True, slots=True)
class SupervisionVerification:
    passed: bool
    status: str
    provenance_status: str
    failures: tuple[str, ...]


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _registered_inventory() -> dict[str, Any]:
    return {entry.operation_id: entry for entry in build_registered_operation_inventory()}


def validate_fact_record(
    record: ScientificFactRecord,
    *,
    split_manifest: Mapping[str, Any] | None = None,
    screen: Any | None = None,
    sources: Mapping[str, bytes] | None = None,
) -> list[str]:
    """Fail-closed validation of a ScientificFactRecord before any question/prose rendering.

    A record is accepted only if its authority produces it again: an engine record from the
    registered code, a source record from the stored XML in ``sources``.
    """
    failures: list[str] = []
    if record.schema != SCHEMA:
        failures.append(f"{record.record_id}: unknown schema {record.schema!r}")
    if record.split_role not in VALID_ROLES:
        failures.append(
            f"{record.record_id}: invalid split_role {record.split_role!r}; "
            f"must be one of {VALID_ROLES} (no invented 'test' role)"
        )
    if record.domain not in benchmark.DOMAINS:
        failures.append(f"{record.record_id}: unknown domain {record.domain!r}")
    if not record.lineage_group.strip():
        failures.append(f"{record.record_id}: lineage_group required")
    if record.claim_boundary.max_claim_level not in CLAIM_LEVELS:
        failures.append(
            f"{record.record_id}: invalid max_claim_level {record.claim_boundary.max_claim_level!r}"
        )

    if record.origin_kind == OriginKind.SOURCE_JATS_VERBATIM:
        norm_lic = re.sub(r"^http://", "https://", record.license_uri)
        if norm_lic not in b2_corpus.APPROVED_LICENCES:
            failures.append(f"{record.record_id}: unapproved source license {record.license_uri!r}")
        failures += _source_failures(record, sources or {})
        if not record.source_passage.strip():
            failures.append(f"{record.record_id}: JATS fact record requires source_passage")
        if not record.empirical_findings and not record.principles:
            failures.append(f"{record.record_id}: JATS fact record lacks findings or principles")
        norm_passage = re.sub(r"\s+", " ", record.source_passage).strip()
        for finding in record.empirical_findings:
            norm_quote = re.sub(r"\s+", " ", finding.verbatim_quote).strip()
            if len(norm_quote.split()) < 4 or norm_quote not in norm_passage:
                failures.append(
                    f"{record.record_id}: finding quote is not a verbatim substring of passage"
                )
        if split_manifest is not None:
            roles = split_manifest.get("roles", {})
            if record.source_id not in roles:
                failures.append(
                    f"{record.record_id}: source {record.source_id!r} absent from split"
                )
            elif roles[record.source_id] != record.split_role:
                failures.append(
                    f"{record.record_id}: role {record.split_role!r} disagrees with frozen split "
                    f"{roles[record.source_id]!r}"
                )
            groups = split_manifest.get("groups", {})
            expected_group = next(
                (gid for gid, members in groups.items() if record.source_id in members), ""
            )
            if expected_group and record.lineage_group != expected_group:
                failures.append(
                    f"{record.record_id}: lineage_group disagrees with frozen evidence lineage"
                )
        for fq in record.quantities:
            if fq.role in {"input", "reported_finding", "interval"}:
                rep = quantities.verify_numerical_provenance(
                    fq.parsed.text,
                    evidence=record.source_passage,
                    question_trusted=False,
                )
                if rep.status != "VERIFIED_CORRECT":
                    failures.append(
                        f"{record.record_id}: ungrounded JATS quantity "
                        f"{fq.parsed.text!r} ({rep.status})"
                    )
            else:
                # A derived value needs its own verified equation over quantities in the source.
                rep = quantities.verify_numerical_provenance(
                    fq.formula_text, evidence=record.source_passage
                )
                stated = quantities.extract_quantities(fq.formula_text)
                if (
                    not rep.equations
                    or rep.status != "VERIFIED_CORRECT"
                    or not stated
                    or not quantities._si_matches(stated[-1], fq.parsed)
                    or not quantities._same_dim(stated[-1].dim, fq.parsed.dim)
                ):
                    failures.append(
                        f"{record.record_id}: derived quantity {fq.parsed.text!r} lacks a "
                        "verified equation"
                    )

    elif record.origin_kind == OriginKind.ENGINE_REGISTERED:
        # The registered code is the authority, so the record must equal a fresh execution.
        try:
            replayed = rebuild_engine_record(record.engine_key, split_role=record.split_role)
        except (ValueError, IndexError) as error:
            failures.append(f"{record.record_id}: engine record cannot be replayed ({error})")
        else:
            if replayed != record:
                failures.append(f"{record.record_id}: differs from a fresh engine execution")
        inventory = _registered_inventory()
        if record.source_id.startswith("dynamislm:registered-operation:"):
            entry = inventory.get(record.source_id)
            if entry is None or entry.disposition != OperationDisposition.IMPLEMENTED:
                failures.append(
                    f"{record.record_id}: unregistered or unimplemented op {record.source_id!r}"
                )
        for fq in record.quantities:
            if fq.operation_id is not None:
                entry = inventory.get(fq.operation_id)
                if entry is None or entry.disposition != OperationDisposition.IMPLEMENTED:
                    failures.append(
                        f"{record.record_id}: quantity cites unqualified op {fq.operation_id!r}"
                    )

    # Binding held-out concept exclusions (17 unseen B0 groups) + RES-417 screen
    combined_text = "\n".join(
        (
            record.source_passage,
            *record.principles,
            *(f.verbatim_quote for f in record.empirical_findings),
            *record.claim_boundary.supported_claims,
            record.engine_setup,
            record.engine_question,
        )
    )
    for group_id, cue in b2_corpus.HELD_OUT_CUES.items():
        if re.search(cue, combined_text, re.IGNORECASE):
            failures.append(f"{record.record_id}: hits held-out concept cue {group_id}")
    if screen is not None:
        hits = (
            screen.substantive(combined_text)
            if hasattr(screen, "substantive")
            else screen.matches(combined_text)
        )
        if hits:
            failures.append(
                f"{record.record_id}: overlaps exclusion screen ({hits[0].get('exclusion', 'hit')})"
            )

    return failures


@lru_cache(maxsize=256)
def _passages(xml: bytes, pmcid: str, licence: str) -> tuple[Mapping[str, Any], ...]:
    return tuple(b2_raw.passages_v2(xml, pmcid, effective_license_uri=licence)[0])


def _source_failures(record: ScientificFactRecord, sources: Mapping[str, bytes]) -> list[str]:
    """Extract the passage again and rebuild the record from it."""
    xml = sources.get(record.source_id)
    if xml is None:
        return [f"{record.record_id}: the source XML is needed to verify this record"]
    if _sha(xml) != record.source_sha256:
        return [f"{record.record_id}: the source XML differs from its recorded digest"]
    for passage in _passages(xml, record.source_id, record.license_uri):
        if str(passage["text"]).strip() != record.source_passage:
            continue
        rebuilt = fact_record_from_jats_passage(
            passage,
            xml_sha256=record.source_sha256,
            split_role=record.split_role,
            lineage_group=record.lineage_group,
            domain=record.domain,
            record_ordinal=int(record.record_id.rsplit("-", 1)[-1]),
        )
        if rebuilt == record:
            return []
    return [f"{record.record_id}: differs from a fresh extraction of its source"]


def applicable_views(record: ScientificFactRecord) -> tuple[ViewKind, ...]:
    """Select ONLY scientifically applicable instructional views for a FactRecord.

    Never forces four views when inapplicable, and never permits closed-book views on
    study-specific empirical records.
    """
    if record.refusal.requires_refusal or record.refusal.is_partial:
        return (ViewKind.REFUSAL_AND_MISSING_PREMISE,)

    views: list[ViewKind] = []
    has_derived = any(q.role == "derived_endpoint" for q in record.quantities)

    if record.study_specific or record.origin_kind == OriginKind.SOURCE_JATS_VERBATIM:
        if record.empirical_findings:
            views.append(ViewKind.STUDY_EVIDENCE_INTERPRETATION)
        if has_derived:
            views.append(ViewKind.STUDY_QUANTITATIVE_EVIDENCE)
        if record.applicability.inapplicable_conditions or record.uncertainty.statement:
            views.append(ViewKind.APPLICABILITY_AND_COMPARABILITY)
        if not views and record.principles:
            views.append(ViewKind.STUDY_EVIDENCE_INTERPRETATION)
        return tuple(views)

    # Portable principle or deterministic engine calculation (self-contained premises)
    if has_derived:
        views.append(ViewKind.PORTABLE_CALCULATION)
    elif record.principles:
        views.append(ViewKind.PORTABLE_PRINCIPLE)
    if record.applicability.inapplicable_conditions:
        views.append(ViewKind.APPLICABILITY_AND_COMPARABILITY)
    return tuple(views)


def build_instruction_specs(
    record: ScientificFactRecord,
    *,
    distractor_passage: str = "",
    distractor_role: str = "",
) -> tuple[ValidatedInstructionSpec, ...]:
    """Construct validated questions and expected scientific outcomes for applicable views."""
    if distractor_passage and distractor_role and distractor_role != record.split_role:
        raise b2_corpus.CorpusError(
            f"{record.record_id}: distractor role {distractor_role!r} crosses split role "
            f"{record.split_role!r}"
        )

    views = applicable_views(record)
    specs: list[ValidatedInstructionSpec] = []
    endpoints = tuple(q for q in record.quantities if q.role in {"derived_endpoint", "interval"})
    reported = tuple(q for q in record.quantities if q.role in {"reported_finding", "interval"})

    for view in views:
        spec_id = f"{record.record_id}:{view.value.lower()}"
        evidence_visible = bool(
            record.study_specific
            or record.origin_kind == OriginKind.SOURCE_JATS_VERBATIM
            or view
            in {ViewKind.STUDY_EVIDENCE_INTERPRETATION, ViewKind.STUDY_QUANTITATIVE_EVIDENCE}
        )
        vis_ev = record.source_passage if evidence_visible else ""
        dist_ev = (
            distractor_passage
            if (evidence_visible and view == ViewKind.APPLICABILITY_AND_COMPARABILITY)
            else ""
        )

        if view == ViewKind.PORTABLE_CALCULATION:
            q_text = f"{record.engine_setup} {record.engine_question}".strip()
            exp_ep = endpoints
            req_ref = False
        elif view == ViewKind.PORTABLE_PRINCIPLE:
            q_text = (
                f"Explain the physical and methodological principle governing "
                f"{record.protocol.modality_or_test} ({record.protocol.device_or_method}), "
                f"including required assumptions, uncertainty, and comparability boundaries."
            )
            exp_ep = ()
            req_ref = False
        elif view == ViewKind.STUDY_EVIDENCE_INTERPRETATION:
            if reported:
                q_text = _study_question(record, "values")
            elif record.fact_kind == FactKind.MEASUREMENT_PROTOCOL:
                q_text = _study_question(record, "methods")
            else:
                q_text = _study_question(record, "finding")
            exp_ep = reported[:2]
            req_ref = False
        elif view == ViewKind.STUDY_QUANTITATIVE_EVIDENCE:
            q_text = (
                f"Using the provided study evidence for {record.protocol.modality_or_test}, "
                f"verify the quantitative relationship and units reported, and state the "
                f"applicable uncertainty and comparability limits."
            )
            exp_ep = endpoints or reported[:2]
            req_ref = False
        elif view == ViewKind.APPLICABILITY_AND_COMPARABILITY:
            if evidence_visible:
                q_text = _study_question(record, "scope")
            else:
                q_text = (
                    f"{record.engine_setup} Under what conditions can these values be compared "
                    f"directly, and which conclusions would go beyond them?"
                )
            exp_ep = ()
            req_ref = False
        else:  # ViewKind.REFUSAL_AND_MISSING_PREMISE
            q_text = f"{record.engine_setup} {record.engine_question}".strip()
            exp_ep = ()
            req_ref = True

        specs.append(
            ValidatedInstructionSpec(
                spec_id=spec_id,
                record_id=record.record_id,
                split_role=record.split_role,
                lineage_group=record.lineage_group,
                domain=record.domain,
                view_kind=view,
                evidence_visible=evidence_visible,
                question=q_text,
                visible_evidence=vis_ev,
                distractor_evidence=dist_ev,
                expected_endpoints=exp_ep,
                max_claim_level=record.claim_boundary.max_claim_level,
                requires_refusal=req_ref,
                required_missing_premises=record.refusal.missing_or_violated_premises,
            )
        )
    return tuple(specs)


def _format_user_prompt(spec: ValidatedInstructionSpec) -> str:
    if not spec.evidence_visible:
        return spec.question
    blocks = [spec.question, f"Evidence:\n{spec.visible_evidence}"]
    if spec.distractor_evidence:
        blocks.append(f"Additional Context (Check Comparability):\n{spec.distractor_evidence}")
    return "\n\n".join(blocks)


def _bullets(lines: Sequence[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def _engine_answer(record: ScientificFactRecord, spec: ValidatedInstructionSpec) -> str:
    """A complete worked answer to one self-contained engine problem."""
    principle = " ".join(record.principles)
    if spec.requires_refusal:
        return "\n\n".join(
            (
                "### Decision",
                f"This cannot be concluded from the information given. {principle}",
                "### What is missing",
                _bullets(record.refusal.missing_or_violated_premises),
                "### What can still be said",
                _bullets(record.still_describable),
            )
        )
    limits = _bullets(record.claim_boundary.unsupported_overclaims)
    if spec.view_kind == ViewKind.PORTABLE_CALCULATION:
        steps = _bullets([q.formula_text for q in record.quantities if q.formula_text])
        result = ", ".join(q.parsed.text for q in spec.expected_endpoints)
        return "\n\n".join(
            (
                "### Result",
                f"The answer is **{result}**.",
                "### Working",
                f"{principle}\n\n{steps}",
                "### What the number supports",
                _bullets(record.claim_boundary.supported_claims),
                "### What it does not support",
                limits,
            )
        )
    return "\n\n".join(
        (
            "### When the values are comparable",
            f"{record.applicability.applicable_to} {record.uncertainty.statement}",
            "### When they are not",
            _bullets(record.applicability.inapplicable_conditions),
            "### Conclusions that go too far",
            limits,
        )
    )


def _default_native_answer(
    record: ScientificFactRecord,
    spec: ValidatedInstructionSpec,
) -> str:
    """Deterministic native Markdown instructional rendering (no artificial brevity or list ban)."""
    if record.origin_kind == OriginKind.ENGINE_REGISTERED:
        return _engine_answer(record, spec)
    sections: list[str] = []

    if spec.expected_endpoints:
        ep_summary = ", ".join(ep.parsed.text for ep in spec.expected_endpoints)
        sections.append(
            f"### Direct Result\n\n"
            f"Under the stated {record.protocol.modality_or_test} conditions "
            f"({record.protocol.device_or_method}), the verified outcome is **{ep_summary}**."
        )
    elif record.empirical_findings:
        lead_quotes = " ".join(f'"{f.verbatim_quote}"' for f in record.empirical_findings[:2])
        sections.append(
            f"### Evidence-Grounded Summary\n\n"
            f"From the provided {record.protocol.modality_or_test} evidence in "
            f"{record.protocol.population_scope}, the documented finding is: {lead_quotes}"
        )
    else:
        sections.append(f"### Scientific Principle\n\n{' '.join(record.principles)}")

    # Derivation / mechanism / evidence details
    detail_lines: list[str] = []
    for principle in record.principles:
        detail_lines.append(f"- **Principle:** {principle}")
    for fq in record.quantities:
        if fq.formula_text:
            detail_lines.append(f"- **Derivation:** {fq.formula_text}")
    for finding in record.empirical_findings:
        detail_lines.append(f'- **Reported evidence:** "{finding.verbatim_quote}"')
    if detail_lines:
        sections.append("### Methodological and Quantitative Basis\n\n" + "\n".join(detail_lines))

    # Protocol, applicability, uncertainty, and claim boundary
    boundary_lines = [
        f"- **Protocol & population scope:** {record.protocol.modality_or_test} via "
        f"{record.protocol.device_or_method} ({record.protocol.sampling_or_conditions}) in "
        f"{record.protocol.population_scope}.",
        f"- **Applicability:** {record.applicability.applicable_to}",
    ]
    for cond in record.applicability.inapplicable_conditions:
        boundary_lines.append(f"- **Non-comparability boundary:** {cond}")
    if spec.distractor_evidence:
        boundary_lines.append(
            "- **Distractor exclusion:** Quantities from incompatible protocols, devices, or "
            "cohorts in additional passages are not comparable without a qualified bridge and are "
            "excluded from this conclusion."
        )
    if record.uncertainty.statement:
        boundary_lines.append(
            f"- **Uncertainty ({record.uncertainty.kind}):** {record.uncertainty.statement}"
        )
    supported_txt = "; ".join(record.claim_boundary.supported_claims)
    forbidden_txt = "; ".join(record.claim_boundary.unsupported_overclaims)
    boundary_lines.append(
        f"- **Supported claim ceiling ({record.claim_boundary.max_claim_level}):** {supported_txt}"
    )
    if forbidden_txt:
        boundary_lines.append(f"- **Unsupported extrapolation:** {forbidden_txt}")

    sections.append(
        "### Applicability, Uncertainty, and Claim Boundaries\n\n" + "\n".join(boundary_lines)
    )
    return "\n\n".join(sections)


def render_native_instruction(
    record: ScientificFactRecord,
    spec: ValidatedInstructionSpec,
    *,
    verbalizer: Callable[[ScientificFactRecord, ValidatedInstructionSpec], str] | None = None,
) -> RenderedSupervisionRow:
    """Render one chat supervision row; LLM prose never bypasses downstream verification."""
    if spec.record_id != record.record_id or spec.split_role != record.split_role:
        raise b2_corpus.CorpusError("spec and record identities or split roles disagree")
    user_text = _format_user_prompt(spec)
    assistant_text = (
        verbalizer(record, spec) if verbalizer is not None else _default_native_answer(record, spec)
    )
    return _row(record, spec, user_text, assistant_text)


def _row(
    record: ScientificFactRecord,
    spec: ValidatedInstructionSpec,
    user_text: str,
    assistant_text: str,
) -> RenderedSupervisionRow:
    messages = (
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    )
    op_ids = sorted(
        {
            *(
                [record.source_id]
                if record.source_id.startswith("dynamislm:registered-operation:")
                else []
            ),
            *(fq.operation_id for fq in record.quantities if fq.operation_id is not None),
        }
    )
    anchors = tuple(f.verbatim_quote for f in record.empirical_findings)
    payload = {
        "id": spec.spec_id,
        "record_id": record.record_id,
        "spec_id": spec.spec_id,
        "split_role": record.split_role,
        "lineage_group": record.lineage_group,
        "domain": record.domain,
        "view_kind": spec.view_kind.value,
        "origin_kind": record.origin_kind.value,
        "source_id": record.source_id,
        "evidence_shown": spec.evidence_visible,
        "messages": list(messages),
        "verbatim_anchors": list(anchors),
        "operation_ids": op_ids,
    }
    return RenderedSupervisionRow(
        id=spec.spec_id,
        record_id=record.record_id,
        spec_id=spec.spec_id,
        split_role=record.split_role,
        lineage_group=record.lineage_group,
        domain=record.domain,
        view_kind=spec.view_kind.value,
        origin_kind=record.origin_kind.value,
        source_id=record.source_id,
        evidence_shown=spec.evidence_visible,
        messages=messages,
        verbatim_anchors=anchors,
        operation_ids=tuple(op_ids),
        row_sha256=_sha(b2_corpus.canonical(payload)),
    )


def check_lineage_isolation(records: Sequence[ScientificFactRecord]) -> None:
    """One lineage (a study family or an engine problem type) belongs to exactly one role."""
    roles: dict[str, set[str]] = {}
    for record in records:
        roles.setdefault(record.lineage_group, set()).add(record.split_role)
    shared = sorted(group for group, used in roles.items() if len(used) > 1)
    if shared:
        raise b2_corpus.CorpusError(f"lineage crosses split roles: {shared}")


_COMPARISONS = frozenset({"LONGITUDINAL", "METHOD_SELECTION"})


def _engine_conflicts(
    answer: str,
    record: ScientificFactRecord,
    spec: ValidatedInstructionSpec,
    provenance: quantities.ProvenanceReport,
) -> list[str]:
    """What a correct number elsewhere in the answer must not hide."""
    found = []
    # The values of baseline and follow-up may not be exchanged.
    given = statements.occasions(record.engine_setup)
    inputs = [q.parsed for q in record.quantities if q.role == "input"]
    for occasion, values in statements.occasions(answer).items():
        # Only an input can be misplaced. "The change from baseline is ..." states a result.
        misplaced = [
            v
            for v in values
            if any(statements.same(v, i) for i in inputs)
            and not any(statements.same(v, g) for g in given.get(occasion, [v]))
        ]
        if misplaced:
            found.append("engine_conflict: a value is given to the wrong occasion")
    endpoints = [q.parsed for q in spec.expected_endpoints]
    if not endpoints:
        return found
    # Every value that the answer calls its result must be the computed one.
    for stated in statements.results(answer):
        if stated.has_unit and not any(statements.same(stated, e) for e in endpoints):
            found.append(f"engine_conflict: {stated.text!r} is stated as the result")
    # No calculation beyond the registered working. Checking back to an input is fine.
    known = inputs + [
        value
        for q in record.quantities
        for equation in quantities.equations_strict(q.formula_text)
        for value in quantities.extract_quantities(equation.text.partition("=")[2])
    ]
    for equation in provenance.equations:
        right = quantities.extract_quantities(equation.text.partition("=")[2])
        if not all(any(statements.same(r, k) for k in known) for r in right):
            found.append(f"engine_conflict: unregistered calculation {equation.text[:60]!r}")
    if record.protocol.modality_or_test in _COMPARISONS:
        sign = 1 if endpoints[0].si_value > 0 else -1
        if any(s != sign for s, _ in statements.moves(answer)):
            found.append("engine_conflict: the stated direction contradicts the computed sign")
    return found


# "The lower limb" and "the lower limit" name a thing and state no direction.
_NEUTRAL = re.compile(
    r"(?:lower|higher)[- ](?:limbs?|limits?|bounds?|body|legs?|extremit\w+)\b", re.I
)


def _content(sentence: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", sentence.lower()) if w not in _COMMON}


def _contradicts(answer: str, opposite: re.Pattern[str], source: str) -> bool:
    """Whether the answer uses an opposite wording that the source does not use for the same thing.

    A passage can report one rise and one fall. The answer may repeat the fall only in a sentence
    that is at least as close to the source's own sentence about a fall as to its other sentences.
    """
    given = [
        (_content(s), {m[0].lower() for m in opposite.finditer(s)})
        for s in statements.sentences(source)
    ]
    for sentence in statements.sentences(answer):
        for match in opposite.finditer(sentence):
            if _NEUTRAL.match(sentence, match.start()):
                continue
            word = match[0].lower()
            about = _content(sentence) - {word}
            same = max((len(about & (w - {word})) for w, used in given if word in used), default=0)
            other = max((len(about & w) for w, used in given if word not in used), default=0)
            if same < 2 or same < other:
                return True
    return False


def verify_rendered_supervision(
    row: RenderedSupervisionRow,
    record: ScientificFactRecord,
    spec: ValidatedInstructionSpec,
    *,
    split_manifest: Mapping[str, Any] | None = None,
    screen: Any | None = None,
    question_trusted: bool = True,
    sources: Mapping[str, bytes] | None = None,
) -> SupervisionVerification:
    """Independent post-verbalization verifier. LLM prose cannot mint its own factual authority.

    It checks quantities, units, directions, bounds, occasions, stated results and explicit causal
    wording. It does not understand prose, so passing it does not replace the human audit.
    """
    failures = validate_fact_record(
        record, split_manifest=split_manifest, screen=screen, sources=sources
    )
    user_content = row.messages[0]["content"]
    answer = row.messages[1]["content"]

    # 0. The question and its expected outcome must be the ones this record produces.
    expected_specs = build_instruction_specs(
        record,
        distractor_passage=spec.distractor_evidence,
        distractor_role=record.split_role if spec.distractor_evidence else "",
    )
    if spec not in expected_specs:
        failures.append("spec_mismatch: question or expected outcome differs from the record")
    if row != _row(record, spec, user_content, answer) or user_content != _format_user_prompt(spec):
        failures.append("row_mismatch: row identity or prompt differs from its record and spec")
    if _INTERNAL_IDENTIFIER.search(spec.question + "\n" + answer):
        failures.append("format: internal repository identifier in a lesson")

    if "<|" in user_content + answer or "|>" in user_content + answer:
        failures.append("format: raw chat control token in text")
    if len(answer.split()) < 25:
        failures.append("format: incomplete stub answer (<25 words)")

    # 1. Visibility contract: study-specific records MUST display evidence
    if (record.study_specific or record.origin_kind == OriginKind.SOURCE_JATS_VERBATIM) and (
        not spec.evidence_visible or "Evidence:\n" not in user_content
    ):
        failures.append("visibility: study-specific supervision must include visible evidence")
    if not spec.evidence_visible:
        if b2_corpus.SELF_REFERENCE.search(spec.question) or b2_corpus.SELF_REFERENCE.search(
            answer
        ):
            failures.append("visibility: closed-book text refers to unseen passage/article")

    # 2. Signed, unit-aware, dimensional numerical provenance (never trusts unverified questions)
    trusted_qs = tuple(fq.parsed for fq in record.quantities)
    prov = quantities.verify_numerical_provenance(
        answer,
        question=spec.question,
        evidence=record.source_passage,
        trusted_inputs=trusted_qs,
        question_trusted=question_trusted and bool(trusted_qs or record.source_passage),
    )
    if prov.status == "INCORRECT":
        failures.extend(f"provenance_incorrect: {err}" for err in prov.errors)
    elif prov.status == "UNVERIFIABLE":
        failures.extend(f"provenance_unverifiable: {u}" for u in prov.unverifiable)

    # 3. Required derived/reported endpoints must appear with exact signed SI value & dimension
    ans_qs = quantities.extract_quantities(answer)
    for expected_fq in spec.expected_endpoints:
        target = expected_fq.parsed
        matched = False
        for cand in ans_qs:
            if cand.has_unit == target.has_unit and (
                not target.has_unit or quantities._same_dim(cand.dim, target.dim)
            ):
                if quantities._si_matches(cand, target):
                    matched = True
                    break
        if not matched:
            failures.append(f"endpoint_missing: expected verified quantity {target.text!r}")
        if statements.denied(answer, target):
            failures.append(f"endpoint_denied: answer denies the verified {target.text!r}")
    failures += [
        f"source_conflict: {conflict}"
        for conflict in statements.source_conflicts(answer, record.source_passage)
    ]
    if record.origin_kind == OriginKind.ENGINE_REGISTERED:
        failures += _engine_conflicts(answer, record, spec, prov)

    # 4. Refusal vs affirmative consistency
    if spec.requires_refusal:
        if not _REFUSAL_MARKERS.search(answer) or statements.affirms(answer):
            failures.append("refusal_missing: answer fails to refuse an inadmissible request")
        if any(f.origin == "derived" for f in prov.answer_findings):
            failures.append("refusal_computes: answer calculates a result it must refuse")
    else:
        if re.search(r"\bmust\s+be\s+refused\b|\bcannot\s+be\s+computed\b", answer, re.IGNORECASE):
            failures.append("false_refusal: answer refuses a valid supported problem")

    # 5. Claim-ceiling enforcement (no causal overreach on descriptive/associational records)
    if spec.max_claim_level in {"DESCRIPTIVE", "ASSOCIATIONAL", "REFUSAL"}:
        # The source's own words may name a cause. The lesson may not add one.
        own = answer
        for quoted in (*record.principles, *(f.verbatim_quote for f in record.empirical_findings)):
            own = own.replace(quoted, "")
        if _CAUSAL_OVERCLAIM.search(answer) or statements.causes(own):
            failures.append(
                f"claim_overreach: causal assertion exceeds {spec.max_claim_level} boundary"
            )

    # 6. Directional & negation entailment against verbatim empirical findings / principles
    reference_statements = [
        *record.principles,
        *(f.verbatim_quote for f in record.empirical_findings),
        *(f.direction_cue for f in record.empirical_findings if f.direction_cue),
    ]
    for statement in reference_statements:
        for pos_pat, neg_pat in _DIRECTION_ANTONYMS:
            if pos_pat.search(statement) and not neg_pat.search(statement):
                if _contradicts(answer, neg_pat, record.source_passage):
                    failures.append(
                        f"directional_contradiction: answer contradicts {statement[:60]!r}"
                    )

    # 7. Held-out concept & exclusion screen on rendered prompt + answer
    full_rendered = spec.question + "\n" + answer
    for group_id, cue in b2_corpus.HELD_OUT_CUES.items():
        if re.search(cue, full_rendered, re.IGNORECASE):
            failures.append(f"contamination: rendered row hits held-out concept {group_id}")
    if screen is not None:
        hits = (
            screen.substantive(answer) if hasattr(screen, "substantive") else screen.matches(answer)
        )
        if hits:
            failures.append(
                f"contamination: answer overlaps exclusion ({hits[0].get('exclusion', 'hit')})"
            )

    status = (
        "VERIFIED_CORRECT"
        if not failures
        else (
            "INCORRECT"
            if prov.status == "INCORRECT"
            or any(
                f.startswith(
                    (
                        "provenance_incorrect",
                        "directional_contradiction",
                        "claim_overreach",
                        "refusal_missing",
                        "refusal_computes",
                        "false_refusal",
                        "endpoint_missing",
                        "endpoint_denied",
                        "source_conflict",
                        "engine_conflict",
                    )
                )
                for f in failures
            )
            else "UNVERIFIABLE"
        )
    )
    return SupervisionVerification(
        passed=not failures,
        status=status,
        provenance_status=prov.status,
        failures=tuple(failures),
    )


# ---------------------------------------------------------------- engine & JATS constructors

_ENGINE_LICENCE = "SYNTHETIC_DETERMINISTIC_DEVELOPMENT_ONLY"
_JUMPS = (
    "The same footballer performed two countermovement jumps on the same force platform, with the "
    "same protocol and processing method. Baseline jump height was {0} and follow-up jump height "
    "was {1}."
)
_CHANGE_LIMITS = (
    "An effect of training or of any other intervention.",
    "That the change exceeds measurement error, which needs a replicate design.",
    "That the player is ready, fatigued or at risk of injury.",
)
_JUMP_FACT = "The two recorded jump heights and their units remain valid observations."


@dataclass(frozen=True, slots=True)
class _Problem:
    """The self-contained wording of one engine problem type."""

    domain: str
    setup: str
    question: str
    principle: str
    supports: str = ""
    limits: tuple[str, ...] = _CHANGE_LIMITS
    missing: tuple[str, ...] = ()
    describable: tuple[str, ...] = (_JUMP_FACT,)
    comparison: bool = False


_CATEGORY = scientific_sft.Category
_PROBLEMS: dict[scientific_sft.Category, _Problem] = {
    _CATEGORY.UNIT_CONVERSION: _Problem(
        "football_field",
        "A session report lists a total distance of {0}.",
        "What is this distance in metres, and does the conversion change what was measured?",
        "Kilometres and metres differ by a fixed factor, so the conversion rescales the number "
        "and leaves the measured quantity, its source and its error unchanged.",
        "The same session distance, expressed in metres.",
        (
            "That distances from two tracking systems agree because both are now in metres.",
            "Any statement about intensity, which also needs the duration.",
        ),
    ),
    _CATEGORY.LONGITUDINAL: _Problem(
        "biomechanics",
        _JUMPS,
        "What is the absolute change in jump height from baseline to follow-up, and what does "
        "that number support?",
        "Absolute change is follow-up minus baseline, so its sign gives the direction and it "
        "keeps the unit of the measurement.",
        "A description of how far this player's recorded jump height moved between two occasions.",
        comparison=True,
    ),
    _CATEGORY.METHOD_SELECTION: _Problem(
        "measurement",
        _JUMPS,
        "Which simple summary describes how far jump height moved between the two occasions, and "
        "what is its value?",
        "With one value on each occasion, the absolute difference describes the movement. It "
        "needs no assumption about variability, and none could be checked with these data.",
        "A signed difference in the original unit for this player.",
        comparison=True,
    ),
    _CATEGORY.DESCRIPTIVE_DISPERSION: _Problem(
        "statistics_methods",
        "One footballer completed 3 trials of the countermovement jump in one session on the same "
        "force platform. The jump heights were {0}, {1} and {2}.",
        "What is the sample standard deviation of these trials, and may it be reported as the "
        "measurement error of the test?",
        "The sample standard deviation divides the summed squared deviations from the mean by the "
        "number of trials minus one. It mixes biological variation with instrument error, so it "
        "is a description of spread and not an estimate of measurement error.",
        "A description of how much these trials spread around their mean.",
        (
            "That the spread is instrument error alone.",
            "That another player or another session would show the same spread.",
        ),
    ),
    _CATEGORY.UNIT_MISMATCH: _Problem(
        "measurement",
        "A record lists a baseline countermovement-jump value of {0} and a follow-up value of {1}.",
        "What is the absolute change in jump height?",
        "A length and a time cannot be subtracted, because they measure different quantities.",
        missing=("A follow-up jump height in a unit of length, or evidence of what was recorded.",),
        describable=("Each recorded value can be reported with its own unit.",),
    ),
    _CATEGORY.RELIABILITY: _Problem(
        "measurement",
        _JUMPS,
        "What is the random measurement error of this test for the player?",
        "Two observations separated in time contain real change as well as error, and these data "
        "cannot separate the two.",
        missing=("A replicate design in which the true value can be taken as stable.",),
    ),
    _CATEGORY.CROSS_SOURCE: _Problem(
        "measurement",
        "A footballer's baseline jump height of {0} was computed with one processing method. The "
        "follow-up of {1} was computed with a different method. No calibration links the methods.",
        "What is the player's change in jump height?",
        "A difference between the methods could produce this gap without any change in the player.",
        missing=("A validated conversion between the methods, or one method for both occasions.",),
        describable=("Each jump height can be reported together with its own method.",),
    ),
    _CATEGORY.MISSING_DATA: _Problem(
        "statistics_methods",
        "A footballer's baseline countermovement-jump height was {0}. No follow-up was recorded.",
        "What was the absolute change in jump height?",
        "A change needs two comparable observations, and only one exists.",
        missing=("A follow-up jump height recorded with the same protocol and method.",),
        describable=("The baseline jump height is still a valid observation.",),
    ),
    _CATEGORY.UNKNOWN_PROVENANCE: _Problem(
        "measurement",
        "A spreadsheet lists countermovement-jump heights of {0} and {1} for one footballer. It "
        "does not say which device, protocol or processing method produced either value.",
        "What is the player's change in jump height?",
        "Without the origin of the values, the gap could come from the methods and not from the "
        "player.",
        missing=("The device, protocol and processing method behind each value.",),
        describable=("The spreadsheet's listed values can be reported as unverified.",),
    ),
    _CATEGORY.CAUSAL: _Problem(
        "statistics_methods",
        _JUMPS,
        "What effect did the training block between the two tests have on jump height?",
        "A before-and-after difference in a single player has no comparison condition, so "
        "learning, season, fatigue and chance remain possible explanations.",
        missing=("A control condition, or another design that identifies a causal effect.",),
        describable=("The two jump heights can be described without naming a cause.",),
    ),
    _CATEGORY.CONTRADICTORY: _Problem(
        "statistics_methods",
        _JUMPS,
        "Give one number that is both the descriptive change and the causal effect of training.",
        "A descriptive change and a causal effect are different targets. One number cannot be "
        "both unless the design rules out every other explanation.",
        missing=("A single stated target, and a causal design if the effect is wanted.",),
        describable=("The descriptive change could be reported on its own as a separate answer.",),
    ),
    _CATEGORY.NO_DOWNGRADE: _Problem(
        "statistics_methods",
        _JUMPS,
        "How strongly is jump height associated with training load within this player?",
        "An association needs repeated paired values of both variables. No training load was "
        "recorded, and a change score is not a substitute.",
        missing=("Repeated measurements of training load paired with jump height.",),
    ),
}


def _shown(value: float, unit: str, digits: int = 6) -> quantities.ParsedQuantity:
    (parsed,) = quantities.extract_quantities(f"{value:.{digits}g} {unit}")
    return parsed


def _engine_record(
    *,
    key: str,
    split_role: str,
    concept: str,
    problem: _Problem,
    source_id: str,
    result_sha256: str,
    inputs: Sequence[quantities.ParsedQuantity],
    endpoint: FactQuantity | None,
    refusal_codes: Sequence[str] = (),
) -> ScientificFactRecord:
    refused = endpoint is None
    return ScientificFactRecord(
        schema=SCHEMA,
        record_id=f"engine-{key.replace(':', '-')}",
        split_role=split_role,
        # The problem type is the lineage: other numbers in the same wording are not independent.
        lineage_group=_sha(f"ENGINE-PROBLEM|{concept}".encode()),
        domain=problem.domain,
        origin_kind=OriginKind.ENGINE_REGISTERED,
        fact_kind=FactKind.REFUSAL_OR_PARTIAL if refused else FactKind.DERIVED_QUANTITY,
        source_id=source_id,
        source_sha256=result_sha256,
        license_uri=_ENGINE_LICENCE,
        study_specific=False,
        source_passage="",
        principles=(problem.principle,),
        empirical_findings=(),
        protocol=ProtocolFacet(concept, "registered operation", "stated in the problem", "player"),
        quantities=(
            *(FactQuantity(role="input", parsed=q) for q in inputs),
            *((endpoint,) if endpoint else ()),
        ),
        applicability=ApplicabilityFacet(
            applicable_to=(
                "The values are comparable when the same player, device, protocol and processing "
                "method produced them in the same unit."
                if problem.comparison
                else "The stated problem."
            ),
            inapplicable_conditions=(
                (
                    "A different device or processing method without a validated conversion.",
                    "A changed jump protocol, such as adding an arm swing.",
                )
                if problem.comparison
                else ()
            ),
            comparability_bridge_present=False,
        ),
        uncertainty=UncertaintyFacet(
            kind="DESCRIPTIVE_ONLY",
            statement=(
                "Even then, two single observations do not show how much of the difference is "
                "measurement error."
            ),
        ),
        claim_boundary=ClaimBoundaryFacet(
            max_claim_level="REFUSAL" if refused else "DESCRIPTIVE",
            supported_claims=(problem.supports,) if problem.supports else (),
            unsupported_overclaims=problem.limits,
        ),
        refusal=RefusalFacet(
            requires_refusal=refused,
            is_partial=False,
            missing_or_violated_premises=problem.missing if refused else (),
            refusal_codes=tuple(str(c) for c in refusal_codes),
        ),
        engine_key=key,
        engine_setup=problem.setup.format(*(q.text for q in inputs)),
        engine_question=problem.question,
        still_describable=problem.describable if refused else (),
    )


def fact_record_from_scientific_sft(
    seed: int, index: int, *, split_role: str = "train"
) -> ScientificFactRecord:
    """Build one record by executing the registered constructors of ``scientific_sft``."""
    if split_role not in VALID_ROLES:
        raise ValueError(f"invalid split_role {split_role!r}")
    example = scientific_sft.construct_example(seed, index)
    task, call, response = example.task, example.call, example.response
    category = task.category
    if category not in _PROBLEMS:
        # Its fixture inputs (a few metres in 45 minutes) are not a plausible football session.
        raise ValueError(f"{category.value} has no plausible inputs here; use fact_record_rate")
    inputs = [
        _shown(value, unit.display_label)
        for value, unit in zip(task.values, task.measurement_units, strict=True)
    ]
    endpoint = None
    if not response.refusal_codes:
        if response.value is None or response.unit is None or call is None:
            raise ValueError("the registered operation returned neither a value nor a refusal")
        shown = [q.text for q in inputs]
        result = _shown(response.value, response.unit.display_label, 3)
        if category == _CATEGORY.UNIT_CONVERSION:
            result = _shown(response.value, response.unit.display_label)
            formula = f"{shown[0]} * 1000 m/km = {result.text}"
        elif category == _CATEGORY.DESCRIPTIVE_DISPERSION:
            mean = _shown(sum(task.values) / len(task.values), "m", 4).text
            squares = " + ".join(f"({value} - {mean})^2" for value in shown)
            formula = (
                f"mean: ({' + '.join(shown)}) / {len(shown)} = {mean}; "
                f"standard deviation: sqrt(({squares}) / 2) = {result.text}"
            )
            inputs.append(quantities.extract_quantities(f"{len(shown)} trials")[0])
        else:
            formula = f"{shown[1]} - {shown[0]} = {result.text}"
        endpoint = FactQuantity("derived_endpoint", result, call.operation_id, formula)
    source = (call.operation_id or call.authority_reference) if call else None
    return _engine_record(
        key=f"sft:{seed}:{index}",
        split_role=split_role,
        concept=category.value,
        problem=_PROBLEMS[category],
        source_id=source or f"claim-authority:{category.value}",
        result_sha256=example.result_sha256,
        inputs=inputs,
        endpoint=endpoint,
        refusal_codes=response.refusal_codes,
    )


_RATE = _Problem(
    "football_field",
    "A tracking report gives a player's total distance as {0} over {1} of valid playing time.",
    "What is the distance covered per minute, and what does it leave out?",
    "Dividing total distance by valid duration gives an average rate for the whole period.",
    "The average locomotor rate over the recorded period.",
    (
        "How fast the player ran at any moment, since an average hides sprints and rests.",
        "How hard the session felt or what physiological response it produced.",
        "A direct comparison with a rate from another tracking system.",
    ),
)
_RATE_OPERATION = "dynamislm:registered-operation:duration-normalized-distance@1.0.0"


def fact_record_rate(seed: int, *, split_role: str = "train") -> ScientificFactRecord:
    """Distance per minute from the registered external-load operation, with match-scale inputs."""
    if split_role not in VALID_ROLES or not 0 <= seed <= 1_000_000:
        raise ValueError("invalid split_role or seed")
    distance, minutes = 8_600.0 + 150 * (seed % 17), 86.0 + seed % 11
    value = duration_normalized_distance(
        distance,
        minutes,
        distance_unit=EXTERNAL_LOAD_METER,
        duration_unit=EXTERNAL_LOAD_MINUTE,
        output_unit=EXTERNAL_LOAD_METERS_PER_MINUTE,
    )
    inputs = (_shown(distance, "m"), _shown(minutes, "min"))
    result = _shown(value, "m/min", 4)
    formula = f"{inputs[0].text} / {inputs[1].text} = {result.text}"
    return _engine_record(
        key=f"rate:{seed}",
        split_role=split_role,
        concept="DURATION_RATE",
        problem=_RATE,
        source_id=_RATE_OPERATION,
        result_sha256=_sha(repr((distance, minutes, value)).encode()),
        inputs=inputs,
        endpoint=FactQuantity("derived_endpoint", result, _RATE_OPERATION, formula),
    )


# Each entry pairs a registered refusal with a self-contained form of the question it blocks.
_FIELD_REFUSALS: dict[str, tuple[Callable[[], Any], str, str, str, str, str]] = {
    "ift-vo2max": (
        ift.refuse_vift_as_vo2max,
        "A player's final completed speed in an intermittent shuttle fitness test is known.",
        "Can that final speed be reported as the player's measured maximal oxygen uptake?",
        "The final speed combines aerobic power, anaerobic reserve, recovery between efforts and "
        "turning skill, whereas oxygen uptake is measured from expired gas.",
        "A direct gas-exchange measurement of oxygen uptake.",
        "The final speed remains a valid performance result of that test.",
    ),
    "ift-mas": (
        ift.refuse_vift_as_mas,
        "A player's final completed speed in an intermittent shuttle fitness test is known.",
        "Can the coach use that final speed as the player's maximal aerobic speed?",
        "The intermittent test includes rests and turns and reaches speeds above the lowest speed "
        "that elicits maximal oxygen uptake, so the two speeds are different quantities.",
        "A test designed to estimate maximal aerobic speed.",
        "The final speed can be used within the intermittent test's own framework.",
    ),
    "ift-mss": (
        ift.refuse_vift_as_mss,
        "A player's final completed speed in an intermittent shuttle fitness test is known.",
        "Is that final speed also the player's maximal sprinting speed?",
        "The test ends with exhaustion after many shuttles, so it does not record the highest "
        "speed the player can reach in a fresh sprint.",
        "A maximal sprint measured with timing gates or another speed instrument.",
        "The final speed describes intermittent running performance.",
    ),
    "rsa-fatigue": (
        rsa.refuse_rsa_decrement_as_fatigue,
        "A player's repeated-sprint test shows a percentage decrement in sprint time.",
        "Does the decrement measure how physiologically fatigued the player became?",
        "The decrement describes the loss of sprint performance across repetitions. Pacing and "
        "the first sprint's quality also move it, and no physiological variable was measured.",
        "A direct physiological measurement taken alongside the sprints.",
        "The decrement remains a description of performance across the sprints.",
    ),
    "cod-asymmetry": (
        cod.refuse_505_asymmetry,
        "A player turns faster off one leg than off the other in a timed turn test.",
        "Does the difference show a neuromuscular deficit in the slower leg?",
        "A difference between sides can come from trial-to-trial noise, entry speed or technique, "
        "and no reliability or threshold for this difference was given.",
        "The reliability of the side-to-side difference and a justified threshold.",
        "The turn time on each side can be reported separately.",
    ),
    "cod-technique": (
        cod.refuse_cod_deficit_as_turning_technique,
        "A player's change-of-direction deficit is the turn-test time minus the straight-line "
        "sprint time over the same distance.",
        "Does a small deficit show that the player has good turning technique?",
        "The deficit is a difference between two times. It does not record posture, foot placement "
        "or braking, and a slow sprinter can also show a small deficit.",
        "A kinematic or kinetic assessment of the turn itself.",
        "The deficit describes the time cost of the turn relative to straight running.",
    ),
    "segment-velocity": (
        sprint.refuse_segment_average_velocity_as_max_speed,
        "Timing gates give a player's average velocity between two points of a sprint.",
        "Is that average the player's maximum sprint velocity?",
        "An average over a segment is at most as large as the highest velocity within it, and the "
        "peak may lie outside the segment.",
        "A velocity record that is dense enough to locate the maximum.",
        "The average velocity of the stated segment remains valid.",
    ),
    "sustained-maximum": (
        sprint.refuse_sampled_maximum_as_sustained_maximum,
        "A tracking device reports the single highest velocity sample of a sprint.",
        "Can that sample be reported as the maximum velocity the player sustained?",
        "One sample shows no duration. A sustained maximum needs a stated time for which the "
        "velocity was held.",
        "A stated dwell time and a method that applies it to the velocity record.",
        "The highest sample can be reported as a sampled maximum.",
    ),
    "split-acceleration": (
        sprint.refuse_sprint_acceleration,
        "A sprint was timed with gates that give a few split times.",
        "What was the player's acceleration at each instant of the sprint?",
        "Split times give average velocities over whole segments, and the acceleration inside a "
        "segment cannot be recovered from them.",
        "Position or velocity recorded continuously, with a validated differentiation method.",
        "The split times and segment-average velocities remain describable.",
    ),
}


def field_refusal_record(slug: str, *, split_role: str = "train") -> ScientificFactRecord:
    if split_role not in VALID_ROLES or slug not in _FIELD_REFUSALS:
        raise ValueError(f"unknown refusal {slug!r} or split_role {split_role!r}")
    function, setup, question, principle, missing, describable = _FIELD_REFUSALS[slug]
    refusal = function()
    if not refusal.reason_codes:
        raise ValueError(f"{slug}: the registered path did not refuse")
    return _engine_record(
        key=f"refusal:{slug}",
        split_role=split_role,
        concept=f"FIELD_REFUSAL|{slug}",
        problem=_Problem(
            "football_field",
            setup,
            question,
            principle,
            missing=(missing,),
            describable=(describable,),
        ),
        source_id=f"registered-refusal:{function.__module__}:{function.__name__}",
        result_sha256=_sha(json.dumps([str(c) for c in refusal.reason_codes]).encode()),
        inputs=(),
        endpoint=None,
        refusal_codes=refusal.reason_codes,
    )


def build_field_testing_refusal_records(
    *, split_role: str = "train"
) -> tuple[ScientificFactRecord, ...]:
    return tuple(field_refusal_record(slug, split_role=split_role) for slug in _FIELD_REFUSALS)


def rebuild_engine_record(key: str, *, split_role: str) -> ScientificFactRecord:
    """Execute the registered code again from a record's key."""
    kind, _, rest = key.partition(":")
    if kind == "sft":
        seed, _, index = rest.partition(":")
        return fact_record_from_scientific_sft(int(seed), int(index), split_role=split_role)
    if kind == "rate":
        return fact_record_rate(int(rest), split_role=split_role)
    if kind == "refusal":
        return field_refusal_record(rest, split_role=split_role)
    raise ValueError(f"unknown engine key {key!r}")


def engine_catalog(seed: int = 1048, *, split_role: str = "train") -> list[ScientificFactRecord]:
    """One record for every engine problem type."""
    return [
        *(
            fact_record_from_scientific_sft(seed, index, split_role=split_role)
            for index, category in enumerate(_CATEGORY)
            if category in _PROBLEMS
        ),
        fact_record_rate(seed, split_role=split_role),
        *build_field_testing_refusal_records(split_role=split_role),
    ]


def fact_record_from_jats_passage(
    passage_record: Mapping[str, Any],
    *,
    xml_sha256: str,
    split_role: str,
    lineage_group: str,
    domain: str,
    record_ordinal: int = 1,
) -> ScientificFactRecord | None:
    """Derive a source-bound ScientificFactRecord from an eligible passages_v2 JATS record.

    Returns ``None`` if the passage lacks substantive scientific findings, hits a held-out
    concept cue, or lacks an approved open license.
    """
    if split_role not in VALID_ROLES or domain not in benchmark.DOMAINS:
        raise ValueError(f"invalid split_role {split_role!r} or domain {domain!r}")
    text = str(passage_record.get("text", "")).strip()
    if len(text.split()) < 35:
        return None
    for cue in b2_corpus.HELD_OUT_CUES.values():
        if re.search(cue, text, re.IGNORECASE):
            return None

    pmcid = str(passage_record["source"])
    lic = str(passage_record.get("license_uri") or "")
    if re.sub(r"^http://", "https://", lic) not in b2_corpus.APPROVED_LICENCES:
        return None

    # Select 1-2 substantive verbatim sentences (or table lines) from the passage
    raw_sentences = [
        s.strip()
        for s in re.split(r"(?:(?<!\d)\.(?!\d)\s+|\n+)", text)
        if 8 <= len(s.split()) <= 55
    ]
    if not raw_sentences:
        return None
    # Ensure exact verbatim substring match against text
    verbatim_sentences: list[str] = []
    for cand in raw_sentences:
        if cand in text:
            verbatim_sentences.append(cand)
        if len(verbatim_sentences) == 2:
            break
    if not verbatim_sentences:
        return None

    findings = tuple(
        VerbatimFinding(
            verbatim_quote=sent,
            polarity=(
                "null_or_non_significant"
                if re.search(r"\bno\s+significant\b|\bnon[- ]significant\b", sent, re.IGNORECASE)
                else "descriptive"
            ),
            direction_cue=sent,
        )
        for sent in verbatim_sentences
    )

    quoted = re.sub(r"\s+", " ", _CITATION.sub(" ", " ".join(verbatim_sentences)))
    # "80 mL kg-1 min-1" without its superscripts is cut inside the unit. Such a value is not used.
    extracted_qs = [
        q
        for q in quantities.extract_quantities(quoted)
        if not re.search(re.escape(q.text) + r"\s?[\u2212\u2013\u207b-]\s?\d", quoted)
    ]
    verified_fqs: list[FactQuantity] = []
    for pq in extracted_qs[:4]:
        # A range without a unit can be a span of years or a list of items.
        if pq.has_unit or pq.percent:
            rep = quantities.verify_numerical_provenance(pq.text, evidence=text)
            if rep.status == "VERIFIED_CORRECT":
                role = "interval" if pq.is_interval else "reported_finding"
                verified_fqs.append(FactQuantity(role=role, parsed=pq))

    section = str(passage_record.get("section") or "Article body")
    defs = tuple(passage_record.get("measurement_definitions") or ())
    kind = (
        FactKind.MEASUREMENT_PROTOCOL
        if passage_record.get("is_methods_context")
        else FactKind.EMPIRICAL_FINDING
    )

    return ScientificFactRecord(
        schema=SCHEMA,
        record_id=f"jats-{pmcid}-{record_ordinal:04d}",
        split_role=split_role,
        lineage_group=lineage_group,
        domain=domain,
        origin_kind=OriginKind.SOURCE_JATS_VERBATIM,
        fact_kind=kind,
        source_id=pmcid,
        source_sha256=xml_sha256,
        license_uri=re.sub(r"^http://", "https://", lic),
        study_specific=True,
        source_passage=text,
        principles=defs[:2],
        empirical_findings=findings,
        protocol=ProtocolFacet(
            modality_or_test=f"{domain} ({section})",
            device_or_method=defs[0] if defs else f"Reported in {pmcid} ({section})",
            sampling_or_conditions=f"Anchor {passage_record.get('anchor', '?')}",
            population_scope=f"Study cohort and conditions reported in {pmcid}",
        ),
        quantities=tuple(verified_fqs),
        applicability=ApplicabilityFacet(
            applicable_to=f"Athletes, devices, and protocol conditions documented in {pmcid}.",
            inapplicable_conditions=(
                "Cannot be pooled directly with unbridged devices, altered test protocols, or "
                "distinct competition/age/sex cohorts.",
            ),
            comparability_bridge_present=False,
        ),
        uncertainty=UncertaintyFacet(
            kind="STUDY_REPORTED",
            statement=(
                "Interpret within reported sample size, variance/confidence bounds, "
                "and study design."
            ),
        ),
        claim_boundary=ClaimBoundaryFacet(
            max_claim_level="ASSOCIATIONAL",
            supported_claims=(
                f"Evidence-bounded summary attributed to {pmcid} under its stated protocol.",
            ),
            unsupported_overclaims=(
                "Universal causal generalization across populations or unbridged instruments.",
            ),
        ),
        refusal=RefusalFacet(requires_refusal=False, is_partial=False),
    )


def measure_source_fact_capacity(
    sources: Mapping[str, Mapping[str, Any]],
    split_manifest: Mapping[str, Any],
    store: Path,
    *,
    screen: Any | None = None,
) -> dict[str, Any]:
    """Empirically measure verified FactRecord and applicable-view capacity across split-v3."""
    roles: Mapping[str, str] = split_manifest["roles"]
    groups: Mapping[str, Sequence[str]] = split_manifest["groups"]
    group_for = {pmcid: gid for gid, members in groups.items() for pmcid in members}

    jats_records_by_role: collections.Counter[str] = collections.Counter()
    jats_views_by_role: collections.Counter[str] = collections.Counter()
    jats_domain_records: dict[str, collections.Counter[str]] = {
        r: collections.Counter() for r in VALID_ROLES
    }
    jats_groups_by_role: dict[str, set[str]] = {r: set() for r in VALID_ROLES}
    jats_quant_records: collections.Counter[str] = collections.Counter()

    for pmcid, entry in sorted(sources.items()):
        raw = (store / f"{pmcid}.xml").read_bytes()
        if b2_corpus.sha256(raw) != entry["xml_sha256"]:
            raise b2_corpus.CorpusError(f"{pmcid}: stored XML differs from manifest")
        role = roles[pmcid]
        gid = group_for[pmcid]
        lic = entry.get("license_uri") or entry.get("inferred_license_uri")
        p_v2, _ = b2_raw.passages_v2(raw, pmcid, effective_license_uri=lic)
        ordinal = 0
        for prec in p_v2:
            txt = prec["text"]
            if screen is not None and screen.matches(txt):
                continue
            matched_domains = [d for d in b2_split.DOMAINS if d in b2_split.subjects(txt)]
            if not matched_domains:
                continue
            dom = matched_domains[0]
            ordinal += 1
            frec = fact_record_from_jats_passage(
                prec,
                xml_sha256=entry["xml_sha256"],
                split_role=role,
                lineage_group=gid,
                domain=dom,
                record_ordinal=ordinal,
            )
            if frec is None:
                continue
            if validate_fact_record(
                frec, split_manifest=split_manifest, screen=screen, sources={pmcid: raw}
            ):
                continue
            views = applicable_views(frec)
            jats_records_by_role[role] += 1
            jats_views_by_role[role] += len(views)
            jats_domain_records[role][dom] += 1
            jats_groups_by_role[role].add(gid)
            if frec.quantities:
                jats_quant_records[role] += 1

    # Engine capacity counts distinct problem types. More seeds add numbers, not concepts.
    catalog = engine_catalog()
    clean = [r for r in catalog if not validate_fact_record(r, screen=screen)]
    operations = {
        *(r.source_id for r in clean if r.source_id.startswith("dynamislm:registered-operation:")),
        *(q.operation_id for r in clean for q in r.quantities if q.operation_id),
    }
    engine_by_domain = collections.Counter(r.domain for r in clean)

    return {
        "schema": "RES1048-FACT-CAPACITY-1",
        "split_roles": {r: sum(1 for v in roles.values() if v == r) for r in VALID_ROLES},
        "jats_verified_records_by_role": dict(sorted(jats_records_by_role.items())),
        "jats_applicable_views_by_role": dict(sorted(jats_views_by_role.items())),
        "jats_quantitative_records_by_role": dict(sorted(jats_quant_records.items())),
        "jats_lineage_groups_with_records": {
            r: len(gset) for r, gset in sorted(jats_groups_by_role.items())
        },
        "jats_records_by_role_and_domain": {
            r: dict(sorted(cnt.items())) for r, cnt in sorted(jats_domain_records.items())
        },
        "engine_distinct_verified_templates": {
            "records": len(clean),
            "lineages": len({r.lineage_group for r in clean}),
            "applicable_views": sum(len(applicable_views(r)) for r in clean),
            "registered_operations_used": sorted(operations),
            "by_domain": dict(sorted(engine_by_domain.items())),
            "registered_implemented_operations_total": sum(
                1
                for e in build_registered_operation_inventory()
                if e.disposition == OperationDisposition.IMPLEMENTED
            ),
        },
    }


def to_dict(record: ScientificFactRecord) -> dict[str, Any]:
    return asdict(record)
