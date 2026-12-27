"""Shared elite-football development environment and matched native baseline (RES-1084).

Reuses the sealed V2 scientific constitution, RES-59-64 ontology/population/longitudinal/external-
load contracts, RES-69-71 registered engines and qualification inventory, Action V3 admission,
Reason inference tools, Science evaluation/retention utilities, and Research Harness V2.
"""

from __future__ import annotations

from projects.football.cases import (
    Case,
    CounterfactualPair,
    audit_no_historical_overlap,
    build_cases,
)
from projects.football.comparison import (
    FOUNDATION,
    analyse,
    colab_proposal_charter,
    rehearsal_charter,
    run_cpu_rehearsal,
)
from projects.football.evidence import (
    EvidencePassage,
    EvidenceStore,
    RetrievedPassage,
    build_evidence_store,
    oracle_passages,
    retrieve,
)
from projects.football.inventory import build_inventory, render_inventory_markdown
from projects.football.world import FootballWorld, build_world

__all__ = [
    "FOUNDATION",
    "Case",
    "CounterfactualPair",
    "EvidencePassage",
    "EvidenceStore",
    "FootballWorld",
    "RetrievedPassage",
    "analyse",
    "audit_no_historical_overlap",
    "build_cases",
    "build_evidence_store",
    "build_inventory",
    "build_world",
    "colab_proposal_charter",
    "oracle_passages",
    "rehearsal_charter",
    "render_inventory_markdown",
    "retrieve",
    "run_cpu_rehearsal",
]
