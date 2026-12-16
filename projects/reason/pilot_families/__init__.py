"""Pilot curriculum families, in domain priority order."""

from __future__ import annotations

from projects.reason.pilot_curriculum import FamilySpec
from projects.reason.pilot_families import (
    compositional,
    d1_impulse,
    d2_ballistics,
    d3_dimensions,
    d4_calibration,
    d5_detectability,
    d6_identifiability,
    d7_comparability,
    d8_causal,
)

FAMILIES: tuple[FamilySpec, ...] = (
    *d1_impulse.FAMILIES,
    *d2_ballistics.FAMILIES,
    *d3_dimensions.FAMILIES,
    *d4_calibration.FAMILIES,
    *d5_detectability.FAMILIES,
    *d6_identifiability.FAMILIES,
    *d7_comparability.FAMILIES,
    *d8_causal.FAMILIES,
    *compositional.FAMILIES,
)
