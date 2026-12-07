"""Fresh fictional scalar readings bound through the deployed longitudinal source models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache

from scripts.research_scenarios import SyntheticScenario

import dynamislm as d
from dynamislm.population import (
    CanonicalSourceDecision,
    ReuseStatus,
    SubgroupSeparability,
    qualify_canonical_source,
)
from dynamislm.provenance import LineageRelation

START = datetime(2027, 1, 5, 9, tzinfo=UTC)
VERSION = "SYNTHETIC-RES833-V4"
POPULATION = "Fictional elite men's senior first-team top-division professional football"


@dataclass(frozen=True)
class Measurement:
    label: str
    unit: str
    protocol: str
    device: str
    min_value: float
    max_value: float


MEASUREMENTS = {
    "jump-height": Measurement("countermovement jump height", "m", "cmj", "plate", 0.27, 0.60),
    "sprint-time": Measurement("10 m sprint time", "s", "sprint", "gates", 1.57, 2.10),
    "peak-force": Measurement("isometric pull peak force", "N", "pull", "cell", 1150, 3250),
    "throw-distance": Measurement("medicine-ball throw distance", "m", "throw", "tape", 3.5, 9.8),
    "ankle-angle": Measurement("ankle dorsiflexion angle", "deg", "ankle", "gauge", 22, 48),
    "body-mass": Measurement("body mass", "kg", "weigh", "scale", 60, 96),
}
UNITS = {"m", "cm", "s", "ms", "N", "kN", "deg", "rad", "kg", "g"}


@dataclass(frozen=True)
class Reading:
    day: int
    measurement: str
    value: float
    unit: str | None = None
    protocol: str | None = None
    device: str | None = None
    source: str = "primary"
    protocol_unreported: bool = False


def display_date(day: int) -> str:
    return (START + timedelta(days=day)).date().isoformat()


@cache
def ref(kind: str, key: str) -> d.RegistryReference:
    return d.RegistryReference(d.ScientificIdentifier("syn", kind, key, "4"), key)


SEASON = d.SeasonIdentity(ref("season", "v4-fictional-series").identifier, "Synthetic V4 series")
TEAM = d.TeamIdentity(
    d.InstanceIdentifier("team", "synthetic-res833-first-team"),
    d.SquadLevel.FIRST_TEAM,
    d.TeamKind.CLUB_SQUAD,
    display_label="Fictional professional first team",
)


@cache
def source_decision(name: str) -> CanonicalSourceDecision:
    dimensions = (
        (d.PopulationDimension.SEX, d.Sex.MALE),
        (d.PopulationDimension.AGE_CLASS, d.AgeClass.SENIOR),
        (d.PopulationDimension.SPORT, d.Sport.ASSOCIATION_FOOTBALL),
        (d.PopulationDimension.PROFESSIONAL_STATUS, d.ProfessionalStatus.PROFESSIONAL),
        (d.PopulationDimension.SQUAD_LEVEL, d.SquadLevel.FIRST_TEAM),
        (d.PopulationDimension.COMPETITION_TIER, d.CompetitionTier.TOP_DOMESTIC_DIVISION),
    )
    population = d.PopulationIdentity(
        sex=d.Sex.MALE,
        age_class=d.AgeClass.SENIOR,
        sport=d.Sport.ASSOCIATION_FOOTBALL,
        professional_status=d.ProfessionalStatus.PROFESSIONAL,
        squad_level=d.SquadLevel.FIRST_TEAM,
        competition_tier=d.CompetitionTier.TOP_DOMESTIC_DIVISION,
        season=SEASON,
        evidence_bindings=tuple(
            d.PopulationEvidenceBinding(dim, value, ref("evidence", dim.value))
            for dim, value in dimensions
        ),
    )
    source = d.CanonicalSource(
        source_id=ref("source", name),
        source_revision=VERSION,
        population=population,
        cohort_scope=d.CohortScope(
            d.CohortScopeType.WHOLE_COHORT, SubgroupSeparability.EXACT_TARGET_COHORT
        ),
        data_origin=d.SourceDataOrigin.SYNTHETIC,
        data_granularity=d.DataGranularity.ATHLETE_LEVEL,
        license_reuse=d.LicenseReuseMetadata(ReuseStatus.UNKNOWN),
    )
    return qualify_canonical_source(source)


def make_entry(
    key: str, row: Reading, index: int, athlete: d.AthleteIdentity, session: d.TestingSession
) -> d.LongitudinalObservationEntry:
    def instance(kind: str) -> d.InstanceIdentifier:
        return d.InstanceIdentifier(kind, f"{key}-{index}")

    metric = MEASUREMENTS[row.measurement]
    unit = row.unit or metric.unit
    if unit not in UNITS:
        raise ValueError(f"Unregistered synthetic unit {unit}")
    protocol = row.protocol or metric.protocol
    device = ref("device", row.device or metric.device)
    method = ref("processing-method", "reported-scalar" if row.protocol_unreported else protocol)
    artifact_id, obs_id = instance("artifact"), instance("observation")
    digest = d.canonical_hash(
        (
            key,
            index,
            row.day,
            row.measurement,
            row.value,
            unit,
            protocol,
            device.stable_id,
            row.source,
            row.protocol_unreported,
        )
    )
    artifact = d.SourceArtifact(artifact_id, digest, "application/synthetic")
    acq = d.AcquisitionRecord(instance("acquisition"), device, artifact_id, sensor_channel=VERSION)
    run = d.ProcessingRun(instance("processing-run"), (artifact_id,), method, (), VERSION, obs_id)
    context = d.ObservationContext(
        context_id=instance("context"),
        athlete_id=athlete.athlete_id,
        session_id=session.session_id,
        test_instance_id=d.InstanceIdentifier("test-instance", f"{key}-{row.day}"),
        trial_id=instance("trial"),
        observed_at=session.start_at + timedelta(minutes=index + 1),
        population_context=POPULATION,
    )
    identity = d.MeasurementIdentity(
        identity_id=ref("measurement-identity", row.measurement).identifier,
        semantic=d.SemanticIdentity(
            construct=ref("construct", row.measurement),
            test_family=ref("test-family", metric.protocol),
            protocol=None if row.protocol_unreported else ref("protocol", protocol),
            measurand=ref("measurand", row.measurement),
            metric_definition=ref("metric", row.measurement),
        ),
        acquisition=d.AcquisitionIdentity(
            device=device, raw_artifact=artifact_id, sensor_channel=VERSION
        ),
        processing=d.ProcessingIdentity(),
        version=d.VersionIdentity(
            processing_method=method, method_registry_version="4.0.0", software_version=VERSION
        ),
    )
    observation = d.ScientificMeasurementObservation(
        observation_id=obs_id,
        context=context,
        identity=identity,
        result=d.MeasurementResult(
            result_id=instance("result"),
            value=d.ScalarValue(row.value),
            unit=d.UnitReference(ref("unit", unit.lower()).identifier, unit),
            classification=d.ScientificClassification(d.ValueOrigin.SOURCE_REPORTED, ()),
        ),
        provenance=d.Provenance(
            provenance_id=instance("provenance"),
            source_artifacts=(artifact,),
            acquisitions=(acq,),
            processing_runs=(run,),
            lineage_edges=(
                d.LineageEdge(
                    artifact_id.qualified, acq.acquisition_id.qualified, LineageRelation.ACQUIRED_AS
                ),
                d.LineageEdge(
                    acq.acquisition_id.qualified,
                    run.processing_run_id.qualified,
                    LineageRelation.PROCESSED_AS,
                ),
                d.LineageEdge(
                    run.processing_run_id.qualified, obs_id.qualified, LineageRelation.PRODUCED
                ),
            ),
        ),
    )
    world = d.FootballWorldContext(
        context_id=instance("football-world-context"),
        athlete=athlete,
        team=TEAM,
        season=SEASON,
        session=session,
        observation_context_id=context.context_id,
    )
    binding = d.SourceArtifactQualificationBinding.from_decision(
        source_decision(row.source), (artifact_id,)
    )
    return d.build_longitudinal_observation_entry(observation, world, (binding,))


def build_scenario(key: str, rows: tuple[Reading, ...]) -> SyntheticScenario:
    days = sorted({row.day for row in rows})
    if not days:
        return SyntheticScenario(key, None, ())
    if days[0] < 0 or tuple(row.day for row in rows) != tuple(sorted(row.day for row in rows)):
        raise ValueError("Synthetic readings must be supplied in chronological order")
    athlete = d.AthleteIdentity(d.InstanceIdentifier("athlete", key), "Fictional athlete")
    time_of_day = timedelta(minutes=int(d.canonical_hash(key)[-8:], 16) % 55)
    sessions = {
        day: d.TestingSession(
            session_id=d.InstanceIdentifier("session", f"{key}-{day}"),
            team=TEAM,
            season=SEASON,
            start_at=START + timedelta(days=day) + time_of_day,
            end_at=START + timedelta(days=day, hours=2) + time_of_day,
        )
        for day in days
    }
    entries = tuple(
        make_entry(key, row, i, athlete, sessions[row.day]) for i, row in enumerate(rows)
    )
    record = d.build_longitudinal_record(
        athlete, entries, d.LongitudinalRecordOrigin.SYNTHETIC_DETERMINISTIC
    )
    scope = (
        d.MultiSourceAnalysisScope.WITHIN_SEASON
        if len(days) > 1
        else d.MultiSourceAnalysisScope.SAME_SESSION
    )
    source = d.build_multi_source_analysis_input(athlete, entries, scope) if len(rows) > 1 else None
    if record.entries != entries or (source is not None and source.entries != entries):
        raise ValueError("Canonical source order differs from synthetic reading order")
    return SyntheticScenario(key, source, (record,))
