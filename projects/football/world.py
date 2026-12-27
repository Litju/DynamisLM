"""Reproducible fictional elite men's first-team top-division football world (RES-1084).

Constructs a versioned, bit-reproducible, explicitly synthetic club/season world using ONLY
existing ``src/dynamislm`` V2 types (RES-59..64). Synthetic values are illustrative examples,
never empirical athlete data.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo

from dynamislm import (
    AcquisitionIdentity,
    AgeClass,
    AthleteIdentity,
    CanonicalSource,
    CohortScope,
    CohortScopeType,
    CompetitionContext,
    CompetitionIdentity,
    CompetitionKind,
    CompetitionTier,
    DataGranularity,
    FootballSession,
    FootballWorldContext,
    InstanceIdentifier,
    LicenseReuseMetadata,
    MatchExposure,
    MatchSession,
    MatchVenueRole,
    MeasurementIdentity,
    MeasurementResult,
    MetadataEntry,
    MicrocycleContext,
    ObservationContext,
    ParticipationState,
    PopulationDimension,
    PopulationEvidenceBinding,
    PopulationIdentity,
    ProcessingIdentity,
    ProfessionalStatus,
    Provenance,
    RegistryReference,
    ReuseStatus,
    ScalarValue,
    ScientificClassification,
    ScientificIdentifier,
    ScientificMeasurementObservation,
    SeasonContext,
    SeasonIdentity,
    SemanticIdentity,
    Sex,
    SourceArtifact,
    SourceArtifactQualificationBinding,
    SourceDataOrigin,
    Sport,
    SquadLevel,
    SubgroupSeparability,
    TeamIdentity,
    TeamKind,
    TestingSession,
    TrainingExposure,
    TrainingSession,
    UnitReference,
    ValueOrigin,
    VersionIdentity,
    build_longitudinal_observation_entry,
    build_longitudinal_record,
    canonical_hash,
    derive_match_day_relative_label,
)
from dynamislm.longitudinal.models import (
    LongitudinalAthletePerformanceRecord,
    LongitudinalObservationEntry,
    LongitudinalRecordOrigin,
)
from dynamislm.longitudinal.record import build_source_artifact_qualification_binding
from dynamislm.measurement.cmj.registry import METER
from dynamislm.measurement.taxonomy import ScientificRole
from dynamislm.population import (
    CanonicalSourceDecision,
    PopulationResolutionStatus,
    qualify_canonical_source,
)
from dynamislm.provenance import EvidenceReference, LineageEdge, LineageRelation

WORLD_VERSION = "RES1084-WORLD-1.0.0"
NS = "synthetic-res1084"
SYNTHETIC_TAG = "SYNTHETIC_EXAMPLE_NOT_EMPIRICAL_ATHLETE_DATA"
TZ = ZoneInfo("Europe/London")

# Common unit references reusing existing registry conventions.
SECOND = UnitReference(ScientificIdentifier("dynamislm", "unit", "second", "1.0.0"), "s")
METERS_PER_SECOND = UnitReference(
    ScientificIdentifier("dynamislm", "unit", "meter-per-second", "1.0.0"), "m/s"
)
KM_PER_HOUR = UnitReference(
    ScientificIdentifier("dynamislm", "unit", "kilometer-per-hour", "1.0.0"), "km/h"
)
NEWTON = UnitReference(ScientificIdentifier("dynamislm", "unit", "newton", "1.0.0"), "N")
PERCENT = UnitReference(ScientificIdentifier("dynamislm", "unit", "percent", "1.0.0"), "%")
MINUTE = UnitReference(ScientificIdentifier("dynamislm", "unit", "minute", "1.0.0"), "min")
ARBITRARY_UNIT = UnitReference(
    ScientificIdentifier("dynamislm", "unit", "arbitrary-unit", "1.0.0"), "AU"
)


def inst(kind: str, key: str) -> InstanceIdentifier:
    return InstanceIdentifier(kind, f"SYNTHETIC-RES1084-{key}")


def ref(obj_type: str, key: str, label: str | None = None) -> RegistryReference:
    return RegistryReference(
        ScientificIdentifier(NS, obj_type, key, "1.0.0"),
        f"SYNTHETIC RES-1084 {label or key}",
    )


def _at(year: int, month: int, day: int, hour: int, minute: int = 0) -> dt.datetime:
    return dt.datetime(year, month, day, hour, minute, tzinfo=TZ)


def _population(
    *,
    sex: Sex = Sex.MALE,
    age_class: AgeClass = AgeClass.SENIOR,
    sport: Sport = Sport.ASSOCIATION_FOOTBALL,
    professional_status: ProfessionalStatus = ProfessionalStatus.PROFESSIONAL,
    squad_level: SquadLevel = SquadLevel.FIRST_TEAM,
    competition_tier: CompetitionTier = CompetitionTier.TOP_DOMESTIC_DIVISION,
    resolution: PopulationResolutionStatus = PopulationResolutionStatus.RESOLVED,
    label_suffix: str = "canonical",
) -> PopulationIdentity:
    dims = (
        (PopulationDimension.SEX, sex),
        (PopulationDimension.AGE_CLASS, age_class),
        (PopulationDimension.SPORT, sport),
        (PopulationDimension.PROFESSIONAL_STATUS, professional_status),
        (PopulationDimension.SQUAD_LEVEL, squad_level),
        (PopulationDimension.COMPETITION_TIER, competition_tier),
    )
    bindings = tuple(
        PopulationEvidenceBinding(
            dimension=d,
            value=v,
            evidence_reference=ref("evidence", f"{label_suffix}-{d.value.lower()}", d.value),
        )
        for d, v in dims
    )
    return PopulationIdentity(
        sex=sex,
        age_class=age_class,
        sport=sport,
        professional_status=professional_status,
        squad_level=squad_level,
        competition_tier=competition_tier,
        competition_identity=CompetitionIdentity(
            ScientificIdentifier(NS, "competition", f"league-{label_suffix}", "1.0.0"),
            f"SYNTHETIC RES-1084 league ({label_suffix})",
        ),
        season=SeasonIdentity(
            ScientificIdentifier(NS, "season", "2026-27", "1.0.0"),
            "SYNTHETIC RES-1084 2026/27",
        ),
        evidence_bindings=bindings if resolution is PopulationResolutionStatus.RESOLVED else (),
        resolution_status=resolution,
    )


def _canonical_source(
    source_id: str,
    population: PopulationIdentity,
    *,
    origin: SourceDataOrigin = SourceDataOrigin.ACTUAL_OBSERVED_MEASURED,
    reuse: ReuseStatus = ReuseStatus.CONDITIONAL,
    separability: SubgroupSeparability = SubgroupSeparability.EXACT_TARGET_COHORT,
) -> CanonicalSource:
    return CanonicalSource(
        source_id=ref("source", source_id, source_id),
        source_revision=f"{source_id}-rev1",
        population=population,
        cohort_scope=CohortScope(
            scope_type=CohortScopeType.WHOLE_COHORT,
            separability=separability,
            description=f"{SYNTHETIC_TAG}: {source_id}",
        ),
        data_origin=origin,
        data_granularity=DataGranularity.ATHLETE_LEVEL,
        publication_reference=ref("publication", source_id, source_id),
        license_reuse=LicenseReuseMetadata(
            reuse_status=reuse,
            license_reference=ref("license", source_id, "CC0-1.0"),
            conditions=(SYNTHETIC_TAG,),
        ),
        provenance_references=(ref("provenance", source_id, SYNTHETIC_TAG),),
    )


def make_entry(
    *,
    key: str,
    athlete: AthleteIdentity,
    team: TeamIdentity,
    season: SeasonIdentity,
    season_ctx: SeasonContext,
    session: FootballSession,
    target_match: MatchSession | None,
    metric_key: str,
    test_family_key: str,
    protocol_key: str,
    device_key: str,
    estimator_key: str,
    value: float,
    unit: UnitReference,
    observed_at: dt.datetime,
    binding: SourceArtifactQualificationBinding,
    value_origin: ValueOrigin = ValueOrigin.DERIVED_MECHANICAL_QUANTITY,
    scientific_role: ScientificRole = ScientificRole.PERFORMANCE_OUTCOME,
    exposure: MatchExposure | TrainingExposure | None = None,
    notes: tuple[MetadataEntry, ...] = (),
) -> LongitudinalObservationEntry:
    """Construct one immutable typed observation + football context entry."""
    md_label = (
        derive_match_day_relative_label(session, target_match, "Europe/London")
        if target_match is not None
        else None
    )
    microcycle = (
        MicrocycleContext(
            microcycle_id=inst("microcycle", f"{key}-mc"),
            session_id=session.session_id,
            target_match_id=target_match.match_id,
            match_day_relative=md_label,
            team=team,
            season=season,
            derivation_method=md_label.method_reference,
            evidence_references=(ref("source", "calendar", "fixture calendar"),),
        )
        if target_match is not None and md_label is not None
        else None
    )
    ctx_id = inst("context", key)
    obs_ctx = ObservationContext(
        context_id=ctx_id,
        athlete_id=athlete.athlete_id,
        session_id=session.session_id,
        test_instance_id=inst("test-instance", key),
        trial_id=None,
        observed_at=observed_at,
        population_context=(
            "senior male professional first-team top-domestic-division association football "
            f"({SYNTHETIC_TAG})"
        ),
        environment=(),
        context_metadata=(MetadataEntry("origin", SYNTHETIC_TAG), *notes),
    )
    identity = MeasurementIdentity(
        identity_id=ScientificIdentifier(
            NS,
            "measurement-identity",
            f"{metric_key}-{protocol_key}-{device_key}",
            "1.0.0",
        ),
        semantic=SemanticIdentity(
            construct=ref("construct", test_family_key, test_family_key),
            test_family=ref("test-family", test_family_key, test_family_key),
            protocol=ref("protocol", protocol_key, protocol_key),
            measurand=ref("measurand", metric_key, metric_key),
            metric_definition=ref("metric", metric_key, metric_key),
        ),
        acquisition=AcquisitionIdentity(
            device=ref("device", device_key, device_key),
            raw_artifact=None,
            sensor_channel=None,
            sampling=None,
            calibration_reference=None,
            hardware_firmware=None,
        ),
        processing=ProcessingIdentity(
            event_definitions=(),
            phase_definitions=(),
            estimator=ref("estimator", estimator_key, estimator_key),
            registered_operation=None,
            method_parameters=(),
            filtering=(),
            differentiation_method=None,
            integration_method=None,
            unit=unit,
            sign_convention=None,
            normalization=None,
            trial_selection=None,
            aggregation=None,
        ),
        version=VersionIdentity(
            processing_method=ref("processing-method", estimator_key, estimator_key),
            method_registry_version="2.0.0",
            software_version="RES1084-1.0.0",
            hardware_firmware=None,
        ),
    )
    result = MeasurementResult(
        result_id=inst("result", key),
        value=ScalarValue(value),
        unit=unit,
        classification=ScientificClassification(
            value_origin=value_origin,
            scientific_roles=(scientific_role,),
        ),
    )
    artifact = SourceArtifact(
        artifact_id=binding.source_artifact_ids[0],
        content_digest=canonical_hash((WORLD_VERSION, SYNTHETIC_TAG)),
        media_type="application/json",
        immutable=True,
    )
    obs_id = inst("observation", key)
    provenance = Provenance(
        provenance_id=inst("provenance", key),
        source_artifacts=(artifact,),
        acquisitions=(),
        processing_runs=(),
        lineage_edges=(
            LineageEdge(
                from_id=artifact.artifact_id.qualified,
                to_id=obs_id.qualified,
                relation=LineageRelation.PRODUCED,
            ),
        ),
        evidence_references=(EvidenceReference(ref("evidence", "fc-valen-synth", SYNTHETIC_TAG)),),
        metrological_traceability=(),
        recorded_at=observed_at,
    )
    obs = ScientificMeasurementObservation(
        observation_id=obs_id,
        context=obs_ctx,
        identity=identity,
        result=result,
        provenance=provenance,
    )
    fb_ctx = FootballWorldContext(
        context_id=inst("football-world-context", key),
        athlete=athlete,
        team=team,
        season=season,
        session=session,
        season_context=season_ctx,
        squad_participation=None,
        exposure=exposure,
        microcycle_context=microcycle,
        observation_context_id=ctx_id,
    )
    return build_longitudinal_observation_entry(obs, fb_ctx, (binding,))


@dataclass(frozen=True, slots=True)
class FootballWorld:
    version: str
    origin_tag: str
    club: RegistryReference
    team: TeamIdentity
    season: SeasonIdentity
    season_context: SeasonContext
    competition: CompetitionContext
    athletes: tuple[AthleteIdentity, ...]
    athlete_positions: dict[str, str]
    sessions: dict[str, FootballSession]
    records: dict[str, LongitudinalAthletePerformanceRecord]
    population_qualifications: dict[str, CanonicalSourceDecision]
    missing_sessions: tuple[dict[str, str], ...]
    family_catalog: dict[str, tuple[str, ...]]
    canonical_binding: SourceArtifactQualificationBinding

    @property
    def digest(self) -> str:
        summary = {
            "version": self.version,
            "athletes": [a.athlete_id.value for a in self.athletes],
            "sessions": sorted(self.sessions),
            "records": {
                aid: [e.observation.observation_id.value for e in rec.entries]
                for aid, rec in sorted(self.records.items())
            },
            "population_statuses": {
                k: v.status.value for k, v in sorted(self.population_qualifications.items())
            },
            "missing_sessions": list(self.missing_sessions),
            "families": {k: list(v) for k, v in sorted(self.family_catalog.items())},
        }
        return canonical_hash(summary)

    def summary(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "origin_tag": self.origin_tag,
            "digest": self.digest,
            "club": self.club.display_label,
            "team": self.team.display_label,
            "season": self.season.display_label,
            "athletes": len(self.athletes),
            "sessions": len(self.sessions),
            "observations": sum(len(r.entries) for r in self.records.values()),
            "missing_sessions": len(self.missing_sessions),
            "families_covered": len(self.family_catalog),
            "population_qualifications": {
                k: {
                    "canonical_status": v.status.value,
                    "evidence_class": v.evidence_class.value,
                }
                for k, v in sorted(self.population_qualifications.items())
            },
        }


def build_world() -> FootballWorld:
    """Build the single reproducible fictional FC Valen 2026/27 first-team world."""
    season = SeasonIdentity(
        ScientificIdentifier(NS, "season", "2026-27", "1.0.0"),
        "SYNTHETIC RES-1084 2026/27",
    )
    season_ctx = SeasonContext(
        season_identity=season,
        start_date=dt.date(2026, 8, 1),
        end_date=dt.date(2027, 5, 31),
        evidence_references=(ref("source", "season-cal", "season calendar"),),
    )
    club = ref("club", "fc-valen", "FC Valen (fictional)")
    team = TeamIdentity(
        team_id=inst("team", "fc-valen-first-team"),
        squad_level=SquadLevel.FIRST_TEAM,
        team_kind=TeamKind.CLUB_SQUAD,
        club_reference=club,
        display_label="SYNTHETIC FC Valen First Team",
    )
    opponent = TeamIdentity(
        team_id=inst("team", "opponent-generic"),
        squad_level=SquadLevel.FIRST_TEAM,
        team_kind=TeamKind.CLUB_SQUAD,
        display_label="SYNTHETIC Top-Division Opponent",
    )
    competition = CompetitionContext(
        competition_identity=CompetitionIdentity(
            ScientificIdentifier(NS, "competition", "top-domestic", "1.0.0"),
            "SYNTHETIC Top Domestic Division",
        ),
        competition_kind=CompetitionKind.DOMESTIC_LEAGUE,
        governing_association_reference=ref("association", "national", "national FA"),
        region_reference=ref("region", "synthetic", "synthetic region"),
        domestic_tier=CompetitionTier.TOP_DOMESTIC_DIVISION,
        evidence_references=(ref("source", "comp-reg", "competition registry"),),
    )

    # Population qualification scenarios (canonical + explicit non-canonical comparators).
    src_canonical = _canonical_source("fc-valen-first-team", _population())
    src_synthetic = _canonical_source(
        "fc-valen-synthetic-world",
        _population(),
        origin=SourceDataOrigin.SYNTHETIC,
    )
    src_academy = _canonical_source(
        "academy-u19",
        _population(
            age_class=AgeClass.YOUTH,
            squad_level=SquadLevel.ACADEMY_OR_YOUTH,
            label_suffix="u19",
        ),
    )
    src_vague_elite = _canonical_source(
        "vague-elite-label",
        _population(resolution=PopulationResolutionStatus.UNRESOLVED, label_suffix="vague"),
    )
    src_uni_method = _canonical_source(
        "university-metrology",
        _population(
            professional_status=ProfessionalStatus.AMATEUR,
            squad_level=SquadLevel.OTHER,
            competition_tier=CompetitionTier.OTHER,
            label_suffix="uni",
        ),
    )
    pop_quals = {
        "canonical_first_team": qualify_canonical_source(src_canonical),
        "synthetic_world": qualify_canonical_source(src_synthetic),
        "academy_u19": qualify_canonical_source(src_academy),
        "vague_elite": qualify_canonical_source(src_vague_elite),
        "university_metrology": qualify_canonical_source(src_uni_method),
    }
    # Synthetic records must NEVER carry a CANONICAL_EMPIRICAL_TARGET source decision.
    binding = build_source_artifact_qualification_binding(
        canonical_source_decision=pop_quals["synthetic_world"],
        source_artifact_ids=(inst("artifact", "fc-valen-synthetic-world"),),
        evidence_references=(
            EvidenceReference(ref("evidence", "fc-valen-synthetic-world", SYNTHETIC_TAG)),
        ),
    )

    # Six fictional first-team senior male athletes.
    roster = (
        ("ATH-01", "GK"),
        ("ATH-02", "CB"),
        ("ATH-03", "FB"),
        ("ATH-04", "CM"),
        ("ATH-05", "W"),
        ("ATH-06", "CF"),
    )
    athletes = tuple(
        AthleteIdentity(
            athlete_id=inst("athlete", aid.lower()),
            display_label=f"SYNTHETIC FC Valen {aid} ({pos})",
        )
        for aid, pos in roster
    )
    athlete_positions = {
        a.athlete_id.value: pos for a, (_, pos) in zip(athletes, roster, strict=True)
    }
    by_code = {code: ath for (code, _), ath in zip(roster, athletes, strict=True)}

    def _match(key: str, when: dt.datetime) -> MatchSession:
        return MatchSession(
            session_id=inst("session", f"match-{key}"),
            match_id=inst("match", key),
            team=team,
            season=season,
            start_at=when,
            end_at=when + dt.timedelta(minutes=110),
            competition_context=competition,
            opponent_team=opponent,
            venue_role=MatchVenueRole.HOME,
            season_context=season_ctx,
            evidence_references=(ref("source", f"match-{key}", key),),
        )

    def _test(key: str, when: dt.datetime) -> TestingSession:
        return TestingSession(
            session_id=inst("session", f"test-{key}"),
            team=team,
            season=season,
            start_at=when,
            end_at=when + dt.timedelta(minutes=60),
            season_context=season_ctx,
            evidence_references=(ref("source", f"test-{key}", key),),
        )

    def _train(key: str, when: dt.datetime) -> TrainingSession:
        return TrainingSession(
            session_id=inst("session", f"train-{key}"),
            team=team,
            season=season,
            start_at=when,
            end_at=when + dt.timedelta(minutes=90),
            season_context=season_ctx,
            evidence_references=(ref("source", f"train-{key}", key),),
        )

    # Standard microcycle around Match 1 (Sat 2026-09-12) + Congested week (Matches 2-4 in 7 days).
    m1 = _match("m1", _at(2026, 9, 12, 15))
    m2 = _match("m2", _at(2026, 9, 19, 15))
    m3 = _match("m3", _at(2026, 9, 22, 19, 45))
    m4 = _match("m4", _at(2026, 9, 26, 15))
    t_w1_md4 = _test("w1-md4", _at(2026, 9, 8, 10))
    t_w1_md2 = _test("w1-md2", _at(2026, 9, 10, 10))
    t_w2_md2 = _test("w2-md2", _at(2026, 9, 17, 10))
    t_w2_mdp2 = _test("w2-mdp2", _at(2026, 9, 21, 10))
    t_w3_md2 = _test("w3-md2", _at(2026, 9, 24, 10))
    tr_w1_md1 = _train("w1-md1", _at(2026, 9, 11, 10))
    tr_w2_md1 = _train("w2-md1", _at(2026, 9, 18, 10))

    sessions: dict[str, FootballSession] = {
        "match_1": m1,
        "match_2": m2,
        "match_3": m3,
        "match_4": m4,
        "test_w1_md4": t_w1_md4,
        "test_w1_md2": t_w1_md2,
        "test_w2_md2": t_w2_md2,
        "test_w2_mdp2": t_w2_mdp2,
        "test_w3_md2": t_w3_md2,
        "train_w1_md1": tr_w1_md1,
        "train_w2_md1": tr_w2_md1,
    }

    entries_by_ath: dict[str, list[LongitudinalObservationEntry]] = {
        a.athlete_id.value: [] for a in athletes
    }
    family_catalog: dict[str, list[str]] = {}

    def _add(family: str, entry: LongitudinalObservationEntry) -> None:
        entries_by_ath[entry.football_context.athlete.athlete_id.value].append(entry)
        family_catalog.setdefault(family, []).append(entry.observation.observation_id.value)

    # Rich multi-occasion, multi-device CMJ (ATH-04 CM, ATH-02 CB).
    _add(
        "cmj",
        make_entry(
            key="ath04-cmj-fp-w1-md2",
            athlete=by_code["ATH-04"],
            team=team,
            season=season,
            season_ctx=season_ctx,
            session=t_w1_md2,
            target_match=m1,
            metric_key="cmj-jump-height-impulse-momentum",
            test_family_key="cmj",
            protocol_key="cmj-hands-on-hips",
            device_key="dual-force-plate-1000hz",
            estimator_key="impulse-momentum-v1",
            value=0.412,
            unit=METER,
            observed_at=t_w1_md2.start_at,
            binding=binding,
        ),
    )
    _add(
        "cmj",
        make_entry(
            key="ath04-cmj-fp-w2-md2",
            athlete=by_code["ATH-04"],
            team=team,
            season=season,
            season_ctx=season_ctx,
            session=t_w2_md2,
            target_match=m2,
            metric_key="cmj-jump-height-impulse-momentum",
            test_family_key="cmj",
            protocol_key="cmj-hands-on-hips",
            device_key="dual-force-plate-1000hz",
            estimator_key="impulse-momentum-v1",
            value=0.444,
            unit=METER,
            observed_at=t_w2_md2.start_at,
            binding=binding,
        ),
    )
    _add(
        "cmj",
        make_entry(
            key="ath04-cmj-mat-w2-md2",
            athlete=by_code["ATH-04"],
            team=team,
            season=season,
            season_ctx=season_ctx,
            session=t_w2_md2,
            target_match=m2,
            metric_key="cmj-jump-height-flight-time",
            test_family_key="cmj",
            protocol_key="cmj-hands-on-hips",
            device_key="optical-jump-mat",
            estimator_key="flight-time-ballistic-v2",
            value=0.451,
            unit=METER,
            observed_at=t_w2_md2.start_at + dt.timedelta(minutes=5),
            binding=binding,
        ),
    )
    _add(
        "cmj",
        make_entry(
            key="ath04-cmj-fp-w2-mdp2",
            athlete=by_code["ATH-04"],
            team=team,
            season=season,
            season_ctx=season_ctx,
            session=t_w2_mdp2,
            target_match=m2,
            metric_key="cmj-jump-height-impulse-momentum",
            test_family_key="cmj",
            protocol_key="cmj-hands-on-hips",
            device_key="dual-force-plate-1000hz",
            estimator_key="impulse-momentum-v1",
            value=0.398,
            unit=METER,
            observed_at=t_w2_mdp2.start_at,
            binding=binding,
        ),
    )
    _add(
        "cmj",
        make_entry(
            key="ath02-cmj-fp-w1-md2",
            athlete=by_code["ATH-02"],
            team=team,
            season=season,
            season_ctx=season_ctx,
            session=t_w1_md2,
            target_match=m1,
            metric_key="cmj-jump-height-impulse-momentum",
            test_family_key="cmj",
            protocol_key="cmj-hands-on-hips",
            device_key="dual-force-plate-1000hz",
            estimator_key="impulse-momentum-v1",
            value=0.390,
            unit=METER,
            observed_at=t_w1_md2.start_at,
            binding=binding,
        ),
    )
    _add(
        "cmj",
        make_entry(
            key="ath02-cmj-fp-w2-md2",
            athlete=by_code["ATH-02"],
            team=team,
            season=season,
            season_ctx=season_ctx,
            session=t_w2_md2,
            target_match=m2,
            metric_key="cmj-jump-height-impulse-momentum",
            test_family_key="cmj",
            protocol_key="cmj-hands-on-hips",
            device_key="dual-force-plate-1000hz",
            estimator_key="impulse-momentum-v1",
            value=0.398,
            unit=METER,
            observed_at=t_w2_md2.start_at,
            binding=binding,
        ),
    )

    # Representative observations across the remaining 11 fixed testing families.
    other_families = (
        (
            "dj",
            "ATH-05",
            "dj-reactive-strength-index",
            "dj-30cm",
            "dual-force-plate-1000hz",
            "rsi-v1",
            2.15,
            ARBITRARY_UNIT,
        ),
        (
            "imtp",
            "ATH-02",
            "imtp-peak-vertical-force",
            "imtp-standard",
            "dual-force-plate-1000hz",
            "peak-force-v1",
            3420.0,
            NEWTON,
        ),
        (
            "squat_vbt",
            "ATH-06",
            "squat-mean-concentric-velocity",
            "back-squat-70pct",
            "linear-encoder",
            "mcv-v1",
            0.72,
            METERS_PER_SECOND,
        ),
        (
            "bench_vbt",
            "ATH-01",
            "bench-mean-concentric-velocity",
            "bench-60pct",
            "linear-encoder",
            "mcv-v1",
            0.84,
            METERS_PER_SECOND,
        ),
        (
            "bench_press_throw",
            "ATH-01",
            "bpt-peak-velocity",
            "bpt-smith-30kg",
            "linear-encoder",
            "peak-vel-v1",
            2.18,
            METERS_PER_SECOND,
        ),
        (
            "medicine_ball_throw",
            "ATH-01",
            "mbt-distance",
            "mbt-seated-3kg",
            "tape-measure",
            "direct-distance-v1",
            5.45,
            METER,
        ),
        (
            "short_linear_sprint",
            "ATH-05",
            "sprint-10m-time",
            "sprint-10m-gates",
            "dual-beam-gates",
            "timing-gate-v1",
            1.74,
            SECOND,
        ),
        (
            "max_sprint_velocity",
            "ATH-05",
            "max-sprint-velocity",
            "flying-20m-radar",
            "radar-gun",
            "peak-speed-v1",
            9.35,
            METERS_PER_SECOND,
        ),
        (
            "cod_505",
            "ATH-03",
            "cod-505-time",
            "505-standard",
            "dual-beam-gates",
            "timing-gate-v1",
            2.21,
            SECOND,
        ),
        (
            "ift_30_15",
            "ATH-04",
            "ift-30-15-vift",
            "ift-30-15-pitch",
            "audio-pacing",
            "final-stage-v1",
            20.5,
            KM_PER_HOUR,
        ),
        (
            "rsa",
            "ATH-03",
            "rsa-percent-decrement",
            "rsa-6x30m",
            "dual-beam-gates",
            "s-dec-v1",
            5.8,
            PERCENT,
        ),
    )
    for fam, code, metric, proto, dev, est, val, unit in other_families:
        _add(
            fam,
            make_entry(
                key=f"{code.lower()}-{fam}-w1-md4",
                athlete=by_code[code],
                team=team,
                season=season,
                season_ctx=season_ctx,
                session=t_w1_md4,
                target_match=m1,
                metric_key=metric,
                test_family_key=fam,
                protocol_key=proto,
                device_key=dev,
                estimator_key=est,
                value=val,
                unit=unit,
                observed_at=t_w1_md4.start_at,
                binding=binding,
            ),
        )

    # External load / exposure (GNSS 10 Hz + optical tracking + provider-derived PlayerLoad).
    exp_m1 = MatchExposure(
        athlete=by_code["ATH-04"],
        participation_state=ParticipationState.STARTER,
        observed_duration_seconds=94.0 * 60.0,
        evidence_references=(ref("source", "m1-minutes", "match minutes"),),
        match_id=m1.match_id,
        match_session_id=m1.session_id,
    )
    exp_m2 = MatchExposure(
        athlete=by_code["ATH-04"],
        participation_state=ParticipationState.STARTER,
        observed_duration_seconds=92.0 * 60.0,
        evidence_references=(ref("source", "m2-minutes", "match minutes"),),
        match_id=m2.match_id,
        match_session_id=m2.session_id,
    )
    m1_end = m1.end_at
    m2_end = m2.end_at
    assert m1_end is not None and m2_end is not None
    _add(
        "external_load_exposure",
        make_entry(
            key="ath04-gnss-dist-m1",
            athlete=by_code["ATH-04"],
            team=team,
            season=season,
            season_ctx=season_ctx,
            session=m1,
            target_match=m1,
            metric_key="total-distance-gnss-10hz",
            test_family_key="external-load",
            protocol_key="match-gnss-10hz",
            device_key="gnss-vendor-a-10hz",
            estimator_key="vendor-gnss-distance-v1",
            value=10810.0,
            unit=METER,
            observed_at=m1_end,
            binding=binding,
            exposure=exp_m1,
            value_origin=ValueOrigin.DIRECT_MEASUREMENT,
        ),
    )
    _add(
        "external_load_exposure",
        make_entry(
            key="ath04-gnss-dist-m2",
            athlete=by_code["ATH-04"],
            team=team,
            season=season,
            season_ctx=season_ctx,
            session=m2,
            target_match=m2,
            metric_key="total-distance-gnss-10hz",
            test_family_key="external-load",
            protocol_key="match-gnss-10hz",
            device_key="gnss-vendor-a-10hz",
            estimator_key="vendor-gnss-distance-v1",
            value=11240.0,
            unit=METER,
            observed_at=m2_end,
            binding=binding,
            exposure=exp_m2,
            value_origin=ValueOrigin.DIRECT_MEASUREMENT,
        ),
    )
    _add(
        "external_load_exposure",
        make_entry(
            key="ath04-gnss-hsr-m1",
            athlete=by_code["ATH-04"],
            team=team,
            season=season,
            season_ctx=season_ctx,
            session=m1,
            target_match=m1,
            metric_key="hsr-distance-gt-5.5-mps",
            test_family_key="external-load",
            protocol_key="match-gnss-10hz-abs-5.5mps",
            device_key="gnss-vendor-a-10hz",
            estimator_key="vendor-gnss-threshold-v1",
            value=820.0,
            unit=METER,
            observed_at=m1_end,
            binding=binding,
            exposure=exp_m1,
            value_origin=ValueOrigin.MODEL_ESTIMATE,
        ),
    )
    _add(
        "external_load_exposure",
        make_entry(
            key="ath04-optical-hsr-m2",
            athlete=by_code["ATH-04"],
            team=team,
            season=season,
            season_ctx=season_ctx,
            session=m2,
            target_match=m2,
            metric_key="hsr-distance-gt-21.0-kmh",
            test_family_key="external-load",
            protocol_key="match-optical-25hz-abs-21kmh",
            device_key="optical-vendor-b-25hz",
            estimator_key="vendor-optical-threshold-v1",
            value=895.0,
            unit=METER,
            observed_at=m2_end,
            binding=binding,
            exposure=exp_m2,
            value_origin=ValueOrigin.MODEL_ESTIMATE,
        ),
    )
    _add(
        "external_load_exposure",
        make_entry(
            key="ath04-gnss-playerload-m1",
            athlete=by_code["ATH-04"],
            team=team,
            season=season,
            season_ctx=season_ctx,
            session=m1,
            target_match=m1,
            metric_key="vendor-playerload-proprietary",
            test_family_key="external-load",
            protocol_key="match-gnss-imu-proprietary",
            device_key="gnss-vendor-a-10hz",
            estimator_key="proprietary-unregistered-vendor-equation",
            value=1042.0,
            unit=ARBITRARY_UNIT,
            observed_at=m1_end,
            binding=binding,
            exposure=exp_m1,
            value_origin=ValueOrigin.MODEL_ESTIMATE,
            notes=(MetadataEntry("authority", "PROVIDER_DERIVED_NO_DYNAMISLM_EQUATION"),),
        ),
    )

    records = {
        a.athlete_id.value: build_longitudinal_record(
            athlete=a,
            entries=entries_by_ath[a.athlete_id.value],
            origin=LongitudinalRecordOrigin.SYNTHETIC_DETERMINISTIC,
        )
        for a in athletes
    }

    missing_sessions = (
        {
            "athlete_id": by_code["ATH-04"].athlete_id.value,
            "session_id": t_w3_md2.session_id.value,
            "family": "cmj",
            "reason": "CANCELLED_SESSION_PRESERVED_AS_MISSING_NOT_IMPUTED",
        },
        {
            "athlete_id": by_code["ATH-05"].athlete_id.value,
            "session_id": t_w2_md2.session_id.value,
            "family": "short_linear_sprint",
            "reason": "TIMING_GATE_FAULT_PRESERVED_AS_MISSING_NOT_IMPUTED",
        },
    )

    return FootballWorld(
        version=WORLD_VERSION,
        origin_tag=SYNTHETIC_TAG,
        club=club,
        team=team,
        season=season,
        season_context=season_ctx,
        competition=competition,
        athletes=athletes,
        athlete_positions=athlete_positions,
        sessions=sessions,
        records=records,
        population_qualifications=pop_quals,
        missing_sessions=missing_sessions,
        family_catalog={k: tuple(v) for k, v in family_catalog.items()},
        canonical_binding=binding,
    )
