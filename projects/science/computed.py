"""RES-1029 release 3: registered computations of many kinds as training problems.

Every number of a problem is an authored synthetic input or the output of a registered operation,
which runs on typed synthetic evidence. The shown working is checked as an equation. Fixed wordings
of an Apache-2.0 model carry the text (``row-templates.json``).

Absolute change and the spread of trials are left out: the checkpoint screen asks for them.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from dynamislm.external_load.metrics import convert_external_load_value
from dynamislm.external_load.registry import (
    EXTERNAL_LOAD_KILOMETER,
    EXTERNAL_LOAD_KILOMETERS_PER_HOUR,
    EXTERNAL_LOAD_METER,
    EXTERNAL_LOAD_METERS_PER_SECOND,
)
from dynamislm.longitudinal.statistics.descriptive import calculate_window_descriptives
from dynamislm.measurement.cmj.weighing import STANDARD_GRAVITY
from dynamislm.measurement.drop_jump.metrics import flight_time_jump_height_metres
from dynamislm.measurement.field_testing import cod, rsa, sprint
from dynamislm.measurement.field_testing._common import (
    build_field_test_qualification_source_observation,
    normalize_field_test_qualification,
)
from dynamislm.measurement.field_testing.identity import (
    FieldTestArtifactHashScope,
    FieldTestArtifactStatus,
    FieldTestHashAlgorithm,
    FieldTestingAcquisitionRecord,
    FieldTestingSegmentDefinition,
    FieldTestingSourceArtifact,
    FieldTestQualificationStatus,
    FieldTestSensorModality,
    FieldTestSide,
)
from dynamislm.measurement.identity import (
    InstanceIdentifier,
    RegistryReference,
    ScientificIdentifier,
)
from dynamislm.measurement.observation import ObservationContext
from dynamislm.training_data.synthetic_science import make_support
from projects.harness.ledger import sha256

SETS = 5
_OPERATION = "dynamislm:registered-operation:"


@dataclass(frozen=True, slots=True)
class Problem:
    kind: str
    number: int
    domain: str
    operation: str
    inputs: tuple[str, ...]
    working: str
    result: str

    @property
    def lineage(self) -> str:
        return sha256(f"ENGINE-PROBLEM|{self.kind}".encode())


# ------------------------------------------------------------------ synthetic evidence


def _evidence(name: str, instance: str, trial: str) -> dict[str, Any]:
    artifact = InstanceIdentifier("artifact", f"SYNTHETIC-{name}")
    return {
        "observation_id": InstanceIdentifier("observation", f"SYNTHETIC-{name}"),
        "context": ObservationContext(
            context_id=InstanceIdentifier("context", f"SYNTHETIC-{name}"),
            athlete_id=InstanceIdentifier("athlete", "SYNTHETIC-player"),
            session_id=InstanceIdentifier("session", "SYNTHETIC-session"),
            test_instance_id=InstanceIdentifier("test-instance", instance),
            trial_id=InstanceIdentifier("trial", trial),
            observed_at=datetime(2026, 1, 1, tzinfo=UTC),
            population_context="SYNTHETIC footballer",
        ),
        "source_artifact": FieldTestingSourceArtifact(
            artifact_id=artifact,
            content_digest=f"sha256:{sha256(name.encode())}",
            media_type="application/vnd.synthetic.field-test",
            immutable=True,
            hash_algorithm=FieldTestHashAlgorithm.SHA256,
            hash_scope=FieldTestArtifactHashScope.CONTENT_BYTES,
            status=FieldTestArtifactStatus.VERIFIED,
        ),
        "acquisition": FieldTestingAcquisitionRecord(
            acquisition_id=InstanceIdentifier("acquisition", f"SYNTHETIC-{name}"),
            device=RegistryReference(
                ScientificIdentifier("synthetic-res1029", "device", "timing-gates", "1"),
                "SYNTHETIC timing gates",
            ),
            source_artifact_id=artifact,
            provider="SYNTHETIC",
            sensor_modality=FieldTestSensorModality.TIMING_GATE,
        ),
    }


def _qualifying(observation: Any, evidence: dict[str, Any]) -> Any:
    return build_field_test_qualification_source_observation(
        target_observation=observation,
        reported_status=FieldTestQualificationStatus.QUALIFIED,
        source_artifact=evidence["source_artifact"],
        acquisition=evidence["acquisition"],
    )


def _qualified(trial: Any, evidence: dict[str, Any]) -> Any:
    found = normalize_field_test_qualification(
        _qualifying(trial.observation, evidence), trial.observation
    )
    return replace(trial, source_qualification=found)


def _gate(name: str, end: float, seconds: float, trial: str) -> Any:
    evidence = _evidence(name, "sprint", trial)
    built = sprint.build_sprint_time_observation(
        protocol=sprint.linear_sprint_30m_protocol_v1(),
        split=sprint.cumulative_split(end),
        time_seconds=seconds,
        **evidence,
    )
    return _qualified(built, evidence)


def _value(result: Any) -> float:
    """The number of an operation. A refusal has none, so it stops the build."""
    value = getattr(result, "value", None)
    if value is None:
        raise ValueError(f"the registered operation refused: {result}")
    return float(value)


def _interval(start: float, end: float, first: float, second: float) -> Any:
    found = sprint.derive_interval_split(
        _gate("gate-a", start, first, "one"), _gate("gate-b", end, second, "one")
    )
    if not isinstance(found, sprint.SprintTimeObservation):
        raise ValueError(f"the registered operation refused: {found}")
    return found


def _repeated(times: Sequence[float], operation: Callable[..., Any]) -> float:
    protocol = rsa.rsa_6x40m_shuttle_protocol_v1()
    group = InstanceIdentifier("rsa-set", "SYNTHETIC-set")
    trials = []
    for number, seconds in enumerate(times, 1):
        evidence = _evidence(f"rsa-{number}", "rsa", f"rsa-{number}")
        built = rsa.build_rsa_repetition_observation(
            protocol=protocol,
            set_id=group,
            sprint_index=number,
            time_seconds=seconds,
            **evidence,
        )
        trials.append(_qualified(built, evidence))
    evidence = _evidence("rsa-criterion", "rsa", "rsa-criterion")
    source = rsa.build_rsa_criterion_sprint_source_observation(
        protocol=protocol, set_id=group, time_seconds=min(times), **evidence
    )
    criterion = rsa.build_rsa_criterion_sprint_evidence(
        source_observation=source,
        source_qualification_observation=_qualifying(source, evidence),
        set_id=group,
    )
    return _value(operation(tuple(trials), criterion))


def _deficit(turn: float, straight: float) -> float:
    """Three equal trials on each side, so that the registered means are the stated values."""
    turns = []
    for number in range(3):
        evidence = _evidence(f"turn-{number}", "505", f"turn-{number}")
        built = cod.build_standard_505_trial_observation(
            protocol=cod.standard_505_protocol_v1(),
            side=FieldTestSide.LEFT,
            time_seconds=turn,
            **evidence,
        )
        turns.append(_qualified(built, evidence))
    line = tuple(_gate(f"line-{n}", 10.0, straight, f"line-{n}") for n in range(3))
    mean = cod.aggregate_standard_505_trials(tuple(turns))
    reference = sprint.aggregate_linear_sprint_30m_reference(line)
    return _value(cod.calculate_cod_deficit(mean, reference))  # type: ignore[arg-type]


def _window(values: Sequence[float], estimand: str) -> float:
    result = calculate_window_descriptives(make_support("res1029-window", tuple(values)))
    for estimate in getattr(result, "estimates", ()):
        if f":{estimand}@" in estimate.estimand.stable_id:
            return float(estimate.value)
    raise ValueError(f"the registered operation gave no {estimand}")


# ------------------------------------------------------------------ the problems


def _listed(values: Sequence[float], unit: str, digits: int) -> str:
    shown = [f"{v:.{digits}f} {unit}" for v in values]
    return ", ".join(shown[:-1]) + " and " + shown[-1]


def _sum(values: Sequence[float], unit: str, digits: int) -> str:
    return " + ".join(f"{v:.{digits}f} {unit}" for v in values)


def _sprints(rng: random.Random) -> list[float]:
    """Six different times that mostly become slower. The first is the best."""
    best = 7.0 + rng.randrange(0, 60) / 100
    steps = [0.0, *(sorted(rng.sample(range(4, 60), 5)))]
    times = [round(best + s / 100, 2) for s in steps]
    times[3], times[4] = times[4], times[3]
    return times


def _jumps(rng: random.Random) -> list[float]:
    base = 330 + rng.randrange(0, 70)
    return [round((base + step) / 1000, 3) for step in rng.sample(range(0, 34), 5)]


def _speed(kind: str, rng: random.Random) -> Problem:
    if kind == "speed-ms":
        value = 18 + rng.randrange(1, 150) / 10
        out = convert_external_load_value(
            value, EXTERNAL_LOAD_KILOMETERS_PER_HOUR, EXTERNAL_LOAD_METERS_PER_SECOND
        )
        given, result, working = f"{value:.1f} km/h", f"{out:.2f} m/s", "{} / 3.6 = {}"
    else:
        value = 5 + rng.randrange(1, 45) / 10
        out = convert_external_load_value(
            value, EXTERNAL_LOAD_METERS_PER_SECOND, EXTERNAL_LOAD_KILOMETERS_PER_HOUR
        )
        given, result, working = f"{value:.1f} m/s", f"{out:.1f} km/h", "{} * 3.6 = {}"
    number = given.split()[0]
    return Problem(
        kind,
        0,
        "measurement",
        f"{_OPERATION}unit-normalization@1.0.0",
        (given,),
        working.format(number, result.split()[0]),
        result,
    )


def _distance(rng: random.Random) -> Problem:
    value = 4 + rng.randrange(1, 75) / 10
    out = convert_external_load_value(value, EXTERNAL_LOAD_KILOMETER, EXTERNAL_LOAD_METER)
    return Problem(
        "UNIT_CONVERSION",
        0,
        "football_field",
        f"{_OPERATION}unit-normalization@1.0.0",
        (f"{value:.1f} km",),
        f"{value:.1f} * 1000 = {out:.0f}",
        f"{out:.0f} m",
    )


def _gates(kind: str, rng: random.Random) -> Problem:
    start, end = rng.choice([(5.0, 10.0), (10.0, 20.0), (5.0, 20.0), (20.0, 30.0)])
    first = round(0.2 + start / 6.2 + rng.randrange(0, 20) / 100, 2)
    elapsed = round((end - start) / (6.6 + rng.randrange(0, 15) / 10), 2)
    second = round(first + elapsed, 2)
    interval = _interval(start, end, first, second)
    split = f"{interval.source_time_seconds:.2f} s"
    if kind == "split":
        return Problem(
            kind,
            0,
            "football_field",
            f"{_OPERATION}sprint-interval-split-v1@1.0.0",
            (f"{start:.0f} m", f"{first:.2f} s", f"{end:.0f} m", f"{second:.2f} s"),
            f"{second:.2f} s - {first:.2f} s = {split}",
            split,
        )
    segment = FieldTestingSegmentDefinition(f"{start:.0f}-{end:.0f}m", start, end)
    velocity = _value(sprint.derive_segment_average_velocity(interval, segment))
    return Problem(
        kind,
        0,
        "football_field",
        f"{_OPERATION}sprint-segment-average-velocity-v1@1.0.0",
        (f"{end - start:.0f} m", split),
        f"{end - start:.0f} m / {split} = {velocity:.2f} m/s",
        f"{velocity:.2f} m/s",
    )


def _rsa(kind: str, rng: random.Random) -> Problem:
    times = _sprints(rng)
    total = _repeated(times, rsa.calculate_rsa_total_time)
    if kind == "rsa-total":
        operation, result = "rsa-total-time-v1", f"{total:.2f} s"
        working = f"{_sum(times, 's', 2)} = {result}"
    elif kind == "rsa-mean":
        operation = "rsa-mean-time-v1"
        result = f"{_repeated(times, rsa.calculate_rsa_mean_time):.2f} s"
        working = f"({_sum(times, 's', 2)}) / 6 = {result}"
    else:
        operation = "rsa-percent-decrement-s-dec-v1"
        result = f"{_repeated(times, rsa.calculate_rsa_percent_decrement):.2f} %"
        working = (
            f"100 * ({total:.2f} / (6 * {min(times):.2f}) - 1) = {result.split()[0]}, "
            f"with the total time {total:.2f} s and the best time {min(times):.2f} s"
        )
    return Problem(
        kind,
        0,
        "football_field",
        f"{_OPERATION}{operation}@1.0.0",
        (_listed(times, "s", 2),),
        working,
        result,
    )


def _turn(rng: random.Random) -> Problem:
    straight = round(1.70 + rng.randrange(0, 20) / 100, 2)
    turn = round(straight + 0.45 + rng.randrange(0, 30) / 100, 2)
    result = f"{_deficit(turn, straight):.2f} s"
    return Problem(
        "cod-deficit",
        0,
        "football_field",
        f"{_OPERATION}505-cod-deficit-mean-505-minus-mean-10m-v1@1.0.0",
        (f"{turn:.2f} s", f"{straight:.2f} s"),
        f"{turn:.2f} s - {straight:.2f} s = {result}",
        result,
    )


def _flight(rng: random.Random) -> Problem:
    seconds = round(0.44 + rng.randrange(1, 130) / 1000, 3)
    result = f"{flight_time_jump_height_metres(seconds, STANDARD_GRAVITY):.3f} m"
    gravity = STANDARD_GRAVITY.value_m_per_s2
    return Problem(
        "flight-height",
        0,
        "biomechanics",
        f"{_OPERATION}drop-jump-flight-time-jump-height-v1@1.0.0",
        (f"{seconds:.3f} s",),
        f"{gravity} m/s^2 * ({seconds:.3f} s)^2 / 8 = {result}",
        result,
    )


def _session(kind: str, rng: random.Random) -> Problem:
    values = _jumps(rng)
    estimand = kind.removeprefix("window-")
    result = f"{_window(values, estimand):.{4 if estimand == 'mean' else 3}f} m"
    working = {
        "mean": f"({_sum(values, 'm', 3)}) / 5 = {result}",
        "median": _listed(sorted(values), "m", 3),
        "range": f"{max(values):.3f} m - {min(values):.3f} m = {result}",
    }[estimand]
    return Problem(
        kind,
        0,
        "statistics_methods",
        f"{_OPERATION}longitudinal-window-descriptives-v1@1.0.0",
        (_listed(values, "m", 3),),
        working,
        result,
    )


_KINDS: dict[str, Callable[[random.Random], Problem]] = {
    "UNIT_CONVERSION": _distance,
    "speed-ms": lambda rng: _speed("speed-ms", rng),
    "speed-kmh": lambda rng: _speed("speed-kmh", rng),
    "split": lambda rng: _gates("split", rng),
    "segment": lambda rng: _gates("segment", rng),
    "rsa-total": lambda rng: _rsa("rsa-total", rng),
    "rsa-mean": lambda rng: _rsa("rsa-mean", rng),
    "rsa-decrement": lambda rng: _rsa("rsa-decrement", rng),
    "cod-deficit": _turn,
    "flight-height": _flight,
    "window-mean": lambda rng: _session("window-mean", rng),
    "window-median": lambda rng: _session("window-median", rng),
    "window-range": lambda rng: _session("window-range", rng),
}


def problems(sets: int = SETS) -> list[Problem]:
    """``sets`` problems of each kind with different inputs, by a fresh run of the operations."""
    found = []
    for kind, build in _KINDS.items():
        seen: set[tuple[str, ...]] = set()
        number = 0
        while len(seen) < sets:
            made = build(random.Random(f"RES-1029|{kind}|{number}"))
            if made.inputs not in seen:
                seen.add(made.inputs)
                found.append(replace(made, number=number))
            number += 1
    return found
