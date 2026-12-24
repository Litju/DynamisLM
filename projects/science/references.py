"""Deterministic reference values for numeric Science B0 benchmark items.

Every numeric item names one formula here and its inputs. The validator
recomputes the value, so an item's stated answer is derived mechanically
rather than typed by hand. Gravity uses the repository's registered
standard value. These formulas are textbook relations for scoring development
questions; they add no measurement authority and register no new operation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

from dynamislm.measurement.cmj.weighing import STANDARD_GRAVITY_VALUE_M_PER_S2

G = STANDARD_GRAVITY_VALUE_M_PER_S2

Inputs = Mapping[str, object]


def _num(inputs: Inputs, key: str) -> float:
    value = inputs[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"input {key!r} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"input {key!r} must be finite")
    return float(value)


def _seq(inputs: Inputs, key: str) -> list[float]:
    value = inputs[key]
    if not isinstance(value, Sequence) or isinstance(value, str) or not value:
        raise ValueError(f"input {key!r} must be a non-empty list")
    return [_num({key: item}, key) for item in value]


def _positive(value: float, key: str) -> float:
    if value <= 0:
        raise ValueError(f"{key} must be positive")
    return value


def velocity_from_net_impulse(i: Inputs) -> float:
    initial = _num(i, "initial_velocity_ms") if "initial_velocity_ms" in i else 0.0
    return initial + _num(i, "impulse_ns") / _positive(_num(i, "mass_kg"), "mass_kg")


def jump_height_flight_time(i: Inputs) -> float:
    return G * _positive(_num(i, "flight_time_s"), "flight_time_s") ** 2 / 8


def power(i: Inputs) -> float:
    return _num(i, "force_n") * _num(i, "velocity_ms")


def moment(i: Inputs) -> float:
    return _num(i, "force_n") * _num(i, "distance_m")


def fick_vo2(i: Inputs) -> float:
    """Litres per minute from cardiac output (L/min) and a-vO2 (mL per 100 mL)."""
    return _num(i, "cardiac_output_l_min") * _num(i, "avo2_ml_per_100ml") * 10 / 1000


def net_force(i: Inputs) -> float:
    return _num(i, "peak_force_n") - _num(i, "baseline_force_n")


def ratio(i: Inputs) -> float:
    return _num(i, "numerator") / _positive(_num(i, "denominator"), "denominator")


def difference(i: Inputs) -> float:
    return _num(i, "a") - _num(i, "b")


def product(i: Inputs) -> float:
    return _num(i, "a") * _num(i, "b")


def load_velocity_1rm(i: Inputs) -> float:
    """Least-squares line of velocity on load, solved at the minimal velocity threshold."""
    loads, velocities = _seq(i, "loads_kg"), _seq(i, "velocities_ms")
    if len(loads) != len(velocities) or len(loads) < 2:
        raise ValueError("loads and velocities need at least two matched values")
    n = len(loads)
    mean_x, mean_y = sum(loads) / n, sum(velocities) / n
    sxx = sum((x - mean_x) ** 2 for x in loads)
    if sxx == 0:
        raise ValueError("loads must vary")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(loads, velocities, strict=True)) / sxx
    if slope >= 0:
        raise ValueError("velocity must fall with load")
    intercept = mean_y - slope * mean_x
    return (_num(i, "mvt_ms") - intercept) / slope


def allometric(i: Inputs) -> float:
    mass = _positive(_num(i, "mass_kg"), "mass_kg")
    return float(_num(i, "force_n") / mass ** _num(i, "exponent"))


def segment_velocity(i: Inputs) -> float:
    elapsed = _positive(_num(i, "t_end_s") - _num(i, "t_start_s"), "segment time")
    return _num(i, "distance_m") / elapsed


def percent_decrement(i: Inputs) -> float:
    times = [_positive(t, "sprint time") for t in _seq(i, "times_s")]
    return (sum(times) / (min(times) * len(times)) - 1) * 100


def mdc95_from_icc(i: Inputs) -> float:
    icc = _num(i, "icc")
    if not 0 <= icc <= 1:
        raise ValueError("icc must lie in [0, 1]")
    sem = _num(i, "sd") * math.sqrt(1 - icc)
    return 1.96 * math.sqrt(2) * sem


def limits_of_agreement(i: Inputs) -> tuple[float, float]:
    bias, sd = _num(i, "bias"), _positive(_num(i, "sd_diff"), "sd_diff")
    return (bias - 1.96 * sd, bias + 1.96 * sd)


def error_of_mean(i: Inputs) -> float:
    return _num(i, "error") / math.sqrt(_positive(_num(i, "n"), "n"))


def nyquist_rate(i: Inputs) -> float:
    return 2 * _positive(_num(i, "max_frequency_hz"), "max_frequency_hz")


def alias_frequency(i: Inputs) -> float:
    signal, fs = _num(i, "signal_hz"), _positive(_num(i, "sampling_hz"), "sampling_hz")
    folded = signal % fs
    return min(folded, fs - folded)


def individual_response_sd(i: Inputs) -> float:
    variance = _num(i, "sd_intervention") ** 2 - _num(i, "sd_control") ** 2
    if variance < 0:
        raise ValueError("control SD exceeds intervention SD")
    return math.sqrt(variance)


def familywise_error(i: Inputs) -> float:
    return float(1 - (1 - _num(i, "alpha")) ** _num(i, "tests"))


def fitness_fatigue_single(i: Inputs) -> float:
    t = _num(i, "t")
    fitness = _num(i, "k1") * math.exp(-t / _positive(_num(i, "tau1"), "tau1"))
    fatigue = _num(i, "k2") * math.exp(-t / _positive(_num(i, "tau2"), "tau2"))
    return _num(i, "w") * (fitness - fatigue)


FORMULAS: dict[str, Callable[[Inputs], float | tuple[float, float]]] = {
    "alias_frequency": alias_frequency,
    "allometric": allometric,
    "difference": difference,
    "error_of_mean": error_of_mean,
    "familywise_error": familywise_error,
    "fick_vo2": fick_vo2,
    "fitness_fatigue_single": fitness_fatigue_single,
    "individual_response_sd": individual_response_sd,
    "jump_height_flight_time": jump_height_flight_time,
    "limits_of_agreement": limits_of_agreement,
    "load_velocity_1rm": load_velocity_1rm,
    "mdc95_from_icc": mdc95_from_icc,
    "moment": moment,
    "net_force": net_force,
    "nyquist_rate": nyquist_rate,
    "percent_decrement": percent_decrement,
    "power": power,
    "product": product,
    "ratio": ratio,
    "segment_velocity": segment_velocity,
    "velocity_from_net_impulse": velocity_from_net_impulse,
}


def reference_value(formula: str, inputs: Inputs) -> tuple[float, ...]:
    """Return the reference value(s) for a numeric item as a tuple."""
    if formula not in FORMULAS:
        raise ValueError(f"unknown formula {formula!r}")
    value = FORMULAS[formula](inputs)
    return value if isinstance(value, tuple) else (value,)
